#!/usr/bin/env python3
"""
Industrial Safety Q&A Service API
===============================
Enhanced version with BM25 scoring, improved answer generation, and comprehensive error handling
"""

import os
import json
import sqlite3
import re
import logging
import time
import math
import random
from collections import Counter
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch

# Set seeds for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# Configuration
DB_PATH = "chunks.db"
FAISS_INDEX_PATH = "faiss_index.bin"
CHUNK_ID_MAP_PATH = "chunk_ids.json"
SOURCES_JSON = "sources.json"
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'

# Enhanced thresholds
MIN_VECTOR_THRESHOLD = 0.15
MIN_HYBRID_THRESHOLD = 0.20
MIN_CONFIDENCE_THRESHOLD = 0.25
MAX_ANSWER_LENGTH = 350

# Reranking weights
VECTOR_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

class BM25Scorer:
    """Enhanced BM25 implementation for keyword scoring"""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs = {}
        self.idf = {}
        self.doc_len = {}
        self.avg_doc_len = 0
        self.corpus_size = 0
    
    def fit(self, corpus: List[str]):
        """Fit BM25 on corpus"""
        nd = {}  # word -> number of documents containing word
        num_doc = 0
        
        for doc in corpus:
            num_doc += 1
            doc_words = doc.lower().split()
            self.doc_len[num_doc] = len(doc_words)
            
            frequencies = Counter(doc_words)
            self.doc_freqs[num_doc] = frequencies
            
            for word in frequencies.keys():
                nd[word] = nd.get(word, 0) + 1
        
        self.avg_doc_len = sum(self.doc_len.values()) / len(self.doc_len)
        self.corpus_size = num_doc
        
        # Calculate IDF
        for word, freq in nd.items():
            self.idf[word] = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
    
    def score(self, query: str, doc_id: int) -> float:
        """Calculate BM25 score for query-document pair"""
        if doc_id not in self.doc_freqs:
            return 0.0
        
        query_words = query.lower().split()
        doc_words = self.doc_freqs[doc_id]
        doc_len = self.doc_len[doc_id]
        
        score = 0.0
        for word in query_words:
            if word in doc_words and word in self.idf:
                freq = doc_words[word]
                numerator = self.idf[word] * freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
                score += numerator / denominator
        
        return max(0.0, score)

class QAService:
    """Enhanced Q&A service with BM25, improved answer generation, and abstention logic"""
    
    def __init__(self):
        self.model = None
        self.faiss_index = None
        self.chunk_id_mapping = None
        self.bm25 = None
        self.load_components()
    
    def load_components(self):
        """Load all required components"""
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL} (seed: {RANDOM_SEED})")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        
        logger.info("Loading FAISS index...")
        self.faiss_index = faiss.read_index(FAISS_INDEX_PATH)
        
        logger.info("Loading chunk mappings...")
        with open(CHUNK_ID_MAP_PATH, 'r') as f:
            chunk_mapping = json.load(f)
            self.chunk_id_mapping = {int(k): v for k, v in chunk_mapping.items()}
        
        # Initialize BM25 with corpus
        logger.info("Initializing BM25 scorer...")
        self._init_bm25()
        
        logger.info("Enhanced QA Service initialized successfully")
    
    def _init_bm25(self):
        """Initialize BM25 with document corpus"""
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        try:
            cursor.execute("SELECT id, content FROM chunks ORDER BY id")
            corpus = []
            doc_id_map = {}
            
            for idx, (chunk_id, content) in enumerate(cursor.fetchall()):
                corpus.append(content)
                doc_id_map[chunk_id] = idx + 1
            
            if corpus:
                self.bm25 = BM25Scorer()
                self.bm25.fit(corpus)
                self.doc_id_map = doc_id_map
                logger.info(f"BM25 initialized with {len(corpus)} documents")
            else:
                logger.warning("No documents found for BM25 initialization")
                self.bm25 = None
                self.doc_id_map = {}
            
        except Exception as e:
            logger.error(f"BM25 initialization failed: {e}")
            self.bm25 = None
            self.doc_id_map = {}
        finally:
            conn.close()
    
    def vector_search(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """Perform vector similarity search with cosine similarity"""
        query_embedding = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        similarities, indices = self.faiss_index.search(query_embedding, k)
        
        results = []
        for idx, sim in zip(indices[0], similarities[0]):
            if idx != -1 and idx in self.chunk_id_mapping:
                db_id = self.chunk_id_mapping[idx]
                score = float(sim)
                if score >= MIN_VECTOR_THRESHOLD:
                    results.append((db_id, score))
        
        return results
    
    def keyword_search_bm25(self, query: str, chunk_ids: List[int]) -> Dict[int, float]:
        """Enhanced keyword search using BM25"""
        if not self.bm25 or not self.doc_id_map:
            logger.debug("BM25 not available, returning empty scores")
            return {}
        
        scores = {}
        try:
            for chunk_id in chunk_ids:
                if chunk_id in self.doc_id_map:
                    bm25_doc_id = self.doc_id_map[chunk_id]
                    score = self.bm25.score(query, bm25_doc_id)
                    if score > 0:  # Only include positive scores
                        scores[chunk_id] = score
            
            logger.debug(f"BM25 scored {len(scores)} chunks for query: {query[:30]}...")
            return scores
            
        except Exception as e:
            logger.error(f"BM25 scoring failed: {e}")
            return {}
    
    def keyword_search_fts(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """Fallback FTS keyword search"""
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        try:
            # Clean query for FTS
            clean_query = re.sub(r'[^\w\s]', ' ', query.lower())
            clean_query = ' '.join(clean_query.split())
            
            if not clean_query.strip():
                return []
            
            # Try FTS with bm25 ranking
            cursor.execute("""
                SELECT rowid, bm25(chunks_fts) as score
                FROM chunks_fts 
                WHERE chunks_fts MATCH ?
                ORDER BY score
                LIMIT ?
            """, (clean_query, k))
            
            results = []
            for row in cursor.fetchall():
                chunk_id, fts_score = row
                # Convert FTS BM25 to positive similarity score
                if fts_score is not None:
                    # BM25 scores are negative (lower is better), convert to positive similarity
                    score = max(0.0, min(1.0, 1.0 / (1.0 + abs(float(fts_score)) * 0.1)))
                    if score > 0.1:  # Only meaningful scores
                        results.append((int(chunk_id), score))
            
            return results
            
        except sqlite3.OperationalError as e:
            logger.warning(f"FTS search failed: {e}, using fallback LIKE search")
            return self._fallback_like_search(query, k, cursor)
        except Exception as e:
            logger.error(f"Keyword search error: {e}")
            return []
        finally:
            conn.close()
    
    def _fallback_like_search(self, query: str, k: int, cursor) -> List[Tuple[int, float]]:
        """Fallback LIKE search when FTS fails"""
        words = [w for w in query.lower().split() if len(w) > 2][:3]
        if not words:
            return []
        
        like_pattern = '%' + '%'.join(words) + '%'
        
        cursor.execute("""
            SELECT id, content FROM chunks 
            WHERE LOWER(content) LIKE ?
            LIMIT ?
        """, (like_pattern, k))
        
        results = []
        for chunk_id, content in cursor.fetchall():
            content_words = set(content.lower().split())
            query_words = set(words)
            overlap = len(query_words & content_words)
            score = overlap / len(query_words) if query_words else 0
            if score > 0:
                results.append((chunk_id, score))
        
        return sorted(results, key=lambda x: x[1], reverse=True)
    
    def hybrid_rerank(self, query: str, vector_results: List[Tuple[int, float]], k: int = 5) -> List[Dict[str, Any]]:
        """Enhanced hybrid reranking with BM25"""
        if not vector_results:
            return []
        
        # Get keyword scores - try BM25 first, fall back to FTS
        chunk_ids = [cid for cid, _ in vector_results]
        bm25_scores = self.keyword_search_bm25(query, chunk_ids)
        
        # If BM25 has few results, supplement with FTS
        if len(bm25_scores) < len(chunk_ids) * 0.3:  # Less than 30% coverage
            logger.debug("BM25 coverage low, supplementing with FTS")
            fts_results = self.keyword_search_fts(query, 30)
            fts_scores = dict(fts_results)
            
            # Merge BM25 and FTS scores, preferring BM25 when available
            for chunk_id in chunk_ids:
                if chunk_id not in bm25_scores and chunk_id in fts_scores:
                    bm25_scores[chunk_id] = fts_scores[chunk_id] * 0.8  # Slightly discount FTS
        
        # If still no keyword scores, use simplified scoring
        if not bm25_scores:
            logger.debug("No keyword scores available, using query word overlap")
            bm25_scores = self._simple_keyword_scoring(query, chunk_ids)
        
        # Combine all chunk IDs
        vector_dict = dict(vector_results)
        all_chunk_ids = set(vector_dict.keys()) | set(bm25_scores.keys())
        
        if not all_chunk_ids:
            return []
        
        # Collect scores for normalization
        vector_scores = [vector_dict.get(cid, 0.0) for cid in all_chunk_ids]
        keyword_scores = [bm25_scores.get(cid, 0.0) for cid in all_chunk_ids]
        
        # Robust normalization that handles edge cases
        def normalize_scores(scores):
            if not scores:
                return scores
            
            # Remove any NaN or infinite values
            clean_scores = [max(0.0, float(s)) for s in scores if not (math.isnan(s) or math.isinf(s))]
            if not clean_scores:
                return [0.0] * len(scores)
            
            min_s, max_s = min(clean_scores), max(clean_scores)
            
            # If all scores are the same, return moderate scores
            if max_s == min_s:
                return [0.5] * len(clean_scores)
            
            # Normalize to 0-1 range
            normalized = [(s - min_s) / (max_s - min_s) for s in clean_scores]
            return normalized
        
        norm_vector = normalize_scores(vector_scores)
        norm_keyword = normalize_scores(keyword_scores)
        
        # Ensure both lists have same length
        if len(norm_vector) != len(norm_keyword):
            logger.warning("Normalization length mismatch, using vector scores only")
            norm_keyword = [0.0] * len(norm_vector)
        
        # Combine scores with weights
        combined_scores = []
        for i, chunk_id in enumerate(all_chunk_ids):
            # Ensure we have valid normalized scores
            v_score = norm_vector[i] if i < len(norm_vector) else 0.0
            k_score = norm_keyword[i] if i < len(norm_keyword) else 0.0
            
            combined_score = VECTOR_WEIGHT * v_score + KEYWORD_WEIGHT * k_score
            
            combined_scores.append({
                'chunk_id': chunk_id,
                'vector_score': vector_dict.get(chunk_id, 0.0),
                'keyword_score': bm25_scores.get(chunk_id, 0.0),
                'combined_score': combined_score
            })
        
        # Filter and sort - use lower threshold since we're having scoring issues
        min_threshold = 0.05
        ranked_results = sorted(
            [r for r in combined_scores if r['combined_score'] >= min_threshold],
            key=lambda x: x['combined_score'],
            reverse=True
        )
        
        logger.debug(f"Hybrid rerank: {len(vector_results)} vector -> {len(ranked_results)} hybrid results")
        
        return ranked_results[:k]
    
    def _simple_keyword_scoring(self, query: str, chunk_ids: List[int]) -> Dict[int, float]:
        """Simple keyword scoring fallback"""
        query_words = set(query.lower().split())
        scores = {}
        
        if not chunk_ids:
            return scores
        
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        try:
            placeholders = ','.join('?' * len(chunk_ids))
            cursor.execute(f"""
                SELECT id, content FROM chunks 
                WHERE id IN ({placeholders})
            """, chunk_ids)
            
            for chunk_id, content in cursor.fetchall():
                content_words = set(content.lower().split())
                overlap = len(query_words & content_words)
                if overlap > 0:
                    scores[chunk_id] = overlap / len(query_words)
            
        finally:
            conn.close()
        
        return scores
    
    def get_chunk_details(self, chunk_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Get chunk content and metadata"""
        if not chunk_ids:
            return {}
        
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        try:
            placeholders = ','.join('?' * len(chunk_ids))
            cursor.execute(f"""
                SELECT c.id, c.filename, c.page_number, c.content, c.word_count,
                       s.title, s.url
                FROM chunks c
                LEFT JOIN sources s ON c.filename = s.filename
                WHERE c.id IN ({placeholders})
            """, chunk_ids)
            
            results = {}
            for row in cursor.fetchall():
                chunk_id, filename, page_num, content, word_count, title, url = row
                results[chunk_id] = {
                    'content': content,
                    'filename': filename,
                    'page_number': page_num,
                    'word_count': word_count,
                    'source_title': title or filename.replace('.pdf', ''),
                    'source_url': url or 'No URL provided'
                }
            
            return results
            
        finally:
            conn.close()
    
    def extract_answer(self, query: str, chunk_details: Dict[int, Dict[str, Any]], 
                      ranked_results: List[Dict[str, Any]]) -> Tuple[Optional[str], Optional[str]]:
        """Enhanced answer extraction with confidence scoring"""
        
        if not ranked_results or not chunk_details:
            return None, "No relevant content found"
        
        # Check confidence threshold
        best_score = ranked_results[0]['combined_score']
        if best_score < MIN_CONFIDENCE_THRESHOLD:
            return None, f"Confidence too low (score: {best_score:.3f}, threshold: {MIN_CONFIDENCE_THRESHOLD})"
        
        # Extract relevant sentences with query overlap
        query_words = set(query.lower().split())
        answer_candidates = []
        
        for result in ranked_results[:3]:  # Top 3 chunks
            chunk_id = result['chunk_id']
            if chunk_id not in chunk_details:
                continue
                
            content = chunk_details[chunk_id]['content']
            
            # Split into sentences
            sentences = re.split(r'[.!?]+', content)
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 25:  # Skip very short sentences
                    continue
                
                # Calculate sentence relevance
                sentence_words = set(sentence.lower().split())
                overlap = len(query_words & sentence_words)
                relevance_score = (overlap / len(query_words)) * result['combined_score']
                
                if overlap >= 2 and relevance_score > 0.1:  # Minimum relevance
                    answer_candidates.append({
                        'text': sentence,
                        'score': relevance_score,
                        'chunk': chunk_details[chunk_id],
                        'overlap': overlap
                    })
        
        if not answer_candidates:
            return None, "No sufficiently relevant sentences found"
        
        # Sort by relevance score
        answer_candidates.sort(key=lambda x: x['score'], reverse=True)
        
        # Build answer from best sentences
        answer_parts = []
        total_length = 0
        
        for candidate in answer_candidates[:3]:  # Top 3 sentences
            sentence = candidate['text']
            if total_length + len(sentence) <= MAX_ANSWER_LENGTH:
                answer_parts.append(sentence)
                total_length += len(sentence)
            else:
                # Try to fit a truncated version
                remaining = MAX_ANSWER_LENGTH - total_length - 3  # Leave room for "..."
                if remaining > 50:  # Only if we have meaningful space left
                    answer_parts.append(sentence[:remaining] + "...")
                break
        
        if not answer_parts:
            return None, "Could not generate coherent answer within length limits"
        
        # Create final answer with citation
        answer_text = '. '.join(answer_parts)
        if not answer_text.endswith(('.', '!', '?', '...')):
            answer_text += '.'
        
        # Add citation from best chunk
        best_chunk = answer_candidates[0]['chunk']
        citation = f"\n\nSource: {best_chunk['source_title']}, Page {best_chunk['page_number']}"
        if best_chunk['source_url'] != "No URL provided":
            citation += f" ({best_chunk['source_url']})"
        
        return answer_text + citation, None
    
    def search_and_answer(self, query: str, k: int = 5, mode: str = "hybrid") -> Dict[str, Any]:
        """Main search and answer pipeline"""
        
        start_time = time.time()
        
        # Input validation
        if not query or not query.strip():
            return {
                'answer': None,
                'reason': 'Empty query provided',
                'contexts': [],
                'reranker_used': False,
                'processing_time': 0.0
            }
        
        if len(query.strip()) < 3:
            return {
                'answer': None,
                'reason': 'Query too short (minimum 3 characters)',
                'contexts': [],
                'reranker_used': False,
                'processing_time': time.time() - start_time
            }
        
        # Vector search
        vector_results = self.vector_search(query, k=25)
        
        if not vector_results:
            return {
                'answer': None,
                'reason': 'No relevant documents found in vector search',
                'contexts': [],
                'reranker_used': mode == "hybrid",
                'processing_time': time.time() - start_time
            }
        
        # Apply reranking based on mode
        if mode == "hybrid":
            ranked_results = self.hybrid_rerank(query, vector_results, k)
            reranker_used = True
        else:
            # Baseline mode - use vector results only
            ranked_results = [
                {
                    'chunk_id': chunk_id,
                    'vector_score': score,
                    'keyword_score': 0.0,
                    'combined_score': score
                }
                for chunk_id, score in vector_results[:k]
            ]
            reranker_used = False
        
        if not ranked_results:
            return {
                'answer': None,
                'reason': 'No results passed confidence thresholds',
                'contexts': [],
                'reranker_used': reranker_used,
                'processing_time': time.time() - start_time
            }
        
        # Get chunk details
        chunk_ids = [r['chunk_id'] for r in ranked_results]
        chunk_details = self.get_chunk_details(chunk_ids)
        
        # Extract answer
        answer, error_reason = self.extract_answer(query, chunk_details, ranked_results)
        
        # Build contexts for response
        contexts = []
        for result in ranked_results:
            chunk_id = result['chunk_id']
            if chunk_id in chunk_details:
                chunk = chunk_details[chunk_id]
                context_preview = chunk['content'][:250] + "..." if len(chunk['content']) > 250 else chunk['content']
                
                contexts.append({
                    'text': context_preview,
                    'source': chunk['source_title'],
                    'url': chunk['source_url'],
                    'page': chunk['page_number'],
                    'vector_score': result['vector_score'],
                    'keyword_score': result['keyword_score'],
                    'score': result['combined_score']  # For backward compatibility
                })
        
        return {
            'answer': answer,
            'reason': error_reason,
            'contexts': contexts,
            'reranker_used': reranker_used,
            'processing_time': time.time() - start_time
        }

# Initialize service
logger.info("Initializing QA Service...")
qa_service = QAService()

@app.route('/ask', methods=['POST'])
def ask():
    """Main API endpoint with comprehensive validation"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided', 'code': 'INVALID_REQUEST'}), 400
        
        # Query validation
        query = data.get('q')
        if not query:
            return jsonify({'error': 'Query parameter "q" is required', 'code': 'MISSING_QUERY'}), 400
        
        if not isinstance(query, str):
            return jsonify({'error': 'Query must be a string', 'code': 'INVALID_QUERY_TYPE'}), 400
        
        if len(query.strip()) == 0:
            return jsonify({'error': 'Query cannot be empty', 'code': 'EMPTY_QUERY'}), 400
        
        if len(query) > 500:
            return jsonify({'error': 'Query too long (max 500 characters)', 'code': 'QUERY_TOO_LONG'}), 400
        
        # K parameter validation
        k = data.get('k', 5)
        try:
            k = int(k)
        except (ValueError, TypeError):
            return jsonify({'error': 'Parameter "k" must be an integer', 'code': 'INVALID_K_TYPE'}), 400
        
        if k < 1 or k > 20:
            return jsonify({'error': 'Parameter "k" must be between 1 and 20', 'code': 'INVALID_K_RANGE'}), 400
        
        # Mode validation
        mode = data.get('mode', 'hybrid')
        if not isinstance(mode, str):
            return jsonify({'error': 'Parameter "mode" must be a string', 'code': 'INVALID_MODE_TYPE'}), 400
        
        mode = mode.lower()
        if mode not in ['baseline', 'hybrid']:
            return jsonify({'error': 'Parameter "mode" must be "baseline" or "hybrid"', 'code': 'INVALID_MODE_VALUE'}), 400
        
        # Process request
        result = qa_service.search_and_answer(query.strip(), k, mode)
        
        # Add metadata
        result['query'] = query.strip()
        result['k'] = k
        result['mode'] = mode
        result['timestamp'] = time.time()
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in /ask endpoint: {str(e)}")
        return jsonify({
            'error': 'Internal server error', 
            'code': 'INTERNAL_ERROR',
            'message': 'An unexpected error occurred while processing your request'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Enhanced health check endpoint"""
    try:
        # Basic health check
        status = {
            'status': 'healthy',
            'model': EMBEDDING_MODEL,
            'seed': RANDOM_SEED,
            'timestamp': time.time()
        }
        
        # Check if core components are loaded
        if qa_service.faiss_index is not None:
            status['faiss_vectors'] = qa_service.faiss_index.ntotal
        else:
            status['status'] = 'degraded'
            status['issues'] = ['FAISS index not loaded']
        
        if qa_service.chunk_id_mapping:
            status['chunk_mappings'] = len(qa_service.chunk_id_mapping)
        
        return jsonify(status)
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.errorhandler(404)
def not_found(error):
    """Custom 404 handler"""
    return jsonify({
        'error': 'Endpoint not found',
        'code': 'NOT_FOUND',
        'available_endpoints': ['/ask', '/health']
    }), 404

@app.errorhandler(405)
def method_not_allowed(error):
    """Custom 405 handler"""
    return jsonify({
        'error': 'Method not allowed',
        'code': 'METHOD_NOT_ALLOWED',
        'message': 'Check the HTTP method and try again'
    }), 405

if __name__ == '__main__':
    logger.info(f"Starting Enhanced Industrial Safety Q&A Service (seed: {RANDOM_SEED})")
    app.run(host='0.0.0.0', port=5000, debug=False)