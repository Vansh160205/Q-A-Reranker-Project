#!/usr/bin/env python3
"""
Document Ingestion for Industrial Safety Q&A
===========================================
Enhanced version with reproducibility and improved chunking
"""

import os
import json
import sqlite3
import re
import logging
import hashlib
import random
from pathlib import Path
from typing import List, Tuple, Dict

import PyPDF2
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import torch

# Set seeds for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# Configuration
PDF_DIR = "industry-safety-pdfs"
SOURCES_JSON = "sources.json"
DB_PATH = "chunks.db"
FAISS_INDEX_PATH = "faiss_index.bin"
CHUNK_ID_MAP_PATH = "chunk_ids.json"
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'

# Enhanced chunking parameters
CHUNK_SIZE_WORDS = 280
OVERLAP_WORDS = 70
MIN_CHUNK_WORDS = 40

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def clean_text(text: str) -> str:
    """Clean and normalize extracted text"""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Fix common PDF extraction issues
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'(\w)\.(\w)', r'\1. \2', text)
    # Fix punctuation spacing
    text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)
    return text.strip()

def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = OVERLAP_WORDS) -> List[str]:
    """Enhanced chunking with sentence boundary detection"""
    words = text.split()
    
    if len(words) <= chunk_size:
        return [text] if len(words) >= MIN_CHUNK_WORDS else []
    
    chunks = []
    start = 0
    
    while start < len(words):
        end = min(start + chunk_size, len(words))
        
        # Try to end at sentence boundary within last 20 words
        if end < len(words):
            chunk_words = words[start:end]
            for i in range(len(chunk_words) - 1, max(0, len(chunk_words) - 20), -1):
                if chunk_words[i].rstrip().endswith(('.', '!', '?', ':', ';')):
                    end = start + i + 1
                    break
        
        chunk_text = ' '.join(words[start:end]).strip()
        
        if len(chunk_text.split()) >= MIN_CHUNK_WORDS:
            chunks.append(chunk_text)
        
        if end >= len(words):
            break
        start = max(start + 1, end - overlap)
    
    return chunks

def extract_text_from_pdf(pdf_path: str) -> List[Tuple[str, int]]:
    """Extract text from PDF pages with enhanced error handling"""
    text_pages = []
    
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(reader.pages):
                try:
                    text = page.extract_text()
                    if text.strip():
                        cleaned_text = clean_text(text)
                        if len(cleaned_text.split()) > 10:
                            text_pages.append((cleaned_text, page_num + 1))
                except Exception as e:
                    logger.warning(f"Error processing page {page_num + 1}: {e}")
                    
    except Exception as e:
        logger.error(f"Error reading PDF {pdf_path}: {e}")
        
    return text_pages

def setup_database():
    """Initialize SQLite database with enhanced FTS"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Drop existing tables
    cursor.execute("DROP TABLE IF EXISTS chunks")
    cursor.execute("DROP TABLE IF EXISTS sources")
    cursor.execute("DROP TABLE IF EXISTS chunks_fts")
    
    # Create tables
    cursor.execute("""
        CREATE TABLE sources (
            filename TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            url TEXT NOT NULL
        )
    """)
    
    cursor.execute("""
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            content TEXT NOT NULL,
            word_count INTEGER NOT NULL,
            chunk_hash TEXT NOT NULL,
            FOREIGN KEY (filename) REFERENCES sources (filename)
        )
    """)
    
    # Create indexes
    cursor.execute("CREATE INDEX idx_chunks_filename ON chunks(filename)")
    cursor.execute("CREATE INDEX idx_chunks_hash ON chunks(chunk_hash)")
    
    # Enhanced FTS table with porter stemming
    cursor.execute("""
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            content,
            content='chunks',
            content_rowid='id',
            tokenize='porter'
        )
    """)
    
    # Triggers to keep FTS in sync
    cursor.execute("""
        CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
        END
    """)
    
    conn.commit()
    conn.close()
    logger.info("Enhanced database initialized with porter stemming")

def load_sources() -> Dict[str, Dict[str, str]]:
    """Load source metadata with validation"""
    if not os.path.exists(SOURCES_JSON):
        logger.error(f"Sources file {SOURCES_JSON} not found")
        return {}
    
    try:
        with open(SOURCES_JSON, 'r', encoding='utf-8') as f:
            sources_data = json.load(f)
        
        # Handle both list and dict formats
        if isinstance(sources_data, list):
            sources_list = sources_data
        else:
            sources_list = sources_data.get('sources', [])
        
        sources = {}
        for item in sources_list:
            filename = item.get('filename', item.get('title', ''))
            if not filename.endswith('.pdf'):
                filename += '.pdf'
            
            sources[filename] = {
                'title': item.get('title', filename.replace('.pdf', '')),
                'url': item.get('url', 'No URL provided')
            }
        
        logger.info(f"Loaded {len(sources)} source metadata entries")
        return sources
        
    except Exception as e:
        logger.error(f"Error loading sources: {e}")
        return {}

def ingest_documents():
    """Main ingestion pipeline with enhanced features"""
    
    if not os.path.exists(PDF_DIR):
        logger.error(f"PDF directory {PDF_DIR} not found")
        return False
    
    sources = load_sources()
    if not sources:
        logger.warning("No sources metadata loaded, using filenames")
    
    # Initialize components
    setup_database()
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL} (seed: {RANDOM_SEED})")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # Find PDF files
    pdf_files = list(Path(PDF_DIR).glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files")
    
    if not pdf_files:
        logger.error("No PDF files found")
        return False
    
    # Storage for processing
    all_chunks = []
    chunk_id_to_db_id = {}
    duplicate_hashes = set()
    
    # Database connection
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    try:
        total_chunks = 0
        for pdf_file in pdf_files:
            filename = pdf_file.name
            
            # Use available metadata or create default
            if filename in sources:
                source_info = sources[filename]
            else:
                source_info = {
                    'title': filename.replace('.pdf', ''),
                    'url': 'No URL provided'
                }
            
            logger.info(f"Processing {filename}...")
            
            # Insert source metadata
            cursor.execute("""
                INSERT OR REPLACE INTO sources (filename, title, url) 
                VALUES (?, ?, ?)
            """, (filename, source_info['title'], source_info['url']))
            
            # Extract and chunk text
            text_pages = extract_text_from_pdf(str(pdf_file))
            file_chunks = 0
            
            for page_text, page_num in text_pages:
                chunks = split_into_chunks(page_text)
                
                for chunk_content in chunks:
                    # Check for duplicates
                    chunk_hash = hashlib.md5(chunk_content.encode()).hexdigest()
                    if chunk_hash in duplicate_hashes:
                        logger.debug(f"Skipping duplicate chunk: {chunk_hash[:8]}")
                        continue
                    
                    duplicate_hashes.add(chunk_hash)
                    word_count = len(chunk_content.split())
                    
                    # Insert chunk into database
                    cursor.execute("""
                        INSERT INTO chunks (filename, page_number, content, word_count, chunk_hash) 
                        VALUES (?, ?, ?, ?, ?)
                    """, (filename, page_num, chunk_content, word_count, chunk_hash))
                    
                    db_id = cursor.lastrowid
                    faiss_index = len(all_chunks)
                    
                    chunk_id_to_db_id[faiss_index] = db_id
                    all_chunks.append(chunk_content)
                    file_chunks += 1
            
            logger.info(f"  -> {file_chunks} unique chunks extracted")
            total_chunks += file_chunks
        
        conn.commit()
        logger.info(f"Processed {len(pdf_files)} files, {total_chunks} total chunks (duplicates removed)")
        
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        return False
    finally:
        conn.close()
    
    if not all_chunks:
        logger.error("No chunks extracted")
        return False
    
    # Generate embeddings with reproducibility
    logger.info(f"Generating embeddings for {len(all_chunks)} chunks (seed: {RANDOM_SEED})...")
    embeddings = model.encode(all_chunks, show_progress_bar=True, normalize_embeddings=True)
    
    # Create and save FAISS index
    logger.info("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype(np.float32))
    
    faiss.write_index(index, FAISS_INDEX_PATH)
    logger.info(f"FAISS index saved: {FAISS_INDEX_PATH}")
    
    # Save chunk mapping
    with open(CHUNK_ID_MAP_PATH, 'w') as f:
        json.dump(chunk_id_to_db_id, f, indent=2)
    logger.info(f"Chunk mapping saved: {CHUNK_ID_MAP_PATH}")
    
    # Save processing stats
    stats = {
        "total_pdfs": len(pdf_files),
        "total_chunks": len(all_chunks),
        "duplicate_chunks_removed": len(duplicate_hashes) - len(all_chunks),
        "embedding_dimension": int(dimension),
        "random_seed": RANDOM_SEED,
        "model": EMBEDDING_MODEL,
        "chunk_params": {
            "chunk_size_words": CHUNK_SIZE_WORDS,
            "overlap_words": OVERLAP_WORDS,
            "min_chunk_words": MIN_CHUNK_WORDS
        }
    }
    
    with open("ingestion_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    
    logger.info("Ingestion complete! Statistics saved to ingestion_stats.json")
    return True

if __name__ == "__main__":
    success = ingest_documents()
    exit(0 if success else 1)