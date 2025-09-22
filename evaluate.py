#!/usr/bin/env python3
"""
Evaluation Script for Q&A Service
================================
Fixed version with better debugging and score extraction
"""

import json
import requests
import time
import statistics
from typing import Dict, Any, List
from datetime import datetime

# Configuration
API_BASE_URL = "http://localhost:5000"
TIMEOUT = 30

# Test questions (8 as required)
TEST_QUESTIONS = [
    {
        "id": 1,
        "question": "What are the main causes of workplace injuries?",
        "type": "easy"
    },
    {
        "id": 2, 
        "question": "What safety equipment is required in manufacturing?",
        "type": "easy"
    },
    {
        "id": 3,
        "question": "How should hazardous materials be stored?",
        "type": "medium"
    },
    {
        "id": 4,
        "question": "What are the requirements for emergency exits?",
        "type": "medium"
    },
    {
        "id": 5,
        "question": "How often should safety inspections be conducted?",
        "type": "medium"
    },
    {
        "id": 6,
        "question": "What are the steps for machine lockout tagout procedures?",
        "type": "tricky"
    },
    {
        "id": 7,
        "question": "How should chemical spill cleanup procedures differ based on the type of hazardous material involved?",
        "type": "tricky"
    },
    {
        "id": 8,
        "question": "What are the specific lockout-tagout procedures for multi-energy source equipment?",
        "type": "tricky"
    }
]

class Evaluator:
    """Enhanced evaluator with better debugging"""
    
    def __init__(self):
        self.session = requests.Session()
    
    def check_health(self) -> bool:
        """Check if service is running"""
        try:
            response = self.session.get(f"{API_BASE_URL}/health", timeout=10)
            return response.status_code == 200
        except:
            return False
    
    def query_api(self, question: str, mode: str = "hybrid", k: int = 5) -> Dict[str, Any]:
        """Query the API with debugging"""
        try:
            response = self.session.post(
                f"{API_BASE_URL}/ask",
                json={"q": question, "k": k, "mode": mode},
                timeout=TIMEOUT
            )
            
            if response.status_code == 200:
                result = response.json()
                # Debug logging
                if mode == "hybrid" and result.get("contexts"):
                    first_score = result["contexts"][0].get("score", 0.0)
                    if first_score == 0.0:
                        print(f"    DEBUG: Hybrid returned 0 score. Full context: {result['contexts'][0]}")
                return result
            else:
                return {"error": f"HTTP {response.status_code}"}
                
        except Exception as e:
            return {"error": str(e)}
    
    def extract_best_score(self, result: Dict[str, Any]) -> float:
        """Extract the best score from result, handling different formats"""
        contexts = result.get("contexts", [])
        if not contexts:
            return 0.0
        
        first_context = contexts[0]
        
        # Try different score fields
        score = first_context.get("score", 0.0)
        if score == 0.0:
            score = first_context.get("combined_score", 0.0)
        if score == 0.0:
            score = first_context.get("vector_score", 0.0)
        
        return float(score)
    
    def evaluate_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single result"""
        metrics = {
            "has_answer": result.get("answer") is not None,
            "num_contexts": len(result.get("contexts", [])),
            "processing_time": result.get("processing_time", 0.0),
            "best_score": self.extract_best_score(result),
            "avg_score": 0.0,
            "error": result.get("error")
        }
        
        contexts = result.get("contexts", [])
        if contexts:
            scores = []
            for ctx in contexts:
                # Try multiple score fields
                score = ctx.get("score", 0.0)
                if score == 0.0:
                    score = ctx.get("combined_score", 0.0)
                if score == 0.0:
                    score = ctx.get("vector_score", 0.0)
                scores.append(score)
            
            if scores:
                metrics["avg_score"] = statistics.mean(scores)
        
        return metrics
    
    def run_evaluation(self) -> List[Dict[str, Any]]:
        """Run evaluation on all test questions"""
        
        print("🚀 Industrial Safety Q&A - Evaluation")
        print("Make sure the API server is running on localhost:5000")
        print("Industrial Safety Q&A - Evaluation")
        print("=" * 40)
        
        if not self.check_health():
            print("❌ Service not available")
            return []
        
        print("✅ Service is healthy")
        print(f"\n🧪 Testing {len(TEST_QUESTIONS)} questions...")
        
        results = []
        
        for i, test_case in enumerate(TEST_QUESTIONS, 1):
            question_id = test_case["id"]
            question = test_case["question"]
            q_type = test_case["type"]
            
            print(f"\n[{i}/{len(TEST_QUESTIONS)}] Q{question_id}: {question[:50]}...")
            
            # Test baseline
            print("  🔍 Baseline...", end=" ")
            baseline_result = self.query_api(question, mode="baseline")
            
            if "error" not in baseline_result:
                baseline_metrics = self.evaluate_result(baseline_result)
                print(f"✅ Score: {baseline_metrics['best_score']:.3f}")
            else:
                baseline_metrics = {"has_answer": False, "best_score": 0.0, "error": baseline_result["error"]}
                print(f"❌ {baseline_result['error']}")
            
            # Test hybrid
            print("  🔄 Hybrid...", end=" ")
            hybrid_result = self.query_api(question, mode="hybrid")
            
            if "error" not in hybrid_result:
                hybrid_metrics = self.evaluate_result(hybrid_result)
                print(f"✅ Score: {hybrid_metrics['best_score']:.3f}")
                
                # Debug hybrid issues
                if hybrid_metrics['best_score'] == 0.0 and hybrid_result.get("contexts"):
                    print(f"    🔧 DEBUG: Zero hybrid score detected")
                    print(f"    Contexts: {len(hybrid_result['contexts'])}")
                    if hybrid_result['contexts']:
                        ctx = hybrid_result['contexts'][0]
                        print(f"    First context scores: vector={ctx.get('vector_score', 'N/A')}, keyword={ctx.get('keyword_score', 'N/A')}, combined={ctx.get('combined_score', 'N/A')}")
                
            else:
                hybrid_metrics = {"has_answer": False, "best_score": 0.0, "error": hybrid_result["error"]}
                print(f"❌ {hybrid_result['error']}")
            
            # Calculate improvement
            score_improvement = hybrid_metrics["best_score"] - baseline_metrics["best_score"]
            
            if score_improvement > 0.05:
                print(f"  📈 Improved by {score_improvement:.3f}")
            elif score_improvement < -0.05:
                print(f"  📉 Degraded by {score_improvement:.3f}")
            else:
                print(f"  ➖ Similar performance ({score_improvement:+.3f})")
            
            results.append({
                "question_id": question_id,
                "question": question,
                "type": q_type,
                "baseline": baseline_metrics,
                "hybrid": hybrid_metrics,
                "improvement": score_improvement
            })
            
            time.sleep(0.2)  # Be nice to the API
        
        return results
    
    def print_summary(self, results: List[Dict[str, Any]]):
        """Print evaluation summary"""
        
        if not results:
            print("No results to summarize")
            return
        
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        
        total_questions = len(results)
        baseline_answered = sum(1 for r in results if r["baseline"]["has_answer"])
        hybrid_answered = sum(1 for r in results if r["hybrid"]["has_answer"])
        
        improvements = sum(1 for r in results if r["improvement"] > 0.05)
        degradations = sum(1 for r in results if r["improvement"] < -0.05)
        
        print(f"\n📊 OVERALL PERFORMANCE:")
        print(f"Total Questions: {total_questions}")
        print(f"Baseline Answered: {baseline_answered}/{total_questions} ({baseline_answered/total_questions:.1%})")
        print(f"Hybrid Answered: {hybrid_answered}/{total_questions} ({hybrid_answered/total_questions:.1%})")
        print(f"Improvements: {improvements}")
        print(f"Degradations: {degradations}")
        
        # Score analysis
        baseline_scores = [r["baseline"]["best_score"] for r in results if r["baseline"]["has_answer"]]
        hybrid_scores = [r["hybrid"]["best_score"] for r in results if r["hybrid"]["has_answer"]]
        
        if baseline_scores and hybrid_scores:
            print(f"\n📈 SCORE ANALYSIS:")
            print(f"Baseline Average: {statistics.mean(baseline_scores):.3f}")
            print(f"Hybrid Average: {statistics.mean(hybrid_scores):.3f}")
            
            avg_improvement = statistics.mean(r["improvement"] for r in results)
            print(f"Average Improvement: {avg_improvement:+.3f}")
        
        # Detailed results
        print(f"\n📋 DETAILED RESULTS:")
        print(f"{'ID':<3} {'Type':<8} {'Baseline':<9} {'Hybrid':<9} {'Change':<8} {'Status'}")
        print("-" * 55)
        
        for r in results:
            baseline_score = r["baseline"]["best_score"]
            hybrid_score = r["hybrid"]["best_score"]
            improvement = r["improvement"]
            
            if improvement > 0.05:
                status = "📈 Better"
            elif improvement < -0.05:
                status = "📉 Worse"
            else:
                status = "➖ Same"
            
            print(f"{r['question_id']:<3} {r['type']:<8} {baseline_score:<9.3f} {hybrid_score:<9.3f} {improvement:<8.3f} {status}")
        
        # Key findings
        print(f"\n💡 KEY FINDINGS:")
        
        if hybrid_answered > baseline_answered:
            print(f"✅ Hybrid mode answered {hybrid_answered - baseline_answered} more questions")
        
        if improvements > degradations:
            print(f"✅ More improvements ({improvements}) than degradations ({degradations})")
        elif improvements == 0 and degradations > 0:
            print(f"⚠️  No improvements found, {degradations} degradations - reranking needs fixing")
        
        if hybrid_scores and baseline_scores and statistics.mean(hybrid_scores) > statistics.mean(baseline_scores):
            print(f"✅ Higher average scores with hybrid reranking")
        
        print(f"\n🎯 CONCLUSION:")
        if improvements >= degradations and hybrid_answered >= baseline_answered:
            print("✅ Hybrid reranking shows clear improvement over baseline")
        else:
            print("⚠️  Mixed results - hybrid reranking needs tuning")
            if all(r["hybrid"]["best_score"] == 0.0 for r in results):
                print("🔧 DEBUG: All hybrid scores are 0.0 - check hybrid implementation")
    
    def save_results(self, results: List[Dict[str, Any]]):
        """Save results to JSON file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_results_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump({
                "timestamp": timestamp,
                "total_questions": len(results),
                "results": results
            }, f, indent=2)
        
        print(f"\n💾 Results saved to: {filename}")

def test_example_queries():
    """Test the example curl requests"""
    
    print("\n🧪 Testing Example API Calls")
    print("=" * 30)
    
    examples = [
        {
            "name": "Easy Question",
            "query": "What safety equipment is required?",
            "mode": "hybrid"
        },
        {
            "name": "Complex Question", 
            "query": "How should chemical spill cleanup procedures differ based on the type of hazardous material?",
            "mode": "hybrid"
        }
    ]
    
    session = requests.Session()
    
    for example in examples:
        print(f"\n{example['name']}:")
        print(f"Query: {example['query'][:50]}...")
        
        try:
            response = session.post(
                f"{API_BASE_URL}/ask",
                json={
                    "q": example['query'],
                    "k": 5,
                    "mode": example['mode']
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ Success - Processing time: {result.get('processing_time', 0):.3f}s")
                if result.get('answer'):
                    print(f"Answer preview: {result['answer'][:100]}...")
                else:
                    print(f"No answer: {result.get('reason', 'Unknown')}")
            else:
                print(f"❌ Failed: HTTP {response.status_code}")
                
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    """Main evaluation function"""
    
    evaluator = Evaluator()
    
    # Run main evaluation
    results = evaluator.run_evaluation()
    
    if results:
        evaluator.print_summary(results)
        evaluator.save_results(results)
    
    # Test example queries
    test_example_queries()
    
    print("\n✅ Evaluation complete!")

if __name__ == "__main__":
    main()