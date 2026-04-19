#!/usr/bin/env python3
"""
Optimized DocVQA Retrieval Benchmark with Tuning
Tests fast retrieval path with different hybrid_alpha blends.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


API_BASE = "http://127.0.0.1:8001"
FAST_QUERY_URL = f"{API_BASE}/query/retrieval-only"
HEALTH_URL = f"{API_BASE}/health"
DELETE_URL = f"{API_BASE}/documents/all"


def check_server() -> bool:
    try:
        resp = requests.get(HEALTH_URL, timeout=5)
        return resp.status_code == 200
    except:
        return False


def clear_docs() -> None:
    try:
        requests.delete(DELETE_URL, timeout=10)
    except:
        pass


def ingest_image(image_path: str) -> str:
    """Ingest a single image and return doc_id."""
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{API_BASE}/ingest",
            files={"file": (Path(image_path).name, f)},
            timeout=120,
        )
    resp.raise_for_status()
    return resp.json()["doc_id"]


def run_fast_query(
    query: str,
    doc_ids: List[str],
    hybrid_alpha: float = 0.55,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Execute fast retrieval query."""
    resp = requests.post(
        FAST_QUERY_URL,
        json={
            "query": query,
            "doc_ids": doc_ids,
            "hybrid_alpha": hybrid_alpha,
            "top_k": top_k,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def normalize_doc_name(path_or_name: str) -> str:
    """Normalize document name for comparison."""
    p = Path(path_or_name)
    name = (p.stem if p.suffix else p.name).lower()
    return name.replace("_", " ")


def hit_at_k(ranked: List[Dict[str, Any]], relevant: str, k: int) -> float:
    """Check if relevant doc in top-k."""
    for i, cit in enumerate(ranked[:k], start=1):
        if normalize_doc_name(cit.get("source_document", "")) == normalize_doc_name(relevant):
            return 1.0
    return 0.0


def reciprocal_rank(ranked: List[Dict[str, Any]], relevant: str) -> float:
    """Reciprocal rank of relevant doc."""
    for i, cit in enumerate(ranked, start=1):
        if normalize_doc_name(cit.get("source_document", "")) == normalize_doc_name(relevant):
            return 1.0 / i
    return 0.0


def benchmark_alpha(
    samples: List[tuple],  # [(question, image_path), ...]
    hybrid_alpha: float,
    image_to_doc_id: Dict[str, str],
) -> Dict[str, Any]:
    """Run benchmark with specific hybrid_alpha."""
    results = {
        "hit@1": 0.0,
        "hit@3": 0.0,
        "hit@5": 0.0,
        "mrr": 0.0,
        "latency_ms": 0.0,
        "evaluated": 0,
        "per_sample": [],
    }
    
    for question, image_path in samples:
        doc_id = image_to_doc_id[image_path]
        relevant_name = normalize_doc_name(Path(image_path).name)
        
        try:
            response = run_fast_query(question, [doc_id], hybrid_alpha=hybrid_alpha)
            citations = response.get("citations", [])
            latency = response.get("retrieval_latency_ms", 0)
            
            h1 = hit_at_k(citations, relevant_name, 1)
            h3 = hit_at_k(citations, relevant_name, 3)
            h5 = hit_at_k(citations, relevant_name, 5)
            rr = reciprocal_rank(citations, relevant_name)
            
            results["hit@1"] += h1
            results["hit@3"] += h3
            results["hit@5"] += h5
            results["mrr"] += rr
            results["latency_ms"] += latency
            results["evaluated"] += 1
            
            results["per_sample"].append({
                "question": question[:80],
                "relevant": relevant_name,
                "hit@1": h1,
                "hit@3": h3,
                "mrr": rr,
                "latency_ms": latency,
            })
        
        except Exception as exc:
            print(f"  Query failed: {exc}")
    
    # Average
    n = results["evaluated"]
    if n > 0:
        results["hit@1"] /= n
        results["hit@3"] /= n
        results["hit@5"] /= n
        results["mrr"] /= n
        results["latency_ms"] /= n
    
    return results


def print_benchmark_table(all_results: Dict[float, Dict[str, Any]]) -> None:
    """Print comparison table."""
    print("\n" + "=" * 80)
    print(f"{'Alpha':<8} {'Hit@1':<10} {'Hit@3':<10} {'Hit@5':<10} {'MRR':<10} {'Latency(ms)':<12}")
    print("-" * 80)
    
    for alpha in sorted(all_results.keys()):
        r = all_results[alpha]
        print(
            f"{alpha:<8.2f} "
            f"{r['hit@1']:<10.4f} "
            f"{r['hit@3']:<10.4f} "
            f"{r['hit@5']:<10.4f} "
            f"{r['mrr']:<10.4f} "
            f"{r['latency_ms']:<12.1f}"
        )
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Tuned DocVQA Retrieval Benchmark")
    parser.add_argument("--dataset-name", default="nielsr/docvqa_1200_examples")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.40, 0.55, 0.70])
    parser.add_argument("--output", default="benchmark_tuning_results.json")
    args = parser.parse_args()
    
    print("Checking server...")
    if not check_server():
        print("ERROR: Server not running at", API_BASE)
        sys.exit(1)
    
    print("Clearing documents...")
    clear_docs()
    
    print(f"Loading {args.dataset_name}...")
    try:
        from datasets import load_dataset
    except ImportError:
        print("pip install datasets pillow")
        sys.exit(1)
    
    ds = load_dataset(args.dataset_name, split=args.split)
    samples = []
    image_to_doc_id = {}
    temp_dir = Path("./temp_docvqa_benchmark")
    temp_dir.mkdir(exist_ok=True)
    
    print(f"Ingesting {args.limit} samples...")
    for idx, raw in enumerate(ds, start=1):
        if len(samples) >= args.limit:
            break
        
        question = raw.get("question") or ""
        image_obj = raw.get("image")
        
        if not question or not image_obj:
            continue
        
        image_path = temp_dir / f"sample_{idx:06d}.png"
        image_obj.save(image_path)
        
        doc_id = ingest_image(str(image_path))
        image_to_doc_id[str(image_path)] = doc_id
        samples.append((question, str(image_path)))
        
        if idx % 10 == 0:
            print(f"  {len(samples)} ingested")
    
    print(f"Benchmarking {len(args.alphas)} alpha values...")
    all_results = {}
    
    for alpha in args.alphas:
        print(f"\nTesting alpha={alpha}...")
        results = benchmark_alpha(samples, alpha, image_to_doc_id)
        all_results[alpha] = results
        print(f"  Hit@1={results['hit@1']:.4f} "
              f"Hit@3={results['hit@3']:.4f} "
              f"MRR={results['mrr']:.4f} "
              f"Latency={results['latency_ms']:.1f}ms")
    
    # Save results
    output_path = Path(args.output)
    output_path.write_text(json.dumps(all_results, indent=2, default=float))
    print(f"\nResults saved: {output_path.resolve()}")
    
    # Print table
    print_benchmark_table(all_results)
    
    # Print recommendations
    best_alpha = max(all_results, key=lambda a: all_results[a]["mrr"])
    print(f"\nRecommendation: Use alpha={best_alpha} for best MRR")


if __name__ == "__main__":
    main()
