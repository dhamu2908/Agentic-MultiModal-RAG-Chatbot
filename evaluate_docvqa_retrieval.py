#!/usr/bin/env python3
"""
DocVQA Retrieval Evaluation for LA-MMARAG
========================================
Evaluates reference-document fetching quality (not answer generation quality).

Primary retrieval metrics
-------------------------
- Hit@1 / Hit@3 / Hit@5
- MRR (Mean Reciprocal Rank)
- nDCG@5 (binary relevance)
- Avg retrieval latency (ms)

This script assumes each DocVQA question has one relevant source document image.
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import re
import string
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests


API_BASE = "http://127.0.0.1:8001"
INGEST_URL = f"{API_BASE}/ingest"
QUERY_URL = f"{API_BASE}/query"
HEALTH_URL = f"{API_BASE}/health"
DELETE_DOC_URL = f"{API_BASE}/documents/all"


@dataclass
class RetrievalSample:
    sample_id: str
    question: str
    image_path: str


def _normalize_text(value: str) -> str:
    value = (value or "").strip().lower()
    value = "".join(ch for ch in value if ch not in set(string.punctuation))
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _normalize_doc_name(path_or_name: str) -> str:
    p = Path(path_or_name)
    stem = p.stem if p.suffix else p.name
    return _normalize_text(stem)


def _extract_image_path(raw: Dict[str, Any]) -> Optional[str]:
    image_obj = raw.get("image")
    if isinstance(image_obj, str):
        return image_obj
    return raw.get("image_path") or raw.get("image_file") or raw.get("document")


def load_hf_samples(dataset_name: str, split: str, limit: int) -> List[RetrievalSample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets and pillow first: pip install datasets pillow") from exc

    ds = load_dataset(dataset_name, split=split)

    temp_dir = Path(tempfile.mkdtemp(prefix="docvqa_retrieval_"))
    samples: List[RetrievalSample] = []

    for idx, raw in enumerate(ds, start=1):
        question = raw.get("question") or raw.get("query")
        if not question:
            continue

        image_path: Optional[str] = None
        image_obj = raw.get("image")
        if isinstance(image_obj, str) and Path(image_obj).exists():
            image_path = str(Path(image_obj).resolve())
        elif image_obj is not None:
            out_file = temp_dir / f"sample_{idx:06d}.png"
            image_obj.save(out_file)
            image_path = str(out_file.resolve())
        else:
            fallback = _extract_image_path(raw)
            if fallback and Path(str(fallback)).exists():
                image_path = str(Path(str(fallback)).resolve())

        if not image_path:
            continue

        sample_id = str(raw.get("questionId") or raw.get("question_id") or raw.get("id") or idx)
        samples.append(RetrievalSample(sample_id=sample_id, question=str(question).strip(), image_path=image_path))
        if len(samples) >= limit:
            break

    return samples


def ingest_document(image_path: str, timeout: int = 120) -> str:
    mime_type, _ = mimetypes.guess_type(image_path)
    mime_type = mime_type or "application/octet-stream"

    with open(image_path, "rb") as f:
        resp = requests.post(
            INGEST_URL,
            files={"file": (Path(image_path).name, f, mime_type)},
            timeout=timeout,
        )
    resp.raise_for_status()
    return resp.json()["doc_id"]


def run_query(query: str, timeout: int = 120) -> Dict[str, Any]:
    resp = requests.post(QUERY_URL, json={"query": query}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def ranked_docs_from_citations(citations: List[Dict[str, Any]]) -> List[str]:
    # Keep order as returned by API and deduplicate by normalized doc name.
    ranked: List[str] = []
    seen = set()
    for citation in citations:
        src = citation.get("source_document") or ""
        if not src:
            continue
        norm = _normalize_doc_name(src)
        if norm and norm not in seen:
            ranked.append(norm)
            seen.add(norm)
    return ranked


def reciprocal_rank(ranked: List[str], relevant: str) -> float:
    for i, name in enumerate(ranked, start=1):
        if name == relevant:
            return 1.0 / i
    return 0.0


def hit_at_k(ranked: List[str], relevant: str, k: int) -> float:
    return float(relevant in ranked[:k])


def ndcg_at_k(ranked: List[str], relevant: str, k: int) -> float:
    # binary relevance, single relevant doc
    for i, name in enumerate(ranked[:k], start=1):
        if name == relevant:
            return 1.0 / math.log2(i + 1)
    return 0.0


def clear_documents() -> None:
    resp = requests.delete(DELETE_DOC_URL, timeout=30)
    resp.raise_for_status()


def evaluate(samples: List[RetrievalSample], verbose: bool = False) -> Dict[str, Any]:
    if not samples:
        return {}

    # Ingest unique images first
    image_to_doc_id: Dict[str, str] = {}
    all_doc_norm_names = set()

    print("[Phase 1] Ingesting unique reference documents...")
    unique_images = sorted({s.image_path for s in samples})
    for idx, image_path in enumerate(unique_images, start=1):
        doc_id = ingest_document(image_path)
        image_to_doc_id[image_path] = doc_id
        all_doc_norm_names.add(_normalize_doc_name(Path(image_path).name))

        if idx % 20 == 0 or idx == len(unique_images):
            print(f"  {idx}/{len(unique_images)} ingested")

    print("[Phase 2] Querying and evaluating retrieval ranking...")

    totals = {
        "hit1": 0.0,
        "hit3": 0.0,
        "hit5": 0.0,
        "mrr": 0.0,
        "ndcg5": 0.0,
        "latency_ms": 0.0,
    }

    per_example: List[Dict[str, Any]] = []
    skipped = 0

    for i, sample in enumerate(samples, start=1):
        try:
            relevant_name = _normalize_doc_name(Path(sample.image_path).name)

            t0 = time.perf_counter()
            result = run_query(sample.question)
            latency_ms = (time.perf_counter() - t0) * 1000

            ranked = ranked_docs_from_citations(result.get("citations", []))

            h1 = hit_at_k(ranked, relevant_name, 1)
            h3 = hit_at_k(ranked, relevant_name, 3)
            h5 = hit_at_k(ranked, relevant_name, 5)
            rr = reciprocal_rank(ranked, relevant_name)
            ndcg5 = ndcg_at_k(ranked, relevant_name, 5)

            totals["hit1"] += h1
            totals["hit3"] += h3
            totals["hit5"] += h5
            totals["mrr"] += rr
            totals["ndcg5"] += ndcg5
            totals["latency_ms"] += latency_ms

            per_example.append(
                {
                    "sample_id": sample.sample_id,
                    "question": sample.question,
                    "relevant_document": relevant_name,
                    "ranked_documents": ranked,
                    "hit@1": h1,
                    "hit@3": h3,
                    "hit@5": h5,
                    "rr": rr,
                    "ndcg@5": ndcg5,
                    "latency_ms": latency_ms,
                }
            )

            if verbose or i % 10 == 0:
                print(
                    f"[{i:>4}/{len(samples)}] H@1={h1:.0f} H@3={h3:.0f} MRR={rr:.3f} nDCG@5={ndcg5:.3f} ({latency_ms:.0f}ms)"
                )

        except Exception as exc:
            skipped += 1
            print(f"[{i:>4}/{len(samples)}] SKIP {sample.sample_id}: {exc}")

    n = len(per_example)
    if n == 0:
        return {}

    aggregate = {
        "evaluated": n,
        "skipped": skipped,
        "candidate_docs": len(all_doc_norm_names),
        "hit@1": totals["hit1"] / n,
        "hit@3": totals["hit3"] / n,
        "hit@5": totals["hit5"] / n,
        "mrr": totals["mrr"] / n,
        "ndcg@5": totals["ndcg5"] / n,
        "avg_latency_ms": totals["latency_ms"] / n,
    }

    return {"aggregate": aggregate, "per_example": per_example}


def print_report(metrics: Dict[str, Any]) -> None:
    agg = metrics.get("aggregate", {})
    print("\n" + "=" * 64)
    print("  LA-MMARAG x DocVQA Retrieval Evaluation")
    print("=" * 64)
    print(f"  Evaluated      : {agg.get('evaluated', 0)} (skipped: {agg.get('skipped', 0)})")
    print(f"  Candidate docs : {agg.get('candidate_docs', 0)}")
    print("-" * 64)
    print(f"  Hit@1          : {agg.get('hit@1', 0.0):.4f}")
    print(f"  Hit@3          : {agg.get('hit@3', 0.0):.4f}")
    print(f"  Hit@5          : {agg.get('hit@5', 0.0):.4f}")
    print(f"  MRR            : {agg.get('mrr', 0.0):.4f}")
    print(f"  nDCG@5         : {agg.get('ndcg@5', 0.0):.4f}")
    print(f"  Avg latency ms : {agg.get('avg_latency_ms', 0.0):.1f}")
    print("=" * 64)


def check_server() -> Dict[str, Any]:
    resp = requests.get(HEALTH_URL, timeout=15)
    resp.raise_for_status()
    return resp.json()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DocVQA reference-document retrieval")
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="nielsr/docvqa_1200_examples",
        help="HuggingFace dataset identifier",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of QA pairs to evaluate",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="docvqa_retrieval_results.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--no-clear-docs",
        action="store_true",
        help="Do not clear existing documents before ingestion",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose per-example logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Checking server at {API_BASE}...")
    try:
        health = check_server()
        print(
            f"  Server healthy | LLM: {health.get('current_model')} | "
            f"Current docs: {health.get('documents_loaded', 0)}"
        )
    except Exception as exc:
        print(f"Server is not reachable: {exc}")
        sys.exit(1)

    if not args.no_clear_docs:
        print("Clearing existing documents to isolate retrieval benchmark...")
        clear_documents()

    print(f"Loading dataset {args.dataset_name} [{args.split}]...")
    samples = load_hf_samples(args.dataset_name, args.split, args.limit)
    if not samples:
        print("No valid samples found in dataset split.")
        sys.exit(1)

    print(f"Loaded {len(samples)} samples.")

    metrics = evaluate(samples, verbose=args.verbose)
    if not metrics:
        print("No samples were evaluated successfully.")
        sys.exit(1)

    print_report(metrics)

    out = Path(args.output)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved detailed retrieval results to: {out.resolve()}")


if __name__ == "__main__":
    main()
