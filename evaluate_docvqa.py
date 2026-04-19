#!/usr/bin/env python3
"""
DocVQA Evaluation for LA-MMARAG
===============================
Evaluates visual document question answering quality against DocVQA-style data.

Metrics computed
----------------
- ANLS (Average Normalized Levenshtein Similarity)  [official DocVQA metric]
- Exact Match (normalized text)
- Avg Latency (ms/query)

Usage examples
--------------
# Local DocVQA annotations JSON/JSONL
python evaluate_docvqa.py --local-file "C:/data/docvqa/val_v1.0.json" --images-root "C:/data/docvqa/images" --limit 200

# HuggingFace dataset (if available in your environment)
python evaluate_docvqa.py --dataset-name nielsr/docvqa_1200_examples --split test --limit 200

Requirements
------------
pip install requests
# For HuggingFace datasets:
pip install datasets pillow
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import string
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests


# API configuration
API_BASE = "http://127.0.0.1:8001"
INGEST_URL = f"{API_BASE}/ingest"
QUERY_URL = f"{API_BASE}/query"
HEALTH_URL = f"{API_BASE}/health"


@dataclass
class DocVQASample:
    sample_id: str
    question: str
    answers: List[str]
    image_path: str


def _normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _exact_match(prediction: str, gold: str) -> float:
    return float(_normalize_text(prediction) == _normalize_text(gold))


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            ins = curr[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(ins, delete, sub))
        prev = curr
    return prev[-1]


def _anls(prediction: str, gold: str, threshold: float = 0.5) -> float:
    pred = _normalize_text(prediction)
    ref = _normalize_text(gold)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0

    distance = _levenshtein_distance(pred, ref)
    normalized_distance = distance / max(len(pred), len(ref))
    score = 1.0 - normalized_distance
    return score if normalized_distance < threshold else 0.0


def _extract_answers(raw: Dict[str, Any]) -> List[str]:
    answers = raw.get("answers")
    if isinstance(answers, list):
        normalized = [str(a).strip() for a in answers if str(a).strip()]
        if normalized:
            return normalized

    if isinstance(answers, dict):
        maybe_text = answers.get("text")
        if isinstance(maybe_text, list):
            normalized = [str(a).strip() for a in maybe_text if str(a).strip()]
            if normalized:
                return normalized

    single = raw.get("answer") or raw.get("label")
    if single is not None and str(single).strip():
        return [str(single).strip()]

    return []


def _resolve_image_path(raw_path: str, images_root: Optional[str]) -> str:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return str(p)

    if images_root:
        joined = Path(images_root) / raw_path
        if joined.exists():
            return str(joined.resolve())

    if p.exists():
        return str(p.resolve())

    raise FileNotFoundError(f"Could not resolve image path: {raw_path}")


def _normalize_local_sample(raw: Dict[str, Any], index: int, images_root: Optional[str]) -> Optional[DocVQASample]:
    question = raw.get("question") or raw.get("query") or raw.get("Question")
    image_raw = (
        raw.get("image")
        or raw.get("image_path")
        or raw.get("image_file")
        or raw.get("image_filename")
        or raw.get("document")
    )
    answers = _extract_answers(raw)

    if not question or not image_raw or not answers:
        return None

    image_path = _resolve_image_path(str(image_raw), images_root)
    sample_id = str(raw.get("questionId") or raw.get("question_id") or raw.get("id") or index)

    return DocVQASample(
        sample_id=sample_id,
        question=str(question).strip(),
        answers=answers,
        image_path=image_path,
    )


def load_local_dataset(local_file: str, images_root: Optional[str], limit: int) -> List[DocVQASample]:
    path = Path(local_file)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    samples: List[DocVQASample] = []

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                sample = _normalize_local_sample(raw, i, images_root)
                if sample:
                    samples.append(sample)
                if len(samples) >= limit:
                    break
        return samples

    data = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(data, dict):
        # Common DocVQA format: {"data": [...]} or {"dataset": [...]}.
        if isinstance(data.get("data"), list):
            rows = data["data"]
        elif isinstance(data.get("dataset"), list):
            rows = data["dataset"]
        else:
            rows = [data]
    elif isinstance(data, list):
        rows = data
    else:
        raise ValueError("Unsupported JSON format for --local-file")

    for i, raw in enumerate(rows, start=1):
        sample = _normalize_local_sample(raw, i, images_root)
        if sample:
            samples.append(sample)
        if len(samples) >= limit:
            break

    return samples


def load_hf_dataset(dataset_name: str, split: str, limit: int) -> List[DocVQASample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required for --dataset-name. Install with: pip install datasets pillow"
        ) from exc

    ds = load_dataset(dataset_name, split=split)

    tmp_dir = Path(tempfile.mkdtemp(prefix="docvqa_hf_"))
    samples: List[DocVQASample] = []

    for idx, raw in enumerate(ds, start=1):
        question = raw.get("question") or raw.get("query")
        answers = _extract_answers(raw)

        image_obj = raw.get("image")
        image_path: Optional[str] = None

        if isinstance(image_obj, str) and Path(image_obj).exists():
            image_path = str(Path(image_obj).resolve())
        elif image_obj is not None:
            # datasets often returns PIL.Image for image columns
            out_path = tmp_dir / f"sample_{idx:06d}.png"
            image_obj.save(out_path)
            image_path = str(out_path)
        else:
            raw_path = raw.get("image_path") or raw.get("image_file") or raw.get("document")
            if raw_path and Path(str(raw_path)).exists():
                image_path = str(Path(str(raw_path)).resolve())

        if not question or not answers or not image_path:
            continue

        sample_id = str(raw.get("questionId") or raw.get("question_id") or raw.get("id") or idx)
        samples.append(
            DocVQASample(
                sample_id=sample_id,
                question=str(question).strip(),
                answers=[a for a in answers if a],
                image_path=image_path,
            )
        )

        if len(samples) >= limit:
            break

    return samples


def check_server() -> Dict[str, Any]:
    resp = requests.get(HEALTH_URL, timeout=15)
    resp.raise_for_status()
    return resp.json()


def ingest_image(image_path: str, timeout: int = 120) -> str:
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


def run_query(question: str, doc_ids: List[str], timeout: int = 120) -> Dict[str, Any]:
    resp = requests.post(
        QUERY_URL,
        json={"query": question, "doc_ids": doc_ids},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def evaluate(samples: List[DocVQASample], anls_threshold: float, verbose: bool = False) -> Dict[str, Any]:
    image_cache: Dict[str, str] = {}
    per_example: List[Dict[str, Any]] = []

    totals = {
        "anls": 0.0,
        "em": 0.0,
        "latency_ms": 0.0,
    }

    skipped = 0

    for i, sample in enumerate(samples, start=1):
        try:
            if sample.image_path in image_cache:
                doc_id = image_cache[sample.image_path]
            else:
                doc_id = ingest_image(sample.image_path)
                image_cache[sample.image_path] = doc_id

            t0 = time.perf_counter()
            result = run_query(sample.question, [doc_id])
            latency_ms = (time.perf_counter() - t0) * 1000

            prediction = (result.get("response") or "").strip()

            best_anls = max(_anls(prediction, gold, threshold=anls_threshold) for gold in sample.answers)
            best_em = max(_exact_match(prediction, gold) for gold in sample.answers)

            totals["anls"] += best_anls
            totals["em"] += best_em
            totals["latency_ms"] += latency_ms

            per_example.append(
                {
                    "sample_id": sample.sample_id,
                    "question": sample.question,
                    "answers": sample.answers,
                    "prediction": prediction,
                    "anls": best_anls,
                    "exact_match": best_em,
                    "latency_ms": latency_ms,
                    "confidence_score": result.get("confidence_score", 0.0),
                    "citations": result.get("citations", []),
                    "image_path": sample.image_path,
                }
            )

            if verbose or i % 10 == 0:
                print(
                    f"[{i:>4}/{len(samples)}] ANLS={best_anls:.4f} EM={best_em:.0f} "
                    f"({latency_ms:.0f}ms)"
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
        "anls": totals["anls"] / n,
        "exact_match": totals["em"] / n,
        "avg_latency_ms": totals["latency_ms"] / n,
        "unique_images_ingested": len(image_cache),
    }

    return {
        "aggregate": aggregate,
        "per_example": per_example,
    }


def print_report(metrics: Dict[str, Any]) -> None:
    agg = metrics.get("aggregate", {})

    print("\n" + "=" * 58)
    print("  LA-MMARAG x DocVQA Evaluation Report")
    print("=" * 58)
    print(f"  Evaluated: {agg.get('evaluated', 0)} (skipped: {agg.get('skipped', 0)})")
    print(f"  Unique images ingested: {agg.get('unique_images_ingested', 0)}")
    print("-" * 58)
    print(f"  ANLS           : {agg.get('anls', 0.0):.4f}")
    print(f"  Exact Match    : {agg.get('exact_match', 0.0):.4f}")
    print(f"  Avg Latency ms : {agg.get('avg_latency_ms', 0.0):.1f}")
    print("=" * 58)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LA-MMARAG on DocVQA-style data")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--local-file",
        type=str,
        help="Path to local JSON/JSONL annotations",
    )
    source.add_argument(
        "--dataset-name",
        type=str,
        help="HuggingFace dataset identifier (for example: nielsr/docvqa_1200_examples)",
    )

    parser.add_argument(
        "--images-root",
        type=str,
        default=None,
        help="Base directory for relative image paths in local annotations",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        help="Dataset split when using --dataset-name",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of examples to evaluate",
    )
    parser.add_argument(
        "--anls-threshold",
        type=float,
        default=0.5,
        help="ANLS normalized distance threshold (default: 0.5)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="docvqa_results.json",
        help="Where to save detailed JSON results",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-sample progress",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Checking server at {API_BASE}...")
    try:
        health = check_server()
        print(
            f"  Server healthy | LLM: {health.get('current_model')} | "
            f"Docs loaded: {health.get('documents_loaded', 0)}"
        )
    except Exception as exc:
        print(f"  Server check failed: {exc}")
        sys.exit(1)

    print("Loading DocVQA samples...")
    if args.local_file:
        samples = load_local_dataset(args.local_file, args.images_root, args.limit)
    else:
        samples = load_hf_dataset(args.dataset_name, args.split, args.limit)

    if not samples:
        print("No valid samples found. Check dataset format and image paths.")
        sys.exit(1)

    print(f"  Loaded {len(samples)} samples.")

    metrics = evaluate(samples, anls_threshold=args.anls_threshold, verbose=args.verbose)
    if not metrics:
        print("Evaluation failed: no samples evaluated successfully.")
        sys.exit(1)

    print_report(metrics)

    output_path = Path(args.output)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Detailed results saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
