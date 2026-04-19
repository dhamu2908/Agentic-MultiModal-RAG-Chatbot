#!/usr/bin/env python3
"""
HotPotQA Evaluation for LA-MMARAG
===================================
Evaluates multi-hop retrieval and generation quality using the HotPotQA
"distractor" setting (2 supporting + 8 distractor paragraphs per question).

Metrics computed
----------------
Answer:
  - Exact Match (EM)         — normalized string equality
  - Token F1                 — token-level precision/recall/F1 (HotPotQA standard)
  - ROUGE-L                  — longest-common-subsequence F1

Supporting Facts (SP):
  - SP Precision / Recall / F1   — how well system citations match gold titles
  - SP EM                        — all gold titles covered by citations

Joint (HotPotQA primary metric):
  - Joint EM  = ans_em  × sp_em
  - Joint F1  = harmonic-mean of (ans_prec × sp_prec) and (ans_recall × sp_recall)

RAG-specific:
  - Faithfulness   — fraction of answer tokens grounded in the retrieved context
  - Avg Latency    — wall-clock ms per query

Usage
-----
  # Auto-download via HuggingFace datasets (best)
  python evaluate_hotpotqa.py --limit 50

  # From local JSON  (download from http://curtis.ml.cmu.edu/datasets/hotpot/)
  python evaluate_hotpotqa.py --local-file hotpot_dev_fullwiki_v1.json --limit 100

  # Save per-example results
  python evaluate_hotpotqa.py --limit 100 --output my_results.json --verbose

Requirements
------------
  pip install requests datasets
"""

import argparse
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

# ─────────────────────────────────────────────────────────
# API configuration  (change if your server uses a different port)
# ─────────────────────────────────────────────────────────
API_BASE    = "http://127.0.0.1:8001"
INGEST_URL  = f"{API_BASE}/ingest"
QUERY_URL   = f"{API_BASE}/query"
HEALTH_URL  = f"{API_BASE}/health"
DOCS_URL    = f"{API_BASE}/debug/documents"


# ═══════════════════════════════════════════════════════════
#  TEXT NORMALISATION & METRIC PRIMITIVES
# ═══════════════════════════════════════════════════════════

def _normalize(s: str) -> str:
    """Lower-case, remove punctuation + articles, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _normalize_title(title: str) -> str:
    """Normalize document titles for robust matching (gold vs citation filenames)."""
    t = (title or "").strip().lower()
    t = t.removesuffix(".txt")
    # Common filename sanitization artifacts on Windows uploads.
    t = t.replace("_", " ")
    # Keep alnum + spaces only for matching.
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(t.split())


def _tokens(s: str) -> List[str]:
    return _normalize(s).split() if s else []


# ── Answer metrics ───────────────────────────────────────

def compute_answer_em(prediction: str, gold: str) -> float:
    return float(_normalize(prediction) == _normalize(gold))


def compute_answer_prf(prediction: str, gold: str) -> Tuple[float, float, float]:
    """Token-level precision, recall, F1 (HotPotQA official formula)."""
    pred_toks = _tokens(prediction)
    gold_toks = _tokens(gold)
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if not pred_toks or not gold_toks:
        equal = float(pred_toks == gold_toks)
        return equal, equal, equal
    if num_same == 0:
        return 0.0, 0.0, 0.0
    prec   = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    f1     = 2 * prec * recall / (prec + recall)
    return prec, recall, f1


# ── ROUGE-L ──────────────────────────────────────────────

def _lcs_len(a: List[str], b: List[str]) -> int:
    """Length of longest common subsequence (O(m*n) DP, rolling array)."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(2)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i % 2][j] = dp[(i - 1) % 2][j - 1] + 1
            else:
                dp[i % 2][j] = max(dp[(i - 1) % 2][j], dp[i % 2][j - 1])
    return dp[m % 2][n]


def compute_rouge_l(prediction: str, gold: str) -> float:
    """Sentence-level ROUGE-L F1."""
    pred_toks = _tokens(prediction)
    gold_toks = _tokens(gold)
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    lcs = _lcs_len(pred_toks, gold_toks)
    prec   = lcs / len(pred_toks)
    recall = lcs / len(gold_toks)
    return 2 * prec * recall / (prec + recall) if (prec + recall) else 0.0


# ── Supporting-Facts metrics ─────────────────────────────

def compute_sp_prf(pred_titles: Set[str], gold_facts: List) -> Tuple[float, float, float, float]:
    """
    Title-level supporting-facts P/R/F1/EM.

    gold_facts : list of (title, sent_idx) tuples
    pred_titles: set of document titles cited by the system
    """
    gold_titles = {_normalize_title(f[0]) for f in gold_facts}
    pred_norm = {_normalize_title(t) for t in pred_titles}
    tp    = len(pred_norm & gold_titles)
    fp    = len(pred_norm - gold_titles)
    fn    = len(gold_titles - pred_norm)
    prec  = tp / (tp + fp) if (tp + fp) else 0.0
    rec   = tp / (tp + fn) if (tp + fn) else 0.0
    f1    = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    em    = float(fp + fn == 0)
    return prec, rec, f1, em


# ── Joint metric (HotPotQA official formula) ─────────────

def compute_joint(
    ans_prec: float, ans_recall: float, ans_em: float,
    sp_prec:  float, sp_recall:  float, sp_em: float,
) -> Tuple[float, float]:
    """
    Joint EM and Joint F1 as defined in the official HotPotQA evaluation script.

      joint_prec   = ans_prec   * sp_prec
      joint_recall = ans_recall * sp_recall
      joint_f1     = 2 * joint_prec * joint_recall / (joint_prec + joint_recall)
      joint_em     = ans_em * sp_em
    """
    j_prec   = ans_prec   * sp_prec
    j_recall = ans_recall * sp_recall
    j_f1     = 2 * j_prec * j_recall / (j_prec + j_recall) if (j_prec + j_recall) else 0.0
    j_em     = ans_em * sp_em
    return j_em, j_f1


# ── Faithfulness ─────────────────────────────────────────

def compute_faithfulness(answer: str, context_text: str) -> float:
    """Fraction of answer tokens that appear in the retrieved context."""
    ans_toks = set(_tokens(answer))
    if not ans_toks:
        return 0.0
    ctx_toks = set(_tokens(context_text))
    return len(ans_toks & ctx_toks) / len(ans_toks)


# ═══════════════════════════════════════════════════════════
#  DATA LOADERS
# ═══════════════════════════════════════════════════════════

def _normalise_example(raw: Dict, source: str) -> Dict:
    """Harmonise field names from HuggingFace or official JSON."""
    if source == "hf":
        return {
            "id":              raw["id"],
            "question":        raw["question"],
            "answer":          raw["answer"],
            "type":            raw["type"],
            "level":           raw["level"],
            # HF datasets returns context as {"title": [...], "sentences": [[...]]}
            "context":         list(zip(raw["context"]["title"],
                                        raw["context"]["sentences"])),
            "supporting_facts": list(zip(raw["supporting_facts"]["title"],
                                          raw["supporting_facts"]["sent_id"])),
        }
    else:  # official JSON format
        return {
            "id":              raw["_id"],
            "question":        raw["question"],
            "answer":          raw["answer"],
            "type":            raw["type"],
            "level":           raw["level"],
            "context":         [(p[0], p[1]) for p in raw["context"]],
            "supporting_facts":[(sf[0], sf[1]) for sf in raw["supporting_facts"]],
        }


def load_from_huggingface(split: str = "validation", limit: int = 100) -> List[Dict]:
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "ERROR: 'datasets' package not installed.\n"
            "  Run:  pip install datasets\n"
            "  Or provide a local file with --local-file"
        )
        sys.exit(1)

    print(f"Downloading HotPotQA (distractor / {split}, limit={limit}) from HuggingFace…")
    # `trust_remote_code` is deprecated for this dataset and now ignored.
    ds = load_dataset("hotpot_qa", "distractor", split=split)
    examples = [_normalise_example(ex, "hf") for ex in list(ds.select(range(min(limit, len(ds)))))]
    print(f"  Loaded {len(examples)} examples.")
    return examples


def load_from_file(filepath: str, limit: int = 100) -> List[Dict]:
    data = json.loads(Path(filepath).read_text(encoding="utf-8"))
    examples = [_normalise_example(ex, "json") for ex in data[:limit]]
    print(f"  Loaded {len(examples)} examples from {filepath}.")
    return examples


# ═══════════════════════════════════════════════════════════
#  API HELPERS
# ═══════════════════════════════════════════════════════════

def _safe_filename(title: str) -> str:
    """Strip characters invalid in Windows filenames."""
    return re.sub(r'[\\/*?:"<>|]', "_", title)


def upload_paragraph(title: str, sentences: List[str], timeout: int = 60) -> Optional[str]:
    """
    Upload a HotPotQA paragraph as a plain-text file.
    Returns the doc_id assigned by the server, or None on failure.
    """
    content  = " ".join(str(s) for s in sentences).encode("utf-8")
    filename = f"{_safe_filename(title)}.txt"
    try:
        resp = requests.post(
            INGEST_URL,
            files={"file": (filename, content, "text/plain")},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["doc_id"]
    except Exception as exc:
        print(f"    ⚠ Upload failed for '{title}': {exc}")
        return None


def run_query(question: str, doc_ids: List[str], timeout: int = 120) -> Optional[Dict]:
    """
    Send a query scoped to specific doc_ids.
    Returns the full response dict or None on failure.
    """
    try:
        resp = requests.post(
            QUERY_URL,
            json={"query": question, "doc_ids": doc_ids},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"    ⚠ Query failed: {exc}")
        return None


# ═══════════════════════════════════════════════════════════
#  MAIN EVALUATION LOOP
# ═══════════════════════════════════════════════════════════

def evaluate(examples: List[Dict], verbose: bool = False) -> Dict:
    """
    Two-phase evaluation:
      Phase 1 — upload every unique paragraph once, build title→doc_id map
      Phase 2 — for each question, query with that question's 10 doc_ids
                 and compute all metrics
    """

    # ── Phase 1: upload unique paragraphs ──────────────────
    print("\n[Phase 1] Collecting & uploading unique context paragraphs…")
    unique_paras: Dict[str, List[str]] = {}
    for ex in examples:
        for title, sentences in ex["context"]:
            if title not in unique_paras:
                unique_paras[title] = list(sentences)

    title_to_doc_id: Dict[str, str] = {}
    n_total = len(unique_paras)
    for i, (title, sentences) in enumerate(unique_paras.items(), 1):
        doc_id = upload_paragraph(title, sentences)
        if doc_id:
            title_to_doc_id[title] = doc_id
        if i % 25 == 0 or i == n_total:
            print(f"  {i}/{n_total} paragraphs uploaded "
                  f"({len(title_to_doc_id)} successful)")

    print(f"  ✓ {len(title_to_doc_id)}/{n_total} paragraphs ready.\n")

    # reverse map: doc_id → title (used to resolve citation block_ids)
    doc_id_to_title: Dict[str, str] = {v: k for k, v in title_to_doc_id.items()}

    # ── Phase 2: evaluate each question ────────────────────
    print("[Phase 2] Running evaluation queries…")
    per_example: List[Dict] = []
    skipped = 0

    # Running metric accumulators
    acc: Counter = Counter()
    type_acc: Dict[str, Counter] = {"bridge": Counter(), "comparison": Counter()}

    for idx, ex in enumerate(examples):
        question    = ex["question"]
        gold_answer = ex["answer"]
        gold_facts  = ex["supporting_facts"]   # list of (title, sent_idx)
        q_type      = ex.get("type", "bridge")

        # Gather doc_ids for this question's context paragraphs
        ctx_doc_ids = [
            title_to_doc_id[t]
            for t, _ in ex["context"]
            if t in title_to_doc_id
        ]
        if not ctx_doc_ids:
            print(f"[{idx+1}/{len(examples)}] SKIP – no docs for {ex['id']}")
            skipped += 1
            continue

        # Query
        t0 = time.perf_counter()
        result = run_query(question, ctx_doc_ids)
        latency_ms = (time.perf_counter() - t0) * 1000

        if result is None:
            print(f"[{idx+1}/{len(examples)}] SKIP – query failed for {ex['id']}")
            skipped += 1
            continue

        predicted = result.get("response", "")
        citations = result.get("citations", [])

        # ── Resolve cited document titles ─────────────────
        pred_titles: Set[str] = set()
        for c in citations:
            src = c.get("source_document", "")
            if src:
                # source_document is stored as "{filename}.txt" or just title
                title_guess = src.removesuffix(".txt")
                pred_titles.add(title_guess)
            # Also try resolving via block_id prefix (e.g. "abc123_p0_b1")
            block_id = c.get("block_id", "")
            if block_id:
                doc_prefix = block_id.split("_")[0]
                if doc_prefix in doc_id_to_title:
                    pred_titles.add(doc_id_to_title[doc_prefix])

        # Context text (for faithfulness)
        context_text = " ".join(
            " ".join(str(s) for s in sents)
            for _, sents in ex["context"]
        )

        # ── Compute metrics ────────────────────────────────
        a_em                  = compute_answer_em(predicted, gold_answer)
        a_prec, a_rec, a_f1   = compute_answer_prf(predicted, gold_answer)
        sp_prec, sp_rec, sp_f1, sp_em = compute_sp_prf(pred_titles, gold_facts)
        j_em, j_f1            = compute_joint(a_prec, a_rec, a_em, sp_prec, sp_rec, sp_em)
        rl                    = compute_rouge_l(predicted, gold_answer)
        faith                 = compute_faithfulness(predicted, context_text)

        # Accumulate
        acc["ans_em"]     += a_em
        acc["ans_f1"]     += a_f1
        acc["ans_prec"]   += a_prec
        acc["ans_rec"]    += a_rec
        acc["sp_prec"]    += sp_prec
        acc["sp_rec"]     += sp_rec
        acc["sp_f1"]      += sp_f1
        acc["sp_em"]      += sp_em
        acc["joint_em"]   += j_em
        acc["joint_f1"]   += j_f1
        acc["rouge_l"]    += rl
        acc["faith"]      += faith
        acc["latency_ms"] += latency_ms

        bucket = q_type if q_type in type_acc else "bridge"
        type_acc[bucket]["count"]    += 1
        type_acc[bucket]["ans_em"]   += a_em
        type_acc[bucket]["ans_f1"]   += a_f1
        type_acc[bucket]["sp_f1"]    += sp_f1
        type_acc[bucket]["joint_f1"] += j_f1

        record = {
            "id":               ex["id"],
            "question":         question,
            "gold_answer":      gold_answer,
            "predicted_answer": predicted,
            "q_type":           q_type,
            "gold_titles":      sorted({f[0] for f in gold_facts}),
            "pred_titles":      sorted(pred_titles),
            "ans_em":           a_em,   "ans_f1":   a_f1,
            "sp_precision":     sp_prec,"sp_recall": sp_rec,
            "sp_f1":            sp_f1,  "sp_em":     sp_em,
            "joint_em":         j_em,   "joint_f1":  j_f1,
            "rouge_l":          rl,
            "faithfulness":     faith,
            "confidence_score": result.get("confidence_score", 0.0),
            "latency_ms":       latency_ms,
        }
        per_example.append(record)

        if verbose or (idx + 1) % 10 == 0:
            print(
                f"[{idx+1:>4}/{len(examples)}] "
                f"EM={a_em:.0f}  F1={a_f1:.3f}  "
                f"SP-F1={sp_f1:.3f}  Joint-F1={j_f1:.3f}  "
                f"ROUGE-L={rl:.3f}  Faith={faith:.3f}  "
                f"({latency_ms:.0f}ms)"
            )

    # ── Aggregate ──────────────────────────────────────────
    n = len(per_example)
    if n == 0:
        print("No examples evaluated successfully.")
        return {}

    def avg(key): return acc[key] / n

    aggregate = {
        "evaluated":     n,
        "skipped":       skipped,
        "answer_em":     avg("ans_em"),
        "answer_f1":     avg("ans_f1"),
        "answer_prec":   avg("ans_prec"),
        "answer_recall": avg("ans_rec"),
        "sp_precision":  avg("sp_prec"),
        "sp_recall":     avg("sp_rec"),
        "sp_f1":         avg("sp_f1"),
        "sp_em":         avg("sp_em"),
        "joint_em":      avg("joint_em"),
        "joint_f1":      avg("joint_f1"),
        "rouge_l":       avg("rouge_l"),
        "faithfulness":  avg("faith"),
        "avg_latency_ms":avg("latency_ms"),
    }

    per_type = {}
    for qt, tc in type_acc.items():
        nc = tc["count"]
        if nc:
            per_type[qt] = {
                "count":    nc,
                "answer_em":  tc["ans_em"]   / nc,
                "answer_f1":  tc["ans_f1"]   / nc,
                "sp_f1":      tc["sp_f1"]    / nc,
                "joint_f1":   tc["joint_f1"] / nc,
            }

    return {"aggregate": aggregate, "per_type": per_type, "per_example": per_example}


# ═══════════════════════════════════════════════════════════
#  REPORT PRINTER
# ═══════════════════════════════════════════════════════════

def print_report(metrics: Dict):
    agg      = metrics.get("aggregate", {})
    per_type = metrics.get("per_type", {})

    bar = "═" * 62
    sep = "─" * 62
    print(f"\n{bar}")
    print("  LA-MMARAG × HotPotQA  —  Evaluation Report")
    print(bar)
    print(f"  Evaluated : {agg.get('evaluated', 0)} questions   "
          f"(skipped: {agg.get('skipped', 0)})")
    print(sep)

    rows = [
        # (key,               label,                             is_ms)
        ("answer_em",        "Answer Exact Match (EM)",          False),
        ("answer_f1",        "Answer Token F1",                  False),
        ("sp_precision",     "Supporting Facts Precision",        False),
        ("sp_recall",        "Supporting Facts Recall",           False),
        ("sp_f1",            "Supporting Facts F1",               False),
        ("sp_em",            "Supporting Facts EM",               False),
        ("joint_em",         "Joint EM",                          False),
        ("joint_f1",         "Joint F1  ← PRIMARY METRIC",        False),
        ("rouge_l",          "ROUGE-L",                           False),
        ("faithfulness",     "Faithfulness (answer grounding)",    False),
        ("avg_latency_ms",   "Avg Latency (ms/query)",            True),
    ]
    print(f"  {'Metric':<40} {'Score':>8}")
    print(sep)
    for key, label, is_ms in rows:
        v = agg.get(key, 0.0)
        fmt = f"{v:>8.1f}" if is_ms else f"{v:>8.4f}"
        print(f"  {label:<40} {fmt}")
    print(sep)

    if per_type:
        print("  Breakdown by question type:")
        print(f"  {'Type':<14} {'N':>5}  {'EM':>7}  {'F1':>7}  {'SP-F1':>7}  {'Joint':>7}")
        print(f"  {'-'*14}  {'-'*5}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}")
        for qt, tm in sorted(per_type.items()):
            print(
                f"  {qt:<14} {tm['count']:>5}  "
                f"{tm['answer_em']:>7.4f}  {tm['answer_f1']:>7.4f}  "
                f"{tm['sp_f1']:>7.4f}  {tm['joint_f1']:>7.4f}"
            )
    print(bar)

    # Interpretation guide
    print("""
Metric guide
────────────
Joint F1   : HotPotQA primary metric; combines answer quality + retrieval
             accuracy. Published models score 0.58–0.72 (fullwiki) / 0.73–0.85
             (distractor). This system uses the distractor setting.
SP F1      : How accurately the system cites the two gold supporting paragraphs.
             Low SP F1 = retriever surfacing wrong documents.
Faithfulness: How much of the answer is grounded in the retrieved context.
             < 0.5 suggests the LLM is hallucinating beyond the context.
ROUGE-L    : N-gram overlap proxy. Be cautious — the system generates longer
             answers than HotPotQA's short gold answers, so ROUGE-L will be lower
             than the answer F1 for verbose responses.
""")


# ═══════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LA-MMARAG on HotPotQA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--local-file", metavar="PATH", default=None,
        help="Path to hotpot_dev_fullwiki_v1.json  (omit to auto-download)",
    )
    parser.add_argument(
        "--split", default="validation", choices=["validation", "train"],
        help="HotPotQA split when downloading from HuggingFace (default: validation)",
    )
    parser.add_argument(
        "--limit", type=int, default=100,
        help="Number of examples to evaluate (default: 100)",
    )
    parser.add_argument(
        "--output", default="hotpotqa_results.json",
        help="Output JSON file for detailed per-example results (default: hotpotqa_results.json)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print metrics for every question (not just every 10th)",
    )
    args = parser.parse_args()

    # ── Check server is up ─────────────────────────────────
    print(f"Checking server at {API_BASE}…")
    try:
        resp = requests.get(HEALTH_URL, timeout=10)
        resp.raise_for_status()
        h = resp.json()
        print(
            f"  ✓ Server healthy  |  LLM: {h.get('current_model')}  |  "
            f"Docs loaded: {h.get('documents_loaded', 0)}"
        )
    except Exception as e:
        print(f"  ✗ Server not reachable: {e}")
        sys.exit(1)

    # ── Load dataset ───────────────────────────────────────
    if args.local_file:
        examples = load_from_file(args.local_file, args.limit)
    else:
        examples = load_from_huggingface(args.split, args.limit)

    # ── Evaluate ───────────────────────────────────────────
    metrics = evaluate(examples, verbose=args.verbose)
    if not metrics:
        sys.exit(1)

    # ── Print report ───────────────────────────────────────
    print_report(metrics)

    # ── Save results ───────────────────────────────────────
    out = Path(args.output)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(f"  Detailed results saved → {out.resolve()}\n")


if __name__ == "__main__":
    main()
