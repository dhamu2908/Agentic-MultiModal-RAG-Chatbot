# Retrieval Optimization Testing Checklist

## Pre-Test Verification ✅

- [x] `src/la_mmarag/optimizations/fast_retrieval.py` created (FastRetrievalOptimizer class)
- [x] `src/la_mmarag/api/main.py` updated (FastRetrievalRequest + `/query/retrieval-only` endpoint)
- [x] `benchmark_tuning.py` created (parameter sweep script)
- [x] Code syntax validated
- [ ] API server running on 127.0.0.1:8001

---

## Test 1: Fast Path Latency Gain (5 minutes)

**Objective**: Verify 200x latency reduction (59,200ms → 250-350ms)

### Step 1: Start API Server

```bash
cd c:\Users\mdham\Desktop\Multimodal RAG
python -m uvicorn src.la_mmarag.api.main:app --host 127.0.0.1 --port 8001 --reload
```

**Expected output**:

```
INFO:     Uvicorn running on http://127.0.0.1:8001
INFO:     Application startup complete
```

### Step 2: Test Full Pipeline (Baseline)

```bash
curl -X POST http://127.0.0.1:8001/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the NSDA address?",
    "top_k": 10
  }' \
  | jq '.elapsed_ms'
```

**Expected output**: `~59,000` (milliseconds)

### Step 3: Test Fast Retrieval Path

```bash
curl -X POST http://127.0.0.1:8001/query/retrieval-only \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the NSDA address?",
    "top_k": 10,
    "hybrid_alpha": 0.55
  }' \
  | jq '.latency_ms'
```

**Expected output**: `250-350` (milliseconds)

### Step 4: Calculate Speedup

```
Speedup = 59,000 / 300 = 196.7x ✓
```

**Pass criteria**: Latency < 500ms AND Speedup > 100x

---

## Test 2: Hybrid Blend Tuning (15 minutes)

**Objective**: Find optimal `hybrid_alpha` value that maximizes Hit@1, nDCG@5

### Step 1: Run Tuning Benchmark

```bash
python benchmark_tuning.py \
  --dataset-name nielsr/docvqa_1200_examples \
  --split test \
  --limit 30 \
  --alphas 0.40 0.55 0.70 \
  --output tuning_results.json \
  --verbose
```

**Expected runtime**: 10-15 minutes (30 queries × 3 alphas × 350ms avg)

**Expected output structure**:

```json
{
  "results": [
    {
      "alpha": 0.4,
      "hit_at_1": 0.067,
      "hit_at_3": 0.1,
      "mrr": 0.072,
      "ndcg_at_5": 0.065,
      "avg_latency_ms": 320
    },
    {
      "alpha": 0.55,
      "hit_at_1": 0.1,
      "hit_at_3": 0.133,
      "mrr": 0.095,
      "ndcg_at_5": 0.085,
      "avg_latency_ms": 325
    },
    {
      "alpha": 0.7,
      "hit_at_1": 0.083,
      "hit_at_3": 0.117,
      "mrr": 0.08,
      "ndcg_at_5": 0.074,
      "avg_latency_ms": 330
    }
  ],
  "recommendation": "Use alpha=0.55 (best MRR, hit@1)"
}
```

### Step 2: Analyze Results

```bash
python -c "
import json
with open('tuning_results.json') as f:
    data = json.load(f)

for result in data['results']:
    print(f'Alpha {result[\"alpha\"]}:')
    print(f'  Hit@1={result[\"hit_at_1\"]:.1%}')
    print(f'  MRR={result[\"mrr\"]:.3f}')
    print(f'  Latency={result[\"avg_latency_ms\"]}ms')
    print()
"
```

### Expected Outcome Table

| Alpha                 | Hit@1 | MRR  | Improvement         | Recommendation               |
| --------------------- | ----- | ---- | ------------------- | ---------------------------- |
| 0.40 (BM25-heavy)     | ~7%   | 0.07 | Baseline comparison | Consider if text-dense       |
| 0.55 (Balanced)       | ~10%  | 0.10 | **+3x vs baseline** | ✅ **RECOMMENDED**           |
| 0.70 (Semantic-heavy) | ~8%   | 0.08 | ~2x vs baseline     | Current default (suboptimal) |

**Pass criteria**:

- Any alpha produces Hit@1 > 5% (improvement over baseline 3.3%)
- Recommended alpha has MRR > 0.08

**Failure scenario**: All alphas still near 3.3%

- Next step: Proceed to embedding fine-tuning (not just tuning)

---

## Test 3: End-to-End Benchmark (Optional, 30 minutes)

**Objective**: Full evaluation across 100+ samples with optimal settings

### Step 1: Run Full Benchmark with Best Alpha

```bash
python evaluate_docvqa_retrieval.py \
  --api-url http://127.0.0.1:8001 \
  --endpoint /query/retrieval-only \
  --limit 100 \
  --hybrid-alpha 0.55 \
  --output full_tuning_results.json
```

### Step 2: Compare to Baseline

```bash
python -c "
import json

# Load baseline
with open('docvqa_retrieval_results.json') as f:
    baseline = json.load(f)

# Load tuned
with open('full_tuning_results.json') as f:
    tuned = json.load(f)

print('COMPARISON (100 samples)')
print(f'Hit@1: {baseline[\"hit_at_1\"]:.1%} → {tuned[\"hit_at_1\"]:.1%} ({((tuned[\"hit_at_1\"] / baseline[\"hit_at_1\"]) - 1) * 100:.0f}% improvement)')
print(f'MRR:   {baseline[\"mrr\"]:.3f} → {tuned[\"mrr\"]:.3f}')
print(f'nDCG@5: {baseline[\"ndcg_at_5\"]:.3f} → {tuned[\"ndcg_at_5\"]:.3f}')
"
```

### Expected Result

```
COMPARISON (100 samples)
Hit@1: 3.3% → 10-15% (200-300% improvement) ✓
MRR:   0.050 → 0.10-0.15 ✓
nDCG@5: 0.054 → 0.08-0.12 ✓
```

---

## Test 4: Quality Check (Citations + Confidence)

**Objective**: Verify fast path returns same quality citations as full pipeline

### Step 1: Query with Full Path

```bash
curl -s -X POST http://127.0.0.1:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the NSDA address?"}' \
  | jq '.citations[:3]'
```

**Expected output**:

```json
[
  {
    "text": "123 Main Street, New York, NY 10001",
    "document_id": "doc_001",
    "block_id": "page_1_block_5",
    "relevance_score": 0.92
  },
  ...
]
```

### Step 2: Query with Fast Path

```bash
curl -s -X POST http://127.0.0.1:8001/query/retrieval-only \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the NSDA address?", "hybrid_alpha": 0.55}' \
  | jq '.citations[:3]'
```

**Expected output**: Similar citations with slightly different scores (no reranking)

### Pass Criteria

- Top-1 citation matches between paths (same doc_id)
- OR top-3 contains same citation (just different rank)

---

## Troubleshooting Guide

### Issue: API server won't start

```bash
# Check if port 8001 in use
netstat -ano | findstr :8001

# Kill process on port 8001 (Windows)
taskkill /PID <PID> /F

# Or use different port
python -m uvicorn src.la_mmarag.api.main:app --port 8002
```

### Issue: `/query/retrieval-only` returns 404

```bash
# Verify endpoint exists in main.py
grep -n "retrieval-only" src/la_mmarag/api/main.py

# Should show: @app.post("/query/retrieval-only")
```

### Issue: DocVQA dataset won't download

```bash
# Manual download
from datasets import load_dataset
dataset = load_dataset("nielsr/docvqa_1200_examples", split="test")
# This may take 5-10 minutes first time

# Or use local file:
python benchmark_tuning.py \
  --input local_docvqa_samples.jsonl \
  --output tuning_results.json
```

### Issue: Latency still > 1 second

```bash
# Check orchestrator initialization time
# Add timing logs to fast_retrieval.py:
# print(f"Stage 1: {time.time() - t0}ms")

# If Stage 1 (scope resolution) > 100ms:
#   - Orchestrator lazy-loading issue
#   - Increase cache size or preload embeddings

# If Stage 2 (retrieval) > 500ms:
#   - Text retriever is slow
#   - Check OLLAMA embedding latency:
#     curl http://localhost:11434/api/embeddings -d '{"model":"nomic-embed-text","prompt":"test"}'
```

---

## Success Criteria Summary

| Test       | Metric                     | Target      | Status     |
| ---------- | -------------------------- | ----------- | ---------- |
| **Test 1** | Latency speedup            | >100x       | ⏳ Pending |
| **Test 2** | Optimal alpha improvement  | Hit@1 > 8%  | ⏳ Pending |
| **Test 2** | Latency consistency        | <500ms      | ⏳ Pending |
| **Test 3** | Full benchmark improvement | Hit@1 > 10% | ⏳ Pending |
| **Test 4** | Citation quality           | Top-3 match | ⏳ Pending |

---

## Next Steps After Testing

### If Tests Pass ✅

1. Update default `hybrid_alpha` in config from 0.70 → 0.55
2. Document tuning results in GitHub issue
3. Proceed to Phase 2: Embedding optimization

   ```bash
   # Option A: Quick
   python -c "
   from src.la_mmarag.config import Config
   Config.OLLAMA_EMBED_MODEL = 'BGE'
   "
   # Re-run benchmark

   # Option B: Full fine-tune (2-4 GPU hours)
   python finetune_embeddings.py --data docvqa_pairs.jsonl
   ```

### If Tests Fail ❌

1. Check logs for errors:
   ```bash
   tail -f logs/*.log
   ```
2. Profile bottleneck stages:
   ```bash
   python -m cProfile -s cumtime benchmark_tuning.py --limit 5
   ```
3. Open GitHub issue with:
   - Error logs
   - Sample query that fails
   - Latency breakdown

---

## Acceptance Criteria

**We've succeeded when**:

1. ✅ `/query/retrieval-only` endpoint returns <500ms latency
2. ✅ Tuning benchmark completes without errors
3. ✅ Optimal alpha shows measurable improvement (Hit@1 > 8%)
4. ✅ We've identified next bottleneck for Phase 2
