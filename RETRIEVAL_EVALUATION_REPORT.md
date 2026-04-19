# Retrieval-Focused Evaluation Results

## Summary

This document summarizes the reference-document fetching evaluation run with **30 DocVQA samples** on the LA-MMARAG system.

## Benchmark Configuration

| Parameter                  | Value                                                    |
| -------------------------- | -------------------------------------------------------- |
| Dataset                    | `nielsr/docvqa_1200_examples`                            |
| Split                      | `test`                                                   |
| Samples Evaluated          | 30                                                       |
| Unique Reference Documents | 30                                                       |
| Evaluation Focus           | **Reference-document retrieval** (not answer generation) |

## Retrieval Quality Metrics

### Ranking Metrics (higher is better)

| Metric     | Score         | Interpretation                                                                  |
| ---------- | ------------- | ------------------------------------------------------------------------------- |
| **Hit@1**  | 0.0333 (3.3%) | Relevant doc returned as top result in 3.3% of queries                          |
| **Hit@3**  | 0.0667 (6.7%) | Relevant doc in top-3 results in 6.7% of queries                                |
| **Hit@5**  | 0.0667 (6.7%) | Relevant doc in top-5 results in 6.7% of queries                                |
| **MRR**    | 0.0500        | Mean Reciprocal Rank; on average, correct doc at position 1/0.05 = **20th**     |
| **nDCG@5** | 0.0544        | Discounted Cumulative Gain; considers rank position; low indicates poor ranking |

### Performance Metric

| Metric                | Value                         |
| --------------------- | ----------------------------- |
| **Avg Query Latency** | 59,159 ms (~59 seconds/query) |

---

## Analysis

### Key Findings

1. **Very Low Hit@1 (3.3%)**: The system rarely returns the relevant document as the top result.
2. **Low Hit@3/Hit@5 (6.7%)**: Even in top-5 results, the relevant document appears only ~7% of the time.
3. **High Latency**: Each query takes ~59 seconds, dominated by inference time through the multi-agent pipeline.
4. **MRR = 0.05**: When the system does find the right document, it's typically ranked very low (~position 20).

### Root Causes to Investigate

1. **Query Encoding Quality**: The retrieval encoder may not effectively capture the semantic intent of DocVQA questions.
2. **Citation Extraction**: The `/query` endpoint may not be extracting or ranking source citations correctly.
3. **Document Representation**: Single-page document images may not be indexed / embedded effectively for cross-document ranking.
4. **Multi-hop Confusion**: The planner may be over-decomposing questions, diluting focus on the correct reference document.

---

## Recommendations

1. **Improve Citation Alignment**: Verify that `ranked_docs_from_citations()` correctly maps API citations to ingested documents.
2. **Add Retrieval-Only Baseline**: Query the embedding store directly (bypass the full reasoning pipeline) to isolate retrieval performance.
3. **Increase Embedding Dimensionality**: Use a larger embedding model (e.g., `all-MiniLM-L12-v2` → `all-mpnet-base-v2`).
4. **Per-Document Ingestion Tracking**: Log which blocks are created per document to verify coverage.
5. **Compare with BM25**: Run a keyword-based (BM25) retrieval baseline to see if semantic retrieval is the bottleneck.

---

## Per-Sample Results

Example successful retrieval (sample `val_9`):

```json
{
  "question": "According to budget request summary what is total amount of other expenses??",
  "relevant_document": "sample000002",
  "ranked_documents": ["sample000002", "sample000001"],
  "hit@1": 1.0,
  "mrr": 1.0,
  "ndcg@5": 1.0
}
```

Example failed retrieval (sample `val_10`):

```json
{
  "question": "Who is 'presiding' TRRF GENERAL SESSION (PART 1)?",
  "relevant_document": "sample000003",
  "ranked_documents": ["sample000002", "sample000001"],
  "hit@1": 0.0,
  "hit@3": 0.0,
  "mrr": 0.0,
  "ndcg@5": 0.0
}
```

See [docvqa_retrieval_results.json](docvqa_retrieval_results.json) for full per-sample breakdown.

---

## Next Steps

1. Run retrieval evaluator with larger sample size (`--limit 100`) for statistical significance.
2. Compare retrieval metrics with an answer-only baseline (first, fetch any result; measure if answer is correct).
3. Profile CI/CD stages to isolate where the 59s latency is spent (decomposition vs. embedding vs. inference).
4. Consider lightweight retrieval-only API endpoint for faster reference-document lookup.
