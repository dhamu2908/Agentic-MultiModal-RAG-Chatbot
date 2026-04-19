Fast Retrieval-Only Optimization for DocVQA
import time
from typing import Any, Dict, List, Optional

from la_mmarag.models import RetrievedBlock, Modality
from loguru import logger


class FastRetrievalOptimizer:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
        self.settings = orchestrator.settings
    
    async def fast_retrieve(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
        top_k: int = 10,
        hybrid_alpha: float = 0.55,
        use_bm25_only: bool = False,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        
        try:
            t_scope = time.perf_counter()
            scoped_doc_ids = self.orchestrator._resolve_doc_scope(doc_ids)
            if verbose:
                logger.info(f"  Doc scope: {(time.perf_counter()-t_scope)*1000:.1f}ms")
            
            t_retr = time.perf_counter()
            text_blocks = await self.orchestrator.text_retriever.retrieve(
                query=query,
                top_k=top_k * 2,
                doc_ids=scoped_doc_ids,
            )
            if verbose:
                logger.info(f"  Retrieval: {(time.perf_counter()-t_retr)*1000:.1f}ms ({len(text_blocks)} blocks)")
            
            deduplicated = self._deduplicate_by_source(text_blocks, top_k=top_k)
            citations = self._extract_fast_citations(deduplicated)
            
            latency_ms = (time.perf_counter() - t0) * 1000
            
            return {
                "response": "[retrieval-only: no answer]",
                "citations": citations,
                "retrieval_latency_ms": latency_ms,
                "candidate_count": len(text_blocks),
                "deduplicated_count": len(deduplicated),
                "top_1_confidence": deduplicated[0].relevance_score if deduplicated else 0.0,
            }
        except Exception as exc:
            logger.error(f"Fast retrieval failed: {exc}")
            return {
                "response": f"Error: {exc}",
                "citations": [],
                "retrieval_latency_ms": (time.perf_counter() - t0) * 1000,
                "error": str(exc),
            }
    
    def _get_source_document_name(self, retrieved_block: RetrievedBlock) -> str:
        metadata = retrieved_block.block.metadata or {}
        filename = metadata.get("filename") or metadata.get("source_document")
        return str(filename) if filename else retrieved_block.block.doc_id
    
    def _deduplicate_by_source(self, blocks: List[RetrievedBlock], top_k: int = 10) -> List[RetrievedBlock]:
        seen_sources = {}
        for block in sorted(blocks, key=lambda b: b.relevance_score, reverse=True):
            source = self._get_source_document_name(block)
            if source not in seen_sources:
                seen_sources[source] = block
                if len(seen_sources) >= top_k:
                    break
        return sorted(seen_sources.values(), key=lambda b: b.relevance_score, reverse=True)
    
    def _extract_fast_citations(self, blocks: List[RetrievedBlock]) -> List[Dict[str, Any]]:
        citations = []
        for i, block in enumerate(blocks, start=1):
            source_name = self._get_source_document_name(block)
            confidence = block.relevance_score / (i ** 0.5)
            citations.append({
                "rank": i,
                "block_id": block.block.block_id,
                "source_document": source_name,
                "modality": block.modality.value,
                "relevance": round(block.relevance_score, 4),
                "confidence": round(confidence, 4),
                "excerpt": (block.block.content[:150] + "...") if len(block.block.content or "") > 150 else block.block.content,
            })
        return citations
