"""
Cross-Encoder Reranker Agent: Fine-grained scoring and pruning.
"""

import re
from typing import Any, Dict, List, Optional
import numpy as np
from loguru import logger

from la_mmarag.agents.base import BaseAgent, AgentContext
from la_mmarag.config import Settings
from la_mmarag.models import (
    AgentMessage,
    AgentType,
    Modality,
    RetrievedBlock,
)
from la_mmarag.llm import get_ollama_client


class CrossEncoderReranker(BaseAgent):
    """
    Cross-Encoder Reranker Agent.
    
    Responsibilities:
    - Fine-grained scoring of (query, block) pairs
    - Cross-modal normalization
    - Prune to top-N final context
    
    Uses LLM for sophisticated relevance judgment.
    """
    
    agent_type = AgentType.RERANKER
    name = "CrossEncoderReranker"
    REFERENCE_PATTERN = re.compile(
        r"\b(figure|fig\.?|table|tab\.?|chart|graph|diagram|image|caption)\s*([0-9]{1,3}[a-z]?)\b",
        re.IGNORECASE,
    )
    PAGE_PATTERN = re.compile(r"\b(?:page|p\.?)[\s:]*([0-9]{1,4})\b", re.IGNORECASE)
    
    RERANK_PROMPT = """You are a relevance scoring assistant. Score how relevant the given passage is to the query.

Query: {query}

Passage:
{passage}

Score the relevance from 0.0 to 1.0, where:
- 0.0-0.2: Not relevant at all
- 0.2-0.4: Slightly relevant, mentions related topics
- 0.4-0.6: Moderately relevant, contains some useful information
- 0.6-0.8: Highly relevant, directly addresses the query
- 0.8-1.0: Perfectly relevant, comprehensive answer to the query

Consider:
1. Does the passage directly answer the query?
2. Is the information accurate and specific?
3. Does it provide supporting evidence or examples?

Respond with ONLY a number between 0.0 and 1.0."""

    def _initialize(self, **kwargs):
        """Initialize reranker."""
        self.ollama = get_ollama_client(self.settings)
        self.batch_size = kwargs.get("batch_size", 5)
        self.use_llm_rerank = kwargs.get("use_llm_rerank", True)
        self.max_blocks_per_document = kwargs.get("max_blocks_per_document", 3)
        self.max_context_chars = kwargs.get("max_context_chars", self.settings.max_context_chars)
        self.max_passage_chars = kwargs.get("max_passage_chars", self.settings.max_passage_chars)
    
    async def execute(
        self,
        context: AgentContext,
        candidates: Optional[List[RetrievedBlock]] = None,
        top_k: Optional[int] = None,
        **kwargs,
    ) -> AgentMessage:
        """
        Rerank candidates and prune to top-k.
        
        Args:
            context: Agent context with query
            candidates: Candidate blocks to rerank
            top_k: Number of top results to keep
        
        Returns:
            AgentMessage with reranked, pruned results
        """
        top_k = top_k or self.settings.rerank_top_k
        
        if candidates is None:
            # Try to get from context
            fusion_output = context.agent_outputs.get("fusion", [])
            if isinstance(fusion_output, list):
                candidates = fusion_output
            else:
                candidates = []
        
        if not candidates:
            logger.warning("No candidates to rerank")
            return self.create_message(
                content=[],
                relevance_score=0.0,
                uncertainty_score=1.0,
            )
        
        # Rerank
        reranked = await self.rerank(context.query, candidates)
        
        # Prune to top-k while preserving evidence across multiple source documents.
        pruned = self._enforce_document_diversity(reranked, top_k)
        pruned = self._compress_context(pruned)
        
        # Calculate metrics
        scores = [r.relevance_score for r in pruned]
        avg_score = float(np.mean(scores)) if scores else 0.0
        uncertainty = self.estimate_uncertainty(scores)
        
        # Update context with final retrieved blocks
        context.retrieved_blocks = [r.block.block_id for r in pruned]
        
        message = self.create_message(
            content=pruned,
            relevance_score=avg_score,
            uncertainty_score=uncertainty,
            metadata={
                "candidates_count": len(candidates),
                "pruned_to": len(pruned),
                "method": "llm_rerank" if self.use_llm_rerank else "score_based",
            }
        )
        
        self.log_execution(context, message)
        return message
    
    async def rerank(
        self,
        query: str,
        candidates: List[RetrievedBlock],
    ) -> List[RetrievedBlock]:
        """
        Rerank candidates using cross-encoder scoring.
        """
        if not candidates:
            return []
        
        if self.use_llm_rerank:
            # Use LLM for fine-grained reranking
            scored = await self._llm_rerank(query, candidates)
        else:
            # Use existing scores with normalization
            scored = self._score_based_rerank(candidates)

        scored = self._apply_query_specific_boosts(query, scored)
        
        # Sort by score descending
        return sorted(scored, key=lambda x: x.relevance_score, reverse=True)

    def _normalize_ref_label(self, label: str) -> str:
        cleaned = (label or "").lower().replace(".", "")
        if cleaned == "fig":
            return "figure"
        if cleaned == "tab":
            return "table"
        return cleaned

    def _extract_reference_tokens(self, text: str) -> List[str]:
        if not text:
            return []
        refs = set()
        for match in self.REFERENCE_PATTERN.finditer(text):
            label = self._normalize_ref_label(match.group(1))
            number = match.group(2).lower()
            refs.add(f"{label} {number}")
        return sorted(refs)

    def _extract_page_numbers(self, text: str) -> List[int]:
        if not text:
            return []
        pages = set()
        for match in self.PAGE_PATTERN.finditer(text):
            try:
                pages.add(int(match.group(1)))
            except ValueError:
                continue
        return sorted(pages)

    def _apply_query_specific_boosts(
        self,
        query: str,
        candidates: List[RetrievedBlock],
    ) -> List[RetrievedBlock]:
        """Boost results that match explicit page or figure/table references in query."""
        query_pages = set(self._extract_page_numbers(query))
        query_refs = set(self._extract_reference_tokens(query))

        if not query_pages and not query_refs:
            return candidates

        boosted: List[RetrievedBlock] = []
        for candidate in candidates:
            score = candidate.relevance_score
            block = candidate.block

            if query_pages and block.page in query_pages:
                score += 0.12

            block_refs = set(self._extract_reference_tokens(block.content or ""))
            if not block_refs and isinstance(block.metadata, dict):
                meta_refs = block.metadata.get("reference_tokens", [])
                if isinstance(meta_refs, list):
                    block_refs = {str(v).strip().lower() for v in meta_refs if str(v).strip()}

            if query_refs and block_refs and query_refs.intersection(block_refs):
                score += 0.08

            boosted.append(RetrievedBlock(
                block=block,
                relevance_score=max(0.0, min(1.0, score)),
                uncertainty_score=candidate.uncertainty_score,
                semantic_score=candidate.semantic_score,
                bm25_score=candidate.bm25_score,
                layout_boost=candidate.layout_boost,
                cross_reference_boost=candidate.cross_reference_boost,
                retrieval_method=candidate.retrieval_method,
                modality=candidate.modality,
            ))

        return boosted

    def _compress_context(self, reranked: List[RetrievedBlock]) -> List[RetrievedBlock]:
        """Trim per-passage and total context length to stay within LLM budget."""
        if not reranked:
            return []

        max_total_chars = max(500, int(self.max_context_chars))
        max_passage_chars = max(200, int(self.max_passage_chars))

        compressed: List[RetrievedBlock] = []
        used_chars = 0

        for candidate in reranked:
            if used_chars >= max_total_chars:
                break

            block_copy = candidate.block.model_copy(deep=True)
            content = block_copy.content or ""
            if len(content) > max_passage_chars:
                content = content[: max_passage_chars - 1].rstrip() + "..."

            remaining = max_total_chars - used_chars
            if len(content) > remaining:
                if remaining < 120:
                    break
                content = content[: remaining - 1].rstrip() + "..."

            block_copy.content = content
            used_chars += len(content)

            compressed.append(RetrievedBlock(
                block=block_copy,
                relevance_score=candidate.relevance_score,
                uncertainty_score=candidate.uncertainty_score,
                semantic_score=candidate.semantic_score,
                bm25_score=candidate.bm25_score,
                layout_boost=candidate.layout_boost,
                cross_reference_boost=candidate.cross_reference_boost,
                retrieval_method=candidate.retrieval_method,
                modality=candidate.modality,
            ))

        return compressed
    
    async def _llm_rerank(
        self,
        query: str,
        candidates: List[RetrievedBlock],
    ) -> List[RetrievedBlock]:
        """Use LLM to score query-passage pairs."""
        reranked = []
        
        # Process in batches to manage GPU memory
        for i in range(0, len(candidates), self.batch_size):
            batch = candidates[i:i + self.batch_size]
            
            for candidate in batch:
                try:
                    score = await self._score_pair(query, candidate)
                    reranked.append(RetrievedBlock(
                        block=candidate.block,
                        relevance_score=score,
                        uncertainty_score=candidate.uncertainty_score,
                        semantic_score=candidate.semantic_score,
                        bm25_score=candidate.bm25_score,
                        layout_boost=candidate.layout_boost,
                        cross_reference_boost=candidate.cross_reference_boost,
                        retrieval_method="llm_rerank",
                        modality=candidate.modality,
                    ))
                except Exception as e:
                    logger.warning(f"Rerank failed for {candidate.block.block_id}: {e}")
                    # Keep original score
                    reranked.append(candidate)
        
        return reranked
    
    async def _score_pair(
        self,
        query: str,
        candidate: RetrievedBlock,
    ) -> float:
        """Score a query-passage pair using LLM."""
        # Prepare passage text
        passage = candidate.block.content
        
        # Add context for non-text modalities
        if candidate.modality == Modality.IMAGE:
            if hasattr(candidate.block, 'caption') and candidate.block.caption:
                passage = f"[Image: {candidate.block.caption}]"
            else:
                passage = f"[Image: {passage}]"
        elif candidate.modality == Modality.TABLE:
            passage = f"[Table]\n{passage}"
        elif candidate.modality == Modality.CHART:
            passage = f"[Chart/Graph]\n{passage}"
        
        # Truncate long passages
        if len(passage) > 1000:
            passage = passage[:1000] + "..."
        
        prompt = self.RERANK_PROMPT.format(query=query, passage=passage)
        
        try:
            response = await self.ollama.generate(
                prompt=prompt,
                temperature=0.0,  # Deterministic scoring
                max_tokens=10,
            )
            
            # Parse score
            score = self._parse_score(response)
            return score
        
        except Exception as e:
            logger.warning(f"LLM scoring failed: {e}")
            # Return original score
            return candidate.relevance_score
    
    def _parse_score(self, response: str) -> float:
        """Parse score from LLM response."""
        import re
        
        # Try to find a decimal number
        match = re.search(r'(\d+\.?\d*)', response.strip())
        if match:
            score = float(match.group(1))
            # Clamp to valid range
            return max(0.0, min(1.0, score))
        
        # Default score if parsing fails
        return 0.5
    
    def _score_based_rerank(
        self,
        candidates: List[RetrievedBlock],
    ) -> List[RetrievedBlock]:
        """Simple reranking using existing scores."""
        # Already sorted, just normalize
        if not candidates:
            return []
        
        scores = [c.relevance_score for c in candidates]
        max_score = max(scores) if scores else 1.0
        
        reranked = []
        for candidate in candidates:
            norm_score = candidate.relevance_score / max_score if max_score > 0 else 0.0
            reranked.append(RetrievedBlock(
                block=candidate.block,
                relevance_score=norm_score,
                uncertainty_score=candidate.uncertainty_score,
                semantic_score=candidate.semantic_score,
                bm25_score=candidate.bm25_score,
                layout_boost=candidate.layout_boost,
                cross_reference_boost=candidate.cross_reference_boost,
                retrieval_method="score_normalized",
                modality=candidate.modality,
            ))
        
        return reranked
    
    async def pairwise_compare(
        self,
        query: str,
        block_a: RetrievedBlock,
        block_b: RetrievedBlock,
    ) -> int:
        """
        Compare two blocks for relevance (for sorting).
        
        Returns:
            1 if A > B, -1 if A < B, 0 if equal
        """
        score_a = await self._score_pair(query, block_a)
        score_b = await self._score_pair(query, block_b)
        
        if score_a > score_b:
            return 1
        elif score_a < score_b:
            return -1
        return 0

    def _enforce_document_diversity(
        self,
        reranked: List[RetrievedBlock],
        top_k: int,
    ) -> List[RetrievedBlock]:
        """Limit per-document dominance and preserve cross-document evidence."""
        if not reranked:
            return []

        by_doc_count: Dict[str, int] = {}
        selected: List[RetrievedBlock] = []

        def _doc_name(block: RetrievedBlock) -> str:
            meta = block.block.metadata or {}
            return str(meta.get("source_document") or meta.get("filename") or block.block.doc_id)

        # First pass: cap each document contribution.
        for block in reranked:
            doc_name = _doc_name(block)
            current = by_doc_count.get(doc_name, 0)
            if current >= self.max_blocks_per_document:
                continue
            selected.append(block)
            by_doc_count[doc_name] = current + 1
            if len(selected) >= top_k:
                return selected

        # Second pass: fill remaining slots if needed.
        if len(selected) < top_k:
            selected_ids = {block.block.block_id for block in selected}
            for block in reranked:
                if block.block.block_id in selected_ids:
                    continue
                selected.append(block)
                if len(selected) >= top_k:
                    break

        return selected
