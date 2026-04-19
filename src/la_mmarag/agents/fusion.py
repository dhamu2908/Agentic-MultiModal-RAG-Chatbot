"""
Cross-Modal Fusion Agent: Combines and normalizes results across modalities.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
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


class CrossModalFusionAgent(BaseAgent):
    """
    Cross-Modal Fusion Agent.
    
    Responsibilities:
    - Normalize relevance scores across modalities
    - Remove redundant content
    - Enforce modality diversity
    - Apply structural weighting (layout proximity boost)
    
    Final Score Formula:
    FinalScore = SemanticScore * LayoutProximityWeight * CrossReferenceBoost - RedundancyPenalty
    """
    
    agent_type = AgentType.FUSION
    name = "CrossModalFusionAgent"
    
    # Modality weights (can be adjusted based on query type)
    DEFAULT_MODALITY_WEIGHTS = {
        Modality.TEXT: 1.0,
        Modality.IMAGE: 0.9,
        Modality.TABLE: 0.95,
        Modality.CHART: 0.9,
        Modality.GRAPH: 0.8,
    }
    
    def _initialize(self, **kwargs):
        """Initialize fusion agent."""
        self.redundancy_threshold = kwargs.get("redundancy_threshold", 0.8)
        self.diversity_weight = kwargs.get("diversity_weight", 0.3)

    @staticmethod
    def _clamp_score(value: float) -> float:
        """Keep relevance scores inside the RetrievedBlock schema range."""
        return float(max(0.0, min(1.0, value)))
    
    async def execute(
        self,
        context: AgentContext,
        retrieved_results: Optional[Dict[Modality, List[RetrievedBlock]]] = None,
        modality_weights: Optional[Dict[Modality, float]] = None,
        **kwargs,
    ) -> AgentMessage:
        """
        Fuse retrieved results from multiple modalities.
        
        Args:
            context: Agent context
            retrieved_results: Results from each retrieval agent
            modality_weights: Custom weights per modality
        
        Returns:
            AgentMessage with fused, ranked results
        """
        if retrieved_results is None:
            retrieved_results = self._extract_results_from_context(context)
        
        weights = modality_weights or self.DEFAULT_MODALITY_WEIGHTS
        
        # Step 1: Normalize scores within each modality
        normalized = self._normalize_scores(retrieved_results)
        
        # Step 2: Apply modality weights
        weighted = self._apply_modality_weights(normalized, weights)
        
        # Step 3: Remove redundancy
        deduplicated = self._remove_redundancy(weighted)
        
        # Step 4: Apply layout and cross-reference boosts
        boosted = self._apply_structural_boosts(deduplicated)
        
        # Step 5: Enforce diversity
        diverse = self._enforce_diversity(boosted)
        
        # Step 6: Final ranking
        final_ranked = sorted(diverse, key=lambda x: x.relevance_score, reverse=True)
        
        # Calculate overall metrics
        avg_score = np.mean([r.relevance_score for r in final_ranked]) if final_ranked else 0.0
        uncertainty = self._calculate_fusion_uncertainty(final_ranked)
        
        message = self.create_message(
            content=final_ranked,
            modality=None,  # Cross-modal
            relevance_score=float(avg_score),
            uncertainty_score=uncertainty,
            metadata={
                "total_fused": len(final_ranked),
                "by_modality": self._count_by_modality(final_ranked),
                "redundancy_removed": len(weighted) - len(deduplicated),
            }
        )
        
        self.log_execution(context, message)
        return message
    
    def _extract_results_from_context(
        self,
        context: AgentContext,
    ) -> Dict[Modality, List[RetrievedBlock]]:
        """Extract retrieval results from agent outputs in context."""
        results: Dict[Modality, List[RetrievedBlock]] = {}
        
        for agent_name, output in context.agent_outputs.items():
            if isinstance(output, list) and output and isinstance(output[0], RetrievedBlock):
                modality = output[0].modality
                results[modality] = output
        
        return results
    
    def _normalize_scores(
        self,
        results: Dict[Modality, List[RetrievedBlock]],
    ) -> List[RetrievedBlock]:
        """
        Normalize scores within each modality to [0, 1].
        
        Uses min-max normalization per modality.
        """
        normalized = []
        
        for modality, blocks in results.items():
            if not blocks:
                continue
            
            scores = [b.relevance_score for b in blocks]
            min_score = min(scores)
            max_score = max(scores)
            score_range = max_score - min_score
            
            for block in blocks:
                # Create a copy with normalized score
                if score_range > 0:
                    norm_score = (block.relevance_score - min_score) / score_range
                else:
                    norm_score = 1.0 if block.relevance_score > 0 else 0.0
                
                # Update relevance score
                normalized_block = RetrievedBlock(
                    block=block.block,
                    relevance_score=self._clamp_score(norm_score),
                    uncertainty_score=block.uncertainty_score,
                    semantic_score=block.semantic_score,
                    bm25_score=block.bm25_score,
                    layout_boost=block.layout_boost,
                    cross_reference_boost=block.cross_reference_boost,
                    retrieval_method=block.retrieval_method,
                    modality=block.modality,
                )
                normalized.append(normalized_block)
        
        return normalized
    
    def _apply_modality_weights(
        self,
        blocks: List[RetrievedBlock],
        weights: Dict[Modality, float],
    ) -> List[RetrievedBlock]:
        """Apply modality-specific weights to scores."""
        weighted = []
        
        for block in blocks:
            weight = weights.get(block.modality, 1.0)
            weighted_score = block.relevance_score * weight
            
            weighted.append(RetrievedBlock(
                block=block.block,
                relevance_score=self._clamp_score(weighted_score),
                uncertainty_score=block.uncertainty_score,
                semantic_score=block.semantic_score,
                bm25_score=block.bm25_score,
                layout_boost=block.layout_boost,
                cross_reference_boost=block.cross_reference_boost,
                retrieval_method=block.retrieval_method,
                modality=block.modality,
            ))
        
        return weighted
    
    def _remove_redundancy(
        self,
        blocks: List[RetrievedBlock],
    ) -> List[RetrievedBlock]:
        """
        Remove redundant blocks based on content similarity.
        
        Keeps the higher-scoring block when duplicates are found.
        """
        if not blocks:
            return []
        
        # Sort by score descending
        sorted_blocks = sorted(blocks, key=lambda x: x.relevance_score, reverse=True)
        
        deduplicated = []
        seen_content: Set[str] = set()
        
        for block in sorted_blocks:
            # Create content signature
            content = block.block.content.lower().strip()
            content_sig = " ".join(content.split()[:50])  # First 50 words
            
            # Check for near-duplicate
            is_duplicate = False
            for seen in seen_content:
                similarity = self._jaccard_similarity(content_sig, seen)
                if similarity > self.redundancy_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                deduplicated.append(block)
                seen_content.add(content_sig)
        
        return deduplicated
    
    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Compute Jaccard similarity between two texts."""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def _apply_structural_boosts(
        self,
        blocks: List[RetrievedBlock],
    ) -> List[RetrievedBlock]:
        """
        Apply layout proximity and cross-reference boosts.
        
        Formula: FinalScore = Score * LayoutBoost * CrossRefBoost
        """
        boosted = []
        
        # Build reference map
        references: Dict[str, Set[str]] = defaultdict(set)
        for block in blocks:
            for ref in block.block.references:
                references[ref].add(block.block.block_id)
        
        for block in blocks:
            layout_boost = block.layout_boost
            cross_ref_boost = block.cross_reference_boost
            
            # Boost if this block is referenced by others in the result set
            if block.block.block_id in references:
                ref_count = len(references[block.block.block_id])
                cross_ref_boost *= (1.0 + 0.1 * ref_count)
            
            final_score = block.relevance_score * layout_boost * cross_ref_boost
            
            boosted.append(RetrievedBlock(
                block=block.block,
                relevance_score=self._clamp_score(final_score),
                uncertainty_score=block.uncertainty_score,
                semantic_score=block.semantic_score,
                bm25_score=block.bm25_score,
                layout_boost=layout_boost,
                cross_reference_boost=cross_ref_boost,
                retrieval_method=block.retrieval_method,
                modality=block.modality,
            ))
        
        return boosted
    
    def _enforce_diversity(
        self,
        blocks: List[RetrievedBlock],
    ) -> List[RetrievedBlock]:
        """
        Enforce diversity across modalities.
        
        Ensures representation from multiple modalities when available.
        """
        if not blocks or len(blocks) <= 3:
            return blocks
        
        # Group by modality
        by_modality: Dict[Modality, List[RetrievedBlock]] = defaultdict(list)
        for block in blocks:
            by_modality[block.modality].append(block)
        
        # If only one modality, return as-is
        if len(by_modality) == 1:
            return blocks
        
        # Interleave results to ensure diversity
        diverse = []
        modality_iters = {
            mod: iter(sorted(blks, key=lambda x: x.relevance_score, reverse=True))
            for mod, blks in by_modality.items()
        }
        
        # Round-robin selection with priority to higher-scoring modalities
        while len(diverse) < len(blocks):
            added = False
            for modality in sorted(
                modality_iters.keys(),
                key=lambda m: max((b.relevance_score for b in by_modality[m]), default=0),
                reverse=True
            ):
                try:
                    block = next(modality_iters[modality])
                    diverse.append(block)
                    added = True
                except StopIteration:
                    continue
            
            if not added:
                break
        
        # Re-sort by score while maintaining some diversity
        # Apply small diversity bonus based on position
        for i, block in enumerate(diverse):
            if i > 0 and block.modality != diverse[i-1].modality:
                # Small bonus for modality change
                diverse[i] = RetrievedBlock(
                    block=block.block,
                    relevance_score=self._clamp_score(block.relevance_score * 1.05),
                    uncertainty_score=block.uncertainty_score,
                    semantic_score=block.semantic_score,
                    bm25_score=block.bm25_score,
                    layout_boost=block.layout_boost,
                    cross_reference_boost=block.cross_reference_boost,
                    retrieval_method=block.retrieval_method,
                    modality=block.modality,
                )
        
        return sorted(diverse, key=lambda x: x.relevance_score, reverse=True)
    
    def _calculate_fusion_uncertainty(
        self,
        blocks: List[RetrievedBlock],
    ) -> float:
        """Calculate overall uncertainty of fused results."""
        if not blocks:
            return 1.0
        
        # Factors contributing to uncertainty:
        # 1. Low average relevance score
        # 2. High variance in scores
        # 3. Lack of modality diversity
        
        scores = [b.relevance_score for b in blocks]
        avg_score = np.mean(scores)
        std_score = np.std(scores)
        
        modalities = set(b.modality for b in blocks)
        diversity_factor = min(len(modalities) / 3.0, 1.0)  # Expect up to 3 modalities
        
        # Uncertainty formula
        uncertainty = (1.0 - avg_score) * 0.5 + std_score * 0.3 + (1.0 - diversity_factor) * 0.2
        
        return min(1.0, max(0.0, uncertainty))
    
    def _count_by_modality(
        self,
        blocks: List[RetrievedBlock],
    ) -> Dict[str, int]:
        """Count blocks by modality."""
        counts: Dict[str, int] = {}
        for block in blocks:
            mod = block.modality.value if block.modality else "unknown"
            counts[mod] = counts.get(mod, 0) + 1
        return counts
