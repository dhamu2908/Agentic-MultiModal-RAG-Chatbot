"""
Retrieval Agents: Modality-specific retrieval with uncertainty estimation.
"""

from abc import abstractmethod
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from la_mmarag.agents.base import BaseAgent, AgentContext
from la_mmarag.config import Settings
from la_mmarag.models import (
    AgentMessage,
    AgentType,
    ContentBlock,
    LayoutGraph,
    Modality,
    RetrievedBlock,
)
from la_mmarag.llm import get_embedding_service, get_ollama_client
from la_mmarag.llm.embeddings import EmbeddingBackend


class BaseRetrievalAgent(BaseAgent):
    """Base class for retrieval agents."""

    REFERENCE_PATTERN = re.compile(
        r"\b(figure|fig\.?|table|tab\.?|chart|graph|diagram|image|caption)\s*([0-9]{1,3}[a-z]?)\b",
        re.IGNORECASE,
    )
    PAGE_PATTERN = re.compile(r"\b(?:page|p\.?)[\s:]*([0-9]{1,4})\b", re.IGNORECASE)
    ANAPHORA_PATTERN = re.compile(r"\b(it|this|that|these|those|they|them|its|their)\b", re.IGNORECASE)
    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

    VISUAL_TERMS = {
        "figure", "fig", "image", "diagram", "flowchart", "chart", "graph", "plot", "illustration", "visual",
    }
    TABLE_TERMS = {"table", "tabular", "row", "rows", "column", "columns", "matrix"}
    CAPTION_TERMS = {"caption", "legend", "label"}
    LAYOUT_TERMS = {"layout", "left", "right", "top", "bottom", "center", "above", "below", "adjacent", "position"}
    
    modality: Modality
    
    def _initialize(self, **kwargs):
        self.embedding_service = get_embedding_service(self.settings)
        self.ollama = get_ollama_client(self.settings)
        
        # Block storage (in production, use vector DB)
        self._blocks: Dict[str, ContentBlock] = {}
        self._embeddings: Dict[str, np.ndarray] = {}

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

    def _tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        return self.TOKEN_PATTERN.findall(text.lower())

    def _build_query_profile(self, query: str) -> Dict[str, Any]:
        tokens = set(self._tokenize(query or ""))
        references = self._extract_reference_tokens(query or "")
        pages = self._extract_page_numbers(query or "")

        requested_types = set()
        if tokens.intersection(self.VISUAL_TERMS):
            requested_types.update({"image", "caption", "layout"})
        if tokens.intersection(self.TABLE_TERMS):
            requested_types.update({"table", "caption"})
        if tokens.intersection(self.CAPTION_TERMS):
            requested_types.add("caption")
        if tokens.intersection(self.LAYOUT_TERMS):
            requested_types.update({"layout", "image", "table"})

        for ref in references:
            if ref.startswith("table"):
                requested_types.update({"table", "caption"})
            elif ref.startswith("caption"):
                requested_types.add("caption")
            else:
                requested_types.update({"image", "caption", "layout"})

        return {
            "tokens": tokens,
            "references": references,
            "pages": pages,
            "requested_types": requested_types,
            "is_visual": bool(requested_types.intersection({"image", "table", "caption", "layout"})),
        }

    def _expand_query(self, query: str, query_profile: Dict[str, Any]) -> str:
        hints: List[str] = []
        requested_types = set(query_profile.get("requested_types") or [])

        if "image" in requested_types:
            hints.extend(["figure", "image", "diagram", "chart", "graph"])
        if "table" in requested_types:
            hints.extend(["table", "tabular", "rows", "columns"])
        if "caption" in requested_types:
            hints.extend(["caption", "legend", "label"])
        if "layout" in requested_types:
            hints.extend(["layout", "left", "right", "top", "bottom", "position"])

        hints.extend(query_profile.get("references") or [])
        hint_text = " ".join(sorted({h for h in hints if h}))

        if not hint_text:
            return query

        return f"{query}\n\nRetrieval hints: {hint_text}"

    def _candidate_content_types(self, block: ContentBlock) -> List[str]:
        metadata = block.metadata if isinstance(block.metadata, dict) else {}
        content_types = metadata.get("content_types", [])
        if isinstance(content_types, list):
            return [str(v).strip().lower() for v in content_types if str(v).strip()]
        return []

    def _matches_requested_type(self, block: ContentBlock, desired_type: str) -> bool:
        btype = block.type.value.lower()
        content_types = set(self._candidate_content_types(block))

        if desired_type == "image":
            return btype in {"image", "chart"} or bool(content_types.intersection({"image", "figure"}))
        if desired_type == "table":
            return btype == "table" or "table" in content_types
        if desired_type == "caption":
            return btype == "caption" or "caption" in content_types
        if desired_type == "layout":
            return "layout" in content_types
        return btype in {"paragraph", "heading", "list", "code", "equation"}

    def _type_affinity_score(self, block: ContentBlock, query_profile: Dict[str, Any]) -> float:
        requested_types = set(query_profile.get("requested_types") or [])
        if not requested_types:
            return 0.0

        for desired in requested_types:
            if self._matches_requested_type(block, desired):
                return 1.0

        return 0.0

    def _lexical_overlap_score(self, query_tokens: set, content: str) -> float:
        if not query_tokens or not content:
            return 0.0

        content_tokens = set(self._tokenize(content))
        overlap = len(query_tokens.intersection(content_tokens))
        return overlap / max(len(query_tokens), 1)

    def _rewrite_query_with_history(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Rewrite anaphoric queries with recent conversation context."""
        if not query:
            return query

        history = conversation_history or []
        if not history:
            return query
        if not self.ANAPHORA_PATTERN.search(query):
            return query

        recent_user_turns: List[str] = []
        for turn in reversed(history[-8:]):
            role = (turn.get("role") or "").lower()
            if role != "user":
                continue
            content = (turn.get("content") or "").strip()
            if content:
                recent_user_turns.append(content)
            if len(recent_user_turns) >= 2:
                break

        if not recent_user_turns:
            return query

        context_hint = " ; ".join(reversed(recent_user_turns))
        return f"{query}\n\nContext from recent user turns: {context_hint}"
    
    def index_blocks(
        self,
        blocks: List[ContentBlock],
        embeddings: Optional[Dict[str, np.ndarray]] = None,
    ):
        """Index blocks for retrieval."""
        for block in blocks:
            self._blocks[block.block_id] = block
        
        if embeddings:
            self._embeddings.update(embeddings)

    def _filter_blocks_by_doc_ids(
        self,
        blocks: Dict[str, ContentBlock],
        doc_ids: Optional[List[str]],
    ) -> Dict[str, ContentBlock]:
        """Restrict candidate blocks to a selected document set when provided."""
        if not doc_ids:
            return blocks

        allowed = set(doc_ids)
        return {
            block_id: block
            for block_id, block in blocks.items()
            if block.doc_id in allowed
        }
    
    @abstractmethod
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> List[RetrievedBlock]:
        """Retrieve relevant blocks."""
        pass
    
    def _calculate_mmr(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: List[np.ndarray],
        candidate_ids: List[str],
        relevance_scores: List[float],
        lambda_param: float = 0.5,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Maximal Marginal Relevance for diversity.
        
        Balances relevance with diversity to avoid redundant results.
        """
        if not candidate_ids:
            return []
        
        selected = []
        remaining = list(range(len(candidate_ids)))
        
        # Normalize query embedding
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        
        while len(selected) < top_k and remaining:
            best_score = -float('inf')
            best_idx = None
            
            for idx in remaining:
                # Relevance to query
                relevance = relevance_scores[idx]
                
                # Max similarity to already selected
                max_sim = 0.0
                if selected:
                    cand_norm = candidate_embeddings[idx] / (np.linalg.norm(candidate_embeddings[idx]) + 1e-10)
                    for sel_idx in selected:
                        sel_norm = candidate_embeddings[sel_idx] / (np.linalg.norm(candidate_embeddings[sel_idx]) + 1e-10)
                        sim = np.dot(cand_norm, sel_norm)
                        max_sim = max(max_sim, sim)
                
                # MMR score
                mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            
            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)
        
        return [(candidate_ids[idx], relevance_scores[idx]) for idx in selected]


class TextRetrievalAgent(BaseRetrievalAgent):
    """
    Text Retrieval Agent using hybrid search (BM25 + semantic).
    
    Features:
    - Hybrid search combining BM25 and dense retrieval
    - MMR for diversity
    - Uncertainty estimation
    """
    
    agent_type = AgentType.TEXT_RETRIEVER
    name = "TextRetrievalAgent"
    modality = Modality.TEXT
    
    def _initialize(self, **kwargs):
        super()._initialize(**kwargs)
        self._bm25: Optional[BM25Okapi] = None
        self._corpus_ids: List[str] = []
    
    def index_blocks(
        self,
        blocks: List[ContentBlock],
        embeddings: Optional[Dict[str, np.ndarray]] = None,
    ):
        """Index text blocks for BM25 and semantic search."""
        super().index_blocks(blocks, embeddings)
        
        # Rebuild BM25 across the full indexed corpus, not only the latest ingestion batch.
        corpus = []
        self._corpus_ids = []
        
        for block in self._blocks.values():
            if block.content:
                tokens = self._tokenize(block.content)
                corpus.append(tokens)
                self._corpus_ids.append(block.block_id)
        
        if corpus:
            self._bm25 = BM25Okapi(corpus)
            logger.info(f"BM25 index built with {len(corpus)} documents")
    
    async def execute(
        self,
        context: AgentContext,
        top_k: Optional[int] = None,
        **kwargs,
    ) -> AgentMessage:
        """Execute text retrieval."""
        top_k = top_k or self.settings.default_top_k
        
        rewritten_query = self._rewrite_query_with_history(context.query, context.conversation_history)

        retrieved = await self.retrieve(
            rewritten_query,
            top_k,
            doc_ids=context.doc_ids,
        )
        
        scores = [r.relevance_score for r in retrieved]
        uncertainty = self.estimate_uncertainty(scores)
        
        message = self.create_message(
            content=retrieved,
            modality=self.modality,
            relevance_score=float(np.mean(scores)) if scores else 0.0,
            uncertainty_score=uncertainty,
            metadata={
                "count": len(retrieved),
                "top_k": top_k,
            }
        )
        
        self.log_execution(context, message)
        return message
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_mmr: bool = True,
        doc_ids: Optional[List[str]] = None,
        **kwargs,
    ) -> List[RetrievedBlock]:
        """
        Hybrid retrieval combining BM25 and semantic search.
        """
        if not self._blocks:
            return []

        candidate_blocks = self._filter_blocks_by_doc_ids(self._blocks, doc_ids)
        if not candidate_blocks:
            return []

        query_profile = self._build_query_profile(query)
        query_refs = set(query_profile.get("references") or [])
        query_pages = set(query_profile.get("pages") or [])
        query_tokens = set(query_profile.get("tokens") or [])
        expanded_query = self._expand_query(query, query_profile)
        
        alpha = self.settings.hybrid_alpha
        
        # BM25 scores
        bm25_scores = self._get_bm25_scores(expanded_query)
        
        # Semantic scores
        semantic_scores = await self._get_semantic_scores(expanded_query)
        
        # Combine scores (hybrid)
        combined_scores: Dict[str, Tuple[float, float, float]] = {}
        
        for block_id, bm25_score in bm25_scores.items():
            if block_id not in candidate_blocks:
                continue
            semantic_score = semantic_scores.get(block_id, 0.0)
            combined = alpha * semantic_score + (1 - alpha) * bm25_score

            block = candidate_blocks[block_id]
            lexical_score = self._lexical_overlap_score(query_tokens, block.content or "")
            type_affinity = self._type_affinity_score(block, query_profile)

            combined += 0.12 * lexical_score
            combined += 0.08 * type_affinity

            block_refs = set(self._extract_reference_tokens(block.content or ""))
            if not block_refs and isinstance(block.metadata, dict):
                meta_refs = block.metadata.get("reference_tokens", [])
                if isinstance(meta_refs, list):
                    block_refs = {str(v).strip().lower() for v in meta_refs if str(v).strip()}
            if query_refs and block_refs and query_refs.intersection(block_refs):
                combined += 0.12

            if query_pages and block.page in query_pages:
                combined += 0.1

            combined = min(1.0, combined)
            combined_scores[block_id] = (combined, semantic_score, bm25_score)
        
        # Sort by combined score
        sorted_ids = sorted(
            combined_scores.keys(),
            key=lambda x: combined_scores[x][0],
            reverse=True
        )
        
        # Apply MMR if requested
        if use_mmr and len(sorted_ids) > top_k:
            query_embedding = (await self.embedding_service.embed_text(query))[0]
            
            candidate_ids = sorted_ids[:top_k * 2]  # Pool for MMR
            candidate_embeddings = [
                self._embeddings.get(bid, np.zeros(self.settings.text_embedding_dim))
                for bid in candidate_ids
            ]
            relevance_scores = [combined_scores[bid][0] for bid in candidate_ids]
            
            mmr_results = self._calculate_mmr(
                query_embedding,
                candidate_embeddings,
                candidate_ids,
                relevance_scores,
                self.settings.mmr_lambda,
                top_k,
            )
            sorted_ids = [bid for bid, _ in mmr_results]
        else:
            sorted_ids = sorted_ids[:top_k]
        
        # Build retrieved blocks
        retrieved = []
        for block_id in sorted_ids:
            if block_id not in candidate_blocks:
                continue
            
            block = candidate_blocks[block_id]
            scores = combined_scores.get(block_id, (0.0, 0.0, 0.0))
            
            retrieved.append(RetrievedBlock(
                block=block,
                relevance_score=scores[0],
                semantic_score=scores[1],
                bm25_score=scores[2],
                retrieval_method="hybrid",
                modality=self.modality,
            ))
        
        return retrieved
    
    def _get_bm25_scores(self, query: str) -> Dict[str, float]:
        """Get BM25 scores for query."""
        if not self._bm25:
            return {}
        
        tokens = self._tokenize(query)
        if not tokens:
            return {}
        scores = self._bm25.get_scores(tokens)
        
        # Normalize to 0-1
        if len(scores) > 0 and max(scores) > 0:
            scores = scores / max(scores)
        
        return dict(zip(self._corpus_ids, scores))
    
    async def _get_semantic_scores(self, query: str) -> Dict[str, float]:
        """Get semantic similarity scores."""
        if not self._embeddings:
            return {}
        
        query_embedding = (await self.embedding_service.embed_text(query))[0]
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        
        scores = {}
        for block_id, embedding in self._embeddings.items():
            emb_norm = embedding / (np.linalg.norm(embedding) + 1e-10)
            score = np.dot(query_norm, emb_norm)
            scores[block_id] = max(0.0, float(score))
        
        return scores


class ImageRetrievalAgent(BaseRetrievalAgent):
    """
    Image Retrieval Agent using CLIP embeddings.
    
    Features:
    - CLIP-based text-to-image retrieval
    - Spatial context expansion
    - Caption search fallback
    """
    
    agent_type = AgentType.IMAGE_RETRIEVER
    name = "ImageRetrievalAgent"
    modality = Modality.IMAGE
    
    async def execute(
        self,
        context: AgentContext,
        top_k: Optional[int] = None,
        include_spatial_context: bool = True,
        **kwargs,
    ) -> AgentMessage:
        """Execute image retrieval."""
        top_k = top_k or self.settings.default_top_k
        
        rewritten_query = self._rewrite_query_with_history(context.query, context.conversation_history)

        retrieved = await self.retrieve(
            rewritten_query,
            top_k,
            include_spatial_context=include_spatial_context,
            doc_ids=context.doc_ids,
        )
        
        scores = [r.relevance_score for r in retrieved]
        uncertainty = self.estimate_uncertainty(scores)
        
        message = self.create_message(
            content=retrieved,
            modality=self.modality,
            relevance_score=float(np.mean(scores)) if scores else 0.0,
            uncertainty_score=uncertainty,
            metadata={"count": len(retrieved)}
        )
        
        self.log_execution(context, message)
        return message
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        include_spatial_context: bool = True,
        doc_ids: Optional[List[str]] = None,
        **kwargs,
    ) -> List[RetrievedBlock]:
        """Retrieve relevant images."""
        if not self._blocks:
            return []
        
        # Get image blocks only
        image_blocks = {
            bid: block for bid, block in self._blocks.items()
            if block.type.value in ["image", "chart"]
        }
        image_blocks = self._filter_blocks_by_doc_ids(image_blocks, doc_ids)
        
        if not image_blocks:
            return []
        
        # CLIP-based retrieval on image embeddings
        scores = await self._get_clip_scores(query, image_blocks)
        
        # Also search by caption
        caption_scores = await self._search_captions(query, image_blocks)
        
        # Combine scores
        combined_scores = {}
        for block_id in image_blocks:
            clip_score = scores.get(block_id, 0.0)
            caption_score = caption_scores.get(block_id, 0.0)
            combined_scores[block_id] = 0.6 * clip_score + 0.4 * caption_score
        
        # Sort and get top-k
        sorted_ids = sorted(
            combined_scores.keys(),
            key=lambda x: combined_scores[x],
            reverse=True
        )[:top_k]
        
        retrieved = []
        for block_id in sorted_ids:
            block = self._blocks[block_id]
            retrieved.append(RetrievedBlock(
                block=block,
                relevance_score=combined_scores[block_id],
                semantic_score=scores.get(block_id, 0.0),
                retrieval_method="clip",
                modality=self.modality,
            ))
        
        return retrieved
    
    async def _get_clip_scores(
        self,
        query: str,
        image_blocks: Dict[str, ContentBlock],
    ) -> Dict[str, float]:
        """Get CLIP similarity scores."""
        scores = {}
        text_emb = (await self.embedding_service.embed_text(query, backend=EmbeddingBackend.CLIP))[0]
        text_norm = text_emb / (np.linalg.norm(text_emb) + 1e-10)
        
        for block_id, block in image_blocks.items():
            if block_id in self._embeddings:
                # Use pre-computed embedding
                image_emb = self._embeddings[block_id]
            elif hasattr(block, 'raw_content') and block.raw_content:
                # Compute embedding
                from PIL import Image
                import io
                pil_image = Image.open(io.BytesIO(block.raw_content))
                image_emb = (await self.embedding_service.embed_image(pil_image))[0]
                self._embeddings[block_id] = image_emb
            else:
                continue
            
            # Normalize and compute cosine similarity
            image_norm = image_emb / (np.linalg.norm(image_emb) + 1e-10)
            
            similarity = np.dot(text_norm, image_norm)
            scores[block_id] = max(0.0, float(similarity))
        
        return scores
    
    async def _search_captions(
        self,
        query: str,
        image_blocks: Dict[str, ContentBlock],
    ) -> Dict[str, float]:
        """Search by image captions."""
        scores = {}
        
        query_emb = (await self.embedding_service.embed_text(query))[0]
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        
        for block_id, block in image_blocks.items():
            caption = getattr(block, 'caption', None) or block.content
            if not caption:
                continue
            
            caption_emb = (await self.embedding_service.embed_text(caption))[0]
            caption_norm = caption_emb / (np.linalg.norm(caption_emb) + 1e-10)
            
            similarity = np.dot(query_norm, caption_norm)
            scores[block_id] = max(0.0, float(similarity))
        
        return scores


class TableRetrievalAgent(BaseRetrievalAgent):
    """
    Table Retrieval Agent.
    
    Features:
    - Semantic search over table content
    - Schema-aware retrieval
    - Row-level retrieval when applicable
    """
    
    agent_type = AgentType.TABLE_RETRIEVER
    name = "TableRetrievalAgent"
    modality = Modality.TABLE
    
    async def execute(
        self,
        context: AgentContext,
        top_k: Optional[int] = None,
        **kwargs,
    ) -> AgentMessage:
        """Execute table retrieval."""
        top_k = top_k or self.settings.default_top_k
        
        rewritten_query = self._rewrite_query_with_history(context.query, context.conversation_history)

        retrieved = await self.retrieve(
            rewritten_query,
            top_k,
            doc_ids=context.doc_ids,
        )
        
        scores = [r.relevance_score for r in retrieved]
        uncertainty = self.estimate_uncertainty(scores)
        
        message = self.create_message(
            content=retrieved,
            modality=self.modality,
            relevance_score=float(np.mean(scores)) if scores else 0.0,
            uncertainty_score=uncertainty,
            metadata={"count": len(retrieved)}
        )
        
        self.log_execution(context, message)
        return message
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: Optional[List[str]] = None,
        **kwargs,
    ) -> List[RetrievedBlock]:
        """Retrieve relevant tables."""
        if not self._blocks:
            return []
        
        # Get table blocks
        table_blocks = {
            bid: block for bid, block in self._blocks.items()
            if block.type.value == "table"
        }
        table_blocks = self._filter_blocks_by_doc_ids(table_blocks, doc_ids)
        
        if not table_blocks:
            return []
        
        # Semantic search over table content
        query_emb = (await self.embedding_service.embed_text(query))[0]
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        
        scores = {}
        for block_id, block in table_blocks.items():
            # Embed table content (headers + sample rows)
            table_text = self._get_table_text(block)
            table_emb = (await self.embedding_service.embed_text(table_text))[0]
            table_norm = table_emb / (np.linalg.norm(table_emb) + 1e-10)
            
            similarity = np.dot(query_norm, table_norm)
            scores[block_id] = max(0.0, float(similarity))
        
        # Sort and get top-k
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
        
        retrieved = []
        for block_id in sorted_ids:
            block = self._blocks[block_id]
            retrieved.append(RetrievedBlock(
                block=block,
                relevance_score=scores[block_id],
                retrieval_method="semantic",
                modality=self.modality,
            ))
        
        return retrieved
    
    def _get_table_text(self, block: ContentBlock) -> str:
        """Convert table to searchable text."""
        parts = [block.content]
        
        if hasattr(block, 'headers') and block.headers:
            parts.append("Headers: " + ", ".join(block.headers))
        
        if hasattr(block, 'rows') and block.rows:
            for row in block.rows[:3]:  # First 3 rows
                parts.append(" | ".join(str(c) for c in row))
        
        return " ".join(parts)


class LayoutGraphAgent(BaseRetrievalAgent):
    """
    Layout Graph Agent for structural reasoning.
    
    Features:
    - Graph traversal for related blocks
    - Section-aware expansion
    - Cross-reference following
    """
    
    agent_type = AgentType.LAYOUT_GRAPH
    name = "LayoutGraphAgent"
    modality = Modality.GRAPH
    
    def _initialize(self, **kwargs):
        super()._initialize(**kwargs)
        self._layout_graphs: Dict[str, LayoutGraph] = {}
    
    def index_layout_graph(self, layout_graph: LayoutGraph):
        """Index a layout graph for traversal."""
        self._layout_graphs[layout_graph.doc_id] = layout_graph
        logger.info(f"Indexed layout graph for doc: {layout_graph.doc_id}")
    
    async def execute(
        self,
        context: AgentContext,
        seed_blocks: Optional[List[str]] = None,
        expansion_depth: int = 2,
        **kwargs,
    ) -> AgentMessage:
        """Execute layout graph traversal."""
        if not seed_blocks:
            # Use previously retrieved blocks as seeds
            seed_blocks = context.retrieved_blocks
        
        expanded = await self.expand_context(seed_blocks, expansion_depth)
        
        message = self.create_message(
            content=expanded,
            modality=self.modality,
            relevance_score=0.8,  # Layout expansion assumed relevant
            uncertainty_score=0.2,
            metadata={
                "seed_count": len(seed_blocks),
                "expanded_count": len(expanded),
            }
        )
        
        self.log_execution(context, message)
        return message
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> List[RetrievedBlock]:
        """Layout agent doesn't do direct retrieval."""
        return []
    
    async def expand_context(
        self,
        seed_block_ids: List[str],
        depth: int = 2,
    ) -> List[RetrievedBlock]:
        """
        Expand context by traversing layout graph.
        
        Follows edges to find related blocks:
        - Section siblings
        - Captions for figures
        - Referenced figures/tables
        - Spatially proximate blocks
        """
        expanded_ids = set(seed_block_ids)
        frontier = set(seed_block_ids)
        
        for _ in range(depth):
            new_frontier = set()
            
            for block_id in frontier:
                # Find which document this block belongs to
                doc_id = self._get_doc_id(block_id)
                if not doc_id or doc_id not in self._layout_graphs:
                    continue
                
                graph = self._layout_graphs[doc_id]
                
                # Get neighbors via all edge types
                for edge in graph.edges:
                    if edge.source_id == block_id:
                        if edge.target_id not in expanded_ids:
                            new_frontier.add(edge.target_id)
                            expanded_ids.add(edge.target_id)
                    elif edge.target_id == block_id:
                        if edge.source_id not in expanded_ids:
                            new_frontier.add(edge.source_id)
                            expanded_ids.add(edge.source_id)
            
            frontier = new_frontier
            if not frontier:
                break
        
        # Build retrieved blocks
        expanded = []
        for block_id in expanded_ids:
            if block_id in self._blocks:
                block = self._blocks[block_id]
                
                # Assign relevance based on distance from seed
                is_seed = block_id in seed_block_ids
                
                expanded.append(RetrievedBlock(
                    block=block,
                    relevance_score=1.0 if is_seed else 0.7,
                    layout_boost=1.2 if not is_seed else 1.0,
                    retrieval_method="layout_expansion",
                    modality=Modality(block.type.value) if block.type.value in ["image", "table", "chart"] else Modality.TEXT,
                ))
        
        return expanded
    
    def _get_doc_id(self, block_id: str) -> Optional[str]:
        """Extract document ID from block ID."""
        if block_id in self._blocks:
            return self._blocks[block_id].doc_id
        # Try to parse from block_id format: doc_page_block
        parts = block_id.split("_p")
        if parts:
            return parts[0]
        return None
    
    def get_section_blocks(
        self,
        section_block_id: str,
        doc_id: str,
    ) -> List[str]:
        """Get all blocks belonging to a section."""
        if doc_id not in self._layout_graphs:
            return []
        
        graph = self._layout_graphs[doc_id]
        section_blocks = []
        
        for edge in graph.edges:
            if edge.source_id == section_block_id and edge.edge_type == "section_contains":
                section_blocks.append(edge.target_id)
        
        return section_blocks
