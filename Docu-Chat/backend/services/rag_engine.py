import logging
import re
from typing import Any, Dict, List, Set, Tuple

from services.vector_store import EMBEDDING_MODEL, search_documents

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
REFERENCE_PATTERN = re.compile(
    r"\b(figure|fig\.?|table|chart|graph|diagram|image|caption)\s*([0-9]{1,3}[a-z]?)\b",
    re.IGNORECASE,
)

VISUAL_TERMS = {
    "figure",
    "fig",
    "image",
    "diagram",
    "flowchart",
    "chart",
    "graph",
    "plot",
    "illustration",
    "visual",
}
TABLE_TERMS = {"table", "tabular", "row", "rows", "column", "columns", "matrix"}
CAPTION_TERMS = {"caption", "legend", "label"}
LAYOUT_TERMS = {
    "layout",
    "left",
    "right",
    "top",
    "bottom",
    "center",
    "above",
    "below",
    "adjacent",
    "next",
    "position",
}


class RAGEngine:
    def __init__(self):
        self.embedding_model_name = EMBEDDING_MODEL
        self.top_k = 10
        self.rerank_top_k = 6
        self.min_similarity_threshold = 0.24
        self.min_visual_similarity_threshold = 0.08
        self.min_context_count = 4

    async def retrieve(
        self,
        query: str,
        document_ids: List[str],
        user_id: str,
        conversation_history: List[Dict[str, str]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Retrieve relevant contexts for a query with multimodal-aware ranking."""
        history = conversation_history or []
        query_profile = self._analyze_query(query)

        enhanced_query = self._rewrite_query(query, history, query_profile)

        contexts, sources = await search_documents(
            query=enhanced_query,
            document_ids=document_ids,
            user_id=user_id,
            top_k=self.top_k,
            query_profile=query_profile,
        )

        if not contexts and enhanced_query != query:
            contexts, sources = await search_documents(
                query=query,
                document_ids=document_ids,
                user_id=user_id,
                top_k=self.top_k,
                query_profile=query_profile,
            )

        if not contexts:
            logger.info("No contexts retrieved for query: %s", query[:80])
            return [], []

        filtered_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for ctx, src in zip(contexts, sources):
            if self._passes_threshold(ctx, query_profile):
                filtered_pairs.append((ctx, src))

        if len(filtered_pairs) < self.min_context_count:
            ranked_pairs = sorted(
                list(zip(contexts, sources)),
                key=lambda item: (
                    item[0].get("retrieval_score", 0),
                    item[0].get("similarity", 0),
                    item[0].get("lexical_score", 0),
                ),
                reverse=True,
            )

            for candidate in ranked_pairs:
                if len(filtered_pairs) >= self.min_context_count:
                    break
                if candidate in filtered_pairs:
                    continue
                filtered_pairs.append(candidate)

        filtered_contexts = [item[0] for item in filtered_pairs]
        filtered_sources = [item[1] for item in filtered_pairs]

        reranked_contexts, reranked_sources = self._rerank(
            query=query,
            contexts=filtered_contexts,
            sources=filtered_sources,
            query_profile=query_profile,
        )

        fair_contexts, fair_sources = self._select_fair_contexts(
            contexts=reranked_contexts,
            sources=reranked_sources,
            query_profile=query_profile,
            max_items=self.rerank_top_k,
        )

        final_contexts = self._compress_context(fair_contexts)
        final_sources = fair_sources[: len(final_contexts)]

        logger.info(
            "Retrieved %s contexts for query: %s",
            len(final_contexts),
            query[:80],
        )

        return final_contexts, final_sources

    def _tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        return TOKEN_PATTERN.findall(text.lower())

    def _normalize_ref_label(self, label: str) -> str:
        cleaned = (label or "").lower().replace(".", "")
        if cleaned == "fig":
            return "figure"
        return cleaned

    def _extract_reference_tokens(self, text: str) -> List[str]:
        refs: Set[str] = set()
        if not text:
            return []

        for match in REFERENCE_PATTERN.finditer(text):
            label = self._normalize_ref_label(match.group(1))
            number = match.group(2).lower()
            refs.add(f"{label} {number}")

        return sorted(refs)

    def _analyze_query(self, query: str) -> Dict[str, Any]:
        query_lower = (query or "").lower()
        tokens = set(self._tokenize(query_lower))
        references = self._extract_reference_tokens(query_lower)

        requested_types: Set[str] = set()

        if tokens.intersection(VISUAL_TERMS):
            requested_types.update({"image", "caption", "layout"})
        if tokens.intersection(TABLE_TERMS):
            requested_types.update({"table", "caption"})
        if tokens.intersection(CAPTION_TERMS):
            requested_types.add("caption")
        if tokens.intersection(LAYOUT_TERMS):
            requested_types.update({"layout", "image", "table"})

        for ref in references:
            if ref.startswith("table"):
                requested_types.update({"table", "caption"})
            elif ref.startswith("caption"):
                requested_types.add("caption")
            else:
                requested_types.update({"image", "caption", "layout"})

        page_refs = []
        for match in re.finditer(r"\bpage\s+([0-9]{1,4})\b", query_lower):
            page_refs.append(int(match.group(1)))

        return {
            "tokens": tokens,
            "references": references,
            "requested_types": requested_types,
            "page_refs": page_refs,
            "is_visual": bool(requested_types.intersection({"image", "table", "caption", "layout"})),
        }

    def _rewrite_query(
        self,
        query: str,
        conversation_history: List[Dict[str, str]],
        query_profile: Dict[str, Any],
    ) -> str:
        if not query:
            return ""

        enhanced_parts: List[str] = [query]

        if conversation_history:
            recent_user_messages = [
                msg.get("content", "")
                for msg in conversation_history[-4:]
                if msg.get("role") == "user"
            ]

            pronouns = ["it", "this", "that", "these", "those", "they", "them"]
            query_lower = query.lower()
            has_reference_pronoun = any(
                f" {pronoun} " in f" {query_lower} " or query_lower.startswith(f"{pronoun} ")
                for pronoun in pronouns
            )

            if has_reference_pronoun and recent_user_messages:
                context_summary = " ".join(recent_user_messages[-2:])[:300]
                if context_summary:
                    enhanced_parts.append(f"Conversation context: {context_summary}")

        requested_types = set(query_profile.get("requested_types") or [])
        references = query_profile.get("references") or []

        hint_terms: List[str] = []
        if "image" in requested_types:
            hint_terms.extend(["figure", "image", "diagram", "chart", "graph"])
        if "table" in requested_types:
            hint_terms.extend(["table", "tabular", "rows", "columns"])
        if "caption" in requested_types:
            hint_terms.extend(["caption", "legend", "label"])
        if "layout" in requested_types:
            hint_terms.extend(["layout", "left", "right", "top", "bottom", "position"])
        hint_terms.extend(references)

        if hint_terms:
            unique_hints = " ".join(sorted(set(hint_terms)))
            enhanced_parts.append(f"Retrieval hints: {unique_hints}")

        return "\n".join(part for part in enhanced_parts if part)

    def _context_matches_type(self, context: Dict[str, Any], desired_type: str) -> bool:
        context_type = str(context.get("type", "text")).lower()
        content_types = {
            str(item).lower() for item in (context.get("content_types") or []) if str(item).strip()
        }

        if desired_type == "image":
            return context_type in {"image", "layout"} or bool(content_types.intersection({"image", "figure"}))
        if desired_type == "table":
            return context_type == "table" or "table" in content_types
        if desired_type == "caption":
            return context_type == "caption" or "caption" in content_types
        if desired_type == "layout":
            return context_type == "layout" or "layout" in content_types
        return context_type == "text"

    def _reference_match(self, context: Dict[str, Any], query_profile: Dict[str, Any]) -> float:
        query_refs = query_profile.get("references") or []
        if not query_refs:
            return 0.0

        context_refs = {
            str(ref).lower().strip()
            for ref in (context.get("reference_tokens") or [])
            if str(ref).strip()
        }
        if context_refs.intersection(set(query_refs)):
            return 1.0

        content_lower = str(context.get("content", "")).lower()
        partial = sum(1 for ref in query_refs if ref in content_lower)
        if partial:
            return min(1.0, partial / max(len(query_refs), 1))

        return 0.0

    def _page_match(self, context: Dict[str, Any], query_profile: Dict[str, Any]) -> float:
        page_refs = query_profile.get("page_refs") or []
        if not page_refs:
            return 0.0

        page = context.get("page")
        try:
            page_int = int(page)
        except (TypeError, ValueError):
            return 0.0

        return 1.0 if page_int in page_refs else 0.0

    def _passes_threshold(self, context: Dict[str, Any], query_profile: Dict[str, Any]) -> bool:
        similarity = float(context.get("similarity", 0.0) or 0.0)
        lexical_score = float(context.get("lexical_score", 0.0) or 0.0)
        retrieval_score = float(context.get("retrieval_score", 0.0) or 0.0)

        requested_types = set(query_profile.get("requested_types") or [])

        base_threshold = (
            self.min_visual_similarity_threshold
            if query_profile.get("is_visual")
            else self.min_similarity_threshold
        )

        if requested_types and any(self._context_matches_type(context, t) for t in requested_types):
            base_threshold = max(0.04, base_threshold - 0.04)

        if similarity >= base_threshold:
            return True

        if retrieval_score >= 0.20:
            return True

        if lexical_score >= 0.35 and any(self._context_matches_type(context, t) for t in requested_types):
            return True

        if self._reference_match(context, query_profile) > 0:
            return True

        if self._page_match(context, query_profile) > 0:
            return True

        return False

    def _keyword_overlap_score(self, query_terms: Set[str], content: str) -> float:
        if not query_terms or not content:
            return 0.0

        content_terms = set(self._tokenize(content))
        overlap = len(query_terms.intersection(content_terms))
        return overlap / max(len(query_terms), 1)

    def _type_affinity(self, context: Dict[str, Any], query_profile: Dict[str, Any]) -> float:
        requested_types = set(query_profile.get("requested_types") or [])
        if not requested_types:
            return 0.0

        if any(self._context_matches_type(context, desired) for desired in requested_types):
            return 1.0

        return 0.0

    def _rerank(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        sources: List[Dict[str, Any]],
        query_profile: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Rerank contexts with multimodal fairness and reference matching."""
        if not contexts:
            return contexts, sources

        query_terms = set(self._tokenize(query))

        scored_items = []
        for ctx, src in zip(contexts, sources):
            content = str(ctx.get("content", ""))

            embedding_score = float(ctx.get("similarity", 0.0) or 0.0)
            lexical_score = float(ctx.get("lexical_score", 0.0) or 0.0)
            retrieval_score = float(ctx.get("retrieval_score", 0.0) or 0.0)
            keyword_score = self._keyword_overlap_score(query_terms, content)
            type_score = self._type_affinity(ctx, query_profile)
            reference_score = self._reference_match(ctx, query_profile)
            page_score = self._page_match(ctx, query_profile)

            final_score = (
                (0.30 * embedding_score)
                + (0.22 * lexical_score)
                + (0.22 * retrieval_score)
                + (0.14 * keyword_score)
                + (0.06 * type_score)
                + (0.04 * reference_score)
                + (0.02 * page_score)
            )

            ctx_scored = dict(ctx)
            src_scored = dict(src)
            ctx_scored["final_score"] = round(final_score, 6)
            src_scored["score"] = round(final_score, 3)
            scored_items.append((ctx_scored, src_scored, final_score))

        scored_items.sort(key=lambda item: item[2], reverse=True)

        reranked_contexts = [item[0] for item in scored_items]
        reranked_sources = [item[1] for item in scored_items]

        return reranked_contexts, reranked_sources

    def _select_fair_contexts(
        self,
        contexts: List[Dict[str, Any]],
        sources: List[Dict[str, Any]],
        query_profile: Dict[str, Any],
        max_items: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if not contexts or max_items <= 0:
            return [], []

        paired = list(zip(contexts, sources))
        selected: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        selected_indices: Set[int] = set()
        dedupe_keys: Set[str] = set()

        requested_types = [
            t
            for t in ["table", "image", "caption", "layout"]
            if t in set(query_profile.get("requested_types") or [])
        ]

        def dedupe_key(content: str) -> str:
            normalized = " ".join(str(content).lower().split())
            return normalized[:240]

        for desired in requested_types:
            for idx, (ctx, src) in enumerate(paired):
                if idx in selected_indices:
                    continue
                if not self._context_matches_type(ctx, desired):
                    continue
                key = dedupe_key(ctx.get("content", ""))
                if key in dedupe_keys:
                    continue
                selected.append((ctx, src))
                selected_indices.add(idx)
                dedupe_keys.add(key)
                break

        type_counts: Dict[str, int] = {}
        for ctx, _ in selected:
            ctype = str(ctx.get("type", "text")).lower()
            type_counts[ctype] = type_counts.get(ctype, 0) + 1

        max_per_type = max(2, max_items - 1)

        for idx, (ctx, src) in enumerate(paired):
            if len(selected) >= max_items:
                break
            if idx in selected_indices:
                continue

            key = dedupe_key(ctx.get("content", ""))
            if key in dedupe_keys:
                continue

            ctype = str(ctx.get("type", "text")).lower()
            if type_counts.get(ctype, 0) >= max_per_type:
                continue

            selected.append((ctx, src))
            selected_indices.add(idx)
            dedupe_keys.add(key)
            type_counts[ctype] = type_counts.get(ctype, 0) + 1

        if len(selected) < max_items:
            for idx, (ctx, src) in enumerate(paired):
                if len(selected) >= max_items:
                    break
                if idx in selected_indices:
                    continue

                key = dedupe_key(ctx.get("content", ""))
                if key in dedupe_keys:
                    continue

                selected.append((ctx, src))
                selected_indices.add(idx)
                dedupe_keys.add(key)

        selected_contexts = [item[0] for item in selected[:max_items]]
        selected_sources = [item[1] for item in selected[:max_items]]

        return selected_contexts, selected_sources

    def _compress_context(self, contexts: List[Dict[str, Any]], max_tokens: int = 3200) -> List[Dict[str, Any]]:
        """Compress context to fit within token limits."""
        compressed: List[Dict[str, Any]] = []
        total_chars = 0
        max_chars = max_tokens * 4

        for ctx in contexts:
            content_raw = ctx.get("content", "")
            content = content_raw if isinstance(content_raw, str) else str(content_raw)

            if total_chars + len(content) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 200:
                    ctx_copy = dict(ctx)
                    ctx_copy["content"] = content[:remaining] + "..."
                    compressed.append(ctx_copy)
                break

            compressed.append(dict(ctx))
            total_chars += len(content)

        return compressed
