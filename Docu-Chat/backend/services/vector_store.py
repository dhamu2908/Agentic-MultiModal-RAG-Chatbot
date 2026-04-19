import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Initialize ChromaDB with persistent storage
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
CHROMA_DIR.mkdir(exist_ok=True)

# Initialize ChromaDB client
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR),
    settings=Settings(anonymized_telemetry=False),
)

# Initialize embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
embedding_model = None

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
REFERENCE_PATTERN = re.compile(
    r"\b(figure|fig\.?|table|chart|graph|diagram|image|caption)\s*([0-9]{1,3}[a-z]?)\b",
    re.IGNORECASE,
)

VISUAL_HINTS = {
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
TABLE_HINTS = {"table", "tabular", "row", "rows", "column", "columns", "matrix"}
CAPTION_HINTS = {"caption", "legend", "label"}
LAYOUT_HINTS = {
    "layout",
    "left",
    "right",
    "top",
    "bottom",
    "center",
    "above",
    "below",
    "next",
    "adjacent",
}


def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return embedding_model


def get_collection_name(user_id: str) -> str:
    """Get collection name for a user"""
    safe_user_id = user_id.replace("-", "_")
    return f"user_{safe_user_id}"


def _tokenize(text: str) -> List[str]:
    if not text:
        return []
    return TOKEN_PATTERN.findall(text.lower())


def _normalize_ref_label(label: str) -> str:
    cleaned = (label or "").lower().replace(".", "")
    if cleaned == "fig":
        return "figure"
    return cleaned


def _extract_reference_tokens(text: str) -> List[str]:
    refs: Set[str] = set()
    if not text:
        return []

    for match in REFERENCE_PATTERN.finditer(text):
        label = _normalize_ref_label(match.group(1))
        number = match.group(2).lower()
        refs.add(f"{label} {number}")

    return sorted(refs)


def _parse_tag_value(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip().lower() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [p.strip().lower() for p in value.split("|") if p.strip()]
    return [str(value).strip().lower()]


def _serialize_tags(values: List[str]) -> str:
    deduped = sorted({v.strip().lower() for v in values if str(v).strip()})
    return "|".join(deduped)


def _infer_content_types(content: str, chunk_type: str, explicit: Any = None) -> List[str]:
    content_lower = (content or "").lower()
    types = set(_parse_tag_value(explicit))

    ctype = (chunk_type or "text").lower()
    if ctype in {"image", "diagram", "chart", "figure"}:
        types.update({"image", "figure"})
    elif ctype == "table":
        types.add("table")
    elif ctype == "caption":
        types.add("caption")
    elif ctype == "layout":
        types.add("layout")
    else:
        types.add("text")

    if any(term in content_lower for term in VISUAL_HINTS):
        types.update({"image", "figure"})
    if any(term in content_lower for term in TABLE_HINTS):
        types.add("table")
    if any(term in content_lower for term in CAPTION_HINTS):
        types.add("caption")
    if any(term in content_lower for term in LAYOUT_HINTS):
        types.add("layout")

    if not types:
        types.add("text")

    return sorted(types)


def _modality_for_type(chunk_type: str, content_types: List[str]) -> str:
    ctype = (chunk_type or "text").lower()
    if ctype == "table" or "table" in content_types:
        return "tabular"
    if ctype in {"image", "layout"}:
        return "visual"
    if ctype == "caption":
        return "caption"
    return "text"


def _build_embedding_input(
    content: str,
    chunk_type: str,
    content_types: List[str],
    reference_tokens: List[str],
) -> str:
    retrieval_hints: List[str] = []

    ctype = (chunk_type or "text").lower()
    if ctype == "table" or "table" in content_types:
        retrieval_hints.extend(["table", "tabular", "rows", "columns"])
    if ctype in {"image", "layout"} or "image" in content_types or "figure" in content_types:
        retrieval_hints.extend(["figure", "image", "diagram", "chart", "graph", "visual"])
    if ctype == "caption" or "caption" in content_types:
        retrieval_hints.extend(["caption", "legend", "label"])
    if ctype == "layout" or "layout" in content_types:
        retrieval_hints.extend(["layout", "left", "right", "top", "bottom", "position"])

    if reference_tokens:
        retrieval_hints.extend(reference_tokens)

    hint_text = " ".join(sorted({h for h in retrieval_hints if h}))
    if not hint_text:
        return content

    return f"{content}\n\n[retrieval_hints]\n{hint_text}"


def _build_query_profile(query: str) -> Dict[str, Any]:
    query_lower = (query or "").lower()
    tokens = set(_tokenize(query_lower))
    references = _extract_reference_tokens(query_lower)

    requested_types: Set[str] = set()

    if tokens.intersection(VISUAL_HINTS):
        requested_types.update({"image", "caption", "layout"})
    if tokens.intersection(TABLE_HINTS):
        requested_types.update({"table", "caption"})
    if tokens.intersection(CAPTION_HINTS):
        requested_types.add("caption")
    if tokens.intersection(LAYOUT_HINTS):
        requested_types.update({"layout", "image", "table"})

    if references:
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
        "requested_types": requested_types,
        "is_visual": bool(requested_types.intersection({"image", "table", "caption", "layout"})),
    }


def _expand_query(query: str, query_profile: Dict[str, Any]) -> str:
    hints: List[str] = []

    requested_types = set(query_profile.get("requested_types") or [])
    if "image" in requested_types:
        hints.extend(["figure", "image", "diagram", "chart", "graph"])
    if "table" in requested_types:
        hints.extend(["table", "tabular", "rows", "columns"])
    if "caption" in requested_types:
        hints.extend(["caption", "legend"])
    if "layout" in requested_types:
        hints.extend(["layout", "left", "right", "top", "bottom", "position"])

    hints.extend(query_profile.get("references") or [])
    hint_text = " ".join(sorted({h for h in hints if h}))

    if not hint_text:
        return query

    return f"{query}\n\nRetrieval hints: {hint_text}"


def _candidate_matches_type(candidate: Dict[str, Any], desired_type: str) -> bool:
    candidate_type = (candidate.get("type") or "text").lower()
    content_types = set(candidate.get("content_types") or [])

    if desired_type == "image":
        return candidate_type in {"image", "layout"} or bool(content_types.intersection({"image", "figure"}))
    if desired_type == "table":
        return candidate_type == "table" or "table" in content_types
    if desired_type == "caption":
        return candidate_type == "caption" or "caption" in content_types
    if desired_type == "layout":
        return candidate_type == "layout" or "layout" in content_types
    return candidate_type == "text"


def _reference_match_score(query_refs: List[str], candidate_refs: List[str], content: str) -> float:
    if not query_refs:
        return 0.0

    query_set = set(query_refs)
    candidate_set = set(candidate_refs)
    if query_set.intersection(candidate_set):
        return 1.0

    content_lower = (content or "").lower()
    partial_matches = sum(1 for ref in query_set if ref in content_lower)
    if partial_matches:
        return min(1.0, partial_matches / max(len(query_set), 1))

    return 0.0


def _lexical_score(
    query_tokens: Set[str],
    content: str,
    query_refs: List[str],
    candidate_refs: List[str],
) -> float:
    if not content:
        return 0.0

    content_tokens = set(_tokenize(content))
    if not query_tokens:
        overlap_score = 0.0
    else:
        overlap = len(query_tokens.intersection(content_tokens))
        overlap_score = overlap / max(len(query_tokens), 1)

    ref_score = _reference_match_score(query_refs, candidate_refs, content)

    phrase_bonus = 0.0
    if len(query_tokens) > 2:
        query_phrase = " ".join(sorted(query_tokens)[:3])
        if query_phrase and query_phrase in content.lower():
            phrase_bonus = 0.1

    return min(1.0, (0.65 * overlap_score) + (0.30 * ref_score) + phrase_bonus)


def _type_affinity_score(query_profile: Dict[str, Any], candidate: Dict[str, Any]) -> float:
    requested_types = set(query_profile.get("requested_types") or [])
    if not requested_types:
        return 0.0

    for desired in requested_types:
        if _candidate_matches_type(candidate, desired):
            return 1.0

    return 0.0


def _parse_reference_tokens_from_metadata(metadata: Dict[str, Any], content: str) -> List[str]:
    refs = _parse_tag_value(metadata.get("reference_tokens"))
    if refs:
        return refs
    return _extract_reference_tokens(content)


def _parse_content_types_from_metadata(metadata: Dict[str, Any], content: str, chunk_type: str) -> List[str]:
    explicit = metadata.get("content_types")
    if explicit:
        parsed = _parse_tag_value(explicit)
        if parsed:
            return sorted(set(parsed))
    return _infer_content_types(content, chunk_type)


def _safe_page(metadata: Dict[str, Any]) -> int:
    page = metadata.get("page", 0)
    try:
        return int(page)
    except (TypeError, ValueError):
        return 0


def _dedupe_key(content: str) -> str:
    normalized = " ".join((content or "").lower().split())
    return normalized[:240]


def _select_diverse_candidates(
    ranked_candidates: List[Dict[str, Any]],
    top_k: int,
    query_profile: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if top_k <= 0:
        return []

    selected: List[Dict[str, Any]] = []
    selected_ids: Set[str] = set()
    dedupe_seen: Set[str] = set()

    requested_types = [
        t
        for t in ["table", "image", "caption", "layout"]
        if t in set(query_profile.get("requested_types") or [])
    ]

    for desired in requested_types:
        for candidate in ranked_candidates:
            candidate_id = candidate.get("id")
            if not candidate_id or candidate_id in selected_ids:
                continue
            key = _dedupe_key(candidate.get("content", ""))
            if key in dedupe_seen:
                continue
            if _candidate_matches_type(candidate, desired):
                selected.append(candidate)
                selected_ids.add(candidate_id)
                dedupe_seen.add(key)
                break

    max_per_type = max(2, top_k - 1)
    type_counts: Dict[str, int] = {}
    for item in selected:
        ctype = (item.get("type") or "text").lower()
        type_counts[ctype] = type_counts.get(ctype, 0) + 1

    for candidate in ranked_candidates:
        if len(selected) >= top_k:
            break

        candidate_id = candidate.get("id")
        if not candidate_id or candidate_id in selected_ids:
            continue

        key = _dedupe_key(candidate.get("content", ""))
        if key in dedupe_seen:
            continue

        ctype = (candidate.get("type") or "text").lower()
        if type_counts.get(ctype, 0) >= max_per_type:
            continue

        selected.append(candidate)
        selected_ids.add(candidate_id)
        dedupe_seen.add(key)
        type_counts[ctype] = type_counts.get(ctype, 0) + 1

    if len(selected) < top_k:
        for candidate in ranked_candidates:
            if len(selected) >= top_k:
                break
            candidate_id = candidate.get("id")
            if not candidate_id or candidate_id in selected_ids:
                continue
            key = _dedupe_key(candidate.get("content", ""))
            if key in dedupe_seen:
                continue
            selected.append(candidate)
            selected_ids.add(candidate_id)
            dedupe_seen.add(key)

    return selected[:top_k]


async def store_document_chunks(document_id: str, user_id: str, chunks: List[Dict[str, Any]]):
    """Store document chunks in ChromaDB."""
    try:
        collection_name = get_collection_name(user_id)
        collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        model = get_embedding_model()

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        embeddings: List[List[float]] = []

        for idx, chunk in enumerate(chunks):
            content_raw = chunk.get("content", "")
            content = content_raw if isinstance(content_raw, str) else str(content_raw)
            content = content.strip()
            if not content:
                continue

            chunk_type = str(chunk.get("type", "text")).lower()
            content_types = _infer_content_types(content, chunk_type, chunk.get("content_types"))
            reference_tokens = sorted(
                set(_extract_reference_tokens(content)).union(_parse_tag_value(chunk.get("reference_tokens")))
            )
            chunk_label = str(chunk.get("chunk_label", chunk_type)).lower()

            embedding_text = _build_embedding_input(
                content=content,
                chunk_type=chunk_type,
                content_types=content_types,
                reference_tokens=reference_tokens,
            )
            embedding = model.encode(embedding_text, normalize_embeddings=True).tolist()

            chunk_id = f"{document_id}_{idx}"

            metadata: Dict[str, Any] = {
                "document_id": document_id,
                "page": int(chunk.get("page", 0) or 0),
                "type": chunk_type,
                "chunk_index": idx,
                "chunk_label": chunk_label,
                "content_types": _serialize_tags(content_types),
                "reference_tokens": _serialize_tags(reference_tokens),
                "has_reference": int(bool(reference_tokens)),
                "modality": _modality_for_type(chunk_type, content_types),
            }

            if isinstance(chunk.get("image_index"), int):
                metadata["image_index"] = int(chunk["image_index"])
            if isinstance(chunk.get("table_index"), int):
                metadata["table_index"] = int(chunk["table_index"])

            ids.append(chunk_id)
            documents.append(content)
            metadatas.append(metadata)
            embeddings.append(embedding)

        if not ids:
            logger.warning("No non-empty chunks generated for document %s", document_id)
            return

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        logger.info("Stored %s chunks for document %s", len(ids), document_id)

    except Exception as e:
        logger.error("Error storing chunks: %s", e)
        raise


async def search_documents(
    query: str,
    document_ids: List[str],
    user_id: str,
    top_k: int = 5,
    query_profile: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Search for relevant chunks using hybrid semantic + lexical ranking."""
    try:
        if not document_ids:
            return [], []

        profile = query_profile or _build_query_profile(query)
        collection_name = get_collection_name(user_id)

        try:
            collection = chroma_client.get_collection(name=collection_name)
        except Exception:
            logger.warning("Collection %s not found", collection_name)
            return [], []

        model = get_embedding_model()
        expanded_query = _expand_query(query, profile)
        query_embedding = model.encode(expanded_query, normalize_embeddings=True).tolist()

        n_results = max(top_k * 10, 30)
        semantic_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where={"document_id": {"$in": document_ids}},
            include=["documents", "metadatas", "distances"],
        )

        candidates: Dict[str, Dict[str, Any]] = {}

        semantic_ids = (semantic_results.get("ids") or [[]])[0]
        semantic_docs = (semantic_results.get("documents") or [[]])[0]
        semantic_metas = (semantic_results.get("metadatas") or [[]])[0]
        semantic_distances = (semantic_results.get("distances") or [[]])[0]

        for rank, chunk_id in enumerate(semantic_ids, start=1):
            content = semantic_docs[rank - 1] if rank - 1 < len(semantic_docs) else ""
            metadata = semantic_metas[rank - 1] if rank - 1 < len(semantic_metas) else {}
            distance = semantic_distances[rank - 1] if rank - 1 < len(semantic_distances) else 1.0

            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            chunk_type = str(metadata.get("type", "text")).lower()
            reference_tokens = _parse_reference_tokens_from_metadata(metadata, content)
            content_types = _parse_content_types_from_metadata(metadata, content, chunk_type)

            candidates[chunk_id] = {
                "id": chunk_id,
                "content": content,
                "metadata": metadata,
                "type": chunk_type,
                "page": _safe_page(metadata),
                "document_id": metadata.get("document_id", ""),
                "reference_tokens": reference_tokens,
                "content_types": content_types,
                "semantic_similarity": similarity,
                "semantic_rank": rank,
                "lexical_score": 0.0,
                "lexical_rank": 0,
            }

        lexical_results = collection.get(
            where={"document_id": {"$in": document_ids}},
            include=["documents", "metadatas"],
        )

        lexical_ids = lexical_results.get("ids", [])
        lexical_docs = lexical_results.get("documents", [])
        lexical_metas = lexical_results.get("metadatas", [])

        lexical_scored: List[Tuple[str, float]] = []
        query_tokens = set(profile.get("tokens") or _tokenize(query))
        query_refs = list(profile.get("references") or _extract_reference_tokens(query))

        for idx, chunk_id in enumerate(lexical_ids):
            content = lexical_docs[idx] if idx < len(lexical_docs) else ""
            metadata = lexical_metas[idx] if idx < len(lexical_metas) else {}
            chunk_type = str(metadata.get("type", "text")).lower()
            reference_tokens = _parse_reference_tokens_from_metadata(metadata, content)
            content_types = _parse_content_types_from_metadata(metadata, content, chunk_type)

            score = _lexical_score(
                query_tokens=query_tokens,
                content=content,
                query_refs=query_refs,
                candidate_refs=reference_tokens,
            )

            if score <= 0:
                continue

            lexical_scored.append((chunk_id, score))

            candidate = candidates.get(chunk_id)
            if candidate is None:
                candidates[chunk_id] = {
                    "id": chunk_id,
                    "content": content,
                    "metadata": metadata,
                    "type": chunk_type,
                    "page": _safe_page(metadata),
                    "document_id": metadata.get("document_id", ""),
                    "reference_tokens": reference_tokens,
                    "content_types": content_types,
                    "semantic_similarity": 0.0,
                    "semantic_rank": 0,
                    "lexical_score": score,
                    "lexical_rank": 0,
                }
            else:
                if score > candidate.get("lexical_score", 0.0):
                    candidate["lexical_score"] = score

        lexical_scored.sort(key=lambda item: item[1], reverse=True)
        lexical_rank_map = {chunk_id: rank for rank, (chunk_id, _) in enumerate(lexical_scored, start=1)}

        for chunk_id, candidate in candidates.items():
            lexical_rank = lexical_rank_map.get(chunk_id, 0)
            candidate["lexical_rank"] = lexical_rank

            semantic_rank = candidate.get("semantic_rank", 0)
            semantic_rrf = 1.0 / (40 + semantic_rank) if semantic_rank else 0.0
            lexical_rrf = 1.0 / (40 + lexical_rank) if lexical_rank else 0.0

            type_affinity = _type_affinity_score(profile, candidate)
            reference_affinity = _reference_match_score(
                query_refs,
                candidate.get("reference_tokens", []),
                candidate.get("content", ""),
            )

            combined_score = (
                (0.52 * candidate.get("semantic_similarity", 0.0))
                + (0.30 * candidate.get("lexical_score", 0.0))
                + (0.08 * type_affinity)
                + (0.07 * reference_affinity)
                + (0.03 * ((semantic_rrf + lexical_rrf) * 40))
            )

            candidate["type_affinity"] = type_affinity
            candidate["reference_affinity"] = reference_affinity
            candidate["retrieval_score"] = combined_score

        ranked_candidates = sorted(
            candidates.values(),
            key=lambda item: (
                item.get("retrieval_score", 0.0),
                item.get("semantic_similarity", 0.0),
                item.get("lexical_score", 0.0),
            ),
            reverse=True,
        )

        selected = _select_diverse_candidates(
            ranked_candidates=ranked_candidates,
            top_k=max(top_k, 1),
            query_profile=profile,
        )

        contexts: List[Dict[str, Any]] = []
        sources: List[Dict[str, Any]] = []

        for candidate in selected:
            content = candidate.get("content", "")
            metadata = candidate.get("metadata", {})

            contexts.append(
                {
                    "content": content,
                    "page": candidate.get("page", 0),
                    "document_id": candidate.get("document_id", ""),
                    "type": candidate.get("type", "text"),
                    "chunk_label": metadata.get("chunk_label", candidate.get("type", "text")),
                    "content_types": candidate.get("content_types", []),
                    "reference_tokens": candidate.get("reference_tokens", []),
                    "similarity": round(candidate.get("semantic_similarity", 0.0), 6),
                    "lexical_score": round(candidate.get("lexical_score", 0.0), 6),
                    "retrieval_score": round(candidate.get("retrieval_score", 0.0), 6),
                    "type_affinity": round(candidate.get("type_affinity", 0.0), 6),
                    "reference_affinity": round(candidate.get("reference_affinity", 0.0), 6),
                }
            )

            snippet = content[:240] + "..." if len(content) > 240 else content
            sources.append(
                {
                    "document_id": candidate.get("document_id", ""),
                    "page": candidate.get("page", 0),
                    "type": candidate.get("type", "text"),
                    "chunk_label": metadata.get("chunk_label", candidate.get("type", "text")),
                    "reference_tokens": candidate.get("reference_tokens", []),
                    "snippet": snippet,
                    "similarity": round(candidate.get("semantic_similarity", 0.0), 3),
                    "lexical": round(candidate.get("lexical_score", 0.0), 3),
                    "score": round(candidate.get("retrieval_score", 0.0), 3),
                }
            )

        return contexts, sources

    except Exception as e:
        logger.error("Error searching documents: %s", e)
        return [], []


async def delete_document_vectors(document_id: str, user_id: str):
    """Delete all vectors for a document"""
    try:
        collection_name = get_collection_name(user_id)

        try:
            collection = chroma_client.get_collection(name=collection_name)
        except Exception:
            logger.warning("Collection %s not found", collection_name)
            return

        results = collection.get(
            where={"document_id": document_id},
            include=[],
        )

        if results and results.get("ids"):
            collection.delete(ids=results["ids"])
            logger.info("Deleted %s vectors for document %s", len(results["ids"]), document_id)

    except Exception as e:
        logger.error("Error deleting document vectors: %s", e)
