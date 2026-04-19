import asyncio
import json
import logging
import os
import re
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

# Ollama configuration
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

REFERENCE_PATTERN = re.compile(
    r"\b(figure|fig\.?|table|chart|graph|diagram|image|caption)\s*([0-9]{1,3}[a-z]?)\b",
    re.IGNORECASE,
)


def _normalize_ollama_base_url(base_url: str) -> str:
    """Normalize Ollama URL to host:port form (without /api or /v1 suffixes)."""
    normalized = base_url.rstrip("/")

    changed = True
    while changed:
        changed = False
        for suffix in ("/api", "/v1"):
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)]
                normalized = normalized.rstrip("/")
                changed = True

    return normalized


class LLMService:
    def __init__(self):
        self.base_url = _normalize_ollama_base_url(OLLAMA_BASE_URL)
        self.model = DEFAULT_MODEL
        self.timeout = self._env_float("OLLAMA_READ_TIMEOUT_SECONDS", 300.0)
        self.connect_timeout = self._env_float("OLLAMA_CONNECT_TIMEOUT_SECONDS", 10.0)
        self.max_context_chars = self._env_int("OLLAMA_MAX_CONTEXT_CHARS", 14000)
        self.max_context_item_chars = self._env_int("OLLAMA_MAX_CONTEXT_ITEM_CHARS", 3200)
        self.max_history_messages = 4
        self.max_history_chars = 800
        self.max_query_chars = 1000
        self.num_predict = self._env_int("OLLAMA_NUM_PREDICT", 448)

        # Timeout hardening
        self.ollama_retries = max(0, self._env_int("OLLAMA_RETRIES", 2))
        self.retry_backoff_seconds = self._env_float("OLLAMA_RETRY_BACKOFF_SECONDS", 1.5)
        self.retry_context_scale = self._bound_ratio(
            self._env_float("OLLAMA_RETRY_CONTEXT_SCALE", 0.65),
            low=0.35,
            high=1.0,
        )
        self.retry_num_predict_scale = self._bound_ratio(
            self._env_float("OLLAMA_RETRY_NUM_PREDICT_SCALE", 0.75),
            low=0.5,
            high=1.0,
        )
        self.min_retry_context_chars = self._env_int("OLLAMA_MIN_RETRY_CONTEXT_CHARS", 3500)
        self.min_retry_item_chars = self._env_int("OLLAMA_MIN_RETRY_ITEM_CHARS", 1000)
        self.min_num_predict = self._env_int("OLLAMA_MIN_NUM_PREDICT", 160)
        self.stream_collect_timeout_seconds = self._env_float(
            "OLLAMA_STREAM_COLLECT_TIMEOUT_SECONDS",
            420.0,
        )

        # Extractive fallback settings
        self.fallback_extract_chars = self._env_int("OLLAMA_FALLBACK_EXTRACT_CHARS", 700)

    @staticmethod
    def _env_float(key: str, default: float) -> float:
        raw = os.environ.get(key)
        if raw is None:
            return default
        try:
            return float(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid %s value %r; using default %.1f", key, raw, default)
            return default

    @staticmethod
    def _env_int(key: str, default: int) -> int:
        raw = os.environ.get(key)
        if raw is None:
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid %s value %r; using default %d", key, raw, default)
            return default

    @staticmethod
    def _bound_ratio(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def _timeout_config(self, streaming: bool = False) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect_timeout,
            read=None if streaming else self.timeout,
            write=30.0,
            pool=30.0,
        )

    def _chat_payload(
        self,
        messages: List[Dict[str, str]],
        stream: bool,
        model: Optional[str] = None,
        num_predict: Optional[int] = None,
    ) -> Dict[str, Any]:
        return {
            "model": model or self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
                "num_predict": int(num_predict if num_predict is not None else self.num_predict),
            },
        }

    async def check_status(self) -> Dict[str, Any]:
        """Check Ollama service status."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=3.0)) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        logger.error(
                            "Ollama /api/tags returned invalid JSON: status=%s body=%s",
                            response.status_code,
                            response.text[:500],
                        )
                        return {"status": "error", "message": "Invalid response from Ollama"}
                    models = [m["name"] for m in data.get("models", [])]
                    return {
                        "status": "connected",
                        "models": models,
                        "default_model": self.model,
                    }
                logger.error(
                    "Ollama /api/tags failed: status=%s body=%s",
                    response.status_code,
                    response.text[:500],
                )
                return {"status": "error", "message": "Failed to get models"}
        except Exception as e:
            logger.warning("Ollama not available: %s", e)
            return {"status": "unavailable", "message": str(e)}

    def _format_context_text(
        self,
        contexts: List[Dict[str, Any]],
        max_context_chars: Optional[int] = None,
        max_context_item_chars: Optional[int] = None,
    ) -> str:
        blocks: List[str] = []
        used_chars = 0
        ctx_char_limit = max_context_chars if max_context_chars is not None else self.max_context_chars
        item_char_limit = (
            max_context_item_chars if max_context_item_chars is not None else self.max_context_item_chars
        )

        for i, ctx in enumerate(contexts, 1):
            page = ctx.get("page", "N/A")
            content_raw = ctx.get("content", "")
            content = content_raw if isinstance(content_raw, str) else str(content_raw)
            content = content.strip()
            if not content:
                continue

            if len(content) > item_char_limit:
                content = f"{content[:item_char_limit]}...[truncated]"

            ctx_type = str(ctx.get("type", "text"))
            chunk_label = str(ctx.get("chunk_label", ctx_type))

            refs = ctx.get("reference_tokens") or []
            if isinstance(refs, str):
                refs = [r.strip() for r in refs.split("|") if r.strip()]
            ref_text = ", ".join(refs[:4]) if refs else ""

            score = ctx.get("final_score")
            if score is None:
                score = ctx.get("retrieval_score")

            header_parts = [f"Source {i}", f"Page {page}", f"type={ctx_type}", f"label={chunk_label}"]
            if ref_text:
                header_parts.append(f"refs={ref_text}")
            if score is not None:
                try:
                    header_parts.append(f"score={float(score):.3f}")
                except (TypeError, ValueError):
                    pass

            block = f"[{' | '.join(header_parts)}]:\n{content}"

            if used_chars + len(block) > ctx_char_limit:
                remaining = ctx_char_limit - used_chars
                if remaining > 160:
                    blocks.append(f"{block[:remaining]}...\n[additional context truncated]")
                break

            blocks.append(block)
            used_chars += len(block)

        return "\n\n".join(blocks)

    def _build_messages(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        conversation_history: Optional[List[Dict[str, str]]] = None,
        max_context_chars: Optional[int] = None,
        max_context_item_chars: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Build Ollama /api/chat messages with multimodal-grounded RAG instructions."""
        context_text = self._format_context_text(
            contexts=contexts,
            max_context_chars=max_context_chars,
            max_context_item_chars=max_context_item_chars,
        ) or "[No usable context text]"

        query_text = (query or "").strip()[: self.max_query_chars]
        if not query_text:
            query_text = "[No question provided]"

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You answer questions using ONLY the provided document context.\n"
                    "Rules:\n"
                    "1. If the answer is not in the provided context, reply exactly: "
                    "\"I couldn't find this information in the uploaded documents.\"\n"
                    "2. Do not hallucinate or add external facts.\n"
                    "3. Treat text, table, image, caption, and layout chunks as equally valid evidence.\n"
                    "4. When the question mentions Figure/Table/Chart/Diagram/Caption numbers, "
                    "prioritize sources with matching refs.\n"
                    "5. Cite page numbers in the answer.\n"
                    "6. Preserve table structure when relevant and list multi-step processes clearly."
                ),
            }
        ]

        if conversation_history:
            for msg in conversation_history[-self.max_history_messages :]:
                role = "user" if msg.get("role") == "user" else "assistant"
                content_raw = msg.get("content", "")
                content = content_raw if isinstance(content_raw, str) else str(content_raw)
                content = content.strip()
                if content:
                    messages.append({"role": role, "content": content[: self.max_history_chars]})

        messages.append(
            {
                "role": "user",
                "content": (
                    f"DOCUMENT CONTEXT:\n{context_text}\n\n"
                    f"USER QUESTION: {query_text}\n\n"
                    "Write one synthesized answer from the context. "
                    "If refs such as Figure 2 or Table 1 are present in the question, match them explicitly."
                ),
            }
        )

        return messages

    def _retry_attempt_plan(self) -> List[Dict[str, int]]:
        attempts = self.ollama_retries + 1
        plan: List[Dict[str, int]] = []

        current_ctx_chars = self.max_context_chars
        current_item_chars = self.max_context_item_chars
        current_num_predict = self.num_predict

        for _ in range(attempts):
            plan.append(
                {
                    "max_context_chars": int(current_ctx_chars),
                    "max_context_item_chars": int(current_item_chars),
                    "num_predict": int(current_num_predict),
                }
            )
            current_ctx_chars = max(
                self.min_retry_context_chars,
                int(current_ctx_chars * self.retry_context_scale),
            )
            current_item_chars = max(
                self.min_retry_item_chars,
                int(current_item_chars * self.retry_context_scale),
            )
            current_num_predict = max(
                self.min_num_predict,
                int(current_num_predict * self.retry_num_predict_scale),
            )

        return plan

    def _extract_chat_content_from_response(self, response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError:
            logger.error(
                "Ollama /api/chat returned invalid JSON: status=%s body=%s",
                response.status_code,
                response.text[:1000],
            )
            return ""

        message = data.get("message", {})
        content_raw = message.get("content", "")
        content = content_raw if isinstance(content_raw, str) else str(content_raw)
        return content.strip()

    async def _collect_answer_from_stream_payload(self, payload: Dict[str, Any]) -> str:
        chunks: List[str] = []

        async with httpx.AsyncClient(timeout=self._timeout_config(streaming=True)) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
            ) as response:
                if response.status_code != 200:
                    raw_body = await response.aread()
                    body = raw_body.decode("utf-8", errors="ignore")
                    logger.error(
                        "Ollama stream /api/chat failed: status=%s body=%s",
                        response.status_code,
                        body[:1000],
                    )
                    return ""

                async for line in response.aiter_lines():
                    if not line:
                        continue

                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        logger.debug("Skipping non-JSON Ollama stream line: %s", line[:200])
                        continue

                    if data.get("error"):
                        logger.error("Ollama stream returned error payload: %s", str(data)[:1000])
                        break

                    message_content = data.get("message", {}).get("content")
                    if message_content:
                        chunks.append(message_content)

        return "".join(chunks).strip()

    async def _collect_answer_from_stream(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        conversation_history: Optional[List[Dict[str, str]]],
        attempt: Dict[str, int],
    ) -> str:
        messages = self._build_messages(
            query=query,
            contexts=contexts,
            conversation_history=conversation_history,
            max_context_chars=attempt["max_context_chars"],
            max_context_item_chars=attempt["max_context_item_chars"],
        )
        payload = self._chat_payload(
            messages=messages,
            stream=True,
            num_predict=attempt["num_predict"],
        )
        return await self._collect_answer_from_stream_payload(payload)

    @staticmethod
    def _extract_reference_tokens(text: str) -> List[str]:
        refs = set()
        if not text:
            return []

        for match in REFERENCE_PATTERN.finditer(text.lower()):
            label = match.group(1).replace(".", "")
            if label == "fig":
                label = "figure"
            number = match.group(2)
            refs.add(f"{label} {number}")

        return sorted(refs)

    def _clean_context_for_fallback(self, content: str) -> str:
        lines: List[str] = []
        for raw_line in (content or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                continue
            if line.startswith("[Type Hints]"):
                continue
            if line.startswith("[Detected References]"):
                continue
            lines.append(line)

        normalized = " ".join(" ".join(lines).split())
        return normalized

    def _extractive_fallback_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        if not contexts:
            return ""

        query_refs = set(self._extract_reference_tokens(query))

        scored_contexts = []
        for ctx in contexts:
            content_raw = ctx.get("content", "")
            content = content_raw if isinstance(content_raw, str) else str(content_raw)
            cleaned = self._clean_context_for_fallback(content)
            if not cleaned:
                continue

            ctx_refs = ctx.get("reference_tokens") or []
            if isinstance(ctx_refs, str):
                ctx_refs = [r.strip().lower() for r in ctx_refs.split("|") if r.strip()]
            ctx_ref_set = {str(r).strip().lower() for r in ctx_refs if str(r).strip()}

            ref_match = bool(query_refs.intersection(ctx_ref_set))
            if query_refs and not ref_match:
                lowered = cleaned.lower()
                ref_match = any(ref in lowered for ref in query_refs)

            base_score = float(ctx.get("final_score") or ctx.get("retrieval_score") or 0.0)
            type_bonus = 0.0
            if str(ctx.get("type", "text")).lower() in {"image", "caption", "layout", "table"}:
                type_bonus = 0.12

            score = base_score + type_bonus + (0.35 if ref_match else 0.0)
            scored_contexts.append((score, ref_match, ctx, cleaned))

        if not scored_contexts:
            return ""

        scored_contexts.sort(key=lambda item: item[0], reverse=True)
        _, _, top_ctx, cleaned_text = scored_contexts[0]
        page = top_ctx.get("page", "N/A")

        sentences = re.split(r"(?<=[.!?])\s+", cleaned_text)
        summary = " ".join(sentences[:3]).strip()
        if not summary:
            summary = cleaned_text

        if len(summary) > self.fallback_extract_chars:
            summary = summary[: self.fallback_extract_chars].rstrip() + "..."

        if not summary:
            return ""

        return f"Based on the retrieved context (Page {page}), {summary}"

    async def generate_answer(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Generate answer with retries and timeout-safe streaming fallback."""

        if not contexts:
            return "I couldn't find this information in the uploaded documents."

        attempt_plan = self._retry_attempt_plan()

        for idx, attempt in enumerate(attempt_plan, start=1):
            messages = self._build_messages(
                query=query,
                contexts=contexts,
                conversation_history=conversation_history,
                max_context_chars=attempt["max_context_chars"],
                max_context_item_chars=attempt["max_context_item_chars"],
            )
            payload = self._chat_payload(
                messages=messages,
                stream=False,
                num_predict=attempt["num_predict"],
            )

            try:
                async with httpx.AsyncClient(timeout=self._timeout_config()) as client:
                    response = await client.post(
                        f"{self.base_url}/api/chat",
                        json=payload,
                    )

                if response.status_code != 200:
                    logger.error(
                        "Ollama /api/chat failed on attempt %s/%s: status=%s body=%s",
                        idx,
                        len(attempt_plan),
                        response.status_code,
                        response.text[:1000],
                    )
                else:
                    content = self._extract_chat_content_from_response(response)
                    if content:
                        return content

                    logger.error(
                        "Ollama /api/chat missing content on attempt %s/%s",
                        idx,
                        len(attempt_plan),
                    )

            except httpx.TimeoutException:
                logger.warning(
                    "Timed out calling Ollama /api/chat on attempt %s/%s for model=%s",
                    idx,
                    len(attempt_plan),
                    self.model,
                )
            except httpx.HTTPError:
                logger.exception(
                    "HTTP error calling Ollama /api/chat on attempt %s/%s for model=%s",
                    idx,
                    len(attempt_plan),
                    self.model,
                )
            except Exception:
                logger.exception("Error generating answer on attempt %s/%s", idx, len(attempt_plan))

            if idx < len(attempt_plan) and self.retry_backoff_seconds > 0:
                await asyncio.sleep(self.retry_backoff_seconds * idx)

        # Final fallback: collect from streaming API with no read timeout.
        stream_attempt = attempt_plan[-1]
        try:
            stream_answer = await asyncio.wait_for(
                self._collect_answer_from_stream(
                    query=query,
                    contexts=contexts,
                    conversation_history=conversation_history,
                    attempt=stream_attempt,
                ),
                timeout=self.stream_collect_timeout_seconds,
            )
            if stream_answer:
                return stream_answer
        except asyncio.TimeoutError:
            logger.error(
                "Timed out collecting Ollama streaming response after %.1f seconds for model=%s",
                self.stream_collect_timeout_seconds,
                self.model,
            )
        except Exception:
            logger.exception("Failed to collect answer from Ollama streaming fallback")

        return self._fallback_response(query, contexts)

    async def generate_answer_stream(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncGenerator[str, None]:
        """Generate answer using Ollama (streaming)."""

        if not contexts:
            yield "I couldn't find this information in the uploaded documents."
            return

        messages = self._build_messages(query, contexts, conversation_history)
        payload = self._chat_payload(messages, stream=True)

        try:
            async with httpx.AsyncClient(timeout=self._timeout_config(streaming=True)) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/api/chat",
                    json=payload,
                ) as response:
                    if response.status_code != 200:
                        raw_body = await response.aread()
                        body = raw_body.decode("utf-8", errors="ignore")
                        logger.error(
                            "Ollama stream /api/chat failed: status=%s body=%s",
                            response.status_code,
                            body[:1000],
                        )
                        yield self._fallback_response(query, contexts)
                        return

                    emitted = False
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            logger.debug("Skipping non-JSON Ollama stream line: %s", line[:200])
                            continue

                        if data.get("error"):
                            logger.error("Ollama stream returned error payload: %s", str(data)[:1000])
                            break

                        message_content = data.get("message", {}).get("content")
                        if message_content:
                            emitted = True
                            yield message_content

                    if not emitted:
                        yield self._fallback_response(query, contexts)

        except httpx.TimeoutException:
            logger.exception("Timed out during Ollama streaming /api/chat for model=%s", self.model)
            yield self._fallback_response(query, contexts)
        except httpx.HTTPError:
            logger.exception("HTTP error during Ollama streaming /api/chat for model=%s", self.model)
            yield self._fallback_response(query, contexts)
        except Exception:
            logger.exception("Error in streaming generation")
            yield self._fallback_response(query, contexts)

    def _fallback_response(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """Fallback when Ollama generation fails. Uses extractive context answer first."""
        if not contexts:
            return "I couldn't find this information in the uploaded documents."

        extractive = self._extractive_fallback_answer(query=query, contexts=contexts)
        if extractive:
            return extractive

        pages = sorted({str(ctx.get("page")) for ctx in contexts if ctx.get("page") is not None})
        page_hint = ", ".join(pages[:5]) if pages else "the retrieved document sections"

        return (
            "I found relevant context (pages: "
            f"{page_hint}) but couldn't generate a synthesized answer because the local LLM request failed. "
            "Please ensure Ollama is running and the configured model is available, then retry."
        )
