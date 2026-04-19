import base64
import io
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import httpx
import pdfplumber
import pytesseract
from motor.motor_asyncio import AsyncIOMotorClient
from PIL import Image

logger = logging.getLogger(__name__)

# MongoDB connection
mongo_url = os.environ.get("MONGO_URL", "mongodb://localhost:27017")
db_name = os.environ.get("DB_NAME", "test_database")

# Ollama config for vision model
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "llava:latest")
TESSERACT_CMD = os.environ.get("TESSERACT_CMD")
ENABLE_TESSERACT_OCR = os.environ.get("ENABLE_TESSERACT_OCR", "true").lower() in {
    "1",
    "true",
    "yes",
}

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

CAPTION_START_PATTERN = re.compile(
    r"^\s*(figure|fig\.?|table|chart|graph|diagram|image|caption)\s*([0-9]{1,3}[a-z]?)\s*[:.\-)]+",
    re.IGNORECASE,
)
REFERENCE_PATTERN = re.compile(
    r"\b(figure|fig\.?|table|chart|graph|diagram|image|caption)\s*([0-9]{1,3}[a-z]?)\b",
    re.IGNORECASE,
)

VISUAL_KEYWORDS = {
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
TABLE_KEYWORDS = {"table", "tabular", "row", "rows", "column", "columns", "matrix"}
CAPTION_KEYWORDS = {"caption", "legend", "label"}
LAYOUT_KEYWORDS = {
    "layout",
    "left",
    "right",
    "top",
    "bottom",
    "center",
    "above",
    "below",
    "adjacent",
    "position",
}


def _normalize_ollama_base_url(base_url: str) -> str:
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


async def get_db():
    client = AsyncIOMotorClient(mongo_url)
    return client[db_name]


class MultimodalPDFProcessor:
    """
    Enhanced PDF processor that handles:
    1. Text extraction
    2. Table extraction (preserving structure)
    3. Image extraction
    4. OCR for scanned/image-based text
    5. Image/Chart/Diagram description via vision model
    6. Caption and layout-aware chunk generation
    """

    def __init__(self):
        self.chunk_size = 1000
        self.chunk_overlap = 200
        self.min_image_size = 50
        self.ollama_timeout = 60.0
        self.ollama_base_url = _normalize_ollama_base_url(OLLAMA_BASE_URL)
        self.ocr_enabled = ENABLE_TESSERACT_OCR
        self.tesseract_available = self._is_tesseract_available() if self.ocr_enabled else False
        self.max_vision_images_per_page = self._env_int("MAX_VISION_IMAGES_PER_PAGE", 8)
        self.max_layout_analysis_pages = self._env_int("MAX_LAYOUT_ANALYSIS_PAGES", 6)
        self.layout_render_dpi = self._env_int("LAYOUT_RENDER_DPI", 140)

        if self.ocr_enabled and not self.tesseract_available:
            logger.warning(
                "Tesseract OCR is enabled but binary not found. "
                "Image OCR and scanned-page OCR are disabled; vision captioning will still run."
            )

    def _env_int(self, key: str, default: int) -> int:
        raw = os.environ.get(key)
        if raw is None:
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid %s value %r; using default %d", key, raw, default)
            return default

    def _is_tesseract_available(self) -> bool:
        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def _normalize_ref_label(self, label: str) -> str:
        cleaned = (label or "").lower().replace(".", "")
        if cleaned == "fig":
            return "figure"
        return cleaned

    def _extract_reference_tokens(self, text: str) -> List[str]:
        refs = set()
        if not text:
            return []
        for match in REFERENCE_PATTERN.finditer(text):
            label = self._normalize_ref_label(match.group(1))
            number = match.group(2).lower()
            refs.add(f"{label} {number}")
        return sorted(refs)

    def _infer_content_types(self, content: str, chunk_type: str, explicit: Any = None) -> List[str]:
        content_lower = (content or "").lower()
        types = set()

        if isinstance(explicit, list):
            types.update(str(v).strip().lower() for v in explicit if str(v).strip())
        elif isinstance(explicit, str):
            types.update(v.strip().lower() for v in explicit.split("|") if v.strip())

        ctype = (chunk_type or "text").lower()
        if ctype == "table":
            types.add("table")
        elif ctype == "image":
            types.update({"image", "figure"})
        elif ctype == "caption":
            types.add("caption")
        elif ctype == "layout":
            types.add("layout")
        else:
            types.add("text")

        if any(k in content_lower for k in VISUAL_KEYWORDS):
            types.update({"image", "figure"})
        if any(k in content_lower for k in TABLE_KEYWORDS):
            types.add("table")
        if any(k in content_lower for k in CAPTION_KEYWORDS):
            types.add("caption")
        if any(k in content_lower for k in LAYOUT_KEYWORDS):
            types.add("layout")

        if not types:
            types.add("text")

        return sorted(types)

    def _annotate_chunk_metadata(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        content_raw = chunk.get("content", "")
        content = content_raw if isinstance(content_raw, str) else str(content_raw)
        chunk_type = str(chunk.get("type", "text")).lower()

        refs = set(self._extract_reference_tokens(content))
        existing_refs = chunk.get("reference_tokens")
        if isinstance(existing_refs, list):
            refs.update(str(v).strip().lower() for v in existing_refs if str(v).strip())
        elif isinstance(existing_refs, str):
            refs.update(v.strip().lower() for v in existing_refs.split("|") if v.strip())

        chunk["reference_tokens"] = sorted(refs)
        chunk["chunk_label"] = str(chunk.get("chunk_label", chunk_type)).lower()
        chunk["content_types"] = self._infer_content_types(
            content=content,
            chunk_type=chunk_type,
            explicit=chunk.get("content_types"),
        )
        return chunk

    async def process_pdf(self, file_path: str) -> Tuple[List[Dict[str, Any]], int]:
        """Extract all supported content from a PDF."""
        all_chunks: List[Dict[str, Any]] = []

        try:
            doc = fitz.open(file_path)
            page_count = len(doc)
            remaining_layout_budget = self.max_layout_analysis_pages

            for page_idx in range(page_count):
                page_num = page_idx + 1
                page = doc[page_idx]

                text_chunks, text_lines, has_visual_reference = self._extract_text_from_page(page, page_num)
                all_chunks.extend(text_chunks)

                compact_page_text = " ".join(text_lines).strip()
                if len(compact_page_text) < 50:
                    ocr_chunks = await self._ocr_full_page(page, page_num)
                    all_chunks.extend(ocr_chunks)

                image_chunks = await self._extract_images_from_page(page, page_num)
                all_chunks.extend(image_chunks)

                drawings_count = 0
                try:
                    drawings_count = len(page.get_drawings())
                except Exception:
                    drawings_count = 0

                should_analyze_layout = (
                    remaining_layout_budget > 0
                    and (bool(image_chunks) or has_visual_reference or drawings_count > 80)
                )
                if should_analyze_layout:
                    layout_chunk = await self._extract_layout_chunk(
                        page=page,
                        page_num=page_num,
                        text_lines=text_lines,
                        drawings_count=drawings_count,
                        image_count=len(image_chunks),
                    )
                    if layout_chunk:
                        all_chunks.append(layout_chunk)
                        remaining_layout_budget -= 1

            doc.close()

            table_chunks = self._extract_tables(file_path)
            all_chunks.extend(table_chunks)

            logger.info("Extracted %s total chunks from %s pages", len(all_chunks), page_count)
            return all_chunks, page_count

        except Exception as e:
            logger.error("Error processing PDF: %s", e)
            raise

    async def _ocr_full_page(self, page, page_num: int) -> List[Dict[str, Any]]:
        """Apply OCR to the entire page (for scanned PDFs)."""
        chunks: List[Dict[str, Any]] = []

        try:
            mat = fitz.Matrix(300 / 72, 300 / 72)
            pix = page.get_pixmap(matrix=mat)

            img_data = pix.tobytes("png")
            image = Image.open(io.BytesIO(img_data))

            if image.mode != "RGB":
                image = image.convert("RGB")

            if self.tesseract_available:
                ocr_text = pytesseract.image_to_string(image, lang="eng").strip()
                if ocr_text and len(ocr_text) > 50:
                    page_chunks = self._split_text(
                        text=f"[OCR from scanned page {page_num}]\n{ocr_text}",
                        page_num=page_num,
                        chunk_type="text",
                    )
                    for chunk in page_chunks:
                        chunks.append(self._annotate_chunk_metadata(chunk))
                    logger.info("Full-page OCR extracted %s chars from page %s", len(ocr_text), page_num)

        except Exception as e:
            logger.warning("Full-page OCR failed for page %s: %s", page_num, e)

        return chunks

    def _extract_text_from_page(self, page, page_num: int) -> Tuple[List[Dict[str, Any]], List[str], bool]:
        """Extract text while preserving structure and generating caption chunks."""
        chunks: List[Dict[str, Any]] = []
        text_lines: List[str] = []

        try:
            blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE).get("blocks", [])

            page_parts: List[str] = []
            for block in blocks:
                if block.get("type") != 0:
                    continue

                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    span_texts = []
                    max_font_size = 0.0

                    for span in spans:
                        text = (span.get("text") or "").strip()
                        if text:
                            span_texts.append(text)
                        try:
                            max_font_size = max(max_font_size, float(span.get("size", 0.0) or 0.0))
                        except (TypeError, ValueError):
                            continue

                    if not span_texts:
                        continue

                    line_text = " ".join(span_texts).strip()
                    if not line_text:
                        continue

                    text_lines.append(line_text)

                    if max_font_size > 14 and len(line_text.split()) <= 18:
                        page_parts.append(f"## {line_text}")
                    else:
                        page_parts.append(line_text)

            page_text = "\n".join(page_parts).strip()
            if page_text:
                text_chunks = self._split_text(page_text, page_num, chunk_type="text")
                for chunk in text_chunks:
                    chunks.append(self._annotate_chunk_metadata(chunk))

            caption_chunks = self._extract_caption_chunks(text_lines, page_num)
            chunks.extend(caption_chunks)

        except Exception as e:
            logger.error("Error extracting text from page %s: %s", page_num, e)

        has_visual_reference = any(self._extract_reference_tokens(line) for line in text_lines)
        return chunks, text_lines, has_visual_reference

    def _is_caption_like_line(self, line: str) -> bool:
        normalized = " ".join((line or "").split())
        if not normalized:
            return False
        if len(normalized) > 300:
            return False

        if CAPTION_START_PATTERN.match(normalized):
            return True

        refs = self._extract_reference_tokens(normalized)
        if refs and len(normalized.split()) <= 28:
            return True

        return False

    def _extract_caption_chunks(self, text_lines: List[str], page_num: int) -> List[Dict[str, Any]]:
        caption_chunks: List[Dict[str, Any]] = []
        seen_lines = set()

        for idx, line in enumerate(text_lines):
            normalized = " ".join((line or "").split())
            if not normalized:
                continue

            lower_key = normalized.lower()
            if lower_key in seen_lines:
                continue

            if not self._is_caption_like_line(normalized):
                continue

            caption_text = normalized
            if (
                len(caption_text) < 120
                and idx + 1 < len(text_lines)
                and not self._is_caption_like_line(text_lines[idx + 1])
            ):
                next_line = " ".join(text_lines[idx + 1].split())
                if 0 < len(next_line) <= 140 and len(next_line.split()) <= 20:
                    caption_text = f"{caption_text} {next_line}".strip()

            refs = self._extract_reference_tokens(caption_text)

            content_lines = [
                f"[Caption on Page {page_num}]",
                "[Type Hints]: caption figure table chart diagram legend label",
                caption_text,
            ]
            if refs:
                content_lines.insert(2, f"[Detected References]: {', '.join(refs)}")

            chunk = {
                "content": "\n".join(content_lines),
                "page": page_num,
                "type": "caption",
                "chunk_label": "caption",
                "reference_tokens": refs,
                "content_types": ["caption"],
            }
            caption_chunks.append(self._annotate_chunk_metadata(chunk))
            seen_lines.add(lower_key)

        return caption_chunks

    def _image_position_hint(self, page, xref: int) -> Optional[str]:
        try:
            rects = page.get_image_rects(xref)
            if not rects:
                return None
            rect = rects[0]
            page_rect = page.rect
            x_center = (rect.x0 + rect.x1) / 2
            y_center = (rect.y0 + rect.y1) / 2

            if x_center < page_rect.width / 3:
                horizontal = "left"
            elif x_center > (2 * page_rect.width / 3):
                horizontal = "right"
            else:
                horizontal = "center"

            if y_center < page_rect.height / 3:
                vertical = "top"
            elif y_center > (2 * page_rect.height / 3):
                vertical = "bottom"
            else:
                vertical = "middle"

            return f"{vertical}-{horizontal}"
        except Exception:
            return None

    async def _extract_images_from_page(self, page, page_num: int) -> List[Dict[str, Any]]:
        """Extract images and generate multimodal chunks."""
        chunks: List[Dict[str, Any]] = []

        try:
            image_list = page.get_images(full=True)
            if not image_list:
                return chunks

            seen_xrefs = set()
            processed = 0

            for img_info in image_list:
                if processed >= self.max_vision_images_per_page:
                    break

                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                try:
                    base_image = page.parent.extract_image(xref)
                    if not base_image:
                        continue

                    image_bytes = base_image.get("image")
                    if not image_bytes:
                        continue

                    image = Image.open(io.BytesIO(image_bytes))
                    if image.width < self.min_image_size or image.height < self.min_image_size:
                        continue

                    if image.mode != "RGB":
                        image = image.convert("RGB")

                    position_hint = self._image_position_hint(page, xref)
                    image_chunk = await self._process_image(
                        image=image,
                        page_num=page_num,
                        img_idx=processed,
                        position_hint=position_hint,
                    )
                    if image_chunk:
                        chunks.append(image_chunk)
                        processed += 1

                except Exception as e:
                    logger.warning("Error processing image xref=%s on page %s: %s", xref, page_num, e)
                    continue

        except Exception as e:
            logger.error("Error extracting images from page %s: %s", page_num, e)

        return chunks

    async def _process_image(
        self,
        image: Image.Image,
        page_num: int,
        img_idx: int,
        position_hint: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Process a single image with OCR + vision captioning."""
        ocr_text = ""
        if self.tesseract_available:
            try:
                ocr_text = pytesseract.image_to_string(image, lang="eng").strip()
            except Exception as e:
                logger.warning("OCR failed for image on page %s: %s", page_num, e)

        vision_description = await self._describe_image_with_vision(
            image=image,
            prompt=None,
            num_predict=550,
            allow_fallback=True,
        )

        if not ocr_text and not vision_description:
            return None

        combined_text = "\n".join(part for part in [ocr_text, vision_description] if part)
        refs = self._extract_reference_tokens(combined_text)

        content_lines = [
            f"[Visual on Page {page_num}, Image {img_idx + 1}]",
            "[Type Hints]: figure image chart graph diagram flowchart illustration visual caption",
        ]

        if position_hint:
            content_lines.append(f"[Page Position]: {position_hint}")

        if refs:
            content_lines.append(f"[Detected References]: {', '.join(refs)}")

        if ocr_text:
            content_lines.append("[OCR Text]")
            content_lines.append(ocr_text)

        if vision_description:
            content_lines.append("[Vision Description]")
            content_lines.append(vision_description)

        chunk = {
            "content": "\n".join(content_lines),
            "page": page_num,
            "type": "image",
            "chunk_label": "image",
            "image_index": img_idx,
            "reference_tokens": refs,
            "content_types": ["image", "figure"],
        }

        return self._annotate_chunk_metadata(chunk)

    async def _extract_layout_chunk(
        self,
        page,
        page_num: int,
        text_lines: List[str],
        drawings_count: int,
        image_count: int,
    ) -> Optional[Dict[str, Any]]:
        """Capture page-level layout summary for layout and diagram queries."""
        try:
            mat = fitz.Matrix(self.layout_render_dpi / 72, self.layout_render_dpi / 72)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            image = Image.open(io.BytesIO(pix.tobytes("png")))
            if image.mode != "RGB":
                image = image.convert("RGB")

            caption_candidates = [line for line in text_lines if self._is_caption_like_line(line)][:4]
            known_text = "\n".join(caption_candidates)

            prompt = (
                "Analyze this full PDF page layout. Return:\n"
                "1) Main regions and their positions (top/middle/bottom, left/center/right).\n"
                "2) Where figures, tables, charts, and captions appear.\n"
                "3) Any visible labels, numbering, and relationships between visuals and nearby text.\n"
                "4) A concise but information-dense structural summary."
            )
            if known_text:
                prompt += f"\n\nKnown extracted text lines:\n{known_text}"

            layout_description = await self._describe_image_with_vision(
                image=image,
                prompt=prompt,
                num_predict=380,
                allow_fallback=False,
            )

            if not layout_description:
                return None

            refs = self._extract_reference_tokens(f"{known_text}\n{layout_description}")
            content_lines = [
                f"[Page Layout Summary - Page {page_num}]",
                "[Type Hints]: layout structure position left right top bottom figure table caption diagram",
                f"[Layout Signals]: drawings={drawings_count}, extracted_images={image_count}",
            ]

            if refs:
                content_lines.append(f"[Detected References]: {', '.join(refs)}")

            if caption_candidates:
                content_lines.append("[Nearby Caption/Text Lines]")
                content_lines.extend(caption_candidates)

            content_lines.append("[Layout Description]")
            content_lines.append(layout_description)

            chunk = {
                "content": "\n".join(content_lines),
                "page": page_num,
                "type": "layout",
                "chunk_label": "layout",
                "reference_tokens": refs,
                "content_types": ["layout", "image", "caption"],
            }
            return self._annotate_chunk_metadata(chunk)

        except Exception as e:
            logger.warning("Layout extraction failed on page %s: %s", page_num, e)
            return None

    async def _describe_image_with_vision(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        num_predict: int = 500,
        allow_fallback: bool = True,
    ) -> Optional[str]:
        """Use Ollama's vision model to describe image content."""
        final_prompt = prompt or (
            "Analyze this image from a PDF document and return all usable facts. Include:\n"
            "1) visual type (chart, table, diagram, figure, photo, etc.)\n"
            "2) exact labels/text/numbers visible\n"
            "3) detected figure/table/chart numbering (e.g., Figure 2, Table 3)\n"
            "4) key relationships/trends/steps shown\n"
            "5) concise interpretation without losing detail"
        )

        try:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

            async with httpx.AsyncClient(timeout=self.ollama_timeout) as client:
                response = await client.post(
                    f"{self.ollama_base_url}/api/chat",
                    json={
                        "model": VISION_MODEL,
                        "messages": [
                            {
                                "role": "user",
                                "content": final_prompt,
                                "images": [image_base64],
                            }
                        ],
                        "stream": False,
                        "options": {
                            "temperature": 0.2,
                            "num_predict": num_predict,
                        },
                    },
                )

                if response.status_code == 200:
                    data = response.json()
                    description = data.get("message", {}).get("content", "").strip()
                    if description:
                        return description

                logger.warning("Vision model error: %s - %s", response.status_code, response.text[:200])

        except httpx.TimeoutException:
            logger.warning("Vision model request timed out")
        except Exception as e:
            logger.warning("Vision model request failed: %s", e)

        if allow_fallback:
            return (
                f"[Image detected: {image.width}x{image.height} pixels. "
                "Vision model unavailable for detailed description.]"
            )

        return None

    def _extract_tables(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract tables using pdfplumber with structure preservation."""
        table_chunks: List[Dict[str, Any]] = []

        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    tables = page.extract_tables() or []

                    for table_idx, table in enumerate(tables):
                        if not table:
                            continue

                        table_text = self._table_to_markdown(table)
                        if not table_text.strip():
                            continue

                        base_content = (
                            f"[Table on Page {page_num}, Table {table_idx + 1}]\n"
                            "[Type Hints]: table tabular rows columns matrix\n"
                            f"{table_text}"
                        )
                        refs = self._extract_reference_tokens(base_content)
                        if refs:
                            base_content = (
                                f"[Table on Page {page_num}, Table {table_idx + 1}]\n"
                                f"[Detected References]: {', '.join(refs)}\n"
                                "[Type Hints]: table tabular rows columns matrix\n"
                                f"{table_text}"
                            )

                        chunk = {
                            "content": base_content,
                            "page": page_num,
                            "type": "table",
                            "chunk_label": "table",
                            "table_index": table_idx,
                            "reference_tokens": refs,
                            "content_types": ["table"],
                        }
                        table_chunks.append(self._annotate_chunk_metadata(chunk))

            return table_chunks

        except Exception as e:
            logger.error("Error extracting tables from PDF: %s", e)
            return []

    def _table_to_markdown(self, table: List[List[Any]]) -> str:
        """Convert table to markdown format for better LLM understanding."""
        if not table:
            return ""

        normalized_rows: List[List[str]] = []
        max_cols = 0

        for row in table:
            if row is None:
                continue

            clean_row = [self._clean_table_cell(cell) for cell in row]
            if any(clean_row):
                normalized_rows.append(clean_row)
                max_cols = max(max_cols, len(clean_row))

        if not normalized_rows or max_cols == 0:
            return ""

        for idx, row in enumerate(normalized_rows):
            if len(row) < max_cols:
                normalized_rows[idx] = row + [""] * (max_cols - len(row))

        header = normalized_rows[0]
        if not any(header):
            header = [f"Column {i + 1}" for i in range(len(header))]

        lines = [f"| {' | '.join(header)} |"]
        lines.append(f"| {' | '.join(['---' for _ in header])} |")

        for row in normalized_rows[1:]:
            lines.append(f"| {' | '.join(row)} |")

        return "\n".join(lines)

    def _clean_table_cell(self, cell: Any) -> str:
        if cell is None:
            return ""
        cleaned = str(cell).replace("\n", " ").replace("\r", " ").strip()
        return " ".join(cleaned.split())

    def _split_text(self, text: str, page_num: int, chunk_type: str = "text") -> List[Dict[str, Any]]:
        """Split text into semantic chunks with overlap."""
        chunks: List[Dict[str, Any]] = []
        paragraphs = [para.strip() for para in text.split("\n\n") if para.strip()]

        current_chunk = ""

        for para in paragraphs:
            candidate = f"{current_chunk}\n\n{para}" if current_chunk else para
            if len(candidate) <= self.chunk_size:
                current_chunk = candidate
                continue

            if current_chunk:
                chunks.append(
                    {
                        "content": current_chunk.strip(),
                        "page": page_num,
                        "type": chunk_type,
                    }
                )

            if len(para) <= self.chunk_size:
                current_chunk = para
                continue

            step = max(self.chunk_size - self.chunk_overlap, 1)
            start = 0
            while start < len(para):
                window = para[start : start + self.chunk_size].strip()
                if window:
                    chunks.append(
                        {
                            "content": window,
                            "page": page_num,
                            "type": chunk_type,
                        }
                    )

                if start + self.chunk_size >= len(para):
                    break
                start += step

            current_chunk = ""

        if current_chunk:
            chunks.append(
                {
                    "content": current_chunk.strip(),
                    "page": page_num,
                    "type": chunk_type,
                }
            )

        return chunks


async def process_pdf_document(document_id: str, file_path: str, user_id: str):
    """Background task to process PDF document with multimodal support."""
    db = await get_db()

    try:
        await db.documents.update_one(
            {"id": document_id},
            {"$set": {"status": "processing", "updated_at": datetime.now(timezone.utc).isoformat()}},
        )

        processor = MultimodalPDFProcessor()
        all_chunks, page_count = await processor.process_pdf(file_path)

        if not all_chunks:
            raise ValueError("No content could be extracted from the PDF")

        text_count = len([c for c in all_chunks if c.get("type") == "text"])
        table_count = len([c for c in all_chunks if c.get("type") == "table"])
        image_count = len([c for c in all_chunks if c.get("type") == "image"])
        caption_count = len([c for c in all_chunks if c.get("type") == "caption"])
        layout_count = len([c for c in all_chunks if c.get("type") == "layout"])

        logger.info(
            "Extracted chunks - text=%s table=%s image=%s caption=%s layout=%s",
            text_count,
            table_count,
            image_count,
            caption_count,
            layout_count,
        )

        from services.vector_store import store_document_chunks

        await store_document_chunks(document_id, user_id, all_chunks)

        await db.documents.update_one(
            {"id": document_id},
            {
                "$set": {
                    "status": "completed",
                    "page_count": page_count,
                    "chunk_count": len(all_chunks),
                    "text_chunks": text_count,
                    "table_chunks": table_count,
                    "image_chunks": image_count,
                    "caption_chunks": caption_count,
                    "layout_chunks": layout_count,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            },
        )

        logger.info(
            "Document %s processed successfully: %s chunks from %s pages",
            document_id,
            len(all_chunks),
            page_count,
        )

    except Exception as e:
        logger.error("Error processing document %s: %s", document_id, e)
        await db.documents.update_one(
            {"id": document_id},
            {
                "$set": {
                    "status": "failed",
                    "error_message": str(e),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            },
        )


class PDFProcessor(MultimodalPDFProcessor):
    """Alias for backward compatibility."""

    pass
