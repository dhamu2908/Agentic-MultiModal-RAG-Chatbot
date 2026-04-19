"""
PDF Decomposer Agent: Layout-aware PDF parsing and block extraction.
"""

import hashlib
import io
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from loguru import logger
import fitz  # PyMuPDF
from PIL import Image

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional dependency in some environments
    pytesseract = None

from la_mmarag.agents.base import BaseAgent, AgentContext
from la_mmarag.config import Settings
from la_mmarag.models import (
    AgentMessage,
    AgentType,
    BlockType,
    BoundingBox,
    ChartBlock,
    ContentBlock,
    ImageBlock,
    LayoutEdge,
    LayoutGraph,
    Modality,
    TableBlock,
)
from la_mmarag.llm import get_ollama_client


class PDFDecomposerAgent(BaseAgent):
    """
    Layout-Aware PDF Decomposer Agent.
    
    Responsibilities:
    - Parse PDF using layout-aware parsing
    - Detect block types (paragraph, heading, table, image, chart, equation, caption)
    - Extract bounding boxes and page numbers
    - Preserve section hierarchy
    - Detect cross-references
    - Construct layout graph
    """
    
    agent_type = AgentType.PDF_DECOMPOSER
    name = "PDFDecomposerAgent"
    
    # Block type detection patterns
    HEADING_PATTERNS = [
        r"^(?:chapter|section|\d+\.|\d+\.\d+)",
        r"^[A-Z][A-Z\s]+$",  # All caps
        r"^(?:abstract|introduction|conclusion|references|appendix)",
    ]
    
    CAPTION_PATTERNS = [
        r"^(?:figure|fig\.?|table|tab\.?)\s*\d+",
        r"^(?:image|chart|diagram)\s*\d+",
    ]

    REFERENCE_PATTERN = re.compile(
        r"\b(figure|fig\.?|table|tab\.?|chart|graph|diagram|image|caption)\s*([0-9]{1,3}[a-z]?)\b",
        re.IGNORECASE,
    )

    VISUAL_KEYWORDS = {
        "figure", "fig", "image", "diagram", "flowchart", "chart", "graph", "plot", "illustration", "visual",
    }
    TABLE_KEYWORDS = {"table", "tabular", "row", "rows", "column", "columns", "matrix"}
    CAPTION_KEYWORDS = {"caption", "legend", "label"}
    LAYOUT_KEYWORDS = {"layout", "left", "right", "top", "bottom", "center", "above", "below", "position"}
    
    EQUATION_PATTERNS = [
        r"^\s*\$.*\$\s*$",  # LaTeX inline
        r"^\s*\\begin\{equation\}",
        r"^[a-zA-Z]\s*=\s*",  # Simple equations
    ]
    
    def _initialize(self, **kwargs):
        """Initialize PDF decomposer."""
        self.ollama = get_ollama_client(self.settings)
        self._layout_detector = None
        self.ocr_enabled = bool(self.settings.enable_tesseract_ocr)
        self.ocr_min_chars = max(1, int(self.settings.ocr_min_chars))
        self.ocr_full_page_text_threshold = max(0, int(self.settings.ocr_full_page_text_threshold))
        self.ocr_render_dpi = max(72, int(self.settings.ocr_render_dpi))
        self.min_image_size = max(1, int(self.settings.min_image_size))
        self.max_vision_images_per_page = max(1, int(self.settings.max_vision_images_per_page))
        self.tesseract_available = self._setup_tesseract()

    def _setup_tesseract(self) -> bool:
        """Configure and validate Tesseract availability."""
        if not self.ocr_enabled:
            return False
        if pytesseract is None:
            logger.warning("pytesseract not installed; Tesseract OCR disabled.")
            return False

        tesseract_cmd = (self.settings.tesseract_cmd or os.environ.get("TESSERACT_CMD") or "").strip()
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            logger.warning(
                "Tesseract OCR enabled but binary is unavailable. Set settings.tesseract_cmd or TESSERACT_CMD."
            )
            return False

    def _normalize_ref_label(self, label: str) -> str:
        cleaned = (label or "").lower().replace(".", "")
        if cleaned == "fig":
            return "figure"
        if cleaned == "tab":
            return "table"
        return cleaned

    def _extract_reference_tokens(self, text: str) -> List[str]:
        refs = set()
        if not text:
            return []

        for match in self.REFERENCE_PATTERN.finditer(text):
            label = self._normalize_ref_label(match.group(1))
            number = match.group(2).lower()
            refs.add(f"{label} {number}")

        return sorted(refs)

    def _infer_content_types(self, content: str, block_type: BlockType, explicit: Optional[List[str]] = None) -> List[str]:
        content_lower = (content or "").lower()
        inferred = set((explicit or []))

        if block_type == BlockType.TABLE:
            inferred.add("table")
        elif block_type in {BlockType.IMAGE, BlockType.CHART}:
            inferred.update({"image", "figure"})
        elif block_type == BlockType.CAPTION:
            inferred.add("caption")
        else:
            inferred.add("text")

        if any(term in content_lower for term in self.VISUAL_KEYWORDS):
            inferred.update({"image", "figure"})
        if any(term in content_lower for term in self.TABLE_KEYWORDS):
            inferred.add("table")
        if any(term in content_lower for term in self.CAPTION_KEYWORDS):
            inferred.add("caption")
        if any(term in content_lower for term in self.LAYOUT_KEYWORDS):
            inferred.add("layout")

        if not inferred:
            inferred.add("text")

        return sorted(inferred)

    def _build_retrieval_hints(self, block_type: BlockType, refs: List[str], content_types: List[str]) -> List[str]:
        hints: List[str] = []

        if block_type == BlockType.TABLE or "table" in content_types:
            hints.extend(["table", "tabular", "rows", "columns"])
        if block_type in {BlockType.IMAGE, BlockType.CHART} or bool({"image", "figure"}.intersection(content_types)):
            hints.extend(["figure", "image", "diagram", "chart", "graph", "visual"])
        if block_type == BlockType.CAPTION or "caption" in content_types:
            hints.extend(["caption", "legend", "label"])
        if "layout" in content_types:
            hints.extend(["layout", "left", "right", "top", "bottom", "position"])

        hints.extend(refs)
        return sorted({hint for hint in hints if hint})

    def _annotate_block_metadata(self, block: ContentBlock) -> ContentBlock:
        metadata = dict(block.metadata or {})
        refs = set(self._extract_reference_tokens(block.content or ""))

        existing_refs = metadata.get("reference_tokens", [])
        if isinstance(existing_refs, list):
            refs.update(str(v).strip().lower() for v in existing_refs if str(v).strip())

        content_types = self._infer_content_types(
            content=block.content or "",
            block_type=block.type,
            explicit=metadata.get("content_types") if isinstance(metadata.get("content_types"), list) else None,
        )
        hints = self._build_retrieval_hints(block.type, sorted(refs), content_types)

        metadata["reference_tokens"] = sorted(refs)
        metadata["content_types"] = content_types
        metadata["chunk_label"] = block.type.value
        metadata["retrieval_hints"] = hints

        block.metadata = metadata
        return block
        
    # ==================== MAIN EXECUTION ====================
    
    async def execute(
        self,
        context: AgentContext,
        pdf_path: Optional[Union[str, Path]] = None,
        pdf_bytes: Optional[bytes] = None,
        **kwargs,
    ) -> AgentMessage:
        """
        Decompose a PDF into structured blocks.
        
        Args:
            context: Agent context
            pdf_path: Path to PDF file
            pdf_bytes: PDF content as bytes
        
        Returns:
            AgentMessage with blocks and layout graph
        """
        if pdf_path:
            pdf_path = Path(pdf_path)
            pdf_bytes = pdf_path.read_bytes()
            doc_id = self._generate_doc_id(pdf_path.name)
        elif pdf_bytes:
            doc_id = self._generate_doc_id("uploaded_pdf")
        else:
            raise ValueError("Either pdf_path or pdf_bytes must be provided")
        
        logger.info(f"Decomposing PDF: {doc_id}")
        
        # Parse PDF
        blocks, layout_graph = await self._decompose_pdf(pdf_bytes, doc_id)
        
        # Calculate confidence
        confidence = self._calculate_extraction_confidence(blocks)
        
        result = {
            "doc_id": doc_id,
            "blocks": blocks,
            "layout_graph": layout_graph,
            "stats": {
                "total_blocks": len(blocks),
                "by_type": self._count_by_type(blocks),
                "pages": max((b.page for b in blocks), default=0),
            },
        }
        
        message = self.create_message(
            content=result,
            modality=Modality.TEXT,
            relevance_score=confidence,
            uncertainty_score=1.0 - confidence,
        )
        
        self.log_execution(context, message)
        return message
    
    # ==================== PDF PARSING ====================
    
    async def _decompose_pdf(
        self,
        pdf_bytes: bytes,
        doc_id: str,
    ) -> Tuple[List[ContentBlock], LayoutGraph]:
        """
        Main decomposition pipeline.
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        
        blocks: List[ContentBlock] = []
        layout_edges: List[LayoutEdge] = []
        
        current_section = ""
        section_level = 0
        page_sections: Dict[int, str] = {}
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_blocks = await self._extract_page_blocks(
                page,
                page_num + 1,  # 1-indexed
                doc_id,
                current_section,
                section_level,
            )
            
            # Update section tracking
            for block in page_blocks:
                if block.type == BlockType.HEADING:
                    current_section = block.content
                    section_level = block.section_level
                    page_sections[page_num + 1] = current_section
            
            blocks.extend(page_blocks)
            
            # Build layout edges for this page
            page_edges = self._build_page_edges(page_blocks)
            layout_edges.extend(page_edges)
        
        doc.close()
        
        # Build cross-reference edges
        cross_ref_edges = self._detect_cross_references(blocks)
        layout_edges.extend(cross_ref_edges)
        
        # Construct layout graph
        layout_graph = LayoutGraph(
            doc_id=doc_id,
            nodes=[b.block_id for b in blocks],
            edges=layout_edges,
            section_tree=self._build_section_tree(blocks),
        )
        
        return blocks, layout_graph
    
    async def _extract_page_blocks(
        self,
        page: fitz.Page,
        page_num: int,
        doc_id: str,
        current_section: str,
        section_level: int,
    ) -> List[ContentBlock]:
        """Extract blocks from a single page."""
        blocks = []
        block_counter = 0
        extracted_image_blocks = 0
        extracted_text_chars = 0
        
        # Extract text blocks with layout
        text_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        
        for block in text_dict.get("blocks", []):
            block_counter += 1
            block_id = f"{doc_id}_p{page_num}_b{block_counter}"
            
            if block["type"] == 0:  # Text block
                text_block = self._process_text_block(
                    block, block_id, doc_id, page_num,
                    current_section, section_level
                )
                if text_block:
                    blocks.append(text_block)
                    extracted_text_chars += len((text_block.content or "").strip())
                    # Update section if heading
                    if text_block.type == BlockType.HEADING:
                        current_section = text_block.content
                        section_level = text_block.section_level
            
            elif block["type"] == 1:  # Image block
                if extracted_image_blocks >= self.max_vision_images_per_page:
                    continue
                image_block = await self._process_image_block(
                    page, block, block_id, doc_id, page_num, current_section
                )
                if image_block:
                    blocks.append(image_block)
                    extracted_image_blocks += 1
        
        # Extract tables
        table_blocks = await self._extract_tables(
            page, page_num, doc_id, current_section, block_counter
        )
        blocks.extend(table_blocks)

        # Fallback for image-only/scanned PDFs: text dict sometimes omits type-1 image blocks.
        if extracted_image_blocks == 0:
            fallback_images = await self._extract_page_images_fallback(
                page=page,
                page_num=page_num,
                doc_id=doc_id,
                current_section=current_section,
                start_index=block_counter,
            )
            blocks.extend(fallback_images)

        # Scanned/low-text fallback: run full-page OCR when native extraction is sparse.
        if extracted_text_chars < self.ocr_full_page_text_threshold:
            ocr_block = await self._extract_full_page_ocr_block(
                page=page,
                page_num=page_num,
                doc_id=doc_id,
                current_section=current_section,
            )
            if ocr_block is not None:
                blocks.append(ocr_block)
        
        return blocks

    async def _extract_full_page_ocr_block(
        self,
        page: fitz.Page,
        page_num: int,
        doc_id: str,
        current_section: str,
    ) -> Optional[ContentBlock]:
        """Apply OCR to an entire page for scanned/image-based PDFs."""
        if not self.tesseract_available or pytesseract is None:
            return None

        try:
            scale = self.ocr_render_dpi / 72
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            image = Image.open(io.BytesIO(pix.tobytes("png")))
            if image.mode != "RGB":
                image = image.convert("RGB")

            ocr_text = pytesseract.image_to_string(image, lang="eng").strip()
            min_chars_required = max(12, min(self.ocr_min_chars, 40))
            if len(ocr_text) < min_chars_required:
                return None

            bbox = BoundingBox(
                x1=page.rect.x0,
                y1=page.rect.y0,
                x2=page.rect.x1,
                y2=page.rect.y1,
            )

            return ContentBlock(
                block_id=f"{doc_id}_p{page_num}_ocr",
                doc_id=doc_id,
                type=BlockType.PARAGRAPH,
                content=f"[OCR from scanned page {page_num}]\n{ocr_text}",
                bbox=bbox,
                page=page_num,
                section=current_section,
                section_level=0,
                confidence=0.72,
                metadata={
                    "source": "full_page_ocr",
                    "ocr_engine": "tesseract",
                    "chars": len(ocr_text),
                    "dpi": self.ocr_render_dpi,
                },
            )
        except Exception as e:
            logger.warning(f"Full-page OCR failed on page {page_num}: {e}")
            return None

    async def _extract_page_images_fallback(
        self,
        page: fitz.Page,
        page_num: int,
        doc_id: str,
        current_section: str,
        start_index: int,
    ) -> List[ContentBlock]:
        """Extract embedded images directly from page resources when layout blocks miss them."""
        images: List[ContentBlock] = []
        seen_xrefs = set()

        for idx, image_info in enumerate(page.get_images(full=True), start=1):
            if len(images) >= self.max_vision_images_per_page:
                break
            xref = image_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            rects = page.get_image_rects(xref)
            if rects:
                rect = rects[0]
                bbox = [rect.x0, rect.y0, rect.x1, rect.y1]
            else:
                # If no placement rectangle is available, use full-page bounds.
                bbox = [page.rect.x0, page.rect.y0, page.rect.x1, page.rect.y1]

            block = {
                "bbox": bbox,
                "image": xref,
            }
            block_id = f"{doc_id}_p{page_num}_ib{start_index + idx}"
            image_block = await self._process_image_block(
                page=page,
                block=block,
                block_id=block_id,
                doc_id=doc_id,
                page_num=page_num,
                current_section=current_section,
            )
            if image_block is not None:
                images.append(image_block)

        if images:
            logger.info(f"Fallback image extraction recovered {len(images)} image blocks on page {page_num}")

        return images
    
    def _process_text_block(
        self,
        block: Dict,
        block_id: str,
        doc_id: str,
        page_num: int,
        current_section: str,
        section_level: int,
    ) -> Optional[ContentBlock]:
        """Process a text block and determine its type."""
        # Extract text from lines
        text_parts = []
        font_sizes = []
        
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text_parts.append(span.get("text", ""))
                font_sizes.append(span.get("size", 12))
        
        text = " ".join(text_parts).strip()
        if not text:
            return None
        
        # Calculate average font size
        avg_font_size = sum(font_sizes) / len(font_sizes) if font_sizes else 12
        
        # Determine block type
        block_type = self._classify_text_block(text, avg_font_size)
        
        # Calculate section level for headings
        new_section_level = section_level
        if block_type == BlockType.HEADING:
            new_section_level = self._determine_heading_level(text, avg_font_size)
        
        # Extract bounding box
        bbox = BoundingBox(
            x1=block["bbox"][0],
            y1=block["bbox"][1],
            x2=block["bbox"][2],
            y2=block["bbox"][3],
        )
        
        block_obj = ContentBlock(
            block_id=block_id,
            doc_id=doc_id,
            type=block_type,
            content=text,
            bbox=bbox,
            page=page_num,
            section=current_section,
            section_level=new_section_level,
            confidence=0.9 if block_type == BlockType.PARAGRAPH else 0.8,
            metadata={
                "font_size": avg_font_size,
                "line_count": len(block.get("lines", [])),
            },
        )
        return self._annotate_block_metadata(block_obj)
    
    def _classify_text_block(
        self,
        text: str,
        font_size: float,
    ) -> BlockType:
        """Classify text block type based on content and formatting."""
        text_lower = text.lower().strip()
        
        # Check for caption
        for pattern in self.CAPTION_PATTERNS:
            if re.match(pattern, text_lower, re.IGNORECASE):
                return BlockType.CAPTION
        
        # Check for equation
        for pattern in self.EQUATION_PATTERNS:
            if re.match(pattern, text, re.IGNORECASE):
                return BlockType.EQUATION
        
        # Check for heading (larger font or pattern match)
        if font_size > 14:
            return BlockType.HEADING
        
        for pattern in self.HEADING_PATTERNS:
            if re.match(pattern, text_lower, re.IGNORECASE):
                return BlockType.HEADING
        
        # Check for list
        if re.match(r"^[\•\-\*\d+\.]\s+", text):
            return BlockType.LIST
        
        return BlockType.PARAGRAPH
    
    def _determine_heading_level(
        self,
        text: str,
        font_size: float,
    ) -> int:
        """Determine heading level (1=main, 2=sub, etc.)."""
        # Check for numbered heading
        if re.match(r"^\d+\.\d+\.\d+", text):
            return 3
        elif re.match(r"^\d+\.\d+", text):
            return 2
        elif re.match(r"^\d+\.", text):
            return 1
        
        # Based on font size
        if font_size > 18:
            return 1
        elif font_size > 14:
            return 2
        else:
            return 3
    
    async def _process_image_block(
        self,
        page: fitz.Page,
        block: Dict,
        block_id: str,
        doc_id: str,
        page_num: int,
        current_section: str,
    ) -> Optional[ImageBlock]:
        """Process an image block."""
        try:
            bbox = BoundingBox(
                x1=block["bbox"][0],
                y1=block["bbox"][1],
                x2=block["bbox"][2],
                y2=block["bbox"][3],
            )
            
            # Extract image
            xref = block.get("image")
            if xref:
                image_dict = page.parent.extract_image(xref)
                image_bytes = image_dict.get("image") if image_dict else None
                if image_bytes:
                    pil_image = Image.open(io.BytesIO(image_bytes))
                else:
                    pix = fitz.Pixmap(page.parent, xref)
                    if pix.n - pix.alpha > 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    pil_image = Image.open(io.BytesIO(pix.tobytes("png")))
            else:
                # Try to extract image from the region
                clip = fitz.Rect(bbox.x1, bbox.y1, bbox.x2, bbox.y2)
                pix = page.get_pixmap(clip=clip, dpi=150)
                pil_image = Image.open(io.BytesIO(pix.tobytes("png")))

            if pil_image.mode != "RGB":
                pil_image = pil_image.convert("RGB")

            if pil_image.width < self.min_image_size or pil_image.height < self.min_image_size:
                return None

            # Preserve a high-resolution copy for OCR; downsampling harms text extraction quality.
            ocr_image = pil_image.copy()

            # Resize only the vision-analysis copy for memory efficiency.
            max_size = self.settings.image_max_size
            vision_image = pil_image
            if max(vision_image.size) > max_size:
                vision_image = vision_image.copy()
                vision_image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

            # Determine if chart
            is_chart = await self._detect_chart(vision_image)

            # Generate caption using vision model
            caption = await self._generate_image_caption(vision_image, is_chart)
            extracted_text = await self._extract_image_text(ocr_image)

            # OCR-rich document scans (certificates/marksheets) should be treated as images, not charts.
            if self._looks_like_document_scan(extracted_text, caption):
                is_chart = False

            if extracted_text and len(extracted_text) >= 120:
                combined_content = (
                    f"[OCR Extracted]\n{extracted_text}\n\n"
                    f"[Vision Summary - unverified]\n{caption[:320]}"
                )
            elif extracted_text:
                combined_content = f"{caption}\n\nExtracted text: {extracted_text}"
            else:
                combined_content = caption
            
            # Save image bytes
            buffer = io.BytesIO()
            pil_image.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()
            
            refs = self._extract_reference_tokens(combined_content)
            base_metadata = {"is_chart": is_chart, "has_extracted_text": bool(extracted_text), "reference_tokens": refs}

            if is_chart:
                block_obj = ChartBlock(
                    block_id=block_id,
                    doc_id=doc_id,
                    content=combined_content,
                    raw_content=image_bytes,
                    bbox=bbox,
                    page=page_num,
                    section=current_section,
                    width=pil_image.width,
                    height=pil_image.height,
                    format="png",
                    caption=caption,
                    confidence=0.75,
                    metadata=base_metadata,
                )
                return self._annotate_block_metadata(block_obj)
            else:
                block_obj = ImageBlock(
                    block_id=block_id,
                    doc_id=doc_id,
                    content=combined_content,
                    raw_content=image_bytes,
                    bbox=bbox,
                    page=page_num,
                    section=current_section,
                    width=pil_image.width,
                    height=pil_image.height,
                    format="png",
                    caption=caption,
                    confidence=0.8,
                    metadata=base_metadata,
                )
                return self._annotate_block_metadata(block_obj)
        
        except Exception as e:
            logger.warning(f"Failed to process image block {block_id}: {e}")
            return None

    def _looks_like_document_scan(self, extracted_text: str, caption: str) -> bool:
        """Heuristic to distinguish scanned documents from charts/plots."""
        haystack = f"{extracted_text or ''} {caption or ''}".lower()
        if not haystack.strip():
            return False

        doc_terms = {
            "board", "certificate", "intermediate", "education", "registered", "name",
            "father", "mother", "subject", "marks", "grade", "cgpa", "college", "public examination",
        }
        chart_terms = {
            "x-axis", "y-axis", "bar chart", "line chart", "pie chart", "legend", "trend", "histogram",
        }

        doc_hits = sum(1 for term in doc_terms if term in haystack)
        chart_hits = sum(1 for term in chart_terms if term in haystack)

        return doc_hits >= 2 and doc_hits >= chart_hits

    async def _extract_image_text(self, image: Image.Image) -> str:
        """Extract visible text from image using Tesseract, with vision fallback."""
        if self.tesseract_available and pytesseract is not None:
            try:
                candidates: List[Image.Image] = [image]

                gray = image.convert("L")
                boosted = gray.point(lambda x: 255 if x > 165 else 0, mode="1").convert("RGB")
                candidates.append(boosted)

                upscaled = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
                candidates.append(upscaled)

                best_text = ""
                for candidate in candidates:
                    text = pytesseract.image_to_string(candidate, lang="eng").strip()
                    text = re.sub(r"\s+", " ", text)
                    if len(text) > len(best_text):
                        best_text = text

                if len(best_text) >= max(12, min(self.ocr_min_chars, 40)):
                    return best_text[:2500]
            except Exception as e:
                logger.warning(f"Tesseract image OCR failed: {e}")

        try:
            prompt = (
                "Extract all clearly visible text from this image. "
                "Return only extracted text lines in reading order. "
                "Preserve names, marks/scores, percentages, and table-like values exactly when visible. "
                "Do not infer missing values. If no readable text is present, return exactly: NONE"
            )
            text = await self.ollama.analyze_image(image, prompt)
            cleaned = (text or "").strip()
            if not cleaned or cleaned.upper() == "NONE":
                return ""
            cleaned = re.sub(r"\s+", " ", cleaned)
            return cleaned[:2000]
        except Exception as e:
            logger.warning(f"Image text extraction failed: {e}")
            return ""
    
    async def _detect_chart(self, image: Image.Image) -> bool:
        """Detect if image is a chart/graph."""
        try:
            response = await self.ollama.analyze_image(
                image,
                prompt="Is this image a chart, graph, or data visualization? Answer only 'yes' or 'no'.",
            )
            return "yes" in response.lower()
        except Exception:
            # Fallback: check for typical chart characteristics
            return False
    
    async def _generate_image_caption(
        self,
        image: Image.Image,
        is_chart: bool = False,
    ) -> str:
        """Generate dense, retrieval-friendly image captions using the vision model."""
        try:
            if is_chart:
                prompt = (
                    "Analyze this chart/graph and extract as much grounded detail as possible. "
                    "Include chart type, labels, legends, numeric values, key trends, and the main takeaway. "
                    "If any figure/table number is visible, include it exactly."
                )
            else:
                prompt = (
                    "Analyze this document image and extract all useful facts. Include:\n"
                    "1) document type and purpose\n"
                    "2) all visible names, labels, subjects, headings, and identifiers\n"
                    "3) all visible numbers, scores/marks, grades, percentages, and totals\n"
                    "4) if content is tabular, summarize rows/columns with exact values when readable\n"
                    "5) concise interpretation without inventing missing values"
                )

            caption = await self.ollama.analyze_image(image, prompt)
            cleaned = (caption or "").strip()
            if not cleaned:
                return "Image content"
            return cleaned[:900]
        except Exception as e:
            logger.warning(f"Caption generation failed: {e}")
            return "Image content"
    
    async def _extract_tables(
        self,
        page: fitz.Page,
        page_num: int,
        doc_id: str,
        current_section: str,
        block_counter: int,
    ) -> List[TableBlock]:
        """Extract tables from page."""
        tables = []
        
        try:
            # Use PyMuPDF's table finder
            tab_finder = page.find_tables()
            
            for idx, table in enumerate(tab_finder.tables):
                block_counter += 1
                block_id = f"{doc_id}_p{page_num}_t{idx + 1}"
                
                # Extract table structure
                data = table.extract()
                if not data:
                    continue
                
                headers = data[0] if data else []
                rows = data[1:] if len(data) > 1 else []
                
                table_markdown = self._table_to_markdown(headers=headers, rows=rows)
                if not table_markdown.strip():
                    continue

                content = (
                    f"[Table on Page {page_num}, Table {idx + 1}]\n"
                    "[Type Hints]: table tabular rows columns matrix\n"
                    f"{table_markdown}"
                )
                refs = self._extract_reference_tokens(content)
                
                bbox = BoundingBox(
                    x1=table.bbox[0],
                    y1=table.bbox[1],
                    x2=table.bbox[2],
                    y2=table.bbox[3],
                )
                
                block_obj = TableBlock(
                    block_id=block_id,
                    doc_id=doc_id,
                    content=content,
                    bbox=bbox,
                    page=page_num,
                    section=current_section,
                    headers=[str(h) for h in headers],
                    rows=[[str(c) for c in row] for row in rows],
                    num_rows=len(rows),
                    num_cols=len(headers),
                    confidence=0.85,
                    metadata={"extraction_method": "pymupdf", "reference_tokens": refs},
                )
                tables.append(self._annotate_block_metadata(block_obj))
        
        except Exception as e:
            logger.warning(f"Table extraction failed on page {page_num}: {e}")
        
        return tables

    def _table_to_markdown(self, headers: List[Any], rows: List[List[Any]]) -> str:
        """Convert extracted table into markdown for better retrieval and reasoning."""
        normalized_headers = [str(h).strip() if h is not None else "" for h in headers]
        if not any(normalized_headers):
            normalized_headers = [f"Column {idx + 1}" for idx in range(max(len(headers), 1))]

        normalized_rows = []
        for row in rows:
            if row is None:
                continue
            normalized_rows.append([str(cell).strip() if cell is not None else "" for cell in row])

        max_cols = max([len(normalized_headers)] + [len(row) for row in normalized_rows] or [1])
        normalized_headers = (normalized_headers + [""] * max(0, max_cols - len(normalized_headers)))[:max_cols]

        padded_rows = []
        for row in normalized_rows:
            padded_rows.append((row + [""] * max(0, max_cols - len(row)))[:max_cols])

        lines = [f"| {' | '.join(normalized_headers)} |", f"| {' | '.join(['---' for _ in normalized_headers])} |"]
        for row in padded_rows[:12]:
            lines.append(f"| {' | '.join(row)} |")

        return "\n".join(lines)
    
    # ==================== LAYOUT GRAPH ====================
    
    def _build_page_edges(
        self,
        blocks: List[ContentBlock],
    ) -> List[LayoutEdge]:
        """Build layout edges for blocks on a page."""
        edges = []
        
        # Sort by vertical position
        sorted_blocks = sorted(blocks, key=lambda b: b.bbox.y1 if b.bbox else 0)
        
        current_section_block = None
        
        for i, block in enumerate(sorted_blocks):
            # Section containment
            if block.type == BlockType.HEADING:
                current_section_block = block
            elif current_section_block:
                edges.append(LayoutEdge(
                    source_id=current_section_block.block_id,
                    target_id=block.block_id,
                    edge_type="section_contains",
                    weight=1.0,
                ))
            
            # Caption-figure association
            if block.type == BlockType.CAPTION:
                # Find nearest image/table above
                for j in range(i - 1, -1, -1):
                    prev_block = sorted_blocks[j]
                    if prev_block.type in [BlockType.IMAGE, BlockType.CHART, BlockType.TABLE]:
                        edges.append(LayoutEdge(
                            source_id=prev_block.block_id,
                            target_id=block.block_id,
                            edge_type="caption_of",
                            weight=1.0,
                        ))
                        break
            
            # Spatial proximity
            if i > 0:
                prev_block = sorted_blocks[i - 1]
                if block.bbox and prev_block.bbox:
                    distance = block.bbox.y1 - prev_block.bbox.y2
                    if distance < 50:  # Close proximity
                        edges.append(LayoutEdge(
                            source_id=prev_block.block_id,
                            target_id=block.block_id,
                            edge_type="spatial_near",
                            weight=1.0 / (1.0 + distance),
                        ))
        
        return edges
    
    def _detect_cross_references(
        self,
        blocks: List[ContentBlock],
    ) -> List[LayoutEdge]:
        """Detect cross-references in text (e.g., 'see Figure 3')."""
        edges = []
        
        # Build index of figures/tables
        figure_index: Dict[str, str] = {}
        table_index: Dict[str, str] = {}
        
        for block in blocks:
            if block.type in [BlockType.IMAGE, BlockType.CHART]:
                # Try to extract figure number from nearby caption
                for ref_id in block.referenced_by:
                    pass  # Will be populated later
                # Use block content or caption pattern
                match = re.search(r"(?:figure|fig\.?)\s*(\d+)", block.content, re.I)
                if match:
                    figure_index[match.group(1)] = block.block_id
            elif block.type == BlockType.TABLE:
                match = re.search(r"(?:table|tab\.?)\s*(\d+)", block.content, re.I)
                if match:
                    table_index[match.group(1)] = block.block_id
        
        # Find references in text blocks
        ref_pattern = r"(?:see\s+)?(?:figure|fig\.?|table|tab\.?)\s*(\d+)"
        
        for block in blocks:
            if block.type == BlockType.PARAGRAPH:
                matches = re.finditer(ref_pattern, block.content, re.I)
                for match in matches:
                    ref_num = match.group(1)
                    ref_type = match.group(0).lower()
                    
                    target_id = None
                    if "fig" in ref_type and ref_num in figure_index:
                        target_id = figure_index[ref_num]
                    elif "tab" in ref_type and ref_num in table_index:
                        target_id = table_index[ref_num]
                    
                    if target_id:
                        edges.append(LayoutEdge(
                            source_id=block.block_id,
                            target_id=target_id,
                            edge_type="references",
                            weight=0.9,
                        ))
                        block.references.append(target_id)
        
        return edges
    
    def _build_section_tree(
        self,
        blocks: List[ContentBlock],
    ) -> Dict[str, List[str]]:
        """Build section hierarchy tree."""
        tree: Dict[str, List[str]] = {}
        current_sections: Dict[int, str] = {}
        
        for block in blocks:
            if block.type == BlockType.HEADING:
                level = block.section_level
                current_sections[level] = block.block_id
                
                # Clear deeper levels
                for l in list(current_sections.keys()):
                    if l > level:
                        del current_sections[l]
                
                # Add to parent
                if level > 1 and (level - 1) in current_sections:
                    parent_id = current_sections[level - 1]
                    if parent_id not in tree:
                        tree[parent_id] = []
                    tree[parent_id].append(block.block_id)
        
        return tree
    
    # ==================== UTILITIES ====================
    
    def _generate_doc_id(self, filename: str) -> str:
        """Generate a unique document ID."""
        import time
        hash_input = f"{filename}_{time.time()}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]
    
    def _calculate_extraction_confidence(
        self,
        blocks: List[ContentBlock],
    ) -> float:
        """Calculate overall extraction confidence."""
        if not blocks:
            return 0.0
        
        confidences = [b.confidence for b in blocks]
        return sum(confidences) / len(confidences)
    
    def _count_by_type(
        self,
        blocks: List[ContentBlock],
    ) -> Dict[str, int]:
        """Count blocks by type."""
        counts: Dict[str, int] = {}
        for block in blocks:
            block_type = block.type.value
            counts[block_type] = counts.get(block_type, 0) + 1
        return counts
