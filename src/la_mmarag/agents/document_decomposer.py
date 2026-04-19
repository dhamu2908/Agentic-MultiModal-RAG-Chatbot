"""
Multimodal document decomposer supporting PDF, image, text, and DOCX inputs.
"""

import hashlib
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from loguru import logger
from PIL import Image

from la_mmarag.agents.base import AgentContext, BaseAgent
from la_mmarag.agents.pdf_decomposer import PDFDecomposerAgent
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


class DocumentDecomposerAgent(BaseAgent):
    """Route supported document types through the appropriate decomposition flow."""

    agent_type = AgentType.DOCUMENT_DECOMPOSER
    name = "DocumentDecomposerAgent"

    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".txt": "text",
        ".md": "text",
        ".docx": "docx",
        ".png": "image",
        ".jpg": "image",
        ".jpeg": "image",
        ".webp": "image",
        ".bmp": "image",
        ".tif": "image",
        ".tiff": "image",
    }

    def _initialize(self, **kwargs):
        self.pdf_decomposer = PDFDecomposerAgent(self.settings)

    async def execute(
        self,
        context: AgentContext,
        file_path: Optional[Union[str, Path]] = None,
        file_bytes: Optional[bytes] = None,
        file_name: Optional[str] = None,
        mime_type: Optional[str] = None,
        **kwargs,
    ) -> AgentMessage:
        if file_path:
            path = Path(file_path)
            file_name = file_name or path.name
            file_bytes = file_bytes or path.read_bytes()
        elif not file_bytes:
            raise ValueError("Either file_path or file_bytes must be provided")

        file_name = file_name or "uploaded_document"
        source_type = self._detect_source_type(file_name, mime_type)

        if source_type == "pdf":
            return await self.pdf_decomposer.execute(
                context,
                pdf_path=file_path,
                pdf_bytes=file_bytes,
            )

        doc_id = self._generate_doc_id(file_name)
        logger.info(f"Decomposing {source_type} document: {file_name}")

        if source_type == "text":
            blocks, layout_graph = await self._decompose_text(file_bytes, doc_id)
        elif source_type == "docx":
            blocks, layout_graph = await self._decompose_docx(file_bytes, doc_id)
        elif source_type == "image":
            blocks, layout_graph = await self._decompose_image(file_bytes, doc_id)
        else:
            raise ValueError(f"Unsupported file type: {file_name}")

        confidence = self.pdf_decomposer._calculate_extraction_confidence(blocks)
        result = {
            "doc_id": doc_id,
            "blocks": blocks,
            "layout_graph": layout_graph,
            "source_type": source_type,
            "filename": file_name,
            "stats": {
                "total_blocks": len(blocks),
                "by_type": self.pdf_decomposer._count_by_type(blocks),
                "pages": max((b.page for b in blocks), default=0),
                "source_type": source_type,
                "filename": file_name,
            },
        }

        message = self.create_message(
            content=result,
            modality=Modality.TEXT,
            relevance_score=confidence,
            uncertainty_score=1.0 - confidence,
            metadata={"source_type": source_type, "filename": file_name},
        )
        self.log_execution(context, message)
        return message

    def get_supported_extensions(self) -> List[str]:
        return sorted(self.SUPPORTED_EXTENSIONS.keys())

    def _detect_source_type(self, file_name: str, mime_type: Optional[str]) -> str:
        extension = Path(file_name).suffix.lower()
        if extension in self.SUPPORTED_EXTENSIONS:
            return self.SUPPORTED_EXTENSIONS[extension]

        if mime_type:
            if mime_type == "application/pdf":
                return "pdf"
            if mime_type.startswith("image/"):
                return "image"
            if mime_type in {
                "text/plain",
                "text/markdown",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            }:
                return "docx" if "wordprocessingml" in mime_type else "text"

        raise ValueError(f"Unsupported file type for {file_name}")

    async def _decompose_text(
        self,
        file_bytes: bytes,
        doc_id: str,
    ) -> Tuple[List[ContentBlock], LayoutGraph]:
        text = file_bytes.decode("utf-8", errors="ignore").replace("\r\n", "\n")
        chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

        blocks: List[ContentBlock] = []
        current_section = ""

        for idx, chunk in enumerate(chunks, start=1):
            lines = [line.strip() for line in chunk.splitlines() if line.strip()]
            if not lines:
                continue

            content = "\n".join(lines)
            block_type = self._classify_text_chunk(content)
            section_level = 0
            if block_type == BlockType.HEADING:
                current_section = content
                section_level = 1

            blocks.append(ContentBlock(
                block_id=f"{doc_id}_p1_b{idx}",
                doc_id=doc_id,
                type=block_type,
                content=content,
                page=1,
                section=current_section,
                section_level=section_level,
                confidence=0.9 if block_type == BlockType.PARAGRAPH else 0.8,
                metadata={"source": "text"},
            ))

        return blocks, self._build_linear_layout_graph(doc_id, blocks)

    async def _decompose_docx(
        self,
        file_bytes: bytes,
        doc_id: str,
    ) -> Tuple[List[ContentBlock], LayoutGraph]:
        from docx import Document

        document = Document(io.BytesIO(file_bytes))
        blocks: List[ContentBlock] = []
        current_section = ""
        block_counter = 0

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue

            block_counter += 1
            style_name = (paragraph.style.name if paragraph.style else "").lower()
            block_type = self._classify_docx_paragraph(text, style_name)
            section_level = 0
            if block_type == BlockType.HEADING:
                current_section = text
                section_level = self._extract_docx_heading_level(style_name)

            blocks.append(ContentBlock(
                block_id=f"{doc_id}_p1_b{block_counter}",
                doc_id=doc_id,
                type=block_type,
                content=text,
                page=1,
                section=current_section,
                section_level=section_level,
                confidence=0.9 if block_type == BlockType.PARAGRAPH else 0.8,
                metadata={"source": "docx", "style": style_name},
            ))

        for table_index, table in enumerate(document.tables, start=1):
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            if not rows:
                continue

            headers = rows[0]
            data_rows = rows[1:] if len(rows) > 1 else []
            content = "\n".join(" | ".join(row) for row in rows[:6])
            blocks.append(TableBlock(
                block_id=f"{doc_id}_p1_t{table_index}",
                doc_id=doc_id,
                content=content,
                page=1,
                section=current_section,
                headers=headers,
                rows=data_rows,
                num_rows=len(data_rows),
                num_cols=len(headers),
                confidence=0.85,
                metadata={"source": "docx"},
            ))

        image_hashes = set()
        image_index = 0
        for rel in document.part.rels.values():
            if "image" not in rel.reltype:
                continue

            image_bytes = rel.target_part.blob
            digest = hashlib.md5(image_bytes).hexdigest()
            if digest in image_hashes:
                continue
            image_hashes.add(digest)

            image_index += 1
            image_block = await self._build_image_block(
                image_bytes=image_bytes,
                block_id=f"{doc_id}_p1_i{image_index}",
                doc_id=doc_id,
                page_num=1,
                current_section=current_section,
            )
            blocks.append(image_block)

        return blocks, self._build_linear_layout_graph(doc_id, blocks)

    async def _decompose_image(
        self,
        file_bytes: bytes,
        doc_id: str,
    ) -> Tuple[List[ContentBlock], LayoutGraph]:
        image_block = await self._build_image_block(
            image_bytes=file_bytes,
            block_id=f"{doc_id}_p1_i1",
            doc_id=doc_id,
            page_num=1,
            current_section="",
        )
        blocks = [image_block]
        return blocks, self._build_linear_layout_graph(doc_id, blocks)

    async def _build_image_block(
        self,
        image_bytes: bytes,
        block_id: str,
        doc_id: str,
        page_num: int,
        current_section: str,
    ) -> ContentBlock:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        max_size = self.settings.image_max_size
        if max(pil_image.size) > max_size:
            pil_image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        is_chart = await self.pdf_decomposer._detect_chart(pil_image)
        caption = await self.pdf_decomposer._generate_image_caption(pil_image, is_chart)

        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        png_bytes = buffer.getvalue()
        bbox = BoundingBox(x1=0, y1=0, x2=float(pil_image.width), y2=float(pil_image.height))

        if is_chart:
            return ChartBlock(
                block_id=block_id,
                doc_id=doc_id,
                content=caption,
                raw_content=png_bytes,
                bbox=bbox,
                page=page_num,
                section=current_section,
                width=pil_image.width,
                height=pil_image.height,
                format="png",
                caption=caption,
                confidence=0.8,
                metadata={"source": "image", "is_chart": True},
            )

        return ImageBlock(
            block_id=block_id,
            doc_id=doc_id,
            content=caption,
            raw_content=png_bytes,
            bbox=bbox,
            page=page_num,
            section=current_section,
            width=pil_image.width,
            height=pil_image.height,
            format="png",
            caption=caption,
            confidence=0.85,
            metadata={"source": "image"},
        )

    def _build_linear_layout_graph(
        self,
        doc_id: str,
        blocks: List[ContentBlock],
    ) -> LayoutGraph:
        edges: List[LayoutEdge] = []
        current_section_block: Optional[ContentBlock] = None

        for idx, block in enumerate(blocks):
            if block.type == BlockType.HEADING:
                current_section_block = block
            elif current_section_block is not None:
                edges.append(LayoutEdge(
                    source_id=current_section_block.block_id,
                    target_id=block.block_id,
                    edge_type="section_contains",
                    weight=1.0,
                ))

            if idx > 0:
                edges.append(LayoutEdge(
                    source_id=blocks[idx - 1].block_id,
                    target_id=block.block_id,
                    edge_type="spatial_near",
                    weight=0.9,
                ))

        return LayoutGraph(
            doc_id=doc_id,
            nodes=[block.block_id for block in blocks],
            edges=edges,
            section_tree=self.pdf_decomposer._build_section_tree(blocks),
        )

    def _classify_text_chunk(self, text: str) -> BlockType:
        stripped = text.strip()
        if len(stripped) < 120 and (stripped.isupper() or stripped.istitle()):
            return BlockType.HEADING
        if stripped.startswith(("- ", "* ", "• ")):
            return BlockType.LIST
        return BlockType.PARAGRAPH

    def _classify_docx_paragraph(self, text: str, style_name: str) -> BlockType:
        if "heading" in style_name:
            return BlockType.HEADING
        if "list" in style_name:
            return BlockType.LIST
        return self._classify_text_chunk(text)

    def _extract_docx_heading_level(self, style_name: str) -> int:
        for token in style_name.split():
            if token.isdigit():
                return int(token)
        return 1

    def _generate_doc_id(self, filename: str) -> str:
        return self.pdf_decomposer._generate_doc_id(filename)
