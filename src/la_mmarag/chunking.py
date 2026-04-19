"""
Semantic Chunking Module for Layout-Aware Document Processing.

Implements dynamic chunking that respects:
- Section boundaries and headers
- Natural paragraph breaks
- Semantic coherence
- Optimal chunk sizes for embedding models
"""

import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger

from la_mmarag.models import ContentBlock, BlockType


@dataclass
class ChunkConfig:
    """Configuration for semantic chunking."""
    min_chunk_size: int = 100  # Minimum chars per chunk
    max_chunk_size: int = 1500  # Maximum chars per chunk (optimal for most embedding models)
    overlap_size: int = 100  # Overlap between chunks for context continuity
    preserve_sections: bool = True  # Keep content within same section
    include_header_context: bool = True  # Prepend section header to chunks
    sentence_boundary_preference: bool = True  # Try to break at sentence boundaries


@dataclass
class SemanticChunk:
    """A semantically coherent chunk of content."""
    chunk_id: str
    doc_id: str
    content: str
    section_header: Optional[str] = None
    section_path: List[str] = field(default_factory=list)  # Full section hierarchy
    page_start: int = 1
    page_end: int = 1
    source_block_ids: List[str] = field(default_factory=list)
    modality: str = "text"
    metadata: Dict = field(default_factory=dict)


class SemanticChunker:
    """
    Dynamic semantic chunker that respects document structure.
    
    Key features:
    - Groups content by section headers
    - Merges small blocks to maintain context
    - Splits large blocks at natural boundaries
    - Preserves section hierarchy in chunk metadata
    """
    
    def __init__(self, config: Optional[ChunkConfig] = None):
        self.config = config or ChunkConfig()
        
    def chunk_document(
        self,
        blocks: List[ContentBlock],
        doc_id: str,
    ) -> Tuple[List[ContentBlock], Dict[str, str]]:
        """
        Apply semantic chunking to document blocks.
        
        Args:
            blocks: List of content blocks from PDF decomposer
            doc_id: Document identifier
            
        Returns:
            Tuple of (chunked blocks, section_map)
        """
        if not blocks:
            return [], {}
        
        logger.info(f"Semantic chunking {len(blocks)} blocks for {doc_id}")
        
        # Step 1: Build section hierarchy
        sections = self._build_section_hierarchy(blocks)
        
        # Step 2: Group blocks by section
        section_groups = self._group_by_section(blocks, sections)
        
        # Step 3: Create semantic chunks for each section
        chunked_blocks = []
        section_map = {}
        chunk_counter = 0
        
        for section_path, section_blocks in section_groups.items():
            section_header = section_path.split(" > ")[-1] if section_path else None
            
            # Chunk the section content
            section_chunks = self._chunk_section(
                section_blocks,
                section_header,
                section_path,
                doc_id,
                chunk_counter,
            )
            
            for chunk in section_chunks:
                section_map[chunk.block_id] = section_path
                chunk_counter += 1
            
            chunked_blocks.extend(section_chunks)
        
        logger.info(f"Created {len(chunked_blocks)} semantic chunks from {len(blocks)} blocks")
        return chunked_blocks, section_map
    
    def _build_section_hierarchy(self, blocks: List[ContentBlock]) -> Dict[str, int]:
        """Build a mapping of section headers to their levels."""
        sections = {}
        
        for block in blocks:
            if block.type == BlockType.HEADING:
                level = block.section_level or 1
                sections[block.content.strip()] = level
        
        return sections
    
    def _group_by_section(
        self,
        blocks: List[ContentBlock],
        sections: Dict[str, int],
    ) -> Dict[str, List[ContentBlock]]:
        """Group blocks by their containing section."""
        groups: Dict[str, List[ContentBlock]] = {}
        current_section_path = []
        current_section_key = "Document Root"
        
        for block in blocks:
            if block.type == BlockType.HEADING:
                # Update section hierarchy
                level = block.section_level or 1
                header_text = block.content.strip()
                
                # Trim hierarchy to current level
                while len(current_section_path) >= level:
                    current_section_path.pop()
                
                current_section_path.append(header_text)
                current_section_key = " > ".join(current_section_path)
            
            # Add block to current section
            if current_section_key not in groups:
                groups[current_section_key] = []
            groups[current_section_key].append(block)
        
        return groups
    
    def _chunk_section(
        self,
        blocks: List[ContentBlock],
        section_header: Optional[str],
        section_path: str,
        doc_id: str,
        start_counter: int,
    ) -> List[ContentBlock]:
        """Create semantic chunks for a section's blocks."""
        if not blocks:
            return []
        
        chunks = []
        current_content = []
        current_block_ids = []
        current_size = 0
        page_start = blocks[0].page
        page_end = blocks[0].page
        
        # Prepare header context
        header_prefix = ""
        if self.config.include_header_context and section_header:
            header_prefix = f"[Section: {section_header}]\n"
        
        for block in blocks:
            block_content = block.content.strip()
            block_size = len(block_content)
            
            # Skip empty blocks
            if not block_content:
                continue
            
            # Update page range
            page_end = max(page_end, block.page)
            
            # Check if adding this block would exceed max size
            if current_size + block_size > self.config.max_chunk_size and current_content:
                # Create chunk from current content
                chunk = self._create_chunk(
                    current_content,
                    current_block_ids,
                    header_prefix,
                    section_path,
                    doc_id,
                    start_counter + len(chunks),
                    page_start,
                    page_end,
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_content = self._get_overlap_content(current_content)
                current_content = [overlap_content] if overlap_content else []
                current_block_ids = []
                current_size = len(overlap_content) if overlap_content else 0
                page_start = block.page
            
            # Handle very large blocks (need to split)
            if block_size > self.config.max_chunk_size:
                # First, save current content if any
                if current_content:
                    chunk = self._create_chunk(
                        current_content,
                        current_block_ids,
                        header_prefix,
                        section_path,
                        doc_id,
                        start_counter + len(chunks),
                        page_start,
                        page_end,
                    )
                    chunks.append(chunk)
                    current_content = []
                    current_block_ids = []
                    current_size = 0
                
                # Split large block
                split_chunks = self._split_large_block(
                    block,
                    header_prefix,
                    section_path,
                    doc_id,
                    start_counter + len(chunks),
                )
                chunks.extend(split_chunks)
                page_start = block.page
            else:
                # Add block to current chunk
                current_content.append(block_content)
                current_block_ids.append(block.block_id)
                current_size += block_size
        
        # Don't forget the last chunk
        if current_content:
            # Check minimum size - if too small, might need to merge with previous
            total_size = sum(len(c) for c in current_content)
            if total_size >= self.config.min_chunk_size or not chunks:
                chunk = self._create_chunk(
                    current_content,
                    current_block_ids,
                    header_prefix,
                    section_path,
                    doc_id,
                    start_counter + len(chunks),
                    page_start,
                    page_end,
                )
                chunks.append(chunk)
            elif chunks:
                # Merge with previous chunk if too small
                prev_chunk = chunks[-1]
                merged_content = prev_chunk.content + "\n\n" + "\n\n".join(current_content)
                if len(merged_content) <= self.config.max_chunk_size * 1.2:
                    prev_chunk.content = merged_content
                    prev_chunk.references.extend(current_block_ids)
                else:
                    # Still create separate chunk even if small
                    chunk = self._create_chunk(
                        current_content,
                        current_block_ids,
                        header_prefix,
                        section_path,
                        doc_id,
                        start_counter + len(chunks),
                        page_start,
                        page_end,
                    )
                    chunks.append(chunk)
        
        return chunks
    
    def _create_chunk(
        self,
        content_parts: List[str],
        source_block_ids: List[str],
        header_prefix: str,
        section_path: str,
        doc_id: str,
        chunk_num: int,
        page_start: int,
        page_end: int,
    ) -> ContentBlock:
        """Create a ContentBlock from chunk data."""
        content = header_prefix + "\n\n".join(content_parts)
        
        # Clean up multiple newlines
        content = re.sub(r'\n{3,}', '\n\n', content)
        
        chunk_id = f"{doc_id}_chunk_{chunk_num}"
        
        return ContentBlock(
            block_id=chunk_id,
            doc_id=doc_id,
            type=BlockType.PARAGRAPH,
            content=content,
            page=page_start,
            section=section_path,
            section_level=0,
            references=source_block_ids,
            confidence=0.95,
            metadata={
                "chunk_type": "semantic",
                "page_range": f"{page_start}-{page_end}",
                "source_blocks": len(source_block_ids),
                "section_path": section_path,
            },
        )
    
    def _split_large_block(
        self,
        block: ContentBlock,
        header_prefix: str,
        section_path: str,
        doc_id: str,
        start_counter: int,
    ) -> List[ContentBlock]:
        """Split a large block at natural boundaries."""
        chunks = []
        content = block.content
        
        # Try to split at sentence boundaries
        if self.config.sentence_boundary_preference:
            sentences = self._split_into_sentences(content)
        else:
            # Split at paragraph boundaries
            sentences = content.split('\n\n')
        
        current_content = []
        current_size = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_size = len(sentence)
            
            if current_size + sentence_size > self.config.max_chunk_size and current_content:
                # Create chunk
                chunk_content = header_prefix + " ".join(current_content)
                chunk = ContentBlock(
                    block_id=f"{doc_id}_chunk_{start_counter + len(chunks)}",
                    doc_id=doc_id,
                    type=BlockType.PARAGRAPH,
                    content=chunk_content,
                    page=block.page,
                    section=section_path,
                    section_level=0,
                    references=[block.block_id],
                    confidence=0.95,
                    metadata={
                        "chunk_type": "split",
                        "source_block": block.block_id,
                        "section_path": section_path,
                    },
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap = current_content[-1] if current_content else ""
                current_content = [overlap] if overlap and len(overlap) < self.config.overlap_size else []
                current_size = sum(len(s) for s in current_content)
            
            current_content.append(sentence)
            current_size += sentence_size
        
        # Last chunk
        if current_content:
            chunk_content = header_prefix + " ".join(current_content)
            chunk = ContentBlock(
                block_id=f"{doc_id}_chunk_{start_counter + len(chunks)}",
                doc_id=doc_id,
                type=BlockType.PARAGRAPH,
                content=chunk_content,
                page=block.page,
                section=section_path,
                section_level=0,
                references=[block.block_id],
                confidence=0.95,
                metadata={
                    "chunk_type": "split",
                    "source_block": block.block_id,
                    "section_path": section_path,
                },
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting - handles common cases
        # Pattern: split on . ! ? followed by space and capital letter (or end of string)
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])$'
        sentences = re.split(sentence_pattern, text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _get_overlap_content(self, content_parts: List[str]) -> str:
        """Get overlap content from previous chunk."""
        if not content_parts or not self.config.overlap_size:
            return ""
        
        # Take last content part, up to overlap_size chars
        last_part = content_parts[-1]
        if len(last_part) <= self.config.overlap_size:
            return last_part
        
        # Try to break at sentence boundary
        sentences = self._split_into_sentences(last_part)
        if sentences:
            # Take last sentence(s) up to overlap size
            overlap = ""
            for sentence in reversed(sentences):
                if len(overlap) + len(sentence) <= self.config.overlap_size:
                    overlap = sentence + " " + overlap
                else:
                    break
            return overlap.strip()
        
        return last_part[-self.config.overlap_size:]


# Singleton instance
_chunker: Optional[SemanticChunker] = None


def get_semantic_chunker(config: Optional[ChunkConfig] = None) -> SemanticChunker:
    """Get or create semantic chunker singleton."""
    global _chunker
    if _chunker is None:
        _chunker = SemanticChunker(config)
    return _chunker
