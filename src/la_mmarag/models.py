"""
Core data models for LA-MMARAG Framework.
Defines block structures, agent messages, and response formats.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, Field
import numpy as np


# ==================== ENUMS ====================

class BlockType(str, Enum):
    """Types of content blocks extracted from PDFs."""
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    TABLE = "table"
    IMAGE = "image"
    CHART = "chart"
    EQUATION = "equation"
    CAPTION = "caption"
    LIST = "list"
    FOOTER = "footer"
    HEADER = "header"
    CODE = "code"


class Modality(str, Enum):
    """Content modalities for retrieval."""
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    CHART = "chart"
    GRAPH = "graph"


class AgentType(str, Enum):
    """Types of agents in the system."""
    DOCUMENT_DECOMPOSER = "document_decomposer"
    PDF_DECOMPOSER = "pdf_decomposer"
    PLANNER = "planner"
    TEXT_RETRIEVER = "text_retriever"
    IMAGE_RETRIEVER = "image_retriever"
    TABLE_RETRIEVER = "table_retriever"
    LAYOUT_GRAPH = "layout_graph"
    FUSION = "fusion"
    RERANKER = "reranker"
    VALIDATOR = "validator"
    REASONING = "reasoning"


# ==================== BLOCK MODELS ====================

class BoundingBox(BaseModel):
    """Bounding box coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)
    
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    def to_list(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2]


class ContentBlock(BaseModel):
    """
    A content block extracted from a document.
    This is the fundamental unit of indexing and retrieval.
    """
    block_id: str = Field(..., description="Unique block identifier: doc_page_block")
    doc_id: str = Field(..., description="Parent document ID")
    type: BlockType = Field(..., description="Type of content block")
    content: str = Field(default="", description="Text content or description")
    raw_content: Optional[bytes] = Field(default=None, description="Raw binary content for images")
    
    # Spatial information
    bbox: Optional[BoundingBox] = Field(default=None, description="Bounding box on page")
    page: int = Field(..., description="Page number (1-indexed)")
    
    # Structural information
    section: Optional[str] = Field(default=None, description="Section hierarchy")
    section_level: int = Field(default=0, description="Heading level (0=body)")
    
    # Cross-references
    references: List[str] = Field(default_factory=list, description="Referenced block IDs")
    referenced_by: List[str] = Field(default_factory=list, description="Blocks referencing this")
    
    # Embeddings (stored separately, referenced here)
    embedding_id: Optional[str] = Field(default=None, description="Vector DB embedding ID")
    
    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, description="Extraction confidence")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        arbitrary_types_allowed = True


class TableBlock(ContentBlock):
    """Extended block for table content."""
    type: BlockType = BlockType.TABLE
    
    # Table structure
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    num_rows: int = Field(default=0)
    num_cols: int = Field(default=0)
    
    # Schema detection
    detected_schema: Optional[Dict[str, str]] = Field(default=None)
    is_structured: bool = Field(default=False)


class ImageBlock(ContentBlock):
    """Extended block for image content."""
    type: BlockType = BlockType.IMAGE
    
    # Image properties
    width: int = Field(default=0)
    height: int = Field(default=0)
    format: str = Field(default="png")
    
    # Generated caption
    caption: Optional[str] = Field(default=None)
    caption_embedding_id: Optional[str] = Field(default=None)
    
    # Image path for storage
    image_path: Optional[str] = Field(default=None)


class ChartBlock(ImageBlock):
    """Extended block for chart content."""
    type: BlockType = BlockType.CHART
    
    # Chart analysis
    chart_type: Optional[str] = Field(default=None, description="bar, line, pie, etc.")
    data_description: Optional[str] = Field(default=None)
    axis_labels: Dict[str, str] = Field(default_factory=dict)


# ==================== LAYOUT GRAPH ====================

class LayoutEdge(BaseModel):
    """Edge in the layout graph connecting blocks."""
    source_id: str
    target_id: str
    edge_type: str = Field(..., description="section_contains, caption_of, references, spatial_near")
    weight: float = Field(default=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class LayoutGraph(BaseModel):
    """Graph representation of document layout."""
    doc_id: str
    nodes: List[str] = Field(default_factory=list, description="Block IDs")
    edges: List[LayoutEdge] = Field(default_factory=list)
    
    # Section hierarchy
    section_tree: Dict[str, List[str]] = Field(default_factory=dict)
    
    def get_neighbors(self, block_id: str, edge_type: Optional[str] = None) -> List[str]:
        """Get neighboring blocks."""
        neighbors = []
        for edge in self.edges:
            if edge.source_id == block_id:
                if edge_type is None or edge.edge_type == edge_type:
                    neighbors.append(edge.target_id)
            elif edge.target_id == block_id:
                if edge_type is None or edge.edge_type == edge_type:
                    neighbors.append(edge.source_id)
        return neighbors


# ==================== AGENT COMMUNICATION ====================

class AgentMessage(BaseModel):
    """Standardized message format for inter-agent communication."""
    agent_name: AgentType
    content: Any = Field(..., description="Message payload")
    modality: Optional[Modality] = Field(default=None)
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    uncertainty_score: float = Field(default=0.0, ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievedBlock(BaseModel):
    """A block retrieved for a query."""
    block: ContentBlock
    relevance_score: float = Field(ge=0.0, le=1.0)
    uncertainty_score: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieval_method: str = Field(default="semantic")
    modality: Modality
    
    # Scoring components
    semantic_score: float = Field(default=0.0)
    bm25_score: float = Field(default=0.0)
    layout_boost: float = Field(default=1.0)
    cross_reference_boost: float = Field(default=1.0)


# ==================== PLANNER MODELS ====================

class TaskDecomposition(BaseModel):
    """A decomposed sub-task from the planner."""
    task_id: str
    description: str
    required_modalities: List[Modality]
    priority: int = Field(default=1)
    dependencies: List[str] = Field(default_factory=list)


class RetrievalBudget(BaseModel):
    """Retrieval budget allocation per modality."""
    text: int = Field(default=5)
    image: int = Field(default=3)
    table: int = Field(default=2)
    chart: int = Field(default=2)


class PlannerOutput(BaseModel):
    """Output from the Planner Agent."""
    query: str
    intent: str = Field(..., description="Detected user intent")
    task_decomposition: List[TaskDecomposition] = Field(default_factory=list)
    required_modalities: List[Modality]
    layout_reasoning_needed: bool = Field(default=False)
    retrieval_budget: RetrievalBudget = Field(default_factory=RetrievalBudget)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


# ==================== REFLECTION MODELS ====================

class ReflectionOutput(BaseModel):
    """Output from the Reflection/Validator Agent."""
    grounded: bool = Field(..., description="Is response grounded in retrieved content?")
    confidence_score: float = Field(ge=0.0, le=1.0)
    hallucination_risk: float = Field(ge=0.0, le=1.0)
    re_retrieval_needed: bool = Field(default=False)
    
    # Detailed analysis
    missing_information: List[str] = Field(default_factory=list)
    conflicting_sources: List[Tuple[str, str]] = Field(default_factory=list)
    suggested_modalities: List[Modality] = Field(default_factory=list)
    
    reasoning: str = Field(default="", description="Explanation of reflection")


# ==================== FINAL RESPONSE ====================

class Citation(BaseModel):
    """A citation to a source block."""
    block_id: str
    modality: Modality
    relevance: float
    excerpt: Optional[str] = Field(default=None, max_length=200)
    source_document: Optional[str] = Field(default=None, description="Source document filename")


class ModalityTrace(BaseModel):
    """Trace of which modalities contributed to the answer."""
    modality: Modality
    blocks_used: int
    contribution_weight: float


class FinalResponse(BaseModel):
    """Final response from the system."""
    response: str = Field(..., description="Generated answer")
    citations: List[Citation] = Field(default_factory=list)
    modality_trace: List[ModalityTrace] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    
    # Metadata
    query: str
    processing_time_ms: float
    retrieval_attempts: int = Field(default=1)
    reflection_passed: bool = Field(default=True)
    
    # Agent trace for debugging
    agent_trace: List[AgentMessage] = Field(default_factory=list)


# ==================== MEMORY MODELS ====================

class ShortTermMemory(BaseModel):
    """Current session memory."""
    session_id: str
    current_query: str
    planner_decisions: Optional[PlannerOutput] = None
    retrieved_context: List[RetrievedBlock] = Field(default_factory=list)
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)


class RetrievalMemoryEntry(BaseModel):
    """Record of a retrieval operation."""
    query_embedding_id: str
    modality: Modality
    success_score: float
    blocks_retrieved: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class LongTermMemory(BaseModel):
    """Persistent memory across sessions."""
    user_id: Optional[str] = None
    conversation_embeddings: List[str] = Field(default_factory=list)
    retrieval_patterns: List[RetrievalMemoryEntry] = Field(default_factory=list)
    modality_effectiveness: Dict[str, float] = Field(default_factory=dict)
