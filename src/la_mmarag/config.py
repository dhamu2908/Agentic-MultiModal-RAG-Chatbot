"""
Configuration settings for LA-MMARAG Framework.
Optimized for OLLAMA models and 4GB GPU.
"""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class ModelSize(str, Enum):
    """Model size categories for 4GB GPU optimization."""
    TINY = "tiny"      # < 1GB VRAM
    SMALL = "small"    # 1-2GB VRAM
    MEDIUM = "medium"  # 2-3GB VRAM
    LARGE = "large"    # 3-4GB VRAM


class Settings(BaseSettings):
    """
    System configuration optimized for 4GB GPU with OLLAMA.
    
    Recommended OLLAMA models for 4GB GPU:
    - LLM: gemma3:4b, phi3:mini (3.8B, Q4), llama3.2:3b, qwen2:1.5b
    - Embeddings: nomic-embed-text, all-minilm
    - Vision: llava:7b-v1.6-mistral-q4 (vision-language)
    """
    
    # ==================== OLLAMA SETTINGS ====================
    ollama_host: str = Field(
        default="http://localhost:11434",
        description="OLLAMA server URL"
    )
    
    # Primary LLM for reasoning (quantized for 4GB GPU)
    ollama_llm_model: str = Field(
        default="gemma3:4b",
        description="Main LLM model. Alternatives: phi3:mini, llama3.2:3b, qwen2:1.5b, mistral:7b-q4_0"
    )
    
    # Embedding model for text
    ollama_embed_model: str = Field(
        default="nomic-embed-text",
        description="Text embedding model. Alternatives: all-minilm, mxbai-embed-large"
    )
    
    # Vision-Language model for image understanding
    ollama_vision_model: str = Field(
        default="llava:7b-v1.6-mistral-q4_0",
        description="Vision model. Alternatives: bakllava, llava-phi3"
    )
    
    # ==================== GPU OPTIMIZATION ====================
    gpu_memory_limit_mb: int = Field(
        default=3800,
        description="GPU memory limit in MB (leave ~200MB headroom)"
    )
    
    use_cpu_offload: bool = Field(
        default=True,
        description="Offload embeddings to CPU when not in use"
    )
    
    batch_size: int = Field(
        default=4,
        description="Batch size for processing (lower for 4GB GPU)"
    )
    
    max_concurrent_models: int = Field(
        default=1,
        description="Max models loaded simultaneously (1 for 4GB GPU)"
    )
    
    # ==================== EMBEDDING SETTINGS ====================
    text_embedding_dim: int = Field(
        default=768,
        description="Text embedding dimension"
    )
    
    image_embedding_dim: int = Field(
        default=512,
        description="Image embedding dimension (CLIP)"
    )
    
    # Local sentence-transformers model (CPU fallback)
    local_embed_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Local embedding model for CPU fallback"
    )
    
    # ==================== PDF PROCESSING ====================
    max_pages_per_batch: int = Field(
        default=5,
        description="Max pages to process in one batch"
    )
    
    image_max_size: int = Field(
        default=512,
        description="Max image dimension for processing"
    )

    min_image_size: int = Field(
        default=50,
        description="Minimum image width/height to process as meaningful visual content"
    )

    max_vision_images_per_page: int = Field(
        default=8,
        description="Maximum number of images per page to process with vision model"
    )
    
    table_detection_confidence: float = Field(
        default=0.7,
        description="Confidence threshold for table detection"
    )

    enable_tesseract_ocr: bool = Field(
        default=True,
        description="Enable Tesseract OCR for scanned pages and image text extraction"
    )

    tesseract_cmd: Optional[str] = Field(
        default=None,
        description="Optional absolute path to Tesseract binary"
    )

    ocr_render_dpi: int = Field(
        default=300,
        description="DPI used when rasterizing pages for full-page OCR"
    )

    ocr_min_chars: int = Field(
        default=50,
        description="Minimum OCR characters required before emitting OCR text"
    )

    ocr_full_page_text_threshold: int = Field(
        default=80,
        description="Run full-page OCR when extracted text chars on page are below this threshold"
    )
    
    # ==================== CHUNKING SETTINGS ====================
    chunk_min_size: int = Field(
        default=100,
        description="Minimum characters per chunk"
    )
    
    chunk_max_size: int = Field(
        default=1500,
        description="Maximum characters per chunk (optimal for embedding models)"
    )
    
    chunk_overlap: int = Field(
        default=100,
        description="Overlap between chunks for context continuity"
    )
    
    enable_semantic_chunking: bool = Field(
        default=True,
        description="Enable dynamic semantic chunking"
    )
    
    include_section_headers: bool = Field(
        default=True,
        description="Prepend section headers to chunks for context"
    )
    
    # ==================== RETRIEVAL SETTINGS ====================
    default_top_k: int = Field(
        default=10,
        description="Default number of results to retrieve"
    )
    
    rerank_top_k: int = Field(
        default=5,
        description="Number of results after reranking"
    )

    max_context_chars: int = Field(
        default=12800,
        description="Max total characters retained across reranked context"
    )

    max_passage_chars: int = Field(
        default=1600,
        description="Max characters retained per single reranked passage"
    )
    
    hybrid_alpha: float = Field(
        default=0.7,
        description="Weight for semantic vs BM25 (0=BM25, 1=semantic)"
    )
    
    mmr_lambda: float = Field(
        default=0.5,
        description="MMR diversity parameter"
    )
    
    # ==================== AGENT SETTINGS ====================
    confidence_threshold: float = Field(
        default=0.7,
        description="Minimum confidence for valid response"
    )
    
    re_retrieval_threshold: float = Field(
        default=0.5,
        description="Trigger re-retrieval below this confidence"
    )
    
    max_retrieval_attempts: int = Field(
        default=3,
        description="Maximum retrieval attempts per query"
    )
    
    # ==================== VECTOR DB SETTINGS ====================
    vector_db_type: str = Field(
        default="qdrant",
        description="Vector database type: qdrant, chromadb"
    )
    
    qdrant_host: str = Field(
        default="localhost",
        description="Qdrant server host"
    )
    
    qdrant_port: int = Field(
        default=6333,
        description="Qdrant server port"
    )
    
    collection_name: str = Field(
        default="la_mmarag_blocks",
        description="Default vector collection name"
    )
    
    # ==================== DATABASE SETTINGS ====================
    postgres_url: str = Field(
        default="postgresql://user:password@localhost:5432/la_mmarag",
        description="PostgreSQL connection URL"
    )
    
    neo4j_url: str = Field(
        default="bolt://localhost:7687",
        description="Neo4j connection URL"
    )
    
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(default="password")
    
    # ==================== API SETTINGS ====================
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=1)
    
    # ==================== PERFORMANCE SETTINGS ====================
    enable_fast_mode: bool = Field(
        default=True,
        description="Enable fast mode for simpler queries (skips some stages)"
    )
    
    fast_mode_threshold: int = Field(
        default=50,
        description="Query word count below which fast mode is used"
    )
    
    skip_reflection_in_fast_mode: bool = Field(
        default=True,
        description="Skip reflection stage in fast mode"
    )
    
    skip_reranking_in_fast_mode: bool = Field(
        default=True,
        description="Skip LLM reranking in fast mode (use fusion scores)"
    )
    
    enable_response_cache: bool = Field(
        default=True,
        description="Cache responses for repeated queries"
    )
    
    cache_ttl_seconds: int = Field(
        default=300,
        description="Time-to-live for cached responses"
    )
    
    enable_streaming: bool = Field(
        default=True,
        description="Enable streaming responses"
    )
    
    fast_mode_top_k: int = Field(
        default=10,
        description="Reduced top-k for fast mode"
    )
    
    # ==================== LOGGING ====================
    log_level: str = Field(default="INFO")
    enable_tracing: bool = Field(default=True)
    
    # ==================== PATHS ====================
    data_dir: str = Field(default="./data")
    cache_dir: str = Field(default="./cache")
    models_dir: str = Field(default="./models")
    
    class Config:
        env_prefix = "LAMMARAG_"
        env_file = ".env"
        env_file_encoding = "utf-8"


# ==================== MODEL RECOMMENDATIONS ====================
OLLAMA_MODEL_RECOMMENDATIONS = {
    "4gb_gpu": {
        "llm": [
            {"name": "phi3:mini", "vram": "2.3GB", "context": "4K", "recommended": True},
            {"name": "llama3.2:3b", "vram": "2.0GB", "context": "8K", "recommended": True},
            {"name": "qwen2:1.5b", "vram": "1.1GB", "context": "32K", "recommended": False},
            {"name": "gemma2:2b", "vram": "1.4GB", "context": "8K", "recommended": False},
            {"name": "mistral:7b-q4_0", "vram": "3.8GB", "context": "8K", "recommended": False},
        ],
        "embedding": [
            {"name": "nomic-embed-text", "vram": "0.3GB", "dim": 768, "recommended": True},
            {"name": "all-minilm", "vram": "0.1GB", "dim": 384, "recommended": True},
            {"name": "mxbai-embed-large", "vram": "0.7GB", "dim": 1024, "recommended": False},
        ],
        "vision": [
            {"name": "llava-phi3", "vram": "2.9GB", "recommended": True},
            {"name": "llava:7b-v1.6-mistral-q4_0", "vram": "3.8GB", "recommended": False},
            {"name": "bakllava", "vram": "3.5GB", "recommended": False},
        ],
    }
}


def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
