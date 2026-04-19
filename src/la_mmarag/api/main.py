"""
FastAPI Backend for LA-MMARAG Framework.
"""

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, File, HTTPException, UploadFile, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from loguru import logger
import uvicorn

from la_mmarag.config import Settings, get_settings, OLLAMA_MODEL_RECOMMENDATIONS
from la_mmarag.orchestration import get_orchestrator


# ==================== REQUEST/RESPONSE MODELS ====================

class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., description="User query", min_length=1)
    session_id: Optional[str] = Field(default=None, description="Session ID for conversation continuity")
    user_id: Optional[str] = Field(default=None, description="User ID for personalization")
    doc_ids: Optional[List[str]] = Field(default=None, description="Optional document IDs to scope retrieval")
    top_k: Optional[int] = Field(default=None, description="Number of results to retrieve")
    confidence_threshold: Optional[float] = Field(default=None, description="Minimum confidence threshold")


class QueryResponse(BaseModel):
    """Query response model."""
    response: str
    citations: List[Dict[str, Any]]
    confidence_score: float
    modalities_used: List[str]
    processing_time_ms: float
    retrieval_attempts: int
    session_id: str


class DocumentInfo(BaseModel):
    """Document information model."""
    doc_id: str
    block_count: int
    stats: Dict[str, Any]
    source_type: Optional[str] = None
    filename: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    ollama_status: str
    ollama_connected: bool
    documents_loaded: int
    current_model: str
    embedding_model: str
    vision_model: str
    recommended_models: Dict[str, Any]


class IngestResponse(BaseModel):
    """Document ingestion response."""
    doc_id: str
    block_count: int
    stats: Dict[str, Any]
    source_type: Optional[str] = None
    filename: Optional[str] = None
    message: str


# ==================== APP INITIALIZATION ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("=" * 60)
    logger.info("Starting LA-MMARAG API server...")
    logger.info("=" * 60)
    
    try:
        settings = get_settings()
        logger.info(f"LLM Model: {settings.ollama_llm_model}")
        logger.info(f"Embed Model: {settings.ollama_embed_model}")
        logger.info(f"OLLAMA Host: {settings.ollama_host}")
        
        # Initialize orchestrator
        logger.info("Initializing orchestrator...")
        orchestrator = get_orchestrator(settings)
        app.state.orchestrator = orchestrator
        app.state.settings = settings
        logger.info("Orchestrator initialized successfully")
        
        # Check OLLAMA connection
        logger.info("Checking OLLAMA connection...")
        from la_mmarag.llm import get_ollama_client
        ollama = get_ollama_client(settings)
        health = await ollama.health_check()
        logger.info(f"OLLAMA status: {health['status']}")
        
        if health['status'] != 'healthy':
            logger.warning("OLLAMA is not healthy - some features may not work")
        
        logger.info("=" * 60)
        logger.info(f"Server ready! Orchestrator ID: {id(orchestrator)}")
        logger.info("Open http://127.0.0.1:8001 in your browser")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down LA-MMARAG API server...")


# Create FastAPI app
app = FastAPI(
    title="LA-MMARAG API",
    description="Layout-Aware Multimodal Agentic RAG Framework",
    version="0.1.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    logger.info(f"Static files mounted from: {static_dir}")


# ==================== ENDPOINTS ====================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check system health."""
    from la_mmarag.llm import get_ollama_client
    
    settings = app.state.settings
    ollama = get_ollama_client(settings)
    
    ollama_health = await ollama.health_check()
    orchestrator = app.state.orchestrator
    
    ollama_connected = ollama_health.get("status") == "connected"
    
    return HealthResponse(
        status="healthy",
        ollama_status=ollama_health.get("status", "unknown"),
        ollama_connected=ollama_connected,
        documents_loaded=len(orchestrator.list_documents()),
        current_model=settings.ollama_llm_model,
        embedding_model=settings.ollama_embed_model,
        vision_model=settings.ollama_vision_model,
        recommended_models=OLLAMA_MODEL_RECOMMENDATIONS.get("4gb_gpu", {}),
    )


@app.post("/ingest", response_model=IngestResponse)
@app.post("/ingest/pdf", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(..., description="Document file to ingest"),
    background_tasks: BackgroundTasks = None,
):
    """
    Ingest a supported document.

    Supports PDF, TXT, DOCX, and common image formats.
    """
    try:
        file_bytes = await file.read()

        # Ingest document
        orchestrator = app.state.orchestrator
        logger.info(f"Ingest endpoint - Orchestrator ID: {id(orchestrator)}")
        result = await orchestrator.ingest_document(
            file_bytes=file_bytes,
            file_name=file.filename,
            mime_type=file.content_type,
        )

        logger.info(f"Ingestion complete - doc_id: {result['doc_id']}, blocks: {result['block_count']}")

        return IngestResponse(
            doc_id=result["doc_id"],
            block_count=result["block_count"],
            stats=result["stats"],
            source_type=result.get("source_type"),
            filename=result.get("filename"),
            message=f"Successfully ingested {file.filename}",
        )

    except Exception as e:
        logger.error(f"Document ingestion failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Execute a query against ingested documents.
    
    Returns an answer with citations and confidence score.
    """
    orchestrator = app.state.orchestrator
    logger.debug(f"Query endpoint - Orchestrator ID: {id(orchestrator)}")
    
    # Check if documents are loaded
    docs = orchestrator.list_documents()
    logger.debug(f"Documents found: {len(docs)}")
    
    if not docs:
        logger.warning("No documents found in orchestrator")
        raise HTTPException(
            status_code=400,
            detail="No documents loaded. Please ingest a supported document first."
        )
    
    try:
        # Generate session ID if not provided
        session_id = request.session_id or str(uuid.uuid4())
        
        # Execute query
        response = await orchestrator.query(
            query=request.query,
            session_id=session_id,
            user_id=request.user_id,
            doc_ids=request.doc_ids,
        )
        
        return QueryResponse(
            response=response.response,
            citations=[{
                "block_id": c.block_id,
                "modality": c.modality.value if c.modality else "text",
                "relevance": c.relevance,
                "excerpt": c.excerpt,
                "source_document": c.source_document,
            } for c in response.citations],
            confidence_score=response.confidence_score,
            modalities_used=[m.modality.value for m in response.modality_trace],
            processing_time_ms=response.processing_time_ms,
            retrieval_attempts=response.retrieval_attempts,
            session_id=session_id,
        )
    
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class FastRetrievalRequest(BaseModel):
    """Fast retrieval-only request (no generation)."""
    query: str = Field(..., description="User query", min_length=1)
    doc_ids: Optional[List[str]] = Field(default=None, description="Optional document scope")
    top_k: Optional[int] = Field(default=10, description="Top K citations to return")
    hybrid_alpha: Optional[float] = Field(default=0.55, description="Semantic blend weight (0.0-1.0)")
    use_bm25_only: Optional[bool] = Field(default=False, description="Use only BM25, no semantic search")


@app.post("/query/retrieval-only")
async def query_retrieval_only(request: FastRetrievalRequest):
    """
    Fast retrieval-only path for benchmarking.
    
    Bypasses planning, reranking, reflection, and generation.
    Expected latency: 150-350ms vs 59,000ms (200x faster).
    
    Returns citations ranked by relevance only.
    """
    orchestrator = app.state.orchestrator
    
    docs = orchestrator.list_documents()
    if not docs:
        raise HTTPException(status_code=400, detail="No documents loaded")
    
    try:
        from la_mmarag.optimizations.fast_retrieval import FastRetrievalOptimizer
        
        optimizer = FastRetrievalOptimizer(orchestrator)
        result = await optimizer.fast_retrieve(
            query=request.query,
            doc_ids=request.doc_ids,
            top_k=request.top_k or 10,
            hybrid_alpha=request.hybrid_alpha or 0.55,
            use_bm25_only=request.use_bm25_only or False,
            verbose=False,
        )
        
        return result
    
    except Exception as e:
        logger.error(f"Fast retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cache/stats")
async def get_cache_stats():
    """Get response cache statistics."""
    orchestrator = app.state.orchestrator
    return orchestrator.cache.get_stats()


@app.post("/cache/clear")
async def clear_cache():
    """Clear the response cache."""
    orchestrator = app.state.orchestrator
    orchestrator.cache.clear()
    return {"status": "cleared"}


@app.get("/documents", response_model=List[DocumentInfo])
async def list_documents():
    """List all ingested documents."""
    orchestrator = app.state.orchestrator
    documents = orchestrator.list_documents()
    
    return [
        DocumentInfo(
            doc_id=doc["doc_id"],
            block_count=doc["block_count"],
            stats=doc["stats"],
            source_type=doc.get("source_type"),
            filename=doc.get("filename"),
        )
        for doc in documents
    ]


@app.get("/documents/{doc_id}", response_model=DocumentInfo)
async def get_document(doc_id: str):
    """Get information about a specific document."""
    orchestrator = app.state.orchestrator
    doc = orchestrator.get_document_info(doc_id)
    
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return DocumentInfo(
        doc_id=doc["doc_id"],
        block_count=doc["block_count"],
        stats=doc["stats"],
        source_type=doc.get("source_type"),
        filename=doc.get("filename"),
    )


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document (not fully implemented - clears all for now)."""
    orchestrator = app.state.orchestrator
    
    if doc_id == "all":
        orchestrator.clear_documents()
        return {"message": "All documents cleared"}
    
    raise HTTPException(
        status_code=501,
        detail="Individual document deletion not implemented. Use doc_id='all' to clear all."
    )


@app.post("/chat")
async def chat(
    query: str = Query(..., description="Chat message"),
    session_id: str = Query(default=None, description="Session ID"),
):
    """
    Simple chat endpoint for quick queries.
    """
    request = QueryRequest(
        query=query,
        session_id=session_id,
    )
    return await query(request)


# ==================== CONFIGURATION ENDPOINTS ====================

@app.get("/config/models")
async def get_model_recommendations():
    """Get recommended OLLAMA models for 4GB GPU."""
    return OLLAMA_MODEL_RECOMMENDATIONS


@app.get("/config/settings")
async def get_current_settings():
    """Get current system settings (sanitized)."""
    settings = app.state.settings
    
    return {
        "ollama_host": settings.ollama_host,
        "ollama_llm_model": settings.ollama_llm_model,
        "ollama_embed_model": settings.ollama_embed_model,
        "ollama_vision_model": settings.ollama_vision_model,
        "gpu_memory_limit_mb": settings.gpu_memory_limit_mb,
        "batch_size": settings.batch_size,
        "default_top_k": settings.default_top_k,
        "confidence_threshold": settings.confidence_threshold,
    }


@app.get("/debug/documents")
async def debug_documents():
    """Debug endpoint to list all loaded documents."""
    orchestrator = app.state.orchestrator
    docs = orchestrator.list_documents()
    return {
        "orchestrator_id": id(orchestrator),
        "document_count": len(docs),
        "documents": docs,
        "block_count": len(orchestrator._blocks) if hasattr(orchestrator, '_blocks') else 0,
    }


# ==================== FRONTEND ROUTES ====================

@app.get("/")
async def serve_frontend():
    """Serve the frontend application."""
    static_dir = Path(__file__).parent.parent / "static"
    index_file = static_dir / "index.html"
    
    if index_file.exists():
        return FileResponse(str(index_file))
    else:
        return JSONResponse(
            content={"error": "Frontend not found. Please check installation."},
            status_code=404
        )


# ==================== MAIN ====================

def main():
    """Run the API server."""
    settings = get_settings()
    
    uvicorn.run(
        "la_mmarag.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=False,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
