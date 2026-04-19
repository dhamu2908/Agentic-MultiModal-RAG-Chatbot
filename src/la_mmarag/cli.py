"""
CLI for LA-MMARAG Framework.
"""

import argparse
import asyncio
import sys
from pathlib import Path
from loguru import logger


def setup_logging(verbose: bool = False):
    """Configure logging."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        level=level,
    )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="LA-MMARAG: Layout-Aware Multimodal Agentic RAG Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start the API server
  la-mmarag serve
  
    # Ingest a supported document
    la-mmarag ingest document.pdf
    la-mmarag ingest notes.txt
    la-mmarag ingest report.docx
    la-mmarag ingest diagram.png
  
  # Query the system
  la-mmarag query "What is the main finding?"
  
  # Check system health
  la-mmarag health
        """,
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start the API server")
    serve_parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to (default: 8000)",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a supported document")
    ingest_parser.add_argument(
        "file_path",
        type=str,
        help="Path to file (.pdf, .txt, .docx, .png, .jpg, .jpeg, .webp, .bmp, .tif, .tiff)",
    )
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query the system")
    query_parser.add_argument(
        "query",
        type=str,
        help="Query string",
    )
    query_parser.add_argument(
        "--document",
        type=str,
        help="Document to query (will ingest if not already loaded)",
    )
    
    # Health command
    health_parser = subparsers.add_parser("health", help="Check system health")
    
    # Setup command
    setup_parser = subparsers.add_parser("setup", help="Setup OLLAMA models")
    setup_parser.add_argument(
        "--models",
        nargs="+",
        default=["phi3:mini", "nomic-embed-text"],
        help="Models to pull",
    )
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    if args.command == "serve":
        run_server(args)
    elif args.command == "ingest":
        asyncio.run(run_ingest(args))
    elif args.command == "query":
        asyncio.run(run_query(args))
    elif args.command == "health":
        asyncio.run(run_health(args))
    elif args.command == "setup":
        asyncio.run(run_setup(args))
    else:
        parser.print_help()


def run_server(args):
    """Start the API server."""
    import uvicorn
    
    logger.info(f"Starting server on {args.host}:{args.port}")
    
    uvicorn.run(
        "la_mmarag.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


async def run_ingest(args):
    """Ingest a supported document."""
    from la_mmarag.orchestration import get_orchestrator

    file_path = Path(args.file_path)

    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        sys.exit(1)

    logger.info(f"Ingesting document: {file_path}")

    orchestrator = get_orchestrator()
    result = await orchestrator.ingest_document(
        file_path=str(file_path),
        file_name=file_path.name,
    )

    logger.info(f"Document ingested: {result['doc_id']}")
    logger.info(f"Source type: {result.get('source_type', 'unknown')}")
    logger.info(f"Blocks extracted: {result['block_count']}")
    logger.info(f"Block types: {result['stats']['by_type']}")


async def run_query(args):
    """Execute a query."""
    from la_mmarag.orchestration import get_orchestrator
    
    orchestrator = get_orchestrator()
    
    # Ingest document if specified
    if args.document:
        file_path = Path(args.document)
        if file_path.exists():
            logger.info(f"Ingesting document: {file_path}")
            await orchestrator.ingest_document(file_path=str(file_path), file_name=file_path.name)
    
    # Check if documents are loaded
    if not orchestrator.list_documents():
        logger.error("No documents loaded. Use --document to specify a document.")
        sys.exit(1)
    
    logger.info(f"Query: {args.query}")
    
    response = await orchestrator.query(args.query)
    
    print("\n" + "=" * 60)
    print("ANSWER:")
    print("=" * 60)
    print(response.response)
    print("\n" + "-" * 60)
    print(f"Confidence: {response.confidence_score:.2f}")
    print(f"Processing time: {response.processing_time_ms:.0f}ms")
    print(f"Retrieval attempts: {response.retrieval_attempts}")
    
    if response.citations:
        print("\nCitations:")
        for i, citation in enumerate(response.citations, 1):
            print(f"  [{i}] {citation.modality.value}: {citation.excerpt}")


async def run_health(args):
    """Check system health."""
    from la_mmarag.llm import get_ollama_client
    from la_mmarag.config import get_settings
    
    settings = get_settings()
    ollama = get_ollama_client(settings)
    
    health = await ollama.health_check()
    
    print("\n" + "=" * 40)
    print("LA-MMARAG Health Check")
    print("=" * 40)
    print(f"OLLAMA Status: {health['status']}")
    print(f"OLLAMA Host: {health.get('host', 'unknown')}")
    print(f"Models Available: {health.get('models_available', 0)}")
    print(f"Recommended LLM: {health.get('recommended_llm', 'N/A')}")
    print(f"Recommended Embed: {health.get('recommended_embed', 'N/A')}")
    
    if health['status'] == 'unhealthy':
        print(f"\nError: {health.get('error', 'Unknown error')}")
        print("\nMake sure OLLAMA is running:")
        print("  ollama serve")
        sys.exit(1)


async def run_setup(args):
    """Setup OLLAMA models."""
    from la_mmarag.llm import get_ollama_client
    from la_mmarag.config import get_settings
    import httpx
    
    settings = get_settings()
    
    print("\n" + "=" * 40)
    print("LA-MMARAG Setup")
    print("=" * 40)
    print(f"OLLAMA Host: {settings.ollama_host}")
    print(f"Models to install: {args.models}")
    print()
    
    # Check OLLAMA is running
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{settings.ollama_host}/api/tags")
            existing = [m["name"] for m in response.json().get("models", [])]
            print(f"Existing models: {existing}")
    except Exception as e:
        print(f"Error connecting to OLLAMA: {e}")
        print("\nMake sure OLLAMA is running:")
        print("  ollama serve")
        sys.exit(1)
    
    # Pull models
    for model in args.models:
        print(f"\nPulling model: {model}")
        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                async with client.stream(
                    "POST",
                    f"{settings.ollama_host}/api/pull",
                    json={"name": model},
                ) as response:
                    async for line in response.aiter_lines():
                        if line:
                            import json
                            data = json.loads(line)
                            status = data.get("status", "")
                            if "pulling" in status or "downloading" in status:
                                print(f"  {status}", end="\r")
                            elif status == "success":
                                print(f"  ✓ {model} pulled successfully")
        except Exception as e:
            print(f"  ✗ Failed to pull {model}: {e}")
    
    print("\nSetup complete!")
    print("\nRecommended models for 4GB GPU:")
    print("  - LLM: phi3:mini (2.3GB)")
    print("  - Embeddings: nomic-embed-text (0.3GB)")
    print("  - Vision: llava-phi3 (2.9GB)")


if __name__ == "__main__":
    main()
