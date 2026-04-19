"""
LLM module initialization.
"""

from la_mmarag.llm.ollama_client import OllamaClient, get_ollama_client
from la_mmarag.llm.embeddings import EmbeddingService, get_embedding_service

__all__ = [
    "OllamaClient",
    "get_ollama_client",
    "EmbeddingService",
    "get_embedding_service",
]
