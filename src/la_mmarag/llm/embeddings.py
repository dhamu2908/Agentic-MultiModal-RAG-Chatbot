"""
Embedding service with OLLAMA and local fallback.
Optimized for 4GB GPU with CPU offloading.
"""

from enum import Enum
from pathlib import Path
from typing import List, Optional, Union
import numpy as np
from loguru import logger
from PIL import Image

from la_mmarag.config import Settings, get_settings
from la_mmarag.llm.ollama_client import OllamaClient, get_ollama_client


class EmbeddingBackend(str, Enum):
    """Available embedding backends."""
    OLLAMA = "ollama"
    SENTENCE_TRANSFORMERS = "sentence_transformers"
    CLIP = "clip"


class EmbeddingService:
    """
    Unified embedding service supporting multiple backends.
    Automatically falls back to CPU when GPU memory is constrained.
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        ollama_client: Optional[OllamaClient] = None,
    ):
        self.settings = settings or get_settings()
        self.ollama = ollama_client or get_ollama_client(self.settings)
        
        # Lazy-loaded local models
        self._sentence_transformer = None
        self._clip_model = None
        self._clip_processor = None
        
        logger.info("Embedding service initialized")
    
    # ==================== TEXT EMBEDDINGS ====================
    
    async def embed_text(
        self,
        texts: Union[str, List[str]],
        backend: EmbeddingBackend = EmbeddingBackend.OLLAMA,
    ) -> np.ndarray:
        """
        Generate text embeddings.
        
        Args:
            texts: Single text or list of texts
            backend: Embedding backend to use
        
        Returns:
            Numpy array of embeddings (N x dim)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        if backend == EmbeddingBackend.OLLAMA:
            return await self._embed_text_ollama(texts)
        elif backend == EmbeddingBackend.SENTENCE_TRANSFORMERS:
            return self._embed_text_local(texts)
        elif backend == EmbeddingBackend.CLIP:
            return self._embed_text_clip(texts)
        else:
            raise ValueError(f"Unsupported text backend: {backend}")
    
    async def _embed_text_ollama(self, texts: List[str]) -> np.ndarray:
        """Embed texts using OLLAMA."""
        try:
            embeddings = await self.ollama.embed_text(texts)
            return np.array(embeddings)
        except Exception as e:
            logger.warning(f"OLLAMA embedding failed, falling back to local: {e}")
            return self._embed_text_local(texts)
    
    def _embed_text_local(self, texts: List[str]) -> np.ndarray:
        """Embed texts using local sentence-transformers (CPU)."""
        if self._sentence_transformer is None:
            self._load_sentence_transformer()
        
        embeddings = self._sentence_transformer.encode(
            texts,
            batch_size=self.settings.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings
    
    def _load_sentence_transformer(self):
        """Load sentence-transformers model on CPU."""
        try:
            from sentence_transformers import SentenceTransformer
            
            model_name = self.settings.local_embed_model
            logger.info(f"Loading sentence-transformer: {model_name}")
            
            self._sentence_transformer = SentenceTransformer(
                model_name,
                device="cpu",  # Force CPU for memory efficiency
            )
            logger.info("Sentence-transformer loaded on CPU")
            
        except ImportError:
            logger.error("sentence-transformers not installed")
            raise

    def _embed_text_clip(self, texts: List[str]) -> np.ndarray:
        """Embed texts using CLIP text encoder for text-image alignment."""
        if self._clip_model is None:
            self._load_clip()

        import torch

        inputs = self._clip_processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to("cpu") for k, v in inputs.items()}

        with torch.no_grad():
            text_features = self._clip_model.get_text_features(**inputs)
            text_features = self._ensure_feature_tensor(text_features)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.numpy()
    
    # ==================== IMAGE EMBEDDINGS ====================
    
    async def embed_image(
        self,
        images: Union[Image.Image, List[Image.Image], str, List[str]],
        backend: EmbeddingBackend = EmbeddingBackend.CLIP,
    ) -> np.ndarray:
        """
        Generate image embeddings using CLIP.
        
        Args:
            images: PIL Images or paths to images
            backend: Embedding backend
        
        Returns:
            Numpy array of embeddings (N x dim)
        """
        # Convert to list of PIL Images
        if not isinstance(images, list):
            images = [images]
        
        pil_images = []
        for img in images:
            if isinstance(img, str):
                pil_images.append(Image.open(img).convert("RGB"))
            elif isinstance(img, Path):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB") if img.mode != "RGB" else img)
        
        # Resize for memory efficiency
        max_size = self.settings.image_max_size
        for i, img in enumerate(pil_images):
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                pil_images[i] = img
        
        return self._embed_image_clip(pil_images)
    
    def _embed_image_clip(self, images: List[Image.Image]) -> np.ndarray:
        """Embed images using CLIP (CPU for 4GB GPU optimization)."""
        if self._clip_model is None:
            self._load_clip()
        
        import torch
        
        embeddings = []
        batch_size = self.settings.batch_size
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            inputs = self._clip_processor(
                images=batch,
                return_tensors="pt",
            )
            
            # Move to CPU for 4GB GPU constraint
            inputs = {k: v.to("cpu") for k, v in inputs.items()}
            
            with torch.no_grad():
                image_features = self._clip_model.get_image_features(**inputs)
                image_features = self._ensure_feature_tensor(image_features)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                embeddings.append(image_features.numpy())
        
        return np.vstack(embeddings)

    def _ensure_feature_tensor(self, features):
        """Normalize transformer outputs into a tensor across library versions."""
        import torch

        if torch.is_tensor(features):
            return features

        if hasattr(features, "pooler_output") and features.pooler_output is not None:
            return features.pooler_output

        if hasattr(features, "last_hidden_state") and features.last_hidden_state is not None:
            # Fallback to CLS token representation.
            return features.last_hidden_state[:, 0, :]

        if isinstance(features, (tuple, list)) and features:
            first = features[0]
            if torch.is_tensor(first):
                return first

        raise TypeError(f"Unsupported embedding output type: {type(features)}")
    
    def _load_clip(self):
        """Load CLIP model on CPU."""
        try:
            from transformers import CLIPModel, CLIPProcessor
            
            # Use smaller CLIP variant for 4GB GPU
            model_name = "openai/clip-vit-base-patch32"
            logger.info(f"Loading CLIP model: {model_name}")
            
            self._clip_processor = CLIPProcessor.from_pretrained(model_name)
            self._clip_model = CLIPModel.from_pretrained(model_name)
            self._clip_model.to("cpu")
            self._clip_model.eval()
            
            logger.info("CLIP model loaded on CPU")
            
        except ImportError:
            logger.error("transformers not installed")
            raise
    
    # ==================== TEXT-IMAGE SIMILARITY ====================
    
    async def compute_text_image_similarity(
        self,
        texts: List[str],
        images: List[Image.Image],
    ) -> np.ndarray:
        """
        Compute cosine similarity between texts and images using CLIP.
        
        Returns:
            Similarity matrix (num_texts x num_images)
        """
        if self._clip_model is None:
            self._load_clip()
        
        import torch
        
        # Get text embeddings
        text_inputs = self._clip_processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        text_inputs = {k: v.to("cpu") for k, v in text_inputs.items()}
        
        with torch.no_grad():
            text_features = self._clip_model.get_text_features(**text_inputs)
            text_features = self._ensure_feature_tensor(text_features)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # Get image embeddings
        image_embeddings = await self.embed_image(images)
        
        # Compute similarity
        similarity = np.dot(text_features.numpy(), image_embeddings.T)
        
        return similarity
    
    # ==================== HYBRID EMBEDDINGS ====================
    
    async def embed_multimodal(
        self,
        text: Optional[str] = None,
        image: Optional[Image.Image] = None,
    ) -> np.ndarray:
        """
        Generate combined text+image embedding.
        
        Concatenates normalized text and image embeddings.
        """
        embeddings = []
        
        if text:
            text_emb = await self.embed_text(text)
            text_emb = text_emb / np.linalg.norm(text_emb)
            embeddings.append(text_emb.flatten())
        
        if image:
            image_emb = await self.embed_image(image)
            image_emb = image_emb / np.linalg.norm(image_emb)
            embeddings.append(image_emb.flatten())
        
        if not embeddings:
            raise ValueError("At least one of text or image must be provided")
        
        return np.concatenate(embeddings)
    
    # ==================== UTILITIES ====================
    
    def normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """L2 normalize embeddings."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-10)
    
    def cosine_similarity(
        self,
        query: np.ndarray,
        corpus: np.ndarray,
    ) -> np.ndarray:
        """Compute cosine similarity between query and corpus."""
        query_norm = self.normalize(query.reshape(1, -1))
        corpus_norm = self.normalize(corpus)
        return np.dot(corpus_norm, query_norm.T).flatten()


# Singleton instance
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service(settings: Optional[Settings] = None) -> EmbeddingService:
    """Get or create embedding service singleton."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService(settings)
    return _embedding_service
