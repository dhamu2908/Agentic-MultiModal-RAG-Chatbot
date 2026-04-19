"""
OLLAMA Client wrapper optimized for 4GB GPU.
Provides LLM, embedding, and vision capabilities with memory management.
"""

import asyncio
import base64
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import httpx
from loguru import logger
from PIL import Image
import ollama
from tenacity import retry, stop_after_attempt, wait_exponential

from la_mmarag.config import Settings, get_settings


class OllamaClient:
    """
    OLLAMA client optimized for 4GB GPU.
    
    Features:
    - Automatic model loading/unloading for memory management
    - Batch processing with memory awareness
    - Fallback to CPU for embeddings
    - Vision model support
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.host = self.settings.ollama_host
        self.client = ollama.Client(host=self.host)
        self.async_client = ollama.AsyncClient(host=self.host)
        
        # Track loaded models for memory management
        self._loaded_models: List[str] = []
        self._max_loaded = self.settings.max_concurrent_models
        
        logger.info(f"OLLAMA client initialized: {self.host}")
    
    # ==================== MODEL MANAGEMENT ====================
    
    async def ensure_model_loaded(self, model_name: str) -> bool:
        """Ensure a model is loaded, unloading others if necessary."""
        try:
            # Check if model exists locally
            models = await self._list_models()
            model_names = self._extract_model_names(models)

            if not self._is_model_available(model_name, model_names):
                logger.warning(f"Model {model_name} not found. Pulling...")
                await self._pull_model(model_name)
            
            # Memory management: unload other models if at limit
            if len(self._loaded_models) >= self._max_loaded:
                if model_name not in self._loaded_models:
                    # Unload least recently used model
                    to_unload = self._loaded_models.pop(0)
                    await self._unload_model(to_unload)
            
            if model_name not in self._loaded_models:
                self._loaded_models.append(model_name)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to ensure model {model_name}: {e}")
            return False

    def _extract_model_names(self, models: List[Any]) -> List[str]:
        """Extract model names from ollama list response objects or dicts."""
        names: List[str] = []

        for model in models:
            name = ""
            if isinstance(model, dict):
                name = str(model.get("model") or model.get("name") or "")
            else:
                name = str(getattr(model, "model", "") or getattr(model, "name", ""))

            if name:
                names.append(name)

        return names

    def _is_model_available(self, requested: str, available: List[str]) -> bool:
        """Match local models robustly (supports :latest and base-name variants)."""
        req = (requested or "").strip().lower()
        if not req:
            return False

        normalized_available = {name.strip().lower() for name in available if str(name).strip()}
        if req in normalized_available:
            return True

        if ":" not in req and f"{req}:latest" in normalized_available:
            return True

        if req.endswith(":latest") and req[:-7] in normalized_available:
            return True

        req_base = req.split(":", 1)[0]
        return any(name.split(":", 1)[0] == req_base for name in normalized_available)
    
    async def _list_models(self) -> List[Dict]:
        """List available models."""
        try:
            response = await self.async_client.list()
            return response.get("models", [])
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []
    
    async def _pull_model(self, model_name: str) -> bool:
        """Pull a model from OLLAMA registry."""
        try:
            logger.info(f"Pulling model: {model_name}")
            await self.async_client.pull(model_name)
            logger.info(f"Model pulled: {model_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to pull model {model_name}: {e}")
            return False
    
    async def _unload_model(self, model_name: str) -> bool:
        """Unload a model to free GPU memory."""
        try:
            # OLLAMA auto-unloads after timeout, but we can force it
            # by loading a tiny model or using the API
            logger.info(f"Unloading model: {model_name}")
            # Generate with keep_alive=0 to unload
            await self.async_client.generate(
                model=model_name,
                prompt="",
                options={"num_predict": 0},
                keep_alive=0
            )
            if model_name in self._loaded_models:
                self._loaded_models.remove(model_name)
            return True
        except Exception as e:
            logger.warning(f"Failed to unload model {model_name}: {e}")
            return False
    
    # ==================== TEXT GENERATION ====================
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        """
        Generate text using the LLM.
        
        Args:
            prompt: User prompt
            system: System prompt
            model: Model name (defaults to settings)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            json_mode: Force JSON output format
        
        Returns:
            Generated text
        """
        model = model or self.settings.ollama_llm_model
        await self.ensure_model_loaded(model)
        
        options = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": 4096,  # Context window (conservative for 4GB GPU)
        }
        
        if json_mode:
            options["format"] = "json"
        
        try:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            
            response = await self.async_client.chat(
                model=model,
                messages=messages,
                options=options,
            )
            
            return response["message"]["content"]
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise
    
    async def generate_structured(
        self,
        prompt: str,
        schema: Dict[str, Any],
        system: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate structured JSON output following a schema."""
        import json
        
        schema_str = json.dumps(schema, indent=2)
        structured_prompt = f"""{prompt}

Respond with valid JSON following this schema:
{schema_str}

JSON Response:"""
        
        response = await self.generate(
            prompt=structured_prompt,
            system=system,
            model=model,
            json_mode=True,
        )
        
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            # Try to extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            raise
    
    # ==================== EMBEDDINGS ====================
    
    async def embed_text(
        self,
        text: Union[str, List[str]],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """
        Generate text embeddings.
        
        Args:
            text: Single text or list of texts
            model: Embedding model (defaults to settings)
        
        Returns:
            List of embedding vectors
        """
        model = model or self.settings.ollama_embed_model
        await self.ensure_model_loaded(model)
        
        if isinstance(text, str):
            text = [text]
        
        embeddings = []
        batch_size = self.settings.batch_size
        
        for i in range(0, len(text), batch_size):
            batch = text[i:i + batch_size]
            
            for t in batch:
                try:
                    response = await self.async_client.embeddings(
                        model=model,
                        prompt=t,
                    )
                    embeddings.append(response["embedding"])
                except Exception as e:
                    logger.error(f"Embedding failed for text: {e}")
                    # Return zero vector as fallback
                    embeddings.append([0.0] * self.settings.text_embedding_dim)
        
        return embeddings
    
    async def embed_text_batch(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """Batch embed multiple texts efficiently."""
        return await self.embed_text(texts, model)
    
    # ==================== VISION ====================
    
    async def analyze_image(
        self,
        image: Union[str, Path, Image.Image, bytes],
        prompt: str = "Describe this image in detail.",
        model: Optional[str] = None,
    ) -> str:
        """
        Analyze an image using vision model.
        
        Args:
            image: Image path, PIL Image, or bytes
            prompt: Question about the image
            model: Vision model (defaults to settings)
        
        Returns:
            Image description/analysis
        """
        model = model or self.settings.ollama_vision_model
        await self.ensure_model_loaded(model)
        
        # Convert image to base64
        image_b64 = await self._prepare_image(image)
        
        try:
            response = await self.async_client.chat(
                model=model,
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": [image_b64],
                }],
                options={
                    "num_predict": 512,
                    "temperature": 0.3,
                },
            )
            
            return response["message"]["content"]
            
        except Exception as e:
            logger.error(f"Image analysis failed: {e}")
            raise
    
    async def generate_caption(
        self,
        image: Union[str, Path, Image.Image, bytes],
        model: Optional[str] = None,
    ) -> str:
        """Generate a caption for an image."""
        return await self.analyze_image(
            image=image,
            prompt="Generate a concise caption for this image. Focus on the main subject and key details.",
            model=model,
        )
    
    async def analyze_chart(
        self,
        image: Union[str, Path, Image.Image, bytes],
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze a chart/graph image."""
        analysis_prompt = """Analyze this chart/graph and provide:
1. Chart type (bar, line, pie, scatter, etc.)
2. Title if visible
3. X-axis label and values
4. Y-axis label and values  
5. Key data points or trends
6. Main conclusion/insight

Respond in JSON format with keys: chart_type, title, x_axis, y_axis, key_points, conclusion"""
        
        response = await self.analyze_image(
            image=image,
            prompt=analysis_prompt,
            model=model,
        )
        
        import json
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            return {
                "chart_type": "unknown",
                "description": response,
            }
    
    async def _prepare_image(
        self,
        image: Union[str, Path, Image.Image, bytes],
    ) -> str:
        """Convert image to base64 string."""
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            with open(image_path, "rb") as f:
                image_bytes = f.read()
        elif isinstance(image, Image.Image):
            # Resize for memory efficiency
            max_size = self.settings.image_max_size
            if max(image.size) > max_size:
                image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()
        elif isinstance(image, bytes):
            image_bytes = image
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        return base64.b64encode(image_bytes).decode("utf-8")
    
    # ==================== HEALTH CHECK ====================
    
    async def health_check(self) -> Dict[str, Any]:
        """Check OLLAMA server health and available resources."""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(f"{self.host}/api/tags")
                models = response.json().get("models", [])
            
            return {
                "status": "healthy",
                "host": self.host,
                "models_available": len(models),
                "loaded_models": self._loaded_models,
                "recommended_llm": self.settings.ollama_llm_model,
                "recommended_embed": self.settings.ollama_embed_model,
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
            }


class OllamaClientSync:
    """Synchronous wrapper for OLLAMA client."""
    
    def __init__(self, settings: Optional[Settings] = None):
        self.async_client = OllamaClient(settings)
    
    def generate(self, prompt: str, **kwargs) -> str:
        return asyncio.run(self.async_client.generate(prompt, **kwargs))
    
    def embed_text(self, text: Union[str, List[str]], **kwargs) -> List[List[float]]:
        return asyncio.run(self.async_client.embed_text(text, **kwargs))
    
    def analyze_image(self, image: Any, prompt: str, **kwargs) -> str:
        return asyncio.run(self.async_client.analyze_image(image, prompt, **kwargs))


# Singleton instance
_ollama_client: Optional[OllamaClient] = None


def get_ollama_client(settings: Optional[Settings] = None) -> OllamaClient:
    """Get or create OLLAMA client singleton."""
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OllamaClient(settings)
    return _ollama_client
