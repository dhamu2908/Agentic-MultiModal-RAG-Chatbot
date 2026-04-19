"""
Response caching for LA-MMARAG Framework.
Provides fast responses for repeated queries.
"""

import hashlib
import time
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class CacheEntry:
    """A cached response entry."""
    response: Any
    created_at: float
    ttl_seconds: int
    hit_count: int = 0
    
    def is_expired(self) -> bool:
        """Check if the cache entry has expired."""
        return time.time() - self.created_at > self.ttl_seconds
    
    def touch(self):
        """Record a cache hit."""
        self.hit_count += 1


class ResponseCache:
    """
    Simple in-memory response cache.
    
    Features:
    - TTL-based expiration
    - LRU eviction when full
    - Query normalization
    """
    
    def __init__(
        self,
        max_size: int = 100,
        default_ttl: int = 300,
        enabled: bool = True,
    ):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.enabled = enabled
        
        self._cache: Dict[str, CacheEntry] = {}
        self._stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
        }
        
        logger.info(f"Response cache initialized (max_size={max_size}, ttl={default_ttl}s)")
    
    def _normalize_query(self, query: str) -> str:
        """Normalize a query for consistent caching."""
        # Lowercase, strip whitespace, collapse spaces
        normalized = " ".join(query.lower().strip().split())
        return normalized
    
    def _generate_key(self, query: str, doc_ids: list = None) -> str:
        """Generate a cache key from query and context."""
        normalized = self._normalize_query(query)
        
        # Include document IDs in cache key
        doc_part = ""
        if doc_ids:
            doc_part = "_" + "_".join(sorted(doc_ids)[:5])  # Use first 5 doc IDs
        
        # Create hash for compact key
        key_str = f"{normalized}{doc_part}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(
        self,
        query: str,
        doc_ids: list = None,
    ) -> Optional[Any]:
        """
        Get a cached response.
        
        Args:
            query: The query string
            doc_ids: Optional list of document IDs for context
        
        Returns:
            Cached response or None
        """
        if not self.enabled:
            return None
        
        key = self._generate_key(query, doc_ids)
        
        if key in self._cache:
            entry = self._cache[key]
            
            if entry.is_expired():
                # Remove expired entry
                del self._cache[key]
                self._stats["misses"] += 1
                return None
            
            # Cache hit
            entry.touch()
            self._stats["hits"] += 1
            logger.debug(f"Cache hit for query: {query[:50]}...")
            return entry.response
        
        self._stats["misses"] += 1
        return None
    
    def set(
        self,
        query: str,
        response: Any,
        doc_ids: list = None,
        ttl: Optional[int] = None,
    ):
        """
        Cache a response.
        
        Args:
            query: The query string
            response: The response to cache
            doc_ids: Optional list of document IDs
            ttl: Optional TTL override
        """
        if not self.enabled:
            return
        
        # Evict expired entries first
        self._evict_expired()
        
        # Evict LRU if at capacity
        if len(self._cache) >= self.max_size:
            self._evict_lru()
        
        key = self._generate_key(query, doc_ids)
        
        self._cache[key] = CacheEntry(
            response=response,
            created_at=time.time(),
            ttl_seconds=ttl or self.default_ttl,
        )
        
        logger.debug(f"Cached response for query: {query[:50]}...")
    
    def _evict_expired(self):
        """Remove all expired entries."""
        expired_keys = [
            key for key, entry in self._cache.items()
            if entry.is_expired()
        ]
        
        for key in expired_keys:
            del self._cache[key]
            self._stats["evictions"] += 1
    
    def _evict_lru(self):
        """Remove least recently used entry."""
        if not self._cache:
            return
        
        # Find entry with oldest access (lowest hit count)
        lru_key = min(
            self._cache.keys(),
            key=lambda k: (self._cache[k].hit_count, -self._cache[k].created_at)
        )
        
        del self._cache[lru_key]
        self._stats["evictions"] += 1
    
    def clear(self):
        """Clear all cached entries."""
        self._cache.clear()
        logger.info("Response cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_requests = self._stats["hits"] + self._stats["misses"]
        hit_rate = self._stats["hits"] / total_requests if total_requests > 0 else 0.0
        
        return {
            "enabled": self.enabled,
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "hit_rate": round(hit_rate, 3),
            "evictions": self._stats["evictions"],
        }


# Global cache instance
_cache: Optional[ResponseCache] = None


def get_response_cache(
    max_size: int = 100,
    default_ttl: int = 300,
    enabled: bool = True,
) -> ResponseCache:
    """Get or create the global response cache."""
    global _cache
    
    if _cache is None:
        _cache = ResponseCache(
            max_size=max_size,
            default_ttl=default_ttl,
            enabled=enabled,
        )
    
    return _cache
