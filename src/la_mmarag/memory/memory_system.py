"""
Memory System for LA-MMARAG Framework.
Provides short-term, long-term, and retrieval memory.
"""

import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from collections import defaultdict
import numpy as np
from loguru import logger

from la_mmarag.config import Settings, get_settings
from la_mmarag.models import (
    LongTermMemory,
    Modality,
    RetrievalMemoryEntry,
    ShortTermMemory,
)


class MemoryStore:
    """
    Base memory store with persistence.
    """
    
    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = storage_path
        self._data: Dict[str, Any] = {}
        
        if storage_path and storage_path.exists():
            self._load()
    
    def _load(self):
        """Load from disk."""
        if self.storage_path and self.storage_path.exists():
            try:
                with open(self.storage_path, 'r') as f:
                    self._data = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load memory: {e}")
    
    def _save(self):
        """Save to disk."""
        if self.storage_path:
            try:
                self.storage_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.storage_path, 'w') as f:
                    json.dump(self._data, f, default=str)
            except Exception as e:
                logger.warning(f"Failed to save memory: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)
    
    def set(self, key: str, value: Any):
        self._data[key] = value
        self._save()
    
    def delete(self, key: str):
        if key in self._data:
            del self._data[key]
            self._save()


class ShortTermMemoryManager:
    """
    Manages short-term memory for current sessions.
    
    Short-term memory includes:
    - Current query
    - Planner decisions
    - Retrieved context
    - Conversation history (current session)
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._sessions: Dict[str, ShortTermMemory] = {}
        self._max_sessions = 100
        self._session_timeout = timedelta(hours=1)
    
    def create_session(self, session_id: str, query: str) -> ShortTermMemory:
        """Get existing session or create a new one."""
        # Return existing session if it exists (preserves history)
        if session_id in self._sessions:
            self._sessions[session_id].current_query = query
            return self._sessions[session_id]
        
        # Create new session
        memory = ShortTermMemory(
            session_id=session_id,
            current_query=query,
        )
        self._sessions[session_id] = memory
        self._cleanup_old_sessions()
        return memory
    
    def get_session(self, session_id: str) -> Optional[ShortTermMemory]:
        """Get session memory."""
        return self._sessions.get(session_id)
    
    def update_query(self, session_id: str, query: str):
        """Update current query."""
        if session_id in self._sessions:
            self._sessions[session_id].current_query = query
    
    def add_to_history(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ):
        """Add turn to conversation history."""
        if session_id in self._sessions:
            self._sessions[session_id].conversation_history.append({
                "user": user_message,
                "assistant": assistant_message,
                "timestamp": datetime.utcnow().isoformat(),
            })
    
    def get_history(
        self,
        session_id: str,
        max_turns: int = 5,
    ) -> List[Dict[str, str]]:
        """Get recent conversation history."""
        if session_id not in self._sessions:
            return []
        return self._sessions[session_id].conversation_history[-max_turns:]
    
    def clear_session(self, session_id: str):
        """Clear session memory."""
        if session_id in self._sessions:
            del self._sessions[session_id]
    
    def _cleanup_old_sessions(self):
        """Remove old sessions."""
        if len(self._sessions) <= self._max_sessions:
            return
        
        # Remove oldest half
        sessions_by_time = sorted(
            self._sessions.items(),
            key=lambda x: x[1].conversation_history[-1].get("timestamp", "") if x[1].conversation_history else "",
        )
        
        for session_id, _ in sessions_by_time[:len(sessions_by_time) // 2]:
            del self._sessions[session_id]


class LongTermMemoryManager:
    """
    Manages long-term memory across sessions.
    
    Long-term memory includes:
    - Conversation embeddings
    - Retrieval success patterns
    - Modality effectiveness history
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        storage_path: Optional[Path] = None,
    ):
        self.settings = settings or get_settings()
        self.storage_path = storage_path or Path(self.settings.data_dir) / "memory" / "long_term.json"
        self._store = MemoryStore(self.storage_path)
        self._users: Dict[str, LongTermMemory] = {}
        self._load_users()
    
    def _load_users(self):
        """Load user memories from store."""
        users_data = self._store.get("users", {})
        for user_id, data in users_data.items():
            self._users[user_id] = LongTermMemory(**data)
    
    def _save_users(self):
        """Save user memories to store."""
        users_data = {
            uid: mem.model_dump() for uid, mem in self._users.items()
        }
        self._store.set("users", users_data)
    
    def get_user_memory(self, user_id: str) -> LongTermMemory:
        """Get or create user memory."""
        if user_id not in self._users:
            self._users[user_id] = LongTermMemory(user_id=user_id)
        return self._users[user_id]
    
    def record_retrieval(
        self,
        user_id: str,
        query_embedding_id: str,
        modality: Modality,
        success_score: float,
        blocks_retrieved: int,
    ):
        """Record a retrieval operation for learning."""
        memory = self.get_user_memory(user_id)
        
        entry = RetrievalMemoryEntry(
            query_embedding_id=query_embedding_id,
            modality=modality,
            success_score=success_score,
            blocks_retrieved=blocks_retrieved,
        )
        
        memory.retrieval_patterns.append(entry)
        
        # Update modality effectiveness
        mod_key = modality.value
        current = memory.modality_effectiveness.get(mod_key, 0.5)
        # Exponential moving average
        memory.modality_effectiveness[mod_key] = 0.9 * current + 0.1 * success_score
        
        # Keep only recent patterns (last 1000)
        if len(memory.retrieval_patterns) > 1000:
            memory.retrieval_patterns = memory.retrieval_patterns[-1000:]
        
        self._save_users()
    
    def get_modality_effectiveness(
        self,
        user_id: str,
    ) -> Dict[str, float]:
        """Get modality effectiveness scores."""
        memory = self.get_user_memory(user_id)
        return memory.modality_effectiveness
    
    def get_similar_queries(
        self,
        user_id: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[str]:
        """Find similar past queries (requires embedding comparison)."""
        # This would require storing and comparing embeddings
        # Placeholder for now
        return []


class RetrievalMemoryManager:
    """
    Manages retrieval-specific memory for adaptive retrieval.
    
    Tracks:
    - Retrieval success/failure patterns
    - Modality effectiveness per query type
    - Confidence evolution
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        
        # Track modality performance
        self._modality_stats: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"success_count": 0, "total_count": 0, "avg_score": 0.5}
        )
        
        # Track query type patterns
        self._query_patterns: Dict[str, List[Modality]] = {}
    
    def record_retrieval_result(
        self,
        query: str,
        modality: Modality,
        success_score: float,
        blocks_retrieved: int,
    ):
        """Record retrieval result for learning."""
        mod_key = modality.value
        stats = self._modality_stats[mod_key]
        
        stats["total_count"] += 1
        if success_score >= 0.5:
            stats["success_count"] += 1
        
        # Update running average
        n = stats["total_count"]
        stats["avg_score"] = ((n - 1) * stats["avg_score"] + success_score) / n
    
    def get_recommended_modalities(
        self,
        query: str,
        detected_modalities: List[Modality],
    ) -> List[Modality]:
        """
        Recommend modalities based on past performance.
        
        Boosts modalities that have historically performed well.
        """
        # Sort by effectiveness
        modality_scores = []
        for modality in detected_modalities:
            stats = self._modality_stats.get(modality.value, {})
            score = stats.get("avg_score", 0.5)
            modality_scores.append((modality, score))
        
        # Sort by score descending
        modality_scores.sort(key=lambda x: x[1], reverse=True)
        
        return [m for m, _ in modality_scores]
    
    def get_adaptive_budget(
        self,
        base_budget: Dict[str, int],
    ) -> Dict[str, int]:
        """
        Adjust retrieval budget based on historical performance.
        """
        adjusted = {}
        
        for modality_str, count in base_budget.items():
            stats = self._modality_stats.get(modality_str, {})
            avg_score = stats.get("avg_score", 0.5)
            
            # Boost high-performing modalities
            if avg_score >= 0.7:
                adjusted[modality_str] = int(count * 1.2)
            elif avg_score <= 0.3:
                adjusted[modality_str] = max(1, int(count * 0.8))
            else:
                adjusted[modality_str] = count
        
        return adjusted
    
    def should_expand_retrieval(
        self,
        current_confidence: float,
        modality: Modality,
    ) -> bool:
        """Determine if retrieval should be expanded for this modality."""
        stats = self._modality_stats.get(modality.value, {})
        historical_avg = stats.get("avg_score", 0.5)
        
        # Expand if current confidence is below historical average
        return current_confidence < historical_avg - 0.1


class MemorySystem:
    """
    Unified memory system combining all memory types.
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        
        self.short_term = ShortTermMemoryManager(settings)
        self.long_term = LongTermMemoryManager(settings)
        self.retrieval = RetrievalMemoryManager(settings)
        
        logger.info("Memory system initialized")
    
    def create_session(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        query: str = "",
    ) -> ShortTermMemory:
        """Create a new session with optional user association."""
        session = self.short_term.create_session(session_id, query)
        
        if user_id:
            # Load user preferences
            user_memory = self.long_term.get_user_memory(user_id)
            # Could enhance session with user-specific settings
        
        return session
    
    def record_interaction(
        self,
        session_id: str,
        user_id: Optional[str],
        query: str,
        response: str,
        retrieval_results: Dict[str, Any],
    ):
        """Record a complete interaction."""
        # Update short-term memory
        self.short_term.add_to_history(session_id, query, response)
        
        # Update retrieval memory
        for modality_str, result in retrieval_results.items():
            try:
                modality = Modality(modality_str)
                self.retrieval.record_retrieval_result(
                    query=query,
                    modality=modality,
                    success_score=result.get("score", 0.5),
                    blocks_retrieved=result.get("count", 0),
                )
                
                # Update long-term if user is known
                if user_id:
                    self.long_term.record_retrieval(
                        user_id=user_id,
                        query_embedding_id="",  # Would store actual embedding ID
                        modality=modality,
                        success_score=result.get("score", 0.5),
                        blocks_retrieved=result.get("count", 0),
                    )
            except ValueError:
                continue
    
    def get_context_for_query(
        self,
        session_id: str,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get memory context for a new query."""
        context = {
            "conversation_history": [],
            "modality_preferences": {},
        }
        
        # Get conversation history
        session = self.short_term.get_session(session_id)
        if session:
            context["conversation_history"] = session.conversation_history[-5:]
        
        # Get user preferences
        if user_id:
            context["modality_preferences"] = self.long_term.get_modality_effectiveness(user_id)
        
        return context


# Singleton instance
_memory_system: Optional[MemorySystem] = None


def get_memory_system(settings: Optional[Settings] = None) -> MemorySystem:
    """Get or create memory system singleton."""
    global _memory_system
    if _memory_system is None:
        _memory_system = MemorySystem(settings)
    return _memory_system
