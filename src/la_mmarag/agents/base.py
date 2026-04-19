"""
Base agent class and context for LA-MMARAG agents.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from loguru import logger

from la_mmarag.config import Settings, get_settings
from la_mmarag.models import AgentMessage, AgentType, Modality


class AgentContext(BaseModel):
    """Context passed between agents during processing."""
    
    session_id: str
    query: str
    
    # Document context
    doc_ids: List[str] = Field(default_factory=list)
    
    # Processing state
    current_step: str = ""
    retrieval_attempts: int = 0
    
    # Retrieved content (block_ids)
    retrieved_blocks: List[str] = Field(default_factory=list)
    
    # Agent outputs
    agent_outputs: Dict[str, Any] = Field(default_factory=dict)
    
    # Conversation history
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    
    # Timing
    start_time: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        arbitrary_types_allowed = True


class BaseAgent(ABC):
    """
    Base class for all agents in the LA-MMARAG system.
    
    Each agent must:
    - Have clear responsibilities
    - Produce structured outputs
    - Estimate uncertainty
    - Support re-execution
    """
    
    agent_type: AgentType
    name: str
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        **kwargs,
    ):
        self.settings = settings or get_settings()
        self._initialize(**kwargs)
        logger.info(f"Agent initialized: {self.name}")
    
    def _initialize(self, **kwargs):
        """Override for custom initialization."""
        pass
    
    @abstractmethod
    async def execute(
        self,
        context: AgentContext,
        **kwargs,
    ) -> AgentMessage:
        """
        Execute the agent's primary function.
        
        Args:
            context: Current processing context
            **kwargs: Additional parameters
        
        Returns:
            AgentMessage with results
        """
        pass
    
    def create_message(
        self,
        content: Any,
        modality: Optional[Modality] = None,
        relevance_score: float = 0.0,
        uncertainty_score: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentMessage:
        """Create a standardized agent message."""
        return AgentMessage(
            agent_name=self.agent_type,
            content=content,
            modality=modality,
            relevance_score=relevance_score,
            uncertainty_score=uncertainty_score,
            metadata=metadata or {},
        )
    
    def estimate_uncertainty(
        self,
        scores: List[float],
        threshold: Optional[float] = None,
    ) -> float:
        """
        Estimate uncertainty based on relevance scores.
        
        Lower scores = higher uncertainty
        High variance = higher uncertainty
        """
        if not scores:
            return 1.0
        
        import numpy as np
        
        scores_arr = np.array(scores)
        mean_score = np.mean(scores_arr)
        std_score = np.std(scores_arr)
        
        # Uncertainty increases with lower mean and higher variance
        uncertainty = 1.0 - mean_score + (std_score * 0.5)
        uncertainty = max(0.0, min(1.0, uncertainty))
        
        return uncertainty
    
    def log_execution(
        self,
        context: AgentContext,
        message: AgentMessage,
    ):
        """Log agent execution for observability."""
        logger.info(
            f"Agent: {self.name} | "
            f"Session: {context.session_id} | "
            f"Relevance: {message.relevance_score:.2f} | "
            f"Uncertainty: {message.uncertainty_score:.2f}"
        )


class CompositeAgent(BaseAgent):
    """
    Agent that orchestrates multiple sub-agents.
    """
    
    def __init__(
        self,
        sub_agents: List[BaseAgent],
        settings: Optional[Settings] = None,
        **kwargs,
    ):
        self.sub_agents = sub_agents
        super().__init__(settings, **kwargs)
    
    async def execute_parallel(
        self,
        context: AgentContext,
        **kwargs,
    ) -> List[AgentMessage]:
        """Execute all sub-agents in parallel."""
        import asyncio
        
        tasks = [
            agent.execute(context, **kwargs)
            for agent in self.sub_agents
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        messages = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Sub-agent failed: {result}")
            else:
                messages.append(result)
        
        return messages
    
    async def execute_sequential(
        self,
        context: AgentContext,
        **kwargs,
    ) -> List[AgentMessage]:
        """Execute sub-agents sequentially."""
        messages = []
        
        for agent in self.sub_agents:
            try:
                message = await agent.execute(context, **kwargs)
                messages.append(message)
                # Update context with agent output
                context.agent_outputs[agent.name] = message.content
            except Exception as e:
                logger.error(f"Sub-agent {agent.name} failed: {e}")
        
        return messages
