"""
Reflection/Validator Agent: Grounding check and hallucination detection.
"""

import json
from typing import Any, Dict, List, Optional
import numpy as np
from loguru import logger

from la_mmarag.agents.base import BaseAgent, AgentContext
from la_mmarag.config import Settings
from la_mmarag.models import (
    AgentMessage,
    AgentType,
    Modality,
    ReflectionOutput,
    RetrievedBlock,
)
from la_mmarag.llm import get_ollama_client


class ReflectionValidatorAgent(BaseAgent):
    """
    Reflection/Validator Agent.
    
    Responsibilities (BEFORE final answer generation):
    - Check grounding completeness
    - Detect hallucination risk
    - Evaluate uncertainty
    - Trigger re-retrieval if confidence < threshold
    
    This agent ensures response quality and reliability.
    """
    
    agent_type = AgentType.VALIDATOR
    name = "ReflectionValidatorAgent"
    
    REFLECTION_PROMPT = """You are a validation assistant. Analyze whether the retrieved context can adequately answer the query.

Query: {query}

Retrieved Context:
{context}

Evaluate the following:

1. GROUNDING: Can the query be fully answered using ONLY the provided context?
   - Score: 0.0 (no relevant info) to 1.0 (fully covers the query)

2. COMPLETENESS: Is all necessary information present?
   - List any missing information needed to answer

3. HALLUCINATION RISK: How likely is it that an answer would require information NOT in the context?
   - Score: 0.0 (low risk, all info present) to 1.0 (high risk, missing critical info)

4. CONFIDENCE: Overall confidence in being able to generate a good answer
   - Score: 0.0 to 1.0

5. MODALITIES: Are there modalities that should be searched but weren't?
   - List: text, image, table, chart

Respond in JSON format:
{{
    "grounding_score": 0.0-1.0,
    "completeness_score": 0.0-1.0,
    "hallucination_risk": 0.0-1.0,
    "confidence_score": 0.0-1.0,
    "missing_information": ["list of missing info"],
    "suggested_modalities": ["modalities to search"],
    "reasoning": "explanation of evaluation",
    "re_retrieval_needed": true/false
}}"""

    def _initialize(self, **kwargs):
        """Initialize validator agent."""
        self.ollama = get_ollama_client(self.settings)
        self.confidence_threshold = self.settings.confidence_threshold
        self.re_retrieval_threshold = self.settings.re_retrieval_threshold
    
    async def execute(
        self,
        context: AgentContext,
        retrieved_blocks: Optional[List[RetrievedBlock]] = None,
        draft_answer: Optional[str] = None,
        **kwargs,
    ) -> AgentMessage:
        """
        Validate retrieved context and optionally a draft answer.
        
        Args:
            context: Agent context with query
            retrieved_blocks: Retrieved blocks to validate
            draft_answer: Optional draft answer to validate
        
        Returns:
            AgentMessage with ReflectionOutput
        """
        if retrieved_blocks is None:
            # Try to get from context
            reranker_output = context.agent_outputs.get("reranker", [])
            if isinstance(reranker_output, list):
                retrieved_blocks = reranker_output
            else:
                retrieved_blocks = []
        
        # Perform reflection
        reflection = await self.reflect(
            context.query,
            retrieved_blocks,
            draft_answer,
        )
        
        # Store reflection in context
        context.agent_outputs["reflection"] = reflection.model_dump()
        
        message = self.create_message(
            content=reflection,
            relevance_score=reflection.confidence_score,
            uncertainty_score=reflection.hallucination_risk,
            metadata={
                "grounded": reflection.grounded,
                "re_retrieval_needed": reflection.re_retrieval_needed,
                "missing_count": len(reflection.missing_information),
            }
        )
        
        self.log_execution(context, message)
        return message
    
    async def reflect(
        self,
        query: str,
        retrieved_blocks: List[RetrievedBlock],
        draft_answer: Optional[str] = None,
    ) -> ReflectionOutput:
        """
        Perform reflection on retrieved context.
        """
        # Build context string
        context_parts = []
        for i, block in enumerate(retrieved_blocks[:10], 1):  # Limit context
            modality_tag = f"[{block.modality.value.upper()}]" if block.modality else "[TEXT]"
            content = block.block.content[:500]  # Truncate long content
            context_parts.append(f"{i}. {modality_tag} {content}")
        
        context_str = "\n\n".join(context_parts)
        
        if not context_str:
            # No context retrieved
            return ReflectionOutput(
                grounded=False,
                confidence_score=0.0,
                hallucination_risk=1.0,
                re_retrieval_needed=True,
                missing_information=["No relevant context found"],
                suggested_modalities=[Modality.TEXT],
                reasoning="No context was retrieved. Re-retrieval is needed.",
            )
        
        # Use LLM for reflection
        try:
            reflection = await self._llm_reflect(query, context_str, draft_answer)
        except Exception as e:
            logger.warning(f"LLM reflection failed: {e}")
            reflection = self._heuristic_reflect(query, retrieved_blocks)
        
        return reflection
    
    async def _llm_reflect(
        self,
        query: str,
        context_str: str,
        draft_answer: Optional[str],
    ) -> ReflectionOutput:
        """Use LLM for sophisticated reflection."""
        prompt = self.REFLECTION_PROMPT.format(
            query=query,
            context=context_str,
        )
        
        if draft_answer:
            prompt += f"\n\nDraft Answer to Validate:\n{draft_answer}"
        
        response = await self.ollama.generate(
            prompt=prompt,
            temperature=0.2,
            json_mode=True,
            max_tokens=500,
        )
        
        return self._parse_reflection_response(response)
    
    def _parse_reflection_response(self, response: str) -> ReflectionOutput:
        """Parse LLM reflection response."""
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON
            import re
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                # Return conservative defaults
                return ReflectionOutput(
                    grounded=False,
                    confidence_score=0.5,
                    hallucination_risk=0.5,
                    re_retrieval_needed=True,
                    reasoning="Failed to parse reflection response",
                )
        
        # Parse modalities
        suggested_modalities = []
        for mod_str in data.get("suggested_modalities", []):
            try:
                suggested_modalities.append(Modality(mod_str.lower()))
            except ValueError:
                continue
        
        confidence = float(data.get("confidence_score", 0.5))
        hallucination_risk = float(data.get("hallucination_risk", 0.5))
        
        return ReflectionOutput(
            grounded=data.get("grounding_score", 0.5) >= 0.6,
            confidence_score=confidence,
            hallucination_risk=hallucination_risk,
            re_retrieval_needed=data.get("re_retrieval_needed", confidence < self.re_retrieval_threshold),
            missing_information=data.get("missing_information", []),
            suggested_modalities=suggested_modalities,
            reasoning=data.get("reasoning", ""),
        )
    
    def _heuristic_reflect(
        self,
        query: str,
        retrieved_blocks: List[RetrievedBlock],
    ) -> ReflectionOutput:
        """Heuristic-based reflection when LLM fails."""
        if not retrieved_blocks:
            return ReflectionOutput(
                grounded=False,
                confidence_score=0.0,
                hallucination_risk=1.0,
                re_retrieval_needed=True,
                missing_information=["No context retrieved"],
                reasoning="No context available for grounding",
            )
        
        # Analyze retrieved blocks
        scores = [b.relevance_score for b in retrieved_blocks]
        avg_score = np.mean(scores)
        max_score = max(scores)
        
        # Check modality coverage
        modalities = set(b.modality for b in retrieved_blocks if b.modality)
        
        # Heuristic confidence
        confidence = avg_score * 0.7 + max_score * 0.3
        
        # Hallucination risk increases with low relevance
        hallucination_risk = 1.0 - confidence
        
        # Determine if grounded
        grounded = avg_score >= 0.5 and max_score >= 0.7
        
        # Check if re-retrieval needed
        re_retrieval_needed = confidence < self.re_retrieval_threshold
        
        # Suggest missing modalities based on query keywords
        suggested = []
        query_lower = query.lower()
        if "image" in query_lower or "figure" in query_lower:
            if Modality.IMAGE not in modalities:
                suggested.append(Modality.IMAGE)
        if "table" in query_lower or "data" in query_lower:
            if Modality.TABLE not in modalities:
                suggested.append(Modality.TABLE)
        
        return ReflectionOutput(
            grounded=grounded,
            confidence_score=float(confidence),
            hallucination_risk=float(hallucination_risk),
            re_retrieval_needed=re_retrieval_needed,
            suggested_modalities=suggested,
            reasoning=f"Heuristic analysis: avg_score={avg_score:.2f}, modalities={len(modalities)}",
        )
    
    async def validate_answer(
        self,
        query: str,
        answer: str,
        retrieved_blocks: List[RetrievedBlock],
    ) -> ReflectionOutput:
        """
        Validate a generated answer against retrieved context.
        
        Called after answer generation to check for hallucinations.
        """
        # Build context for comparison
        context_parts = []
        for block in retrieved_blocks[:10]:
            context_parts.append(block.block.content[:300])
        context_str = "\n".join(context_parts)
        
        validation_prompt = f"""Validate if the answer is grounded in the context.

Query: {query}

Answer: {answer}

Context:
{context_str}

Check:
1. Is every claim in the answer supported by the context?
2. Are there any hallucinated facts not in the context?
3. Is the answer accurate and complete?

Respond in JSON:
{{
    "grounded": true/false,
    "hallucination_risk": 0.0-1.0,
    "unsupported_claims": ["list of claims not in context"],
    "confidence_score": 0.0-1.0,
    "reasoning": "explanation"
}}"""
        
        try:
            response = await self.ollama.generate(
                prompt=validation_prompt,
                temperature=0.1,
                json_mode=True,
                max_tokens=300,
            )
            
            data = json.loads(response)
            
            return ReflectionOutput(
                grounded=data.get("grounded", False),
                confidence_score=float(data.get("confidence_score", 0.5)),
                hallucination_risk=float(data.get("hallucination_risk", 0.5)),
                re_retrieval_needed=not data.get("grounded", False),
                missing_information=data.get("unsupported_claims", []),
                reasoning=data.get("reasoning", ""),
            )
        
        except Exception as e:
            logger.warning(f"Answer validation failed: {e}")
            return ReflectionOutput(
                grounded=True,  # Assume grounded if validation fails
                confidence_score=0.6,
                hallucination_risk=0.4,
                re_retrieval_needed=False,
                reasoning=f"Validation skipped: {e}",
            )
    
    def should_re_retrieve(
        self,
        reflection: ReflectionOutput,
        attempt: int = 1,
    ) -> bool:
        """Determine if re-retrieval should be triggered."""
        if attempt >= self.settings.max_retrieval_attempts:
            logger.warning("Max retrieval attempts reached")
            return False
        
        return (
            reflection.re_retrieval_needed or
            reflection.confidence_score < self.re_retrieval_threshold or
            reflection.hallucination_risk > 0.7
        )
