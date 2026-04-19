"""
Planner Agent: Query understanding and task decomposition.
"""

import json
import re
from typing import Any, Dict, List, Optional
from loguru import logger

from la_mmarag.agents.base import BaseAgent, AgentContext
from la_mmarag.config import Settings
from la_mmarag.models import (
    AgentMessage,
    AgentType,
    Modality,
    PlannerOutput,
    RetrievalBudget,
    TaskDecomposition,
)
from la_mmarag.llm import get_ollama_client


class PlannerAgent(BaseAgent):
    """
    Planner Agent for query understanding and task decomposition.
    
    Responsibilities:
    - Understand user intent
    - Detect required modalities
    - Identify layout reasoning requirements
    - Decompose multi-step tasks
    - Allocate retrieval budget per modality
    """
    
    agent_type = AgentType.PLANNER
    name = "PlannerAgent"
    
    PLANNER_SYSTEM_PROMPT = """You are a query analysis and planning agent for a multimodal RAG system.

Your task is to analyze user queries and create an execution plan.

For each query, determine:
1. User intent (what they want to know)
2. Required modalities (text, image, table, chart)
3. Whether layout/structural reasoning is needed
4. Task decomposition if multi-step
5. Retrieval budget allocation

Respond in JSON format with this structure:
{
    "intent": "brief description of user intent",
    "required_modalities": ["text", "image", "table", "chart"],
    "layout_reasoning_needed": true/false,
    "tasks": [
        {
            "task_id": "1",
            "description": "task description",
            "modalities": ["text"],
            "priority": 1
        }
    ],
    "retrieval_budget": {
        "text": 5,
        "image": 3,
        "table": 2,
        "chart": 2
    },
    "confidence": 0.85
}

Guidelines:
- If query mentions "figure", "image", "picture", "diagram" -> include "image"
- If query mentions "table", "data", "numbers", "statistics" -> include "table"  
- If query mentions "chart", "graph", "plot", "trend" -> include "chart"
- If query asks about relationships between elements -> layout_reasoning_needed = true
- Allocate higher budget to more relevant modalities
- Confidence should reflect how clear the query intent is"""

    MODALITY_KEYWORDS = {
        Modality.IMAGE: [
            "image", "picture", "figure", "diagram", "photo",
            "illustration", "visual", "show", "display"
        ],
        Modality.TABLE: [
            "table", "row", "column", "data", "statistics",
            "numbers", "values", "comparison"
        ],
        Modality.CHART: [
            "chart", "graph", "plot", "trend", "bar", "line",
            "pie", "histogram", "visualization"
        ],
    }
    
    LAYOUT_KEYWORDS = [
        "section", "following", "above", "below", "related",
        "reference", "mentioned", "according to", "as shown in"
    ]

    FEW_SHOT_INTENT_EXAMPLES = """
Example 1
Query: Explain Figure 2 and what it resembles.
Intent profile:
- visual_intent: 0.95
- table_intent: 0.10
- comparison_intent: 0.15
Rewrite: Explain Figure 2, describe the main visual content, and mention what the image most resembles.

Example 2
Query: Compare LTE and 5G throughput from the table.
Intent profile:
- visual_intent: 0.20
- table_intent: 0.90
- comparison_intent: 0.95
Rewrite: Compare LTE versus 5G throughput using the table values and highlight key differences.

Example 3
Query: Summarize the document.
Intent profile:
- visual_intent: 0.20
- table_intent: 0.20
- comparison_intent: 0.10
Rewrite: Summarize the key points from text, figures, and tables if available.
"""
    
    def _initialize(self, **kwargs):
        """Initialize planner agent."""
        self.ollama = get_ollama_client(self.settings)
    
    async def execute(
        self,
        context: AgentContext,
        **kwargs,
    ) -> AgentMessage:
        """
        Analyze query and create execution plan.
        
        Args:
            context: Agent context with query
        
        Returns:
            AgentMessage with PlannerOutput
        """
        query = context.query
        logger.info(f"Planning query: {query[:100]}...")
        
        # Use LLM for complex planning, with robust fallback
        planner_output = None
        try:
            planner_output = await self._plan_with_llm(query, context)
        except Exception as e:
            logger.warning(f"LLM planning failed: {e}")
        
        # Fallback to heuristic if LLM failed
        if planner_output is None:
            logger.info("Using heuristic planner")
            planner_output = self._plan_heuristic(query)
        
        # Store in context
        context.agent_outputs["planner"] = planner_output.model_dump()
        intent_profile = self._calculate_intent_profile(query)
        rewritten_query = self._rewrite_query_for_retrieval(query, intent_profile)
        context.agent_outputs["planner_intent_profile"] = intent_profile
        context.agent_outputs["planner_retrieval_query"] = rewritten_query
        
        message = self.create_message(
            content=planner_output,
            modality=Modality.TEXT,
            relevance_score=planner_output.confidence,
            uncertainty_score=1.0 - planner_output.confidence,
            metadata={
                "modalities": [m.value for m in planner_output.required_modalities],
                "task_count": len(planner_output.task_decomposition),
                "intent_profile": intent_profile,
                "rewritten_query": rewritten_query,
            }
        )
        
        self.log_execution(context, message)
        return message
    
    async def _plan_with_llm(
        self,
        query: str,
        context: AgentContext,
    ) -> PlannerOutput:
        """Use LLM for query planning."""
        # Include conversation history for context
        history_context = ""
        if context.conversation_history:
            recent = context.conversation_history[-3:]  # Last 3 turns
            history_context = "\nRecent conversation:\n"
            for turn in recent:
                history_context += f"User: {turn.get('user', '')}\n"
                history_context += f"Assistant: {turn.get('assistant', '')[:200]}...\n"
        
        # Few-shot prompt to improve intent detection for image/table/comparison queries.
        prompt = f"""Analyze this query: "{query}"
{history_context}

    Few-shot intent patterns:
    {self.FEW_SHOT_INTENT_EXAMPLES}

Return JSON with these fields:
- "intent": what the user wants (1-2 words)
- "required_modalities": list like ["text"] or ["text", "table", "image"]  
- "layout_reasoning_needed": true or false
- "confidence": number 0.0 to 1.0

Example: {{"intent": "information lookup", "required_modalities": ["text"], "layout_reasoning_needed": false, "confidence": 0.8}}

JSON:"""
        
        response = await self.ollama.generate(
            prompt=prompt,
            system="You analyze queries and return JSON. Be concise.",
            temperature=0.2,
            json_mode=False,  # Disabled for better compatibility with smaller models
        )
        
        return self._parse_llm_response(response, query)
    
    def _parse_llm_response(
        self,
        response: str,
        query: str,
    ) -> PlannerOutput:
        """Parse LLM response into PlannerOutput."""
        logger.debug(f"Parsing LLM response: {response[:500]}...")
        
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON
            import re
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    logger.warning("Failed to parse JSON from LLM response, using heuristic")
                    return self._plan_heuristic(query)
            else:
                # Fallback to heuristic
                logger.warning("No JSON found in LLM response, using heuristic")
                return self._plan_heuristic(query)
        
        logger.debug(f"Parsed data: {data}")
        
        # Validate expected fields exist
        if "required_modalities" not in data and "modalities" not in data:
            logger.warning("LLM returned unexpected format, using heuristic")
            return self._plan_heuristic(query)
        
        # Parse modalities
        modalities = []
        for mod_str in data.get("required_modalities", ["text"]):
            try:
                modalities.append(Modality(mod_str.lower()))
            except ValueError:
                continue
        
        if not modalities:
            modalities = [Modality.TEXT]
        
        # Parse tasks
        tasks = []
        for task_data in data.get("tasks", []):
            task_modalities = []
            for mod_str in task_data.get("modalities", ["text"]):
                try:
                    task_modalities.append(Modality(mod_str.lower()))
                except ValueError:
                    continue
            
            tasks.append(TaskDecomposition(
                task_id=str(task_data.get("task_id", len(tasks) + 1)),
                description=task_data.get("description", ""),
                required_modalities=task_modalities or [Modality.TEXT],
                priority=task_data.get("priority", 1),
                dependencies=task_data.get("dependencies", []),
            ))

        if not tasks:
            tasks = self._decompose_tasks_heuristic(query, modalities)
        
        # Parse budget
        budget_data = data.get("retrieval_budget", {})
        budget = RetrievalBudget(
            text=budget_data.get("text", 5),
            image=budget_data.get("image", 3),
            table=budget_data.get("table", 2),
            chart=budget_data.get("chart", 2),
        )
        
        try:
            output = PlannerOutput(
                query=query,
                intent=data.get("intent", "Information retrieval"),
                task_decomposition=tasks,
                required_modalities=modalities,
                layout_reasoning_needed=data.get("layout_reasoning_needed", False),
                retrieval_budget=budget,
                confidence=float(data.get("confidence", 0.7)),
            )
            return self._apply_intent_aware_adjustments(output)
        except Exception as e:
            logger.warning(f"Failed to create PlannerOutput: {e}, using heuristic")
            return self._plan_heuristic(query)
    
    def _plan_heuristic(self, query: str) -> PlannerOutput:
        """Heuristic-based planning without LLM."""
        query_lower = query.lower()
        
        # Detect modalities
        modalities = [Modality.TEXT]  # Always include text
        
        for modality, keywords in self.MODALITY_KEYWORDS.items():
            for keyword in keywords:
                if keyword in query_lower:
                    if modality not in modalities:
                        modalities.append(modality)
                    break
        
        # Detect layout reasoning need
        layout_needed = any(kw in query_lower for kw in self.LAYOUT_KEYWORDS)
        
        # Calculate budget based on detected modalities
        budget = RetrievalBudget(
            text=5,
            image=3 if Modality.IMAGE in modalities else 1,
            table=3 if Modality.TABLE in modalities else 1,
            chart=3 if Modality.CHART in modalities else 1,
        )
        
        tasks = self._decompose_tasks_heuristic(query, modalities)
        
        # Determine intent
        intent = self._detect_intent(query_lower)
        
        output = PlannerOutput(
            query=query,
            intent=intent,
            task_decomposition=tasks,
            required_modalities=modalities,
            layout_reasoning_needed=layout_needed,
            retrieval_budget=budget,
            confidence=0.6,  # Lower confidence for heuristic
        )
        return self._apply_intent_aware_adjustments(output)

    def _decompose_tasks_heuristic(
        self,
        query: str,
        modalities: List[Modality],
    ) -> List[TaskDecomposition]:
        """Build lightweight multi-step tasks when the query implies multiple hops."""
        cleaned_query = query.strip().rstrip("?")
        lowered = cleaned_query.lower()

        comparison_match = re.search(
            r"(?:compare|difference between|distinguish between|versus|vs\.?)(.*)",
            cleaned_query,
            re.IGNORECASE,
        )
        if comparison_match:
            remainder = comparison_match.group(1).strip()
            entities = [part.strip(" ,.") for part in re.split(r"\b(?:and|vs\.?|versus)\b", remainder) if part.strip(" ,.")]
            if len(entities) >= 2:
                return [
                    TaskDecomposition(
                        task_id="1",
                        description=f"Find the key evidence about {entities[0]}",
                        required_modalities=modalities,
                        priority=1,
                    ),
                    TaskDecomposition(
                        task_id="2",
                        description=f"Find the key evidence about {entities[1]}",
                        required_modalities=modalities,
                        priority=2,
                    ),
                    TaskDecomposition(
                        task_id="3",
                        description=f"Compare {entities[0]} and {entities[1]} using the gathered evidence",
                        required_modalities=[Modality.TEXT],
                        priority=3,
                        dependencies=["1", "2"],
                    ),
                ]

        clause_parts = [
            part.strip(" ,.")
            for part in re.split(r"\b(?:and then|then|after that|next|;|\.)\b", cleaned_query, flags=re.IGNORECASE)
            if part.strip(" ,.")
        ]
        if len(clause_parts) > 1:
            tasks = []
            for index, part in enumerate(clause_parts, start=1):
                tasks.append(TaskDecomposition(
                    task_id=str(index),
                    description=part,
                    required_modalities=modalities,
                    priority=index,
                    dependencies=[str(index - 1)] if index > 1 else [],
                ))
            tasks.append(TaskDecomposition(
                task_id=str(len(tasks) + 1),
                description="Synthesize the intermediate findings into a final answer",
                required_modalities=[Modality.TEXT],
                priority=len(tasks) + 1,
                dependencies=[task.task_id for task in tasks],
            ))
            return tasks

        if len(cleaned_query.split()) > 14 and any(keyword in lowered for keyword in ["why", "how", "explain", "analyze"]):
            return [
                TaskDecomposition(
                    task_id="1",
                    description=f"Retrieve the most relevant evidence for: {cleaned_query}",
                    required_modalities=modalities,
                    priority=1,
                ),
                TaskDecomposition(
                    task_id="2",
                    description="Synthesize the evidence into a grounded explanation",
                    required_modalities=[Modality.TEXT],
                    priority=2,
                    dependencies=["1"],
                ),
            ]

        return [TaskDecomposition(
            task_id="1",
            description=f"Retrieve relevant information for: {cleaned_query[:100]}",
            required_modalities=modalities,
            priority=1,
        )]
    
    def _detect_intent(self, query: str) -> str:
        """Detect query intent."""
        if any(q in query for q in ["what is", "define", "explain"]):
            return "Definition/Explanation"
        elif any(q in query for q in ["how to", "how do"]):
            return "Procedural/How-to"
        elif any(q in query for q in ["why", "reason"]):
            return "Causal explanation"
        elif any(q in query for q in ["compare", "difference", "versus"]):
            return "Comparison"
        elif any(q in query for q in ["list", "enumerate"]):
            return "Enumeration"
        elif any(q in query for q in ["where", "location"]):
            return "Location/Reference"
        else:
            return "Information retrieval"

    def _calculate_intent_profile(self, query: str) -> Dict[str, float]:
        """Score intent dimensions used to steer modality choice and retrieval phrasing."""
        q = query.lower()

        visual_cues = [
            "image", "picture", "figure", "diagram", "photo", "visual", "illustration",
            "looks like", "resembles", "what does it show", "what do you see",
            "marksheet", "report card", "transcript", "scan", "scanned",
        ]
        table_cues = [
            "table", "row", "column", "dataset", "statistics", "values", "numbers",
            "from the table", "tabular",
            "marks", "grade", "grades", "subject", "subjects", "score", "scores", "cgpa", "gpa",
        ]
        comparison_cues = [
            "compare", "difference", "versus", "vs", "distinguish", "contrast", "better than",
        ]

        def score(cues: List[str], base: float = 0.1) -> float:
            hits = sum(1 for cue in cues if cue in q)
            return max(0.0, min(1.0, base + 0.22 * hits))

        profile = {
            "visual_intent": score(visual_cues),
            "table_intent": score(table_cues),
            "comparison_intent": score(comparison_cues),
        }
        if len(query.split()) > 10:
            profile["comparison_intent"] = min(1.0, profile["comparison_intent"] + 0.05)
        if any(token in q for token in ["marks", "grade", "subject", "transcript", "report card"]):
            profile["table_intent"] = min(1.0, profile["table_intent"] + 0.15)
            profile["visual_intent"] = min(1.0, profile["visual_intent"] + 0.15)
        return profile

    def _rewrite_query_for_retrieval(self, query: str, intent_profile: Dict[str, float]) -> str:
        """Rewrite query to make retrieval intent explicit for downstream retrievers."""
        rewritten = query.strip()
        additions: List[str] = []

        if intent_profile.get("visual_intent", 0.0) >= 0.5:
            additions.append(
                "Focus on figure/image evidence and describe what the visual content resembles."
            )
        if intent_profile.get("table_intent", 0.0) >= 0.5:
            additions.append("Use table values and numeric evidence where available.")
        if intent_profile.get("comparison_intent", 0.0) >= 0.5:
            additions.append("Highlight key similarities and differences explicitly.")

        if additions:
            rewritten = f"{rewritten}\n\nRetrieval focus: " + " ".join(additions)

        return rewritten

    def _apply_intent_aware_adjustments(self, output: PlannerOutput) -> PlannerOutput:
        """Adjust modalities and budgets according to computed intent profile."""
        intent_profile = self._calculate_intent_profile(output.query)

        required = list(output.required_modalities)
        if intent_profile.get("visual_intent", 0.0) >= 0.45 and Modality.IMAGE not in required:
            required.append(Modality.IMAGE)
        if intent_profile.get("table_intent", 0.0) >= 0.45 and Modality.TABLE not in required:
            required.append(Modality.TABLE)

        budget = output.retrieval_budget
        if intent_profile.get("visual_intent", 0.0) >= 0.65:
            budget.image = max(budget.image, 4)
        if intent_profile.get("table_intent", 0.0) >= 0.65:
            budget.table = max(budget.table, 4)
        if intent_profile.get("comparison_intent", 0.0) >= 0.65:
            budget.text = max(budget.text, 6)

        output.required_modalities = required
        output.retrieval_budget = budget
        return output
    
    async def replan(
        self,
        context: AgentContext,
        feedback: Dict[str, Any],
    ) -> PlannerOutput:
        """
        Replan based on feedback from other agents.
        
        Called when:
        - High uncertainty in retrieval
        - Insufficient grounding
        - Modal conflict
        """
        original_plan = context.agent_outputs.get("planner", {})
        
        # Adjust budget based on feedback
        new_budget = RetrievalBudget(**original_plan.get("retrieval_budget", {}))
        
        if feedback.get("insufficient_text"):
            new_budget.text += 3
        if feedback.get("insufficient_images"):
            new_budget.image += 2
        if feedback.get("insufficient_tables"):
            new_budget.table += 2
        
        # Add missing modalities
        missing = feedback.get("missing_modalities", [])
        modalities = [Modality(m) for m in original_plan.get("required_modalities", ["text"])]
        for mod_str in missing:
            try:
                mod = Modality(mod_str)
                if mod not in modalities:
                    modalities.append(mod)
            except ValueError:
                continue
        
        logger.info(f"Replanning with adjusted budget: {new_budget}")
        
        return PlannerOutput(
            query=context.query,
            intent=original_plan.get("intent", "Information retrieval"),
            task_decomposition=[],
            required_modalities=modalities,
            layout_reasoning_needed=original_plan.get("layout_reasoning_needed", False),
            retrieval_budget=new_budget,
            confidence=0.5,  # Lower confidence for replan
        )
