"""
Orchestration Engine for LA-MMARAG Framework.
Coordinates agents and manages the RAG pipeline.
"""

import asyncio
import uuid
import time
import re
from pathlib import Path
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger

from la_mmarag.config import Settings, get_settings
from la_mmarag.models import (
    AgentMessage,
    ContentBlock,
    FinalResponse,
    LayoutGraph,
    Modality,
    PlannerOutput,
    ReflectionOutput,
    RetrievalBudget,
    RetrievedBlock,
)
from la_mmarag.agents.base import AgentContext
from la_mmarag.agents import (
    DocumentDecomposerAgent,
    PDFDecomposerAgent,
    PlannerAgent,
    TextRetrievalAgent,
    ImageRetrievalAgent,
    TableRetrievalAgent,
    LayoutGraphAgent,
    CrossModalFusionAgent,
    CrossEncoderReranker,
    ReflectionValidatorAgent,
    ReasoningAgent,
)
from la_mmarag.memory import get_memory_system
from la_mmarag.cache import get_response_cache


class PipelineStage(str, Enum):
    """Pipeline execution stages."""
    PLANNING = "planning"
    RETRIEVAL = "retrieval"
    FUSION = "fusion"
    RERANKING = "reranking"
    REFLECTION = "reflection"
    GENERATION = "generation"


@dataclass
class PipelineState:
    """State tracked during pipeline execution."""
    session_id: str
    query: str
    context: AgentContext
    
    # Stage outputs
    planner_output: Optional[PlannerOutput] = None
    retrieved_blocks: Dict[Modality, List[RetrievedBlock]] = field(default_factory=dict)
    fused_blocks: List[RetrievedBlock] = field(default_factory=list)
    reranked_blocks: List[RetrievedBlock] = field(default_factory=list)
    reflection: Optional[ReflectionOutput] = None
    final_response: Optional[FinalResponse] = None
    subtask_summaries: List[Dict[str, Any]] = field(default_factory=list)
    
    # Metrics
    timings: Dict[str, float] = field(default_factory=dict)
    retrieval_attempts: int = 0
    
    # Status
    current_stage: PipelineStage = PipelineStage.PLANNING
    error: Optional[str] = None


class RAGOrchestrator:
    """
    Main orchestrator for the LA-MMARAG pipeline.
    
    Coordinates:
    1. Query planning
    2. Parallel retrieval across modalities
    3. Cross-modal fusion
    4. Reranking
    5. Reflection and re-retrieval
    6. Final answer generation
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.memory = get_memory_system(self.settings)
        
        # Initialize response cache
        self.cache = get_response_cache(
            max_size=100,
            default_ttl=self.settings.cache_ttl_seconds,
            enabled=self.settings.enable_response_cache,
        )
        
        # Initialize agents
        self._init_agents()
        
        # Document store
        self._documents: Dict[str, Dict[str, Any]] = {}
        self._blocks: Dict[str, ContentBlock] = {}
        self._layout_graphs: Dict[str, LayoutGraph] = {}
        
        logger.info("RAG Orchestrator initialized")
    
    def _init_agents(self):
        """Initialize all agents."""
        self.document_decomposer = DocumentDecomposerAgent(self.settings)
        self.pdf_decomposer = PDFDecomposerAgent(self.settings)
        self.planner = PlannerAgent(self.settings)
        self.text_retriever = TextRetrievalAgent(self.settings)
        self.image_retriever = ImageRetrievalAgent(self.settings)
        self.table_retriever = TableRetrievalAgent(self.settings)
        self.layout_agent = LayoutGraphAgent(self.settings)
        self.fusion_agent = CrossModalFusionAgent(self.settings)
        self.reranker = CrossEncoderReranker(self.settings)
        self.validator = ReflectionValidatorAgent(self.settings)
        self.reasoning_agent = ReasoningAgent(self.settings)
    
    # ==================== DOCUMENT INGESTION ====================
    
    async def ingest_pdf(
        self,
        pdf_path: str = None,
        pdf_bytes: bytes = None,
    ) -> Dict[str, Any]:
        return await self.ingest_document(
            file_path=pdf_path,
            file_bytes=pdf_bytes,
            file_name=Path(pdf_path).name if pdf_path else "uploaded.pdf",
            mime_type="application/pdf",
        )

    async def ingest_document(
        self,
        file_path: Optional[str] = None,
        file_bytes: Optional[bytes] = None,
        file_name: Optional[str] = None,
        mime_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a supported document.
        
        Returns document info including doc_id and block counts.
        """
        # Create temporary context for decomposition
        context = AgentContext(
            session_id=str(uuid.uuid4()),
            query="document_ingestion",
        )

        # Decompose input document
        message = await self.document_decomposer.execute(
            context,
            file_path=file_path,
            file_bytes=file_bytes,
            file_name=file_name,
            mime_type=mime_type,
        )

        result = message.content
        doc_id = result["doc_id"]
        raw_blocks = result["blocks"]
        layout_graph = result["layout_graph"]
        source_type = result.get("source_type", "pdf")
        filename = result.get("filename", file_name or file_path or doc_id)
        
        # Apply semantic chunking for better retrieval (if enabled)
        if self.settings.enable_semantic_chunking:
            from la_mmarag.chunking import get_semantic_chunker, ChunkConfig
            
            chunker = get_semantic_chunker(ChunkConfig(
                min_chunk_size=self.settings.chunk_min_size,
                max_chunk_size=self.settings.chunk_max_size,
                overlap_size=self.settings.chunk_overlap,
                preserve_sections=True,
                include_header_context=self.settings.include_section_headers,
            ))
            
            # Separate text blocks for chunking, keep other blocks as-is
            text_blocks = [b for b in raw_blocks if b.type.value in ["paragraph", "heading", "list"]]
            other_blocks = [b for b in raw_blocks if b.type.value not in ["paragraph", "heading", "list"]]
            
            # Apply semantic chunking to text blocks
            chunked_blocks, section_map = chunker.chunk_document(text_blocks, doc_id)
            
            # Combine chunked text blocks with other blocks (images, tables, charts)
            blocks = chunked_blocks + other_blocks
            
            logger.info(f"Semantic chunking: {len(raw_blocks)} raw blocks -> {len(blocks)} chunks")
        else:
            blocks = raw_blocks
            logger.info(f"Chunking disabled, using {len(blocks)} raw blocks")

        # Attach stable source metadata to all indexed blocks so citations can resolve to uploaded files.
        for block in blocks:
            block.metadata = dict(block.metadata or {})
            block.metadata["filename"] = filename
            block.metadata["source_type"] = source_type
            block.metadata["source_document"] = filename
        
        # Store blocks
        for block in blocks:
            self._blocks[block.block_id] = block
        
        # Store layout graph
        self._layout_graphs[doc_id] = layout_graph
        
        # Index blocks in retrieval agents
        await self._index_blocks(blocks, layout_graph)
        
        # Store document info
        self._documents[doc_id] = {
            "doc_id": doc_id,
            "block_count": len(blocks),
            "stats": result["stats"],
            "source_type": source_type,
            "filename": filename,
        }

        logger.info(
            f"Ingested {source_type} document {doc_id} with {len(blocks)} blocks"
        )
        logger.debug(f"Documents stored: {list(self._documents.keys())}")
        logger.debug(f"Orchestrator ID: {id(self)}")

        return self._documents[doc_id]
    
    async def _index_blocks(
        self,
        blocks: List[ContentBlock],
        layout_graph: LayoutGraph,
    ):
        """Index blocks in all retrieval agents."""
        from la_mmarag.llm import get_embedding_service
        
        embedding_service = get_embedding_service(self.settings)
        
        # Separate by type
        text_blocks = []
        image_blocks = []
        table_blocks = []
        
        for block in blocks:
            if block.type.value in ["paragraph", "heading", "list", "caption", "equation", "code"]:
                text_blocks.append(block)
            elif block.type.value in ["image", "chart"]:
                image_blocks.append(block)
            elif block.type.value == "table":
                table_blocks.append(block)
        
        # Generate embeddings for text blocks
        text_embeddings = {}
        if text_blocks:
            texts = [b.content for b in text_blocks]
            embeddings = await embedding_service.embed_text(texts)
            for block, emb in zip(text_blocks, embeddings):
                text_embeddings[block.block_id] = emb
        
        # Index in agents
        self.text_retriever.index_blocks(text_blocks, text_embeddings)
        self.image_retriever.index_blocks(image_blocks)
        self.table_retriever.index_blocks(table_blocks)
        
        # Index layout graph
        self.layout_agent.index_blocks(blocks)
        self.layout_agent.index_layout_graph(layout_graph)
    
    # ==================== QUERY EXECUTION ====================
    
    def _should_use_fast_mode(self, query: str) -> bool:
        """Determine if fast mode should be used for this query."""
        if not self.settings.enable_fast_mode:
            return False

        query_lower = query.lower()

        # Disable fast mode for queries that usually need deeper multimodal grounding.
        grounding_terms = [
            "marks", "grade", "subject", "report card", "transcript", "table", "figure",
            "compare", "difference", "distinguish", "chart", "graph", "image",
        ]
        if any(term in query_lower for term in grounding_terms):
            return False

        # If indexed data contains visual blocks, prefer standard mode for safer grounding.
        if any(block.type.value in {"image", "chart"} for block in self._blocks.values()):
            return False
        
        # Simple heuristics for fast mode
        word_count = len(query.split())
        
        # Short queries use fast mode
        if word_count <= self.settings.fast_mode_threshold:
            return True
        
        return False

    def _resolve_doc_scope(self, requested_doc_ids: Optional[List[str]]) -> List[str]:
        """Resolve requested document IDs to currently indexed documents."""
        available_doc_ids = list(self._documents.keys())
        if not requested_doc_ids:
            return available_doc_ids

        valid_doc_ids = [doc_id for doc_id in requested_doc_ids if doc_id in self._documents]
        if not valid_doc_ids:
            logger.warning("Requested doc_ids are not indexed; using all documents")
            return available_doc_ids
        return valid_doc_ids

    async def _route_document_scope(
        self,
        query_text: str,
        candidate_doc_ids: List[str],
        max_docs: int = 4,
        min_docs: int = 2,
    ) -> List[str]:
        """Route query to the most relevant documents for multi-document workloads."""
        if len(candidate_doc_ids) <= max_docs:
            return candidate_doc_ids

        query_terms = {
            token
            for token in re.findall(r"[a-zA-Z0-9]+", query_text.lower())
            if len(token) >= 3
        }

        async def _score_doc(doc_id: str) -> Tuple[str, float]:
            filename = str(self._documents.get(doc_id, {}).get("filename", "")).lower()
            filename_terms = {
                token
                for token in re.findall(r"[a-zA-Z0-9]+", filename)
                if len(token) >= 3
            }
            lexical_bonus = 0.08 if query_terms and (query_terms & filename_terms) else 0.0

            text_hits = await self.text_retriever.retrieve(
                query_text,
                top_k=2,
                use_mmr=False,
                doc_ids=[doc_id],
            )
            score = text_hits[0].relevance_score if text_hits else 0.0
            return doc_id, score + lexical_bonus

        scores = await asyncio.gather(*[_score_doc(doc_id) for doc_id in candidate_doc_ids])
        ranked = sorted(scores, key=lambda item: item[1], reverse=True)

        selected = [doc_id for doc_id, score in ranked[:max_docs] if score > 0.0]
        floor = min(max(1, min_docs), len(candidate_doc_ids), max_docs)

        # Ensure at least a small multi-document scope for bridge-style questions.
        if len(selected) < floor:
            selected = [doc_id for doc_id, _ in ranked[:floor]]

        logger.debug(f"Doc routing selected: {selected}")
        return selected
    
    async def query(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        fast_mode: Optional[bool] = None,
        use_cache: bool = True,
    ) -> FinalResponse:
        """
        Execute a query through the RAG pipeline.
        
        Args:
            query: User query
            session_id: Optional session ID for conversation continuity
            user_id: Optional user ID for personalization
            fast_mode: Force fast/standard mode (None = auto-detect)
            use_cache: Whether to use response caching
        
        Returns:
            FinalResponse with answer, citations, and metadata
        """
        session_id = session_id or str(uuid.uuid4())
        using_explicit_scope = bool(doc_ids)
        doc_ids = self._resolve_doc_scope(doc_ids)

        # Auto-route query to a tighter document scope for multi-document corpora.
        if not using_explicit_scope and len(doc_ids) > 1:
            doc_ids = await self._route_document_scope(query, doc_ids, max_docs=4, min_docs=2)
        
        # Check cache first
        if use_cache:
            cached = self.cache.get(query, doc_ids)
            if cached is not None:
                logger.info(f"Cache hit for query: {query[:50]}...")
                # Update timing to indicate cache hit
                cached.processing_time_ms = 1.0  # Near-instant
                return cached
        
        # Determine if fast mode should be used
        use_fast_mode = fast_mode if fast_mode is not None else self._should_use_fast_mode(query)
        
        # Initialize state
        context = AgentContext(
            session_id=session_id,
            query=query,
            doc_ids=doc_ids,
        )
        
        # Ensure session exists and load conversation history
        self.memory.create_session(session_id, user_id=user_id, query=query)
        memory_context = self.memory.get_context_for_query(session_id, user_id)
        context.conversation_history = memory_context.get("conversation_history", [])
        
        state = PipelineState(
            session_id=session_id,
            query=query,
            context=context,
        )
        
        try:
            # Execute appropriate pipeline
            if use_fast_mode:
                logger.info(f"Using FAST mode for query: {query[:50]}...")
                final_response = await self._execute_fast_pipeline(state)
            else:
                logger.info(f"Using STANDARD mode for query: {query[:50]}...")
                final_response = await self._execute_pipeline(state)
            
            # Record interaction
            self.memory.record_interaction(
                session_id=session_id,
                user_id=user_id,
                query=query,
                response=final_response.response,
                retrieval_results={
                    mod.value: {"score": 0.7, "count": len(blocks)}
                    for mod, blocks in state.retrieved_blocks.items()
                },
            )
            
            # Cache the response
            if use_cache:
                self.cache.set(query, final_response, doc_ids)
            
            return final_response
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}")
            raise
    
    async def _execute_fast_pipeline(self, state: PipelineState) -> FinalResponse:
        """
        Execute fast RAG pipeline - optimized for speed.
        
        Skips:
        - Complex planning (uses simplified planning)
        - LLM-based reranking (uses fusion scores)
        - Reflection stage (no re-retrieval)
        """
        start_time = time.time()
        
        # Fast planning - just use text retrieval
        state.current_stage = PipelineStage.PLANNING
        state.planner_output = PlannerOutput(
            query=state.context.query,
            intent="simple_query",
            required_modalities=[Modality.TEXT],
            retrieval_budget=RetrievalBudget(
                text=self.settings.fast_mode_top_k,
                image=0,
                table=0,
                chart=0,
            ),
            layout_reasoning_needed=False,
            confidence=0.8,
        )
        state.timings["planning"] = 0.001  # Essentially instant
        
        # Fast retrieval - text only
        state.current_stage = PipelineStage.RETRIEVAL
        stage_start = time.time()
        state.retrieval_attempts = 1
        
        # Direct text retrieval without full agent overhead
        text_results = await self.text_retriever.retrieve(
            state.context.query,
            top_k=self.settings.fast_mode_top_k,
            doc_ids=state.context.doc_ids,
        )
        state.retrieved_blocks = {Modality.TEXT: text_results}

        # Fast-mode fallback for image-only documents.
        if not text_results:
            scoped_doc_ids = set(state.context.doc_ids or [])
            has_visual_blocks = any(
                block.type.value in {"image", "chart"}
                and (not scoped_doc_ids or block.doc_id in scoped_doc_ids)
                for block in self._blocks.values()
            )
            if has_visual_blocks:
                visual_results = await self.image_retriever.retrieve(
                    state.context.query,
                    top_k=max(3, self.settings.fast_mode_top_k),
                    doc_ids=state.context.doc_ids,
                )
                if visual_results:
                    state.retrieved_blocks[Modality.IMAGE] = visual_results

        state.timings["retrieval_1"] = time.time() - stage_start
        
        # Skip fusion (only text)
        fused_fast = list(text_results)
        if Modality.IMAGE in state.retrieved_blocks:
            fused_fast.extend(state.retrieved_blocks[Modality.IMAGE])
        state.fused_blocks = fused_fast
        state.reranked_blocks = fused_fast  # Use retrieval scores directly
        
        # Skip reflection - go straight to generation
        state.current_stage = PipelineStage.GENERATION
        stage_start = time.time()
        state.final_response = await self._execute_generation(state)
        state.timings["generation"] = time.time() - stage_start
        
        # Update timing
        total_time = time.time() - start_time
        state.final_response.processing_time_ms = total_time * 1000
        state.final_response.retrieval_attempts = 1
        
        logger.info(f"Fast pipeline completed in {total_time:.2f}s")
        
        return state.final_response
    
    async def _execute_pipeline(self, state: PipelineState) -> FinalResponse:
        """Execute the full RAG pipeline."""
        start_time = time.time()
        
        # Stage 1: Planning
        state.current_stage = PipelineStage.PLANNING
        stage_start = time.time()
        state.planner_output = await self._execute_planning(state)
        state.timings["planning"] = time.time() - stage_start
        
        # Stage 2: Retrieval (with possible re-retrieval)
        while state.retrieval_attempts < self.settings.max_retrieval_attempts:
            state.retrieval_attempts += 1
            
            state.current_stage = PipelineStage.RETRIEVAL
            stage_start = time.time()
            state.retrieved_blocks = await self._execute_retrieval(state)
            state.timings[f"retrieval_{state.retrieval_attempts}"] = time.time() - stage_start
            
            # Stage 3: Fusion
            state.current_stage = PipelineStage.FUSION
            stage_start = time.time()
            state.fused_blocks = await self._execute_fusion(state)
            state.timings["fusion"] = time.time() - stage_start
            
            # Stage 4: Reranking
            state.current_stage = PipelineStage.RERANKING
            stage_start = time.time()
            state.reranked_blocks = await self._execute_reranking(state)
            state.timings["reranking"] = time.time() - stage_start
            
            # Stage 5: Reflection
            state.current_stage = PipelineStage.REFLECTION
            stage_start = time.time()
            state.reflection = await self._execute_reflection(state)
            state.timings["reflection"] = time.time() - stage_start
            
            # Check if re-retrieval needed
            if not self.validator.should_re_retrieve(state.reflection, state.retrieval_attempts):
                break
            
            # Replan for re-retrieval
            logger.info(f"Re-retrieval triggered (attempt {state.retrieval_attempts})")
            state.planner_output = await self.planner.replan(
                state.context,
                {
                    "missing_modalities": [m.value for m in state.reflection.suggested_modalities],
                    "insufficient_text": state.reflection.confidence_score < 0.5,
                },
            )
        
        # Stage 6: Generation
        state.current_stage = PipelineStage.GENERATION
        stage_start = time.time()
        state.final_response = await self._execute_generation(state)
        state.timings["generation"] = time.time() - stage_start
        
        # Update timing
        state.final_response.processing_time_ms = (time.time() - start_time) * 1000
        state.final_response.retrieval_attempts = state.retrieval_attempts
        
        return state.final_response
    
    async def _execute_planning(self, state: PipelineState) -> PlannerOutput:
        """Execute planning stage."""
        message = await self.planner.execute(state.context)
        return message.content
    
    async def _execute_retrieval(
        self,
        state: PipelineState,
    ) -> Dict[Modality, List[RetrievedBlock]]:
        """Execute parallel retrieval across modalities."""
        plan = state.planner_output
        tasks = [task for task in plan.task_decomposition if task.description.strip()]

        if len(tasks) > 1:
            return await self._execute_task_based_retrieval(state, tasks)

        return await self._execute_retrieval_plan(
            state.context,
            plan,
            state.context.query,
        )

    async def _execute_retrieval_plan(
        self,
        context: AgentContext,
        plan: PlannerOutput,
        query_text: str,
    ) -> Dict[Modality, List[RetrievedBlock]]:
        """Execute retrieval for a specific plan/query pair."""
        budget = plan.retrieval_budget
        effective_query = query_text

        scoped_doc_ids = set(context.doc_ids or [])
        scoped_blocks = [
            block
            for block in self._blocks.values()
            if not scoped_doc_ids or block.doc_id in scoped_doc_ids
        ]
        has_textual_blocks = any(
            block.type.value in {"paragraph", "heading", "list", "caption", "equation", "code"}
            for block in scoped_blocks
        )
        has_visual_blocks = any(
            block.type.value in {"image", "chart"}
            for block in scoped_blocks
        )

        required_modalities = list(plan.required_modalities)
        if has_visual_blocks and not has_textual_blocks and Modality.IMAGE not in required_modalities:
            required_modalities.append(Modality.IMAGE)
            budget.image = max(3, budget.image)
            logger.info("Auto-enabled image retrieval for visual-only document scope")

        # For the top-level user query, prefer planner query rewrite with explicit retrieval intent.
        rewritten_query = context.agent_outputs.get("planner_retrieval_query")
        if isinstance(rewritten_query, str) and rewritten_query.strip() and query_text == context.query:
            effective_query = rewritten_query.strip()
            logger.debug("Using planner rewritten query for retrieval")

        # Prepare retrieval tasks
        tasks = []
        task_modalities: List[Modality] = []

        if Modality.TEXT in required_modalities:
            task_modalities.append(Modality.TEXT)
            tasks.append(
                self._retrieve_with_budget(
                    self.text_retriever,
                    AgentContext(
                        session_id=context.session_id,
                        query=effective_query,
                        doc_ids=context.doc_ids,
                        conversation_history=context.conversation_history,
                    ),
                    budget.text,
                )
            )

        if Modality.IMAGE in required_modalities or Modality.CHART in required_modalities:
            task_modalities.append(Modality.IMAGE)
            tasks.append(
                self._retrieve_with_budget(
                    self.image_retriever,
                    AgentContext(
                        session_id=context.session_id,
                        query=effective_query,
                        doc_ids=context.doc_ids,
                        conversation_history=context.conversation_history,
                    ),
                    budget.image,
                )
            )

        if Modality.TABLE in required_modalities:
            task_modalities.append(Modality.TABLE)
            tasks.append(
                self._retrieve_with_budget(
                    self.table_retriever,
                    AgentContext(
                        session_id=context.session_id,
                        query=effective_query,
                        doc_ids=context.doc_ids,
                        conversation_history=context.conversation_history,
                    ),
                    budget.table,
                )
            )

        # Execute in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Collect results
        retrieved: Dict[Modality, List[RetrievedBlock]] = {}
        for modality, result in zip(task_modalities, results):
            if isinstance(result, Exception):
                logger.error(f"Retrieval failed: {result}")
                continue
            if isinstance(result, list):
                retrieved[modality] = result

        # Fallback: if no evidence was retrieved, probe visual blocks directly.
        if not any(retrieved.values()):
            has_visual_blocks = any(
                block.type.value in {"image", "chart"}
                and (not scoped_doc_ids or block.doc_id in scoped_doc_ids)
                for block in self._blocks.values()
            )
            if has_visual_blocks:
                logger.info("No evidence retrieved for planned modalities; running visual fallback retrieval")
                visual_blocks = await self._retrieve_with_budget(
                    self.image_retriever,
                    AgentContext(
                        session_id=context.session_id,
                        query=effective_query,
                        doc_ids=context.doc_ids,
                        conversation_history=context.conversation_history,
                    ),
                    max(3, budget.image),
                )
                if visual_blocks:
                    retrieved[Modality.IMAGE] = visual_blocks

        # Layout expansion if needed
        if plan.layout_reasoning_needed:
            seed_blocks = []
            for blocks in retrieved.values():
                seed_blocks.extend([b.block.block_id for b in blocks[:3]])
            
            if seed_blocks:
                layout_message = await self.layout_agent.execute(
                    context,
                    seed_blocks=seed_blocks,
                )
                retrieved[Modality.GRAPH] = layout_message.content

        return retrieved

    async def _execute_task_based_retrieval(
        self,
        state: PipelineState,
        tasks: List[Any],
    ) -> Dict[Modality, List[RetrievedBlock]]:
        """Execute planner subtasks as intermediate retrieval hops."""
        aggregated: Dict[Modality, List[RetrievedBlock]] = {}
        completed: Dict[str, Dict[str, Any]] = {}
        state.subtask_summaries = []

        ordered_tasks = sorted(tasks, key=lambda task: (task.priority, task.task_id))
        for task in ordered_tasks:
            dependency_findings = [
                completed[dep]["answer"]
                for dep in task.dependencies
                if dep in completed and completed[dep].get("answer")
            ]
            task_query = task.description
            if dependency_findings:
                task_query = (
                    f"{task.description}\n\n"
                    f"Relevant prior findings:\n- " + "\n- ".join(dependency_findings)
                )

            task_doc_scope = state.context.doc_ids
            if state.context.doc_ids and len(state.context.doc_ids) > 2:
                task_doc_scope = await self._route_document_scope(
                    task.description,
                    state.context.doc_ids,
                    max_docs=2,
                    min_docs=2,
                )

            task_context = AgentContext(
                session_id=state.context.session_id,
                query=task_query,
                doc_ids=task_doc_scope,
                conversation_history=state.context.conversation_history,
            )
            task_plan = PlannerOutput(
                query=task_query,
                intent=task.description,
                task_decomposition=[],
                required_modalities=task.required_modalities or state.planner_output.required_modalities,
                layout_reasoning_needed=state.planner_output.layout_reasoning_needed,
                retrieval_budget=state.planner_output.retrieval_budget,
                confidence=state.planner_output.confidence,
            )

            task_results = await self._execute_retrieval_plan(task_context, task_plan, task_query)
            task_fused = await self.fusion_agent.execute(task_context, retrieved_results=task_results)
            task_candidates = task_fused.content if isinstance(task_fused.content, list) else []
            task_reranked = await self.reranker.execute(
                task_context,
                candidates=task_candidates,
                top_k=self.settings.rerank_top_k,
            )
            task_blocks = task_reranked.content if isinstance(task_reranked.content, list) else []
            task_answer = await self.reasoning_agent.generate_answer(
                query=task.description,
                retrieved_blocks=task_blocks,
                conversation_history=state.context.conversation_history,
                intermediate_findings=dependency_findings,
            )

            summary = {
                "task_id": task.task_id,
                "description": task.description,
                "answer": task_answer["answer"],
                "modalities": [mod.value for mod in task.required_modalities],
                "doc_scope": task_context.doc_ids,
            }
            completed[task.task_id] = summary
            state.subtask_summaries.append(summary)

            for modality, modality_blocks in task_results.items():
                existing = {block.block.block_id: block for block in aggregated.get(modality, [])}
                for block in modality_blocks:
                    current = existing.get(block.block.block_id)
                    if current is None or block.relevance_score > current.relevance_score:
                        existing[block.block.block_id] = block
                aggregated[modality] = sorted(
                    existing.values(),
                    key=lambda block: block.relevance_score,
                    reverse=True,
                )[: max(self.settings.default_top_k, self.settings.rerank_top_k * 2)]

        state.context.agent_outputs["subtask_summaries"] = state.subtask_summaries
        return aggregated
    
    async def _retrieve_with_budget(
        self,
        retriever,
        context: AgentContext,
        top_k: int,
    ) -> List[RetrievedBlock]:
        """Execute retrieval with budget limit."""
        message = await retriever.execute(context, top_k=top_k)
        return message.content if isinstance(message.content, list) else []
    
    async def _execute_fusion(
        self,
        state: PipelineState,
    ) -> List[RetrievedBlock]:
        """Execute cross-modal fusion."""
        message = await self.fusion_agent.execute(
            state.context,
            retrieved_results=state.retrieved_blocks,
        )
        return message.content if isinstance(message.content, list) else []
    
    async def _execute_reranking(
        self,
        state: PipelineState,
    ) -> List[RetrievedBlock]:
        """Execute reranking."""
        message = await self.reranker.execute(
            state.context,
            candidates=state.fused_blocks,
            top_k=self.settings.rerank_top_k,
        )
        return message.content if isinstance(message.content, list) else []
    
    async def _execute_reflection(
        self,
        state: PipelineState,
    ) -> ReflectionOutput:
        """Execute reflection/validation."""
        message = await self.validator.execute(
            state.context,
            retrieved_blocks=state.reranked_blocks,
        )
        return message.content
    
    async def _execute_generation(
        self,
        state: PipelineState,
    ) -> FinalResponse:
        """Execute final answer generation."""
        message = await self.reasoning_agent.execute(
            state.context,
            retrieved_blocks=state.reranked_blocks,
            reflection=state.reflection,
            subtask_summaries=state.subtask_summaries,
        )
        return message.content
    
    # ==================== UTILITIES ====================
    
    def get_document_info(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get information about an ingested document."""
        return self._documents.get(doc_id)
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all ingested documents."""
        logger.debug(f"list_documents called - Orchestrator ID: {id(self)}, docs: {list(self._documents.keys())}")
        return list(self._documents.values())
    
    def clear_documents(self):
        """Clear all ingested documents."""
        self._documents.clear()
        self._blocks.clear()
        self._layout_graphs.clear()
        
        # Reinitialize agents to clear indexes
        self._init_agents()
        
        logger.info("All documents cleared")


# Singleton instance
_orchestrator: Optional[RAGOrchestrator] = None


def get_orchestrator(settings: Optional[Settings] = None) -> RAGOrchestrator:
    """Get or create orchestrator singleton."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = RAGOrchestrator(settings)
    return _orchestrator
