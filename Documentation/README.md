# LA-MMARAG: Layout-Aware Multimodal Agentic RAG

This document explains the LA-MMARAG project end to end: what it does, how the multimodal agentic pipeline works, how data is ingested and retrieved, how the LLM layer is controlled, and how the system is evaluated and optimized.

## Scope and assumptions

- The documentation below describes the core LA-MMARAG runtime in `src/la_mmarag`.
- The core project is API-first. The runtime engine is exposed through the FastAPI service, CLI entry points, and evaluation scripts.
- The browser UI lives in `Docu-Chat/frontend` and is started separately with the React/CRACO toolchain. It authenticates the user, lets them upload documents, and sends chat requests to the backend API.
- The code currently uses in-memory indexes inside the retrieval agents, while the configuration and dependencies are prepared for Qdrant or Chroma deployment. In other words, vector database support is configured, but the implementation shown here is still agent-memory backed in the active runtime.
- Some implementation details are inferred from the current codebase and benchmark scripts where helper files were not required to explain the architecture.

## 1. Project Overview

LA-MMARAG is a layout-aware, multimodal, agentic Retrieval-Augmented Generation system designed to answer questions over PDFs, scanned documents, images, and other document formats. It decomposes documents into structured blocks, embeds them across modalities, retrieves the most relevant evidence, applies fusion and reranking, validates grounding, and then generates a final answer with citations.

In this project, Agentic RAG means the system does more than retrieve top-k chunks and call a language model. It plans the query, decides which modalities matter, decomposes complex questions into subtasks, retrieves evidence in parallel, optionally replans when evidence is weak, and uses a reflection step to reduce hallucination risk before answering.

Primary objectives:

- Ground answers in source documents rather than model memory.
- Handle text, tables, images, charts, and scanned pages in a single pipeline.
- Preserve document layout and structural context so retrieval can use headings, section hierarchy, captions, and page adjacency.
- Keep the system usable on consumer hardware, especially 4 GB GPU systems backed by OLLAMA.
- Provide measurable quality and latency improvements through tuning and benchmarking.

Typical use cases:

- Document Q&A over PDFs, certificates, reports, and scanned forms.
- Visual document understanding for figures, charts, and screenshots.
- Multi-hop questions that need several retrieval steps or multiple source documents.
- Retrieval evaluation and benchmarking against DocVQA and HotPotQA-style tasks.

## 2. System Architecture

The runtime is organized as a pipeline of specialized agents orchestrated by a central controller.

```mermaid
flowchart TB
    U[User Query] --> P[Planner Agent]
    P --> R1[Text Retrieval Agent]
    P --> R2[Image Retrieval Agent]
    P --> R3[Table Retrieval Agent]
    P --> L[Layout Graph Agent]

    R1 --> F[Cross-Modal Fusion Agent]
    R2 --> F
    R3 --> F
    L --> F

    F --> RR[Cross-Encoder Reranker]
    RR --> V[Reflection / Validator Agent]
    V -->|confidence low| P
    V --> G[Reasoning Agent]

    G --> O[Final Answer + Citations]

    D[Document Decomposer Agent / PDF Decomposer] --> R1
    D --> R2
    D --> R3
    D --> L

    LLM[Ollama LLM + Embeddings] --- P
    LLM --- R1
    LLM --- R2
    LLM --- R3
    LLM --- RR
    LLM --- V
    LLM --- G
```

The generated architecture diagram in this folder is also available here: [architecture_pipeline.png](architecture_pipeline.png).

### Components

- Frontend: none in the core runtime. The system is consumed through the API and scripts.
- Backend: FastAPI service in `src/la_mmarag/api/main.py`, with orchestrated execution in `src/la_mmarag/orchestration/orchestrator.py`.
- LLMs: OLLAMA models for planning, reranking, validation, reasoning, and embeddings.
- Vector database: Qdrant or Chroma are configurable in settings; the current runtime uses in-memory indexes inside agents.
- Tools and agents: planner, document decomposer, PDF decomposer, modality-specific retrievers, layout graph reasoning, fusion, reranking, reflection, and reasoning.

### Data flow summary

1. A user uploads a document or asks a question.
2. The document is decomposed into structured blocks and layout metadata.
3. Blocks are embedded and indexed by modality.
4. A query is planned and routed to the relevant retrieval modalities.
5. Retrieved results are fused, reranked, and validated.
6. The reasoning agent generates a grounded answer with citations.

## 3. Data Ingestion Pipeline

### Supported data sources

The core API accepts uploaded documents through `/ingest`.

- PDFs and scanned PDFs.
- Standalone images.
- TXT, Markdown, and DOCX are supported by the broader project documentation and ingestion path.
- Evaluation scripts also ingest local JSON and Hugging Face datasets for DocVQA and HotPotQA benchmarking.

### Step 1: File intake

The API accepts file uploads and passes the raw bytes into the orchestrator. The orchestrator creates a temporary ingestion context and invokes the decomposition agent.

### Step 2: Layout-aware decomposition

The PDF decomposer uses PyMuPDF to extract page-level blocks and classifies them as:

- paragraphs
- headings
- tables
- images
- charts
- equations
- captions
- lists

It also records bounding boxes, page numbers, section hierarchy, and cross-references. For scanned documents or low-text pages, the pipeline can fall back to OCR using Tesseract. For image-heavy pages, embedded images are extracted directly from page resources when native layout blocks are incomplete.

### Step 3: Cleaning and normalization

Cleaning happens at multiple stages:

- Text extraction strips empty spans, normalizes whitespace, and classifies headings and captions by pattern and font size.
- OCR text is only kept when it exceeds a minimum character threshold, which reduces noise from unreadable scans.
- Image inputs are resized for memory efficiency before vision analysis.
- Later in the reasoning stage, generated text is normalized to remove mojibake, stray control characters, and malformed spacing.

### Step 4: Chunking strategy

The orchestrator applies semantic chunking after decomposition when enabled.

- Minimum chunk size: 100 characters.
- Maximum chunk size: 1500 characters.
- Overlap: 100 characters.
- Section headers are optionally prepended to chunks.
- Chunks are grouped by document section so they preserve semantic continuity.

Why this strategy was chosen:

- Short chunks improve retrieval precision and embedding quality.
- Section-aware chunking avoids breaking context across headings and subheadings.
- Overlap preserves continuity across boundaries without inflating context too much.

### Step 5: Embedding generation

Text embeddings are generated through OLLAMA by default, with a local sentence-transformers fallback and CLIP support for image-text alignment.

Recommended embedding models from the configuration:

- `nomic-embed-text`
- `all-minilm`

Why these models were chosen:

- They are lightweight enough for constrained hardware.
- They provide good semantic retrieval quality for short and medium-length document blocks.
- They fit the 4 GB GPU target without forcing large memory footprints.

How embeddings are generated:

- Text blocks are embedded in batches.
- Image blocks are embedded with CLIP when image retrieval is needed.
- Table blocks are represented by table text composed from headers and row samples.

### Step 6: Storage and indexing

The active runtime stores indexed blocks in agent memory, grouped by modality. The code and settings are prepared for Qdrant or Chroma, with a default collection name of `la_mmarag_blocks`.

Indexing strategy:

- Text blocks are indexed with both BM25 and dense embeddings.
- Image and chart blocks are indexed with CLIP-style representations plus caption search.
- Table blocks are indexed using semantic text derived from headers and rows.
- Layout graphs are stored separately for document structure reasoning.

## 4. Retrieval Mechanism

Query retrieval is not a single similarity lookup. It is a hybrid, modality-aware retrieval flow.

### Query processing

1. The planner analyzes the query intent and determines which modalities matter.
2. The retrieval agents rewrite the query when conversation history indicates unresolved references like "it" or "this".
3. For document-scoped queries, the orchestrator can narrow the search to a subset of documents.

### Retrieval techniques

- Similarity search: cosine similarity over normalized dense embeddings.
- Sparse search: BM25 over tokenized text for lexical matching.
- Hybrid scoring: text retrieval blends semantic and BM25 scores using `hybrid_alpha`.
- Metadata filtering: document IDs, page numbers, reference tokens, and modality hints narrow candidate sets.
- MMR: maximal marginal relevance reduces redundancy and improves diversity.

### Top-k selection

- Default retrieval top-k is 10.
- Reranking prunes to 5 by default.
- Fast mode uses a smaller top-k for quick answers.

### Reranking

The cross-encoder reranker uses the LLM to score query-passage relevance at a finer granularity. It also:

- caps the number of blocks per source document,
- compresses context to stay within the answer model budget,
- boosts blocks that match explicit references in the query such as page numbers or figure/table labels.

## 5. Agentic Layer

This is the core of the system.

### What makes it agentic

The system is agentic because it can choose actions based on the query and evidence state rather than executing a fixed retrieval recipe. It can:

- plan the query,
- select modalities,
- decompose complex questions into subtasks,
- execute intermediate retrieval hops,
- replan when evidence is weak,
- validate grounding before final generation.

### Agent architecture

- Planner: detects intent, required modalities, layout reasoning needs, and retrieval budget.
- Tool selection: chooses text, image, table, or layout retrieval based on query analysis.
- Memory: short-term session context plus longer-lived retrieval history and response cache.

### Decision-making flow

1. The planner creates a structured plan in JSON-like form.
2. The orchestrator decides whether to use standard or fast mode.
3. Retrieval is executed in parallel across the selected modalities.
4. Fusion removes duplicates and balances modality coverage.
5. Reranking refines relevance.
6. Reflection checks grounding and hallucination risk.
7. If confidence is too low, the planner replans and another retrieval round is executed.

### Tools used

- Retrieval tool: text, image, and table retrievers.
- Layout tool: layout graph expansion around seed blocks.
- External APIs: OLLAMA for generation and embeddings, FastAPI for serving, Hugging Face datasets in evaluation scripts.
- Code execution: no runtime code execution tool is used in the inference path.

### Prompting strategy

The prompts are structured as explicit contracts rather than open-ended chat.

- Planner prompt: returns intent, modalities, task decomposition, and retrieval budget.
- Validation prompt: returns grounding, hallucination risk, and whether re-retrieval is needed.
- Reasoning prompt: answers only from supplied context and refuses when evidence is off-topic or insufficient.

The system does not expose raw chain-of-thought to users. Instead, it uses structured reasoning, plan outputs, and validation passes.

## 6. Backend Workflow

### End-to-end execution sequence

1. User query received
   - The FastAPI `/query` endpoint receives the request.
   - This is the right choice because it keeps the runtime API-driven and easy to benchmark.

2. Query preprocessing
   - Session context is loaded.
   - Conversation history is attached.
   - Document scope is resolved and may be auto-routed to a smaller candidate set.
   - This reduces search space and improves latency.

3. Agent decision
   - The planner detects intent, modality needs, and layout reasoning needs.
   - Retrieval budget is allocated by modality.
   - This avoids wasting expensive image or table retrieval when the query is text-only.

4. Retrieval step
   - Relevant retrievers run in parallel.
   - Hybrid text retrieval uses semantic and BM25 scores.
   - Image retrieval uses CLIP and caption search.
   - Table retrieval uses semantic table text.
   - Parallelization is used because it reduces wall-clock latency.

5. Context construction
   - The fusion agent normalizes scores, removes redundancy, and enforces modality diversity.
   - The reranker trims the context to the most useful passages.
   - This keeps the final prompt within the model budget.

6. LLM response generation
   - The reasoning agent builds a grounded prompt with source labels and the recent conversation window.
   - The answer model generates the response with citations.
   - This is the best point to generate because the context has already been cleaned and validated.

7. Post-processing
   - Inline citation markers are stripped.
   - Generated text is normalized.
   - Comparison questions are formatted as markdown tables when needed.
   - Low-information responses can be replaced with extractive fallbacks.

8. Final output to user
   - The API returns the final answer, citations, confidence score, modalities used, processing time, and retrieval attempts.
   - Responses are also cached for repeated queries.

## 7. LLM Integration

### Which models are used

The configuration recommends lightweight OLLAMA models suitable for limited GPU memory. Examples in the settings include:

- `gemma3:4b`
- `phi3:mini`
- `llama3.2:3b`
- `qwen2:1.5b`
- `llava:7b-v1.6-mistral-q4_0`

### Prompt structure

Prompts are staged:

- planning prompt for query understanding,
- reranking prompt for passage relevance,
- reflection prompt for grounding assessment,
- reasoning prompt for final answer generation.

### Context window management

The runtime keeps context under control with several measures:

- reranker-level compression to `max_context_chars` and `max_passage_chars`,
- top-10 retrieval followed by top-5 reranking,
- short conversation history windows for planning and answer generation,
- query rewriting rather than dumping the full dialogue into every stage.

### Token optimization

- Use short planning outputs instead of verbose prose.
- Prefer extractive evidence where possible.
- Truncate long source passages before generation.
- Skip expensive stages in fast mode for simple queries.

### Hallucination mitigation

- Reflection validates whether the evidence is sufficient.
- The reasoning prompt explicitly forbids unsupported claims.
- The system can refuse to answer when the topic is off-scope.
- Re-retrieval is triggered when confidence is low.
- Answers are grounded with citations and source document labels.

## 8. Memory Handling

### Types of memory used

- Conversation memory: short-term session state in the in-memory session manager.
- Retrieval memory: historical retrieval success and modality effectiveness tracking.
- Response cache: TTL-based in-memory cache for repeated queries.
- Vector memory: conceptually represented by embeddings and embedding IDs, with partial long-term placeholders in the current code.

### Storage and retrieval

- Short-term memory keeps current query state, retrieved context, and recent conversation turns.
- Long-term memory persists retrieval patterns and modality effectiveness to JSON under the configured data directory.
- Response cache stores complete answers keyed by query plus document scope.

### Context maintenance techniques

- Session history is limited to the most recent turns.
- Queries with anaphora are rewritten using recent conversation context.
- Reranking enforces per-document diversity so one file does not dominate the final context.
- The reasoning agent keeps a short history window to preserve conversational coherence without exceeding the prompt budget.

## 9. Evaluation and Optimization

The project includes both retrieval evaluation and answer-quality evaluation workflows.

### How performance is measured

Retrieval metrics:

- Hit@1, Hit@3, Hit@5
- MRR
- nDCG@5
- average retrieval latency

Answer metrics:

- ANLS for DocVQA-style visual QA
- Exact Match
- Token F1
- ROUGE-L
- supporting-fact precision/recall/F1 for HotPotQA-style evaluation
- faithfulness against retrieved context

The evaluation metrics figure in this folder is available here: [evaluation_metrics.png](evaluation_metrics.png).

### Optimization techniques used

- Prompt tuning: planner and reasoning prompts were constrained to structured outputs and grounded answers.
- Retrieval tuning: `hybrid_alpha` balances BM25 and dense semantics; rerank top-k and modality budgets are configurable.
- Embedding improvements: the system supports OLLAMA embeddings and local fallback models.
- Fast mode: skips planning complexity, reranking, and reflection for simpler queries.
- Doc-scoped routing: narrows the search space to a relevant subset of documents.
- Caching: repeated queries return nearly instantly when cached.

### Benchmarking workflow

The repository includes scripts for DocVQA retrieval, DocVQA answering, and HotPotQA-style multi-hop evaluation. These scripts ingest datasets, call the API, and compute metrics from returned citations and answers.

## 10. Challenges and Solutions

### 1. High latency from multi-stage inference

Problem: full planning, retrieval, reranking, reflection, and generation can be slow.

Solution:

- fast mode for simple queries,
- smaller top-k in quick paths,
- response caching,
- query routing to a smaller document scope,
- conservative OLLAMA context windows.

Trade-off: slightly less thorough reasoning for faster responses.

### 2. OCR-heavy scanned documents

Problem: scanned documents often have sparse native text extraction.

Solution:

- full-page OCR fallback,
- image-region extraction when page blocks miss images,
- combined OCR and vision captions for image blocks.

Trade-off: OCR increases processing cost but improves recall on scanned files.

### 3. Multimodal imbalance

Problem: text retrieval can dominate even when the answer lives in an image or table.

Solution:

- modality detection in the planner,
- image/table specific retrieval agents,
- layout-aware boosts,
- fallback image retrieval when text evidence is weak.

Trade-off: more routing logic, but better cross-modal grounding.

### 4. Hallucinations from weak context

Problem: answer generation may drift when evidence is incomplete.

Solution:

- validator/reflection stage,
- refusal behavior when evidence is insufficient,
- extractive fallback for low-information outputs,
- explicit source labels in prompts.

Trade-off: the system can refuse more often, but answers are safer.

### 5. 4 GB GPU constraint

Problem: large models and high batch sizes can exhaust memory.

Solution:

- OLLAMA-based model recommendations for small footprints,
- CPU fallback for embeddings,
- limited concurrent models,
- batch size tuning,
- image resizing before vision processing.

Trade-off: lower throughput than large-GPU deployments, but practical local execution.

## 11. Tech Stack

| Category            | Technologies                                                          |
| ------------------- | --------------------------------------------------------------------- |
| Language            | Python 3.10+                                                          |
| API framework       | FastAPI, Uvicorn                                                      |
| Data models         | Pydantic, Pydantic Settings                                           |
| LLM runtime         | OLLAMA                                                                |
| PDF processing      | PyMuPDF, pdfplumber, pdf2image, pytesseract                           |
| Embeddings          | sentence-transformers, transformers, CLIP, torch, torchvision, Pillow |
| Retrieval           | rank-bm25, NumPy                                                      |
| Vector database     | Qdrant, Chroma (configurable)                                         |
| Graph / layout      | networkx, Neo4j                                                       |
| Tabular / docs      | pandas, python-docx                                                   |
| Database connectors | SQLAlchemy, asyncpg, psycopg2-binary                                  |
| HTTP / async        | httpx, aiofiles                                                       |
| Utilities           | loguru, tenacity, tqdm, python-dotenv                                 |
| Evaluation          | requests, datasets                                                    |

## 12. Future Improvements

- Persist the active block index into a real vector database backend by default.
- Add a dedicated web UI or chat frontend for document exploration.
- Introduce a trained reranker instead of relying mostly on LLM scoring.
- Expand memory beyond JSON pattern tracking into true embedding-backed long-term memory.
- Add streaming responses for better perceived latency.
- Improve chart understanding with stronger chart-specific parsing and structured data extraction.
- Add observability dashboards for retrieval quality, latency breakdown, and refusal rate.
- Extend benchmark coverage with larger public document QA datasets and per-modality metrics.

## Operational Notes

- Start order for the full app stack:
  1. Start OLLAMA so embeddings and generation are available.
  2. Start the backend engine on port 8001 using `run.py`, `start_app.py`, or `uvicorn`.
  3. Start the React UI in `Docu-Chat/frontend` with `yarn start` or `npm start`, which runs `craco start`.
  4. Open the browser and log in through the UI.

- The UI reads `REACT_APP_BACKEND_URL` from the frontend `.env` file, which determines where uploads and chat requests are sent.

- Start the API with the OLLAMA service running first.
- Use the `/health` endpoint to verify model and service readiness.
- Use `/ingest` to load documents, then `/query` to ask questions over the indexed corpus.
- For benchmarking, use the provided evaluation scripts to separate retrieval quality from answer generation quality.

## 13. User Journey and Runtime Sequence

This section ties the frontend, backend, embeddings, agents, and output layer together.

### 13.1 Frontend startup

The frontend is a React application whose entry point is `App.js`.

Startup order inside the browser app:

1. `AuthProvider` loads first and checks whether a token already exists in `localStorage`.
2. `BrowserRouter` mounts the route table.
3. `/login` and `/signup` render the auth pages.
4. `/` is protected by `ProtectedRoute` and renders `ChatDashboard` only after authentication.
5. `Toaster` is mounted globally so upload and query errors can be surfaced immediately.

What actually triggers backend calls:

- On login or signup, the auth context calls the backend auth endpoints and stores the returned token.
- On dashboard mount, the UI fetches chats and documents.
- A polling loop refreshes the document list every 3 seconds so new uploads appear without a page reload.
- Clicking the upload button opens a dialog, and selecting files triggers the file-upload handler.
- Sending a chat message triggers the query handler.

### 13.2 Upload flow

When the user uploads files, the UI does not perform any document processing itself. It only packages the file bytes and sends them to the backend.

Sketch of the trigger chain:

```mermaid
sequenceDiagram
   participant U as User
   participant UI as React UI
   participant API as Backend API
   participant ORCH as Orchestrator
   participant DECOMP as Decomposer / Parser
   participant EMB as Embedding Service
   participant RET as Retrieval Indexes

   U->>UI: Select files in upload dialog
   UI->>API: multipart/form-data upload
   API->>ORCH: ingest document bytes
   ORCH->>DECOMP: decompose file into blocks
   DECOMP->>DECOMP: OCR / layout / chunking / metadata
   ORCH->>EMB: embed text blocks and image text
   EMB-->>ORCH: vectors
   ORCH->>RET: index blocks by modality
   RET-->>ORCH: indexed corpus ready
   ORCH-->>API: ingestion result
   API-->>UI: document list refreshes
```

What happens in the backend after upload:

1. The backend reads the raw bytes from the multipart request.
2. The document decomposer extracts structured blocks.
3. The PDF decomposer classifies each block as text, table, image, chart, caption, or heading.
4. OCR is applied when a page has too little native text.
5. Semantic chunking groups blocks into retrieval-friendly units.
6. Text embeddings are generated for the text chunks.
7. Image blocks are prepared for CLIP-style retrieval and caption search.
8. The retrieval agents index the resulting blocks in memory.

Techniques used at each step:

- Multipart upload: keeps binary file transfer simple and browser-native.
- Layout-aware decomposition: preserves page structure and block boundaries.
- OCR fallback: recovers text from scans.
- Semantic chunking: improves retrieval quality by keeping coherent passages together.
- Dense embeddings: capture semantic meaning beyond keywords.
- Modality-specific indexing: makes text, image, and table retrieval behave differently instead of treating everything as plain text.

### 13.3 Query and answer flow

Sketch of the answer pipeline:

```mermaid
sequenceDiagram
   participant U as User
   participant UI as React UI
   participant API as Backend API
   participant PL as Planner Agent
   participant TR as Retrievers
   participant FU as Fusion Agent
   participant RR as Reranker
   participant VL as Validator
   participant RG as Reasoning Agent

   U->>UI: Type question and submit
   UI->>API: chat/query request with selected documents
   API->>PL: build execution plan
   PL->>TR: run text/image/table retrieval
   TR-->>FU: modality-specific results
   FU-->>RR: normalized fused candidates
   RR-->>VL: top grounded passages
   VL-->>API: confidence / re-retrieval signal
   API->>RG: generate answer from validated context
   RG-->>API: answer + citations
   API-->>UI: final response rendered in chat
```

What the agents do together:

- The planner interprets the question and decides whether it is text-only, multimodal, comparison-oriented, or layout-sensitive.
- The retrievers pull evidence from the relevant modalities in parallel.
- The fusion agent removes duplicates and balances result coverage.
- The reranker compresses and refines the candidate set.
- The validator checks whether the evidence is strong enough to answer safely.
- The reasoning agent writes the final answer from the validated context.

### 13.4 Embedding flow

Embeddings are created after the document has been broken into blocks.

```mermaid
flowchart LR
   A[Raw PDF / Image / DOCX] --> B[Block Extraction]
   B --> C[Text Blocks]
   B --> D[Image Blocks]
   B --> E[Table Blocks]
   C --> F[Text Embeddings via Ollama or local fallback]
   D --> G[CLIP image embeddings and caption vectors]
   E --> H[Semantic table text embeddings]
   F --> I[Hybrid text index]
   G --> J[Image index]
   H --> K[Table index]
```

Why embeddings matter:

- They turn text, table, and image descriptions into comparable vectors.
- Semantic similarity can retrieve relevant passages even when the wording is different.
- CLIP aligns image descriptions with textual questions.
- Separate embedding paths let the system choose the right representation for each modality.

### 13.5 How agents work together

The agents are not independent services. They are stages in one orchestrated decision loop.

1. The planner sets the retrieval strategy.
2. The retrieval agents gather modality-specific evidence.
3. The fusion agent merges the evidence into one ranked pool.
4. The reranker performs a finer-grained relevance pass.
5. The validator decides whether the evidence is strong enough.
6. The reasoning agent composes the final grounded answer.

That sequence is what makes the system agentic rather than just search-plus-generation.

### 13.6 Why each technique exists

- React Router and protected routes: separate authentication from the chat workspace.
- Polling for documents: keeps the uploaded corpus visible without manual refresh.
- Multipart file uploads: the simplest and most robust browser upload pattern.
- OCR: recovers content from scans and photos.
- Semantic chunking: reduces fragmentation and helps embeddings preserve meaning.
- BM25 plus dense similarity: improves recall because exact terms and semantic matches both matter.
- Cross-modal retrieval: allows text queries to find tables, figures, and charts.
- Fusion and reranking: reduce noise before the LLM sees the context.
- Reflection / validation: reduces hallucination risk and supports re-retrieval.
- Response caching: avoids repeating expensive work for repeated questions.

## Appendix: Why this design works

The system is deliberately layered. Layout-aware decomposition improves the quality of the raw units. Hybrid retrieval balances lexical and semantic matches. The planner and reflection layers make the system adaptive rather than static. The reranker and context compressor keep prompts within budget. The reasoning agent finally answers using only the grounded evidence. That combination is what makes the system suitable for real document QA rather than simple semantic search.
