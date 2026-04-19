# LA-MMARAG: Layout-Aware Multimodal Agentic RAG Framework

A research-grade **Layout-Aware Multimodal Agentic Retrieval-Augmented Generation** system designed to handle PDFs, standalone images, TXT, Markdown, DOCX, and mixed PDF-with-image documents.

**Optimized for OLLAMA and 4GB GPU.**

## 🎯 Core Features

- **Multiformat Ingestion**: Works with PDF, TXT, Markdown, DOCX, and common image formats
- **Layout-Aware Decomposition**: Extracts structured blocks (paragraphs, tables, images, charts, equations) with spatial information when available
- **Multi-Agent Architecture**: Specialized agents for planning, retrieval, fusion, reranking, validation, and reasoning
- **Task-Based Agentic Execution**: Planner subtasks can be executed as intermediate retrieval hops before final synthesis
- **Modality-Specific Retrieval**: Hybrid search for text, CLIP for images, schema-aware for tables
- **Cross-Modal Fusion**: Normalizes and combines results across modalities
- **Self-Reflective RAG**: Validates responses and triggers re-retrieval when confidence is low
- **Layout Graph Reasoning**: Uses document structure for context expansion
- **4GB GPU Optimized**: Designed for consumer hardware with OLLAMA

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Query                                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Planner Agent                                │
│  - Intent detection                                              │
│  - Modality selection                                            │
│  - Task decomposition                                            │
│  - Retrieval budget allocation                                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Task Execution / Retrieval Hops                  │
│  - Execute subtasks sequentially or by dependency                │
│  - Reuse prior findings for later hops                           │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ Text Retriever  │ │ Image Retriever │ │ Table Retriever │
│ (BM25+Semantic) │ │ (CLIP)          │ │ (Schema-aware)  │
└─────────────────┘ └─────────────────┘ └─────────────────┘
              │               │               │
              └───────────────┼───────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Cross-Modal Fusion Agent                        │
│  - Score normalization                                           │
│  - Redundancy removal                                            │
│  - Diversity enforcement                                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Cross-Encoder Reranker                          │
│  - Fine-grained (query, passage) scoring                         │
│  - Prune to top-K                                                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Reflection/Validator Agent                      │
│  - Grounding check                                               │
│  - Hallucination risk assessment                                 │
│  - Re-retrieval trigger                                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Reasoning LLM                                │
│  - Answer generation                                             │
│  - Citation extraction                                           │
│  - Confidence scoring                                            │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- [OLLAMA](https://ollama.ai/) installed and running
- 4GB+ GPU (or CPU fallback)

### Installation

```bash
# Clone the repository
cd "Multimodal RAG"

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install the package
pip install -e .

# Copy environment configuration
copy .env.example .env
```

### Setup OLLAMA Models

```bash
# Pull recommended models for 4GB GPU
ollama pull phi3:mini           # LLM (2.3GB)
ollama pull nomic-embed-text    # Embeddings (0.3GB)
ollama pull llava-phi3          # Vision (2.9GB)

# Or use the setup command
python -m la_mmarag.cli setup
```

### Start the Server

```bash
# Start API server
python -m la_mmarag.cli serve

# Or use Docker
docker-compose up -d
```

### Basic Usage

```python
import asyncio
from la_mmarag.orchestration import get_orchestrator

async def main():
    # Initialize orchestrator
    orchestrator = get_orchestrator()

    # Ingest any supported document
    result = await orchestrator.ingest_document(file_path="document.pdf")
    print(f"Ingested: {result['doc_id']} with {result['block_count']} blocks")

    # Query the document
    response = await orchestrator.query(
        query="What are the main findings?",
        session_id="user123"
    )

    print(f"Answer: {response.response}")
    print(f"Confidence: {response.confidence_score}")
    print(f"Citations: {len(response.citations)}")

asyncio.run(main())
```

### API Usage

```bash
# Ingest a supported document
curl -X POST "http://localhost:8000/ingest" \
  -F "file=@document.pdf"

curl -X POST "http://localhost:8000/ingest" \
  -F "file=@notes.txt"

curl -X POST "http://localhost:8000/ingest" \
  -F "file=@report.docx"

curl -X POST "http://localhost:8000/ingest" \
  -F "file=@figure.png"

# Query
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main findings?"}'

# Check health
curl "http://localhost:8000/health"
```

## 📁 Project Structure

```
Multimodal RAG/
├── src/
│   └── la_mmarag/
│       ├── agents/              # All agent implementations
│       │   ├── base.py          # Base agent class
│       │   ├── document_decomposer.py
│       │   ├── pdf_decomposer.py
│       │   ├── planner.py
│       │   ├── retrieval.py     # Text, Image, Table, Layout agents
│       │   ├── fusion.py
│       │   ├── reranker.py
│       │   ├── validator.py
│       │   └── reasoning.py
│       ├── api/                 # FastAPI backend
│       │   └── main.py
│       ├── llm/                 # LLM and embedding services
│       │   ├── ollama_client.py
│       │   └── embeddings.py
│       ├── memory/              # Memory system
│       │   └── memory_system.py
│       ├── orchestration/       # Pipeline orchestration
│       │   └── orchestrator.py
│       ├── config.py            # Configuration
│       ├── models.py            # Data models
│       └── cli.py               # CLI interface
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── .env.example
└── README.md
```

## ⚙️ Configuration

### OLLAMA Models (4GB GPU)

| Type      | Model            | VRAM  | Recommended |
| --------- | ---------------- | ----- | ----------- |
| LLM       | phi3:mini        | 2.3GB | ✅          |
| LLM       | llama3.2:3b      | 2.0GB | ✅          |
| LLM       | qwen2:1.5b       | 1.1GB | ✅          |
| Embedding | nomic-embed-text | 0.3GB | ✅          |
| Embedding | all-minilm       | 0.1GB | ✅          |
| Vision    | llava-phi3       | 2.9GB | ✅          |

### Key Settings

```env
# GPU optimization
LAMMARAG_GPU_MEMORY_LIMIT_MB=3800
LAMMARAG_BATCH_SIZE=4
LAMMARAG_MAX_CONCURRENT_MODELS=1
LAMMARAG_USE_CPU_OFFLOAD=true

# Retrieval
LAMMARAG_HYBRID_ALPHA=0.7          # Balance BM25/semantic
LAMMARAG_CONFIDENCE_THRESHOLD=0.7   # Min confidence for answer
LAMMARAG_RE_RETRIEVAL_THRESHOLD=0.5 # Trigger re-retrieval below this
```

## 🧪 Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black src/
isort src/

# Type checking
mypy src/
```

## 📊 Evaluation Metrics

The system supports evaluation on:

- **Retrieval Precision@K**: How many retrieved blocks are relevant
- **Cross-modal Ranking Accuracy**: Correct ordering across modalities
- **Hallucination Rate**: Generated claims not in context
- **Layout Reasoning Accuracy**: Correct structural relationships
- **Citation Grounding Score**: Citations supporting claims
- **Latency per Stage**: Performance metrics

Recommended datasets:

- DocVQA
- ChartQA
- MultiModalQA

DocVQA quick start:

```bash
# Local annotations + images
python evaluate_docvqa.py \
  --local-file "C:/data/docvqa/val_v1.0.json" \
  --images-root "C:/data/docvqa/images" \
  --limit 200 \
  --output docvqa_results.json

# HuggingFace dataset
python evaluate_docvqa.py \
  --dataset-name nielsr/docvqa_1200_examples \
  --split test \
  --limit 200 \
  --output docvqa_results.json
```

The DocVQA script reports ANLS (official metric), Exact Match, and average query latency.

### DocVQA Retrieval Evaluation

To measure **reference-document fetching quality** (not answer generation), use the dedicated retrieval evaluator:

```bash
python evaluate_docvqa_retrieval.py \
  --dataset-name nielsr/docvqa_1200_examples \
  --split test \
  --limit 100 \
  --output docvqa_retrieval_results.json
```

This evaluates:

- **Hit@K** — Fraction of queries where relevant document appears in top-K results
- **MRR** (Mean Reciprocal Rank) — Harmonic mean of rank positions
- **nDCG@5** (Normalized Discounted Cumulative Gain) — Quality of ranking
- **Latency** — Per-query evaluation time

📊 See [RETRIEVAL_EVALUATION_REPORT.md](RETRIEVAL_EVALUATION_REPORT.md) for sample benchmark results and interpretation guidelines.

## 🔬 Research Contributions

This framework introduces:

1. **Layout-aware cross-modal scoring**: Weights retrieval by document structure
2. **Uncertainty-aware agent collaboration**: Agents estimate and propagate uncertainty
3. **Adaptive retrieval budget allocation**: Dynamic budget based on query analysis
4. **Graph-based structural reasoning**: Layout graph for context expansion
5. **Self-reflective re-retrieval**: Automatic quality improvement loops

## 📝 Citation

If you use this framework in your research, please cite:

```bibtex
@software{la_mmarag_2024,
  title={LA-MMARAG: Layout-Aware Multimodal Agentic RAG Framework},
  year={2024},
  url={https://github.com/your-repo/la-mmarag}
}
```

## 📄 License

MIT License
