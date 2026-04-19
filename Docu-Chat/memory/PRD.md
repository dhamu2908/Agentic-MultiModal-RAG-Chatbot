# DocuChat - PDF RAG Chatbot PRD

## Original Problem Statement
Build a production-grade, ChatGPT-like web application that allows users to upload PDF documents and interact with them conversationally using Retrieval-Augmented Generation (RAG).

## User Choices
- **LLM**: Fully local execution with Ollama (Llama 3 / Mistral)
- **Embeddings**: Local sentence-transformers (all-MiniLM-L6-v2)
- **Vector DB**: ChromaDB (persistent, local)
- **PDF Processing**: PyMuPDF + pdfplumber
- **Auth**: JWT-based custom authentication
- **Theme**: Dark mode first design

## User Personas
1. **Knowledge Workers** - Need to query large documents efficiently
2. **Researchers** - Want to extract insights from academic PDFs
3. **Students** - Study material interaction and comprehension
4. **Professionals** - Contract/policy document analysis

## Core Requirements
### Implemented ✅
- [x] User Authentication (signup/login/logout)
- [x] JWT token-based session management
- [x] Multi-chat system (create/rename/delete/switch)
- [x] PDF upload and management
- [x] Document status tracking (pending/processing/completed/failed)
- [x] Text & table extraction from PDFs
- [x] Semantic chunking and embedding
- [x] Vector storage with ChromaDB
- [x] RAG retrieval with reranking
- [x] Query rewriting with conversation context
- [x] Context compression for token limits
- [x] Ollama LLM integration (with fallback)
- [x] Source citations with page numbers
- [x] Chat history persistence
- [x] User workspace isolation
- [x] Modern dark-theme UI (Swiss design)

### Deferred (P1)
- [ ] Image extraction and OCR from PDFs
- [ ] Streaming responses in UI
- [ ] Multi-document cross-referencing
- [ ] PDF page preview panel
- [ ] Export chat history

### Future (P2)
- [ ] Document sharing between users
- [ ] Advanced search filters
- [ ] Chat templates
- [ ] Analytics dashboard

## Architecture
```
Frontend (React + shadcn/ui)
    ↓ HTTPS
Backend (FastAPI)
    ├── Auth Service (JWT + bcrypt)
    ├── Document Service (upload, status)
    ├── Chat Service (CRUD, messages)
    └── RAG Service
         ├── PDF Processor (PyMuPDF/pdfplumber)
         ├── Vector Store (ChromaDB)
         ├── Embedding (sentence-transformers)
         └── LLM (Ollama)
    ↓
MongoDB (users, documents, chats, messages)
ChromaDB (vector embeddings)
```

## What's Been Implemented
**Date: 2026-02-13**
- Full backend with FastAPI routes for auth, documents, chats, RAG
- PDF processing with text and table extraction
- ChromaDB integration for vector storage
- sentence-transformers for local embeddings
- Ollama integration for LLM with fallback response
- React frontend with ChatGPT-like interface
- Dark theme with Swiss design aesthetic
- User authentication flow
- Chat management (CRUD)
- Document upload and processing

## Prioritized Backlog
### P0 (Critical)
- None - MVP complete

### P1 (High)
- Streaming response support
- Document processing progress indicator
- Image/OCR extraction
- Better error handling for Ollama unavailability

### P2 (Medium)
- PDF viewer panel
- Export functionality
- Advanced RAG settings

## Next Tasks
1. Install and configure Ollama on user's machine
2. Add real-time document processing status updates
3. Implement streaming responses for better UX
4. Add PDF preview panel
