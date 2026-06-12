# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Machinewise AI-LLM is a FastAPI-based industrial IoT assistant offering two capabilities:
1. **RAG pipeline** (`/rag`) — upload PDFs, extract/chunk text via Marker vision parser, embed with Ollama dense embeddings + BM25 sparse embeddings, store in Qdrant, hybrid search with RRF fusion + cross-encoder reranking, answer via Ollama.
2. **Image-based CTQ extraction** (`/ai/img-chat`) — upload engineering drawings/photos, extract Critical-to-Quality specifications using a vision model (Ollama gemma3:12b).

A legacy static manual indexer (`src/services/data/manual.py`) indexes `user-manual.pdf` into a separate Qdrant collection (`system_manual`) for simple dense-vector search.

## Key Files

| File | Purpose |
|------|---------|
| `run.py` | Entry point — starts uvicorn with config from `Config` |
| `src/main.py` | FastAPI app, CORS, health check, registers `/rag` and `/ai` routers |
| `src/config/settings.py` | All env-var configuration (Ollama URL/model, Qdrant host/port, etc.) |
| `src/config/logger.py` | Loguru setup — daily rotating logs with date-based filenames |
| `src/routes/rag_router.py` | `/rag/*` endpoints: upload, query, list-docs, delete, status, re-embed-all |
| `src/routes/chat_router.py` | `/ai/*` endpoints: image chat (CTQ extraction) |
| `src/services/rag_services/chunking_service.py` | Core RAG logic: blue-green collection swaps, hybrid prefetch+RRF retrieval, CrossEncoder reranking, background processing |
| `src/services/rag_services/chunking_utils.py` | Text extraction + chunking helpers (uses Marker/MARKUP_PARSER) |
| `src/services/rag_services/vision_parser.py` | PDF→image/page conversion for vision parsing pipeline |
| `src/services/rag_services/doc_status.py` | In-memory document processing status tracker |
| `src/services/rag_services/health_check.py` | Ollama + Qdrant health verification |
| `src/services/content_discussions/index.py` | Vision-based CTQ extraction from engineering drawings |
| `src/services/data/manual.py` | Legacy static manual reindexer (dense-only, no sparse) |
| `src/db/qdrant.py` | Singleton Qdrant client factory |
| `src/models/chat_model.py` | Pydantic request models (`QueryRequest`) |
| `docker-compose.yml` | Qdrant service only (app service commented out for local dev) |
| `.env.example` | All configurable env vars |

## Development Commands

```bash
# Start dependencies (Qdrant)
docker compose up -qdrant

# Run the app locally
python run.py

# Build Docker image + tar.gz
./build.sh          # tag 1.0.0
./build.sh 2.0.0    # custom tag

# Reindex the static manual PDF (dev only)
python load_manual.py
```

Config is controlled via `.env` (copied from `.env.example`). Key vars:
- `OLLAMA_API_URL`, `OLLAMA_MODEL`, `OLLAMA_EMBEDDING_MODEL` — LLM backend
- `QDRANT_HOST`, `QDRANT_PORT` — vector store
- `PORT` (default 8453), `HOST` (default 127.0.0.1)

## Architecture Notes

### RAG Pipeline Flow
1. **Upload** (`POST /rag/upload`) → saves file to `storage/manuals/` → queues background task via FastAPI `BackgroundTasks`.
2. **Background processing** → Marker vision parse → chunk by Markdown headers → dense embed (Ollama) + sparse embed (fastembed BM25) → blue-green Qdrant collection swap (creates `_blue` or `_green`, updates alias).
3. **Query** (`POST /rag/query`) → dense + sparse prefetch in Qdrant → RRF fusion → CrossEncoder rerank (BAAI/bge-reranker-v2-m3) → prompt + Ollama generate.

### Blue-Green Collections
The active uploaded-docs collection is accessed via the Qdrant alias `uploaded_docs` pointing to either `uploaded_docs_blue` or `uploaded_docs_green`. Re-embedding (`/rag/re-embed-all`) atomically swaps the alias after rebuilding the opposite collection, avoiding downtime.

### Chunking Strategy
Chunks are split by Markdown document headers (section/hierarchy-aware). Parent text is stored in payload for context expansion during retrieval.

### Key Dependencies
- **FastAPI** + **uvicorn** — web framework
- **Ollama** — LLM inference (gemma3:12b) + embeddings (nomic-embed-text)
- **Qdrant** — vector database (dense + sparse vectors, cosine distance)
- **Marker/MARKUP_PARSER** — PDF vision parsing to Markdown
- **fastembed** — BM25 sparse embeddings
- **sentence-transformers** — CrossEncoder reranker (BAAI/bge-reranker-v2-m3)

### Logging
Loguru writes daily rotating files to `Config.LOG_DIR` (default `/logs`) and stdout. Log level is INFO in production, DEBUG in development. Logs are retained 5 days with zip compression.
