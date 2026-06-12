# Machinewise AI-LLM — Gemini Context File

## Project Overview

**Machinewise AI-LLM** is a FastAPI-based industrial IoT AI backend that powers the Machinewise platform. It provides intelligent chatbot, root cause analysis (RCA), and Why-Why analysis capabilities for industrial machine monitoring, using locally-hosted Ollama LLMs and a RAG (Retrieval-Augmented Generation) pipeline.

- **Version:** `2.6.3` (from `.env`)
- **Language:** Python 3.11
- **Framework:** FastAPI + Uvicorn
- **LLM Backend:** Ollama (self-hosted, default model: `gemma4:e4b`)
- **Vector DB:** Qdrant (for RAG document embeddings)
- **App DB:** MongoDB (via Motor async driver — for RCA/Why-Why history)
- **Session Storage:** JSON file (`Data/memory_store.json`) for chat sessions
- **Embedding Model:** `nomic-embed-text`

---

## Directory Structure

```
ai-llm/
├── src/
│   ├── main.py                  # FastAPI app + all route definitions
│   ├── config/
│   │   ├── settings.py          # Config class — env-driven settings
│   │   └── logger.py            # Logging setup
│   ├── models/
│   │   └── chat_model.py        # Pydantic models & TypedDicts
│   ├── routes/
│   │   ├── agent.py             # LangGraph ReAct agent with system prompt
│   │   ├── chat.py              # Simple chat route
│   │   ├── chat_router.py       # /ai/* routes
│   │   ├── graph.py             # WhyWhyConversationGraph dispatcher
│   │   ├── intent.py            # Maintenance topic guard (LLM + keyword)
│   │   ├── rag_router.py        # /rag/* routes
│   │   ├── rca_nodes.py         # RCA LLM nodes + MongoDB persistence
│   │   ├── scheduled_main_data.py  # Maintenance history fetcher
│   │   └── why_why_node.py      # Why-Why LLM nodes + MongoDB persistence
│   ├── services/
│   │   ├── ask_llama.py         # Intent detection + LLM wrappers
│   │   ├── auth_service.py      # Auth (login, token refresh)
│   │   ├── chat_service.py      # Chat helpers
│   │   ├── context_retriever.py # Context retrieval logic
│   │   ├── kpi.py               # KPI data fetching
│   │   ├── machine_service.py   # Machine data API calls
│   │   ├── navigation_routes.py # Dashboard navigation map
│   │   ├── routecard_tool.py    # Route card data service
│   │   ├── tools.py             # LangChain tool definitions (agent tools)
│   │   ├── data/
│   │   │   ├── db.py            # SQL/MySQL connection (for machine data)
│   │   │   ├── manual.py        # PDF manual indexing into Qdrant
│   │   │   ├── memory.py        # JSONCheckpointer for LangGraph memory
│   │   │   └── history_service.py
│   │   ├── rag_services/
│   │   │   ├── chunking_service.py  # PDF upload, embedding, Qdrant upsert
│   │   │   ├── chunking_utils.py    # Text extraction + chunking helpers
│   │   │   └── health_check.py      # Ollama + Qdrant health checks
│   │   └── handlers/
│   ├── db/
│   │   ├── mongo.py             # MongoDB async client (Motor)
│   │   └── chat_db.py           # Chat DB helpers
│   └── utils/
│       ├── time_handler.py      # Time range parsing (natural language)
│       └── timestamp.py         # Timestamp utilities
├── run.py                       # Uvicorn entrypoint
├── Dockerfile                   # Python 3.11-slim image
├── docker-compose.yml           # App + Qdrant services
├── build.sh                     # Docker build + tag + compress script
├── requirements.txt             # Pinned Python dependencies
├── .env.example                 # Environment variable template
├── Data/                        # Runtime JSON storage (sessions, history)
├── logs/                        # Application logs
└── user-manual.pdf              # Indexed at startup into Qdrant
```

---

## Key API Endpoints

### General
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | System + service health check |
| `POST` | `/ask` | Simple intent-based Q&A (machine status, tool life, etc.) |
| `POST` | `/analysis` | Run a system-prompted LLM analysis |

### Chat (Agentic — LangGraph ReAct)
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat/session` | Create a new chat session |
| `POST` | `/chatbot` | Streaming agentic chat (SSE) |
| `GET`  | `/chat/sessions` | List sessions for a user |
| `GET`  | `/chat/history` | Get session chat history |
| `DELETE` | `/chat/session` | Delete a session |

### Why-Why Root Cause Analysis (`/why-why/*`)
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/why-why/chat` | Conversational Why-Why analysis (stateful, per-user) |
| `GET`  | `/why-why/session` | Get active session state |
| `GET`  | `/why-why/sessions` | List all Why-Why sessions (persisted) |
| `GET`  | `/why-why/history` | Get conversation history for a session |
| `DELETE` | `/why-why/session` | Clear active Why-Why session |
| `DELETE` | `/why-why/history` | Delete a specific session history |

### RCA Analysis (`/rca/*`)
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/rca/analyze` | Start a one-shot RCA for a problem statement |
| `POST` | `/rca/followup` | Ask follow-up questions on an existing RCA session |
| `GET`  | `/rca/session` | Get active RCA session state |
| `GET`  | `/rca/sessions` | List all RCA sessions (persisted) |
| `GET`  | `/rca/history` | Get chat history for a session |
| `DELETE` | `/rca/session` | Clear an active RCA session |
| `DELETE` | `/rca/history` | Delete a session history + vector data |

### RAG (`/rag/*`)
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/rag/upload` | Upload a PDF/document and embed it into Qdrant |
| `POST` | `/rag/query` | Query the RAG knowledge base |
| `GET`  | `/rag/documents` | List all uploaded documents |
| `DELETE` | `/rag/document` | Delete a document + its Qdrant vectors |
| `POST` | `/rag/re-embed` | Re-embed all stored documents |

### AI (`/ai/*`)
- Additional AI endpoints exposed via `chat_router`

---

## Core Architecture

### 1. LangGraph ReAct Agent (`/chatbot`)
- Built with `create_react_agent` from `langgraph.prebuilt`
- Uses `JSONCheckpointer` (custom) to persist conversation memory in `chat_history.json`
- Tools available to agent: `fetch_machine_data`, `fetch_routecard_data`, `navigate_dashboard`, `check_network_status`, `search_manual`, `list_machines`, `create_user`
- Streams response tokens using `StreamingResponse` (SSE)
- System prompt strictly locks the agent to industrial IoT topics; prohibits general knowledge responses

### 2. Why-Why Analysis (Conversational, Stateful)
- Fully conversational — user sends problem, then answers "Why?" questions iteratively
- In-memory state per user (`why_why_sessions` dict); persisted to MongoDB (`why_why_analyses`, `why_why_turns`)
- Flow: `handle_problem_intake` → `handle_user_answer` (repeated) → `generate_final_report`
- Dispatched by `WhyWhyConversationGraph.run_turn()` in `graph.py`
- LLM generates structured JSON at each step; robust `_parse_json()` handles malformed LLM output
- Maintenance history from MongoDB is injected into LLM context for context-aware analysis
- Report includes: Why chain, root cause, corrective/preventive actions, technical steps, monitoring KPIs, maintenance history, similar past failures

### 3. RCA Analysis (One-shot + Followups)
- Single POST to `/rca/analyze` triggers full RCA with maintenance history context
- Followup questions answered via `/rca/followup` with session state held in `rca_sessions` dict
- Stored in MongoDB `rca_analyses` collection for similarity retrieval in future analyses

### 4. RAG Pipeline
- Documents uploaded → text extracted (`pypdf`, `pytesseract` for OCR) → chunked → embedded via Ollama (`nomic-embed-text`) → stored in Qdrant
- At startup, `user-manual.pdf` is automatically indexed into a dedicated Qdrant collection
- Retrieval: query embedded → cosine similarity search in Qdrant → context injected into Ollama prompt
- Agent `search_manual` tool uses this pipeline

### 5. Intent Guard (`intent.py`)
- Two-stage: keyword pre-check (fast, no LLM) → LLM classifier (for ambiguous messages)
- Applies to `/why-why/chat`, `/rca/analyze`, `/rca/followup` to block off-topic queries
- Returns `REFUSAL_MESSAGE` for out-of-scope messages

---

## Configuration (`src/config/settings.py`)

All settings are environment-variable driven. Copy `.env.example` to `.env` and fill in values.

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8453` | Server port |
| `HOST` | `127.0.0.1` | Server host |
| `ENVIRONMENT` | `development` | `development` enables hot-reload |
| `LOG_DIR` | `/logs` | Log directory path |
| `DB_USERNAME` | `machinewise` | MongoDB username |
| `DB_PASSWORD` | — | MongoDB password |
| `DB_HOST` | `machinewiseapp.in` | MongoDB host |
| `DB_PORT` | `11399` | MongoDB port |
| `DB_DATABASE` | `MWDatabase` | MongoDB database name |
| `OLLAMA_API_URL` | `https://ai.machinewiseapp.in/api` | Ollama API endpoint |
| `OLLAMA_MODEL_2` | `gemma4:e4b` | Primary chat/analysis LLM |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text:latest` | Embedding model |
| `QDRANT_HOST` | `qdrant` | Qdrant host |
| `QDRANT_PORT` | `6333` | Qdrant port |
| `BASE_URL` | — | Machinewise backend base URL |
| `LOGIN_URL` | — | Auth login endpoint |
| `EMAIL` / `PASSWORD` | — | Service account for backend API calls |
| `VERSION` | `2.6.3` | App/Docker image version |

---

## Running the Application

### Local Development

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # macOS/Linux
./venv/Scripts/Activate.ps1       # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy and fill environment variables
cp .env.example .env

# 4. Start Qdrant (required for RAG)
docker-compose up qdrant -d

# 5. Run the application
python run.py
# Server starts on http://HOST:PORT (see .env)
```

### Docker (Production)

```bash
# Start full stack (app + Qdrant)
docker-compose up -d

# Or build the image manually
bash build.sh 2.6.3
```

### Docker Compose Services
- **`qdrant`** — Vector database on ports `6333` (HTTP) and `6334` (gRPC), data persisted in `./qdrant_storage`
- **`mw-ai-llm`** — Application container using image from `docker.machinewiseapp.in/machinewise/ai-llm:${VERSION}`

---

## Known Issues / Code Notes

> These observations are for developer awareness during code review or future work.

1. **`agent.py` has dead code** — The first `SYSTEM_PROMPT` + `create_react_agent` block is wrapped in a triple-quoted string (`''' ... '''`), effectively commenting it out. The live agent uses the second (more strict) system prompt below it.

2. **`why-why/chat` bug on line ~471** — `existing("session_id")` should be `existing["session_id"]` (dict access using parentheses is a TypeError).

3. **`/rca/followup` logger misuse (line ~733)** — `logger.info=(...)` uses assignment syntax instead of a call. This silently replaces the `logger.info` attribute and does not log anything.

4. **`/why-why/delete_history` endpoint is incomplete** — The handler at line ~611 fetches sessions but returns nothing (missing implementation body).

5. **`/rca/analyze` typo in response** — Returns `"next_action": "awating_followup"` (missing an 'i'). Clients should handle both spellings or the typo should be fixed.

6. **`/rca/get_session` lookup bug** — Uses `rca_sessions[user_id]` but RCA sessions are keyed by `session_id`, not `user_id`. This endpoint will raise a `KeyError` for valid requests.

7. **In-memory session state** — `why_why_sessions` and `rca_sessions` dicts are held in memory. All active sessions are lost on server restart. Sessions persisted to `Data/memory_store.json` and MongoDB are restored on next request only if the client re-submits.

8. **`TRANSFORMERS_OFFLINE=1` / `HF_DATASETS_OFFLINE=1`** — Set in multiple places including `why_why_node.py` and `rca_nodes.py` via `os.environ.setdefault`. These are also in `.env.example`. This prevents Hugging Face model downloads at runtime (expected for air-gapped/prod environments).

9. **`requirements.txt` contains Windows-only packages** — `pyreadline3`, `win32_setctime` are Windows-only. The `pywin32` entry is commented out. The Dockerfile (Linux) will install these without error since they are soft dependencies, but they are unused.

10. **Duplicate `_parse_json` and `_llm_call`** — Both `why_why_node.py` and `rca_nodes.py` define their own copies of these helpers. Consider extracting to a shared `src/utils/llm_utils.py`.

---

## Dependencies — Key Packages

| Package | Purpose |
|---------|---------|
| `fastapi` + `uvicorn` | Web framework + ASGI server |
| `langchain` + `langgraph` | LLM orchestration + agentic workflows |
| `langchain-ollama` | Ollama LLM integration |
| `ollama` | Ollama Python client (embeddings) |
| `qdrant-client` | Vector database client |
| `motor` + `pymongo` | Async MongoDB driver |
| `pypdf` + `PyPDF2` | PDF text extraction |
| `pytesseract` + `pdf2image` | OCR for scanned PDFs |
| `sentence-transformers` | (Available but Ollama used for embedding) |
| `torch` + `transformers` | ML runtime (for sentence-transformers if needed) |
| `pydantic` v2 | Data validation and serialization |
| `python-dotenv` | `.env` file loading |
| `aiohttp` | Async HTTP client |

---

## Development Tips

- **API Docs:** Available at `http://localhost:{PORT}/docs` (Swagger UI) when running in development.
- **Health Check:** `GET /health` returns status of Ollama and Qdrant; check this first if things are broken.
- **Manual Re-indexing:** `GET /rag/re-embed` re-processes all stored PDFs. Run after model changes.
- **Log Level:** Set `DEBUG=True` in `.env` for verbose logs.
- **Hot Reload:** Enabled automatically when `ENVIRONMENT=development`.
- **Session Reset (Why-Why):** Send `{ "user_id": "...", "message": "new" }` to reset the analysis session.
