# MCP RAG + Agent Server for AI Tutor

A production-grade **RAG (Retrieval-Augmented Generation)** system with:
- 🔌 **MCP server** for VS Code + GitHub Copilot Chat
- 🌐 **FastAPI web app** with multi-department isolation
- 🧠 **pgvector** semantic search (HNSW index)
- 🤖 **Free LLM** via OpenRouter
- 📊 **Built-in evaluation** (Recall@k, faithfulness, hallucination rate)
- 🔐 **JWT auth** + bcrypt passwords

---

## Architecture
┌──────────────────┐ ┌──────────────────┐
│ VS Code + │ │ Web Browser │
│ Copilot Chat │ │ (login/chat/ │
│ │ │ admin) │
└────────┬─────────┘ └────────┬─────────┘
│ stdio (MCP) │ HTTP
▼ ▼
┌──────────────────┐ ┌──────────────────┐
│ server.py │ │ app.py │
│ (FastMCP) │ │ (FastAPI) │
│ │ │ │
│ tools: │ │ routes: │
│ - ingest_docs │ │ /auth/* │
│ - search │ │ /chat │
│ - ask_with_rag │ │ /documents │
│ - create_agent │ │ /admin/* │
└────────┬─────────┘ └────────┬─────────┘
│ │
└───────────┬────────────┘
▼
┌───────────────────────┐
│ db.py (psycopg pool) │
└───────────┬───────────┘
▼
┌───────────────────────┐
│ PostgreSQL + pgvector│
│ (HNSW index) │
└───────────────────────┘
│
▼
┌───────────────────────┐
│ llm_client.py │
│ - OpenRouter (chat) │
│ - local/OpenAI embed │
└───────────────────────┘


---

## Features

| Feature | Description |
|---|---|
| **Multi-department** | Each user belongs to a department; retrieval is scoped. Admin sees all. |
| **Batch embeddings** | One API call per document (not per chunk) → **10x faster** ingestion. |
| **Connection pooling** | `psycopg_pool` reuses connections → no `max_connections` blowup. |
| **HNSW index** | `halfvec(1024)` cosine similarity, `m=16, ef_construction=64`. |
| **Dynamic dimensions** | `EMBEDDING_DIM` env var; startup fails fast on mismatch. |
| **Evaluation harness** | Recall@k, hallucination rate, LLM-as-judge faithfulness. |
| **MCP tools** | `ingest_documents`, `search_knowledge`, `ask_with_rag`, `create_agent`. |
| **JWT auth** | 7-day tokens, bcrypt-hashed passwords. |

---

## Quickstart

### 1. Clone + install

```bash
git clone https://github.com/YOUR_USERNAME/mcp-rag-agent.git
cd mcp-rag-agent

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

