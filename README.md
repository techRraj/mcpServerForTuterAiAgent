[![CI](https://github.com/techRraj/mcpServerForTuterAiAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/techRraj/mcpServerForTuterAiAgent/actions/workflows/ci.yml)

[![Evaluation](https://github.com/techRraj/mcpServerForTuterAiAgent/actions/workflows/eval.yml/badge.svg)](https://github.com/techRraj/mcpServerForTuterAiAgent/actions/workflows/eval.yml)
<h1 align="center">🧠 Multi-Department MCP RAG Agent</h1>

<p align="center">
  
  <b>A measured, multi-tenant Retrieval-Augmented Generation system exposed as a Model Context Protocol server.</b><br/>
  Upload documents · chat with grounded answers · query your knowledge base from inside VS Code Copilot.
</p>

<p align="center">
  <a href="https://mcp-rag-agent-xr9h.onrender.com/"><img src="https://img.shields.io/badge/Live%20Demo-46E3B7?style=for-the-badge&logo=render&logoColor=black" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Recall@5-1.00-success?style=flat-square" />
  <img src="https://img.shields.io/badge/Hallucination-0.60%20→%200.00-success?style=flat-square" />
  <img src="https://img.shields.io/badge/Faithfulness-5.00%20(n%3D10)-success?style=flat-square" />
  <img src="https://img.shields.io/badge/Embeddings-100%25%20local%20·%20%240-orange?style=flat-square" />
</p>

---

## 🎯 What this is

Most RAG demos stop at "it returns an answer." This one asks **"how do you know the answer is right?"**

It is a production-shaped RAG system with:
- **multi-tenant document isolation** (a user in Legal cannot retrieve HR documents),
- **a real evaluation harness** with reproducible seeding and published metrics,
- **MCP integration**, so the same knowledge base is queryable from VS Code / GitHub Copilot,
- and an engineering budget constraint: it must run on a **512 MB free-tier instance**.

That last constraint drove most of the interesting decisions below.

---

## ✨ Key features

| Feature | Implementation |
|---|---|
| **Multi-department isolation** | Department-scoped retrieval (Legal · Medical · HR · Engineering · Sales · General). Admins see all; users see only their own department. |
| **MCP server** | FastMCP over stdio exposing **tools, resources and prompts** — usable from Copilot Chat via `@ai-tutor-rag`. |
| **Zero-cost embeddings** | Local **FastEmbed** (`BAAI/bge-small-en-v1.5`, 384-dim). No embedding API calls, no per-token cost, no OOM on 512 MB. |
| **Engineered vector search** | PostgreSQL 16 + `pgvector`, **HNSW** index (`m=16`, `ef_construction=64`) on half-precision `halfvec` columns, cosine distance. |
| **Connection pooling** | `psycopg_pool.ConnectionPool` (min 1 / max 10) with `register_vector` applied on every pooled connection. |
| **Dimension safety** | Schema dimension derived from `EMBEDDING_DIM`, verified against `pg_attribute.atttypmod`, **fails fast** on mismatch instead of deleting data. |
| **Sentence-aware chunking** | 1000-char chunks with 200-char overlap, snapping to sentence boundaries instead of cutting mid-word. |
| **Batched ingestion** | One batched embedding call + one transaction for many chunks; uploads run in FastAPI `BackgroundTasks` so the UI never blocks. |
| **Conversation memory** | Session-scoped history returning the **latest N messages in chronological order**. |
| **Grounded answers** | Strict system prompt with an explicit refusal fallback — the model must say *"No relevant information found"* rather than guess. |
| **Auth & RBAC** | JWT (`python-jose`) + `bcrypt`, role-based access on both routes and retrieval. |
| **Provider-agnostic LLM** | Any OpenAI-compatible endpoint — Groq, OpenRouter, or a local Ollama model — switched with one env var. |
| **Resilience** | Exponential-backoff retry on rate limits; active provider/model logged at startup. |
| **Evaluation suite** | Recall@k · hallucination rate on out-of-domain queries · LLM-as-judge faithfulness. Reproducible via a seed script. |

---

## 🏗️ Architecture

```
                        ┌──────────────────────────┐
   Web Browser  ───────►│  FastAPI  (app.py)       │
                        │  JWT auth · RBAC · UI    │
                        └────────────┬─────────────┘
                                     │
   VS Code + Copilot ───►┌───────────▼─────────────┐
   (MCP over stdio)      │  MCP Server (server.py) │
                         │  tools/resources/prompts│
                         └───────────┬─────────────┘
                                     │
              ┌──────────────────────┼──────────────────────┐
              ▼                      ▼                      ▼
   ┌────────────────────┐  ┌──────────────────┐  ┌────────────────────┐
   │ PostgreSQL 16      │  │ FastEmbed (local)│  │ Chat LLM           │
   │ + pgvector HNSW    │  │ bge-small 384d   │  │ OpenAI-compatible  │
   │ psycopg_pool       │  │ $0 / offline     │  │ Groq / OR / Ollama │
   └────────────────────┘  └──────────────────┘  └────────────────────┘
```

**Ingestion:** upload → sentence-aware chunking → batched local embeddings → single-transaction insert
**Query:** embed question → HNSW cosine search (department-filtered) → grounded generation with citations

---

## 📊 Evaluation

Reproduce end-to-end:

```bash
python -m evals.seed   # populate 15 chunks across 11 sources
python -m evals.run    # writes evals/results.json
```

**Benchmark:** 15 questions — 10 answerable + 5 deliberately out-of-domain.
**Corpus:** 15 chunks across 11 sources, including **6 distractor domains** so that `top_k=5` is a genuine retrieval test rather than "retrieve everything."
**Embeddings:** local `BAAI/bge-small-en-v1.5` (384-dim), pgvector HNSW cosine.
**Chat + judge:** `openai/gpt-oss-20b` via an OpenAI-compatible endpoint.

| Metric | Baseline | After fixes |
| :--- | :---: | :---: |
| **Recall@5** — correct source in top-5 (10 answerable Qs) | 1.00 | **1.00** (10/10) |
| **Hallucination rate** — answered instead of refusing (5 out-of-domain Qs) | 0.60 | **0.00** (0/5) |
| **Faithfulness** — LLM-as-judge, 1–5 | n/a (0 judgements) | **5.00** (n=10) |

### 🔍 What building this harness exposed

The metrics were the least interesting part. Building the harness surfaced three real defects that were invisible by reading the code:

**1. A destructive schema bug.**
The dimension check computed `atttypmod - 4`, assuming a `VARHDRSZ` offset. But `pgvector` stores the dimension **directly** in `atttypmod`. So `halfvec(384)` was read as `380`, flagged as a mismatch, and the code **dropped the embeddings table on every `init_db()` call** — silently wiping the vector store. Replaced the offset and made the check *fail fast with a clear error* rather than delete data.

**2. A grounding gap.**
The RAG system prompt said "answer using only the reference material" but never told the model what to do when the material was insufficient. It happily answered *"What is the capital of France?"* from parametric knowledge. Adding an explicit refusal fallback plus a similarity threshold took hallucination from **0.60 → 0.00**.

**3. A silent evaluation failure.**
An unhandled upstream daily rate limit made every judge call raise, which the harness swallowed — producing `faithfulness = 0.00, n = 0`. That looked like a terrible score but actually meant *zero judgements happened*. The harness now logs parse/API failures explicitly, retries with backoff, and reports `n` alongside every score.

### ⚠️ Limitations — stated honestly

- **Small smoke benchmark.** 15 questions over 15 chunks is a sanity check, **not** a production-grade evaluation.
- **Ceiling effect.** All three metrics are maxed out, which says more about the benchmark than the system: questions share vocabulary with their source documents, and the domains are well separated.
- **Recall@5 is lenient.** Spot checks show **Precision@5 ≈ 0.40** (2 relevant of 5 retrieved) — the relevant document is found, but ranking is imperfect. Recall@5 hides this.
- **LLM-as-judge is a proxy**, not ground truth, and uses the same model family as the generator.

Next iteration: Precision@k, Recall@1 and MRR; paraphrased questions; a larger distractor pool; hybrid BM25 + dense retrieval with RRF; cross-encoder reranking.

---

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| **API / UI** | FastAPI, Uvicorn, Jinja2 templates, Starlette |
| **MCP** | FastMCP (stdio transport) |
| **Database** | PostgreSQL 16 + `pgvector` (HNSW, `halfvec`), `psycopg` 3 + `psycopg_pool` |
| **Embeddings** | FastEmbed — `BAAI/bge-small-en-v1.5` (384-dim, local, ONNX) |
| **Chat LLM** | Any OpenAI-compatible endpoint (Groq / OpenRouter / Ollama) via OpenAI Python SDK |
| **Auth** | JWT (`python-jose`), `bcrypt` |
| **Evaluation** | Custom harness — Recall@k, refusal detection, LLM-as-judge |
| **Infra** | Docker Compose (local), Render (deployed) |

---

## 🚀 Quick start

### Prerequisites
- Python **3.11 or 3.12**
- Docker Desktop running (or any PostgreSQL 16 with `pgvector ≥ 0.7`)
- An API key for one chat provider — [Groq](https://console.groq.com/keys) is free and fast

### 1. Clone & install

```bash
git clone https://github.com/techRraj/mcpServerForTuterAiAgent.git
cd mcpServerForTuterAiAgent

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
```

> Use `python -m pip` (not bare `pip`) so packages land in the active virtualenv.

### 2. Start PostgreSQL + pgvector

```bash
docker compose up -d db
docker ps          # expect 0.0.0.0:5432->5432/tcp
```

No `db` service in your compose file? Run the image directly:

```bash
docker run -d --name pgvector-demo \
  -e POSTGRES_USER=tutor -e POSTGRES_PASSWORD=tutor123 -e POSTGRES_DB=ai_tutor \
  -p 5432:5432 pgvector/pgvector:pg16
```

### 3. Configure environment

```bash
cp .env.example .env      # then fill in your API key
```

Minimum viable `.env`:

```env
DATABASE_URL=postgresql://tutor:tutor123@localhost:5432/ai_tutor

LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=gsk_your_key_here
OPENROUTER_MODEL=openai/gpt-oss-20b
LLM_REASONING_EFFORT=low

EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIM=384

JWT_SECRET_KEY=replace-with-a-long-random-string-min-32-chars
ADMIN_EMAIL=admin@example.com
ADMIN_PASSWORD=admin123
```

> ⚠️ `EMBEDDING_DIM` **must** match the embedding model. `bge-small-en-v1.5` is 384-dim.
> A mismatch now raises a clear error instead of silently dropping your vectors.

**Not sure which model IDs your provider offers?** Ask it:

```bash
python -m evals.list_models
```

Hardcoded model names are a hidden dependency on a provider's roadmap — they get deprecated without notice. Discover, don't assume.

### 4. Run the web app

```bash
python -m uvicorn app:app --reload --port 5000
```

Open <http://localhost:5000>, log in with `ADMIN_EMAIL` / `ADMIN_PASSWORD`, create a department, upload documents, then register a normal user in the same department and chat.

### 5. Run the evaluation

```bash
python -m evals.seed     # 15 chunks, 11 sources, 6 distractors
python -m evals.run      # prints report, writes evals/results.json
```

Expected output:

```
Recall@5:           100.00%  (10/10)
Hallucination rate:   0.00%  (0/5)
Faithfulness (1-5):   5.00  (n=10)
```

> Run both from the **repository root** using `-m`. Running `python evals/run.py` from inside
> `evals/` will fail with `ModuleNotFoundError: No module named 'db'`.

---

## 🔐 Environment reference

| Variable | Required | Notes |
|---|:---:|---|
| `DATABASE_URL` | ✅ | PostgreSQL with `pgvector`. Add `?sslmode=require` for hosted providers. |
| `LLM_API_KEY` | ✅ | Falls back to `OPENROUTER_API_KEY` if unset. |
| `LLM_BASE_URL` | — | Any OpenAI-compatible base URL. Defaults to Groq. |
| `OPENROUTER_MODEL` | — | Chat/judge model ID. Discover valid IDs with `evals.list_models`. |
| `LLM_REASONING_EFFORT` | — | `low` / `medium` / `high`. Set `low` for reasoning models so they don't spend the token budget thinking. |
| `EMBEDDING_DIM` | ✅ | Must equal the embedding model's dimension (384 for `bge-small-en-v1.5`). |
| `JWT_SECRET_KEY` | ✅ | ≥ 32 random chars in production. |
| `ADMIN_EMAIL` / `ADMIN_PASSWORD` | ✅ | Bootstrap admin, created on first boot. Change immediately in production. |

**Provider presets**

| Provider | `LLM_BASE_URL` | Example model |
|---|---|---|
| Groq | `https://api.groq.com/openai/v1` | `openai/gpt-oss-20b` |
| OpenRouter | `https://openrouter.ai/api/v1` | a current `:free` model ID |
| Ollama (local) | `http://localhost:11434/v1` | `llama3.2:3b` |

---

## 🧩 Use it from VS Code + GitHub Copilot

Create `.vscode/mcp.json` in your project root:

```json
{
  "servers": {
    "ai-tutor-rag": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/Scripts/python.exe",
      "args": ["${workspaceFolder}/server.py"],
      "env": {
        "DATABASE_URL": "postgresql://tutor:tutor123@localhost:5432/ai_tutor",
        "LLM_BASE_URL": "https://api.groq.com/openai/v1",
        "LLM_API_KEY": "gsk_your_key_here",
        "OPENROUTER_MODEL": "openai/gpt-oss-20b",
        "EMBEDDING_DIM": "384"
      }
    }
  }
}
```

> macOS / Linux: use `${workspaceFolder}/.venv/bin/python`.

Then:
1. Open Copilot Chat (`Ctrl+Shift+I`) and switch to **Agent mode** ✨
2. Command Palette → **MCP: List Servers** → start `ai-tutor-rag`
3. Ask: *"Using my knowledge base, what is the API authentication method?"*

### Exposed MCP interface

**Tools**
| Tool | Purpose |
|---|---|
| `ingest_documents` | Import documents with automatic sentence-aware chunking |
| `search_knowledge` | Semantic search with optional source / department filter |
| `ask_with_rag` | Full RAG pipeline — retrieve, then generate a grounded answer with sources |
| `create_agent` | Spin up a specialised agent with optional session memory |

**Resources** — `knowledge://stats`, `knowledge://config`
**Prompts** — `explain_concept`

Inspect the server locally:

```bash
fastmcp dev inspector server.py
```

---

## ☁️ Deployment (Render free tier)

1. Create a PostgreSQL database on Render (or Neon / Supabase) and enable the extension:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
2. Create a **Web Service** linked to this repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Add all environment variables from `.env` (use the **internal** database URL on Render).
6. Set `PYTHON_VERSION=3.12.7` to avoid build failures.

Because embeddings are computed locally with FastEmbed, the service fits in **512 MB RAM** and incurs **no embedding API cost**.

---

## 📁 Project structure

```
.
├── app.py                 # FastAPI app: auth, upload, chat, admin panel
├── server.py              # FastMCP server: tools, resources, prompts
├── db.py                  # pooling, schema, chunking, vector search, memory
├── llm_client.py          # provider-agnostic chat + local FastEmbed embeddings
├── auth.py                # JWT + bcrypt helpers
├── evals/
│   ├── dataset.json       # 15 questions (10 answerable + 5 out-of-domain)
│   ├── seed.py            # reproducible corpus incl. distractor sources
│   ├── run.py             # Recall@k, hallucination rate, LLM-as-judge
│   ├── results.json       # published baseline
│   └── list_models.py     # discover provider model IDs
├── templates/ · static/   # chat + admin UI
├── docker-compose.yml     # local pgvector
├── render.yaml            # deploy config
└── requirements.txt
```

---

## 🗺️ Roadmap

- [ ] Precision@k, Recall@1 and MRR alongside Recall@5
- [ ] Larger benchmark with paraphrased questions and cross-domain confusables
- [ ] Hybrid retrieval (BM25 + dense, RRF fusion)
- [ ] Cross-encoder reranking (`bge-reranker`)
- [ ] Token-level cost and latency tracing per query
- [ ] Streaming (SSE) responses in the chat UI
- [ ] CI job that runs the eval suite on every push

---

## 📄 License

Apache License 2.0 — see [LICENSE](LICENSE).

<p align="center"><i>Built by <a href="https://github.com/techRraj">Rajkumar Chourasiya</a> · Indore, India 🇮🇳 · powered by chai ☕</i></p>
