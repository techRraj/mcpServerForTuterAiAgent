# 🧠 Multi-Department MCP RAG Agent

A production-grade **Retrieval-Augmented Generation (RAG)** system combined with a **Model Context Protocol (MCP)** server. It allows users to upload documents, chat with an AI that only answers based on those documents, and integrates directly with **VS Code + GitHub Copilot** for an AI coding assistant experience.

## 🚀 Key Features

- **Multi-Department Isolation:** Users can only query documents belonging to their assigned department (e.g., HR, Engineering, Legal). Admins can view all.
- **MCP Integration:** Connect directly to VS Code Copilot using `@ai-tutor-rag` to query your knowledge base without opening a browser.
- **Lightweight Embeddings:** Uses `FastEmbed` (`BAAI/bge-small-en-v1.5`) locally. Zero API costs, blazing fast, and runs perfectly on free-tier servers (512MB RAM) without crashing.
- **Background Processing:** Document uploads are processed in the background using FastAPI `BackgroundTasks`, preventing UI freezing and timeouts.
- **High Performance:** PostgreSQL with `pgvector` (HNSW index) and connection pooling (`psycopg_pool`) for instant semantic search.
- **Secure:** JWT-based authentication, bcrypt password hashing, and strict role-based access control.
- **Evaluation Suite:** Built-in scripts to measure Recall@k, Faithfulness (LLM-as-judge), and Hallucination rate.

---

## 🏗️ Architecture

text
[Web Browser] <----> [FastAPI (app.py)] <----> [PostgreSQL + pgvector]
                                                      ^
                                                      |
[VS Code + Copilot] <----> [MCP Server (server.py)] --+
                                |
                      [FastEmbed (Local) / OpenRouter (Chat)]

## 🛠️ Tech Stack
> Backend: FastAPI, Uvicorn
> 
> 
> 
> Database: PostgreSQL 16 + pgvector
> 
> 
> 
> AI & Embeddings: OpenRouter (Chat LLM), FastEmbed (Local Vectors)
> 
> 
> 
> MCP Framework: FastMCP
> 
> 
> 
> Security: JWT (python-jose), Bcrypt
> 
> 
> 
> Deployment: Render (Web Service & PostgreSQL)



## # **💻 Local Setup Guide**

****1. Clone the Repository****

`git clone https://github.com/techRraj/mcpServerForTuterAiAgent.git
cd mcpServerForTuterAiAgent`

## # **2. Setup Python Environment (Python 3.11 or 3.12 recommended)**

`# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt`

## # **3. Start PostgreSQL + pgvector (Docker)**

If you don't have PostgreSQL installed locally, use Docker (make sure Docker Desktop is running):

`**docker compose up -d db**`

**(This starts a Postgres instance on localhost:5432 with user tutor, password tutor123, and db ai_tutor)**

## # **4. Configure Environment Variables**
Copy the example file and fill in your details:


`cp .env.example .env`

**Edit .env:**

`# Database (Local Docker)
DATABASE_URL=postgresql://tutor:tutor123@localhost:5432/ai_tutor

# OpenRouter (Chat)
OPENROUTER_API_KEY=sk-or-v1-your-api-key-here
OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct:free

# Embeddings (Local FastEmbed)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIM=384

# Security
JWT_SECRET_KEY=generate-a-long-random-string-min-32-chars
ADMIN_EMAIL=admin@example.com
ADMIN_PASSWORD=admin123`

## # **5. Run the Web Application**


`python -m uvicorn app:app --reload --port 5000`


Open [http://localhost:5000 ]in your browser.

## Login as Admin using ADMIN_EMAIL and ADMIN_PASSWORD.

Go to the Admin Panel to create departments and upload documents (e.g., Engineering Docs).

Register a new user (select the same department) to test the chat interface.

.

### 🧩 VS Code + Copilot Integration (MCP)

To use this knowledge base directly inside VS Code with GitHub Copilot:

**Ensure .vscode/mcp.json exists in your project root:
**
``{
  "servers": {
    "ai-tutor-rag": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/Scripts/python.exe",
      "args": ["${workspaceFolder}/server.py"],
      "env": {
        "DATABASE_URL": "postgresql://tutor:tutor123@localhost:5432/ai_tutor",
        "OPENROUTER_API_KEY": "sk-or-v1-your-api-key-here",
        "EMBEDDING_PROVIDER": "local",
        "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
        "EMBEDDING_DIM": "384"
      }
    }
  }
}``


(Mac/Linux users: change the command path to ${workspaceFolder}/.venv/bin/python)

> Open GitHub Copilot Chat in VS Code (Ctrl+Shift+I).
> 
> 
> 
> Switch to Agent Mode (the sparkle icon ✨).
> 
> 
> 
> Open Command Palette (Ctrl+Shift+P) -> Type MCP: List Servers -> Start ai-tutor-rag.
> 
> 
> 
> Ask Copilot: "Using my knowledge base, what is the API authentication method?"

## ☁️ Deployment (Render)
> This project is optimized to run on Render's Free Tier.
> 
> 
> 
> Create a PostgreSQL Database on Render (or use Neon.tech/Supabase).
> 
> 
> 
> Connect to the DB using psql and enable the extension:
`
**CREATE EXTENSION IF NOT EXISTS vector;`

Create a Web Service on Render and link your GitHub repo.

Add Environment Variables in Render Dashboard (same as .env, but use the Internal Database URL for DATABASE_URL).

Build Command: pip install -r requirements.txt

Start Command: uvicorn app:app --host 0.0.0.0 --port $PORT

Important: Add PYTHON_VERSION=3.12.7 in Render Environment variables to prevent build errors.**

## 📊 Evaluation Suite

To check how accurate your RAG system is, run the evaluation script:

`python -m evals.run`

This will test your retrieval against a sample dataset and output:

> Recall@5
> 
> 
> 
> Hallucination Rate
> 
> 
> 
> Faithfulness Score (1-5)

Results are saved to evals/results.json.

## 📄 License
This project is licensed under the Apache License 2.0.