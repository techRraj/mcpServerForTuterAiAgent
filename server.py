"""MCP RAG + Agent server for VS Code + Copilot Chat."""
import sys
import logging
import os
from typing import Optional
from fastmcp import FastMCP

from db import (
    init_db, close_pool,
    insert_document, insert_embeddings_batch,
    search_similar, get_stats, chunk_text,
    save_message, get_history, create_session,
)
from llm_client import get_embedding, get_embeddings, rag_query, chat_completion
from agent_executor import create_and_run_agent  # noqa: F401 (used below)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr,  # stdout reserved for MCP stdio
)
logger = logging.getLogger("MCP-RAG-Server")

mcp = FastMCP(
    "AI_Tutor_RAG",
    instructions="RAG + Agent creation server. Use ingest_documents "
                 "to load knowledge, then search_knowledge or ask_with_rag.",
)


@mcp.tool()
def ingest_documents(documents: list[dict]) -> dict:
    """Import documents with automatic chunking and batch embedding."""
    imported = 0
    errors: list[str] = []
    total_chunks = 0

    for doc in documents:
        try:
            content = doc.get("content", "").strip()
            if not content:
                continue
            source = doc.get("source", "manual")
            metadata = doc.get("metadata", {})

            chunks = chunk_text(content)
            if not chunks:
                continue
            total_chunks += len(chunks)

            embeddings = get_embeddings(chunks)

            pairs: list[tuple[int, list[float]]] = []
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                chunk_metadata = {**metadata, "chunk_index": i,
                                  "total_chunks": len(chunks)}
                doc_id = insert_document(
                    content=chunk, source=source, metadata=chunk_metadata,
                )
                pairs.append((doc_id, emb))
                imported += 1
            insert_embeddings_batch(pairs)

        except Exception as e:
            errors.append(str(e))
            logger.error(f"Failed to ingest: {e}")

    return {
        "imported": imported,
        "total_chunks": total_chunks,
        "errors": errors,
        "total_attempted": len(documents),
    }


@mcp.tool()
def search_knowledge(
    query: str,
    top_k: int = 5,
    source_filter: Optional[str] = None,
) -> dict:
    """Semantic search with optional source filter."""
    results = search_similar(
        get_embedding(query), top_k=top_k, source_filter=source_filter,
    )
    return {
        "query": query, "filter": source_filter,
        "results_count": len(results), "results": results,
    }


@mcp.tool()
def ask_with_rag(
    question: str,
    top_k: int = 5,
    source_filter: Optional[str] = None,
) -> dict:
    """RAG Q&A with optional source filter."""
    docs = search_similar(
        get_embedding(question), top_k=top_k, source_filter=source_filter,
    )
    if not docs:
        return {
            "question": question,
            "answer": "No relevant info found. Use ingest_documents first.",
            "sources": [],
        }
    answer = rag_query(question, docs)
    return {
        "question": question, "answer": answer, "filter": source_filter,
        "sources": [
            {"id": d["id"], "source": d["source"], "similarity": d["similarity"]}
            for d in docs
        ],
    }


@mcp.tool()
def create_agent(
    agent_name: str,
    system_prompt: str,
    task: str,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
) -> dict:
    """Create an agent with optional conversation memory."""
    logger.info(f"Creating agent: {agent_name}")
    return create_and_run_agent(
        agent_name=agent_name,
        system_prompt=system_prompt,
        task=task,
        session_id=session_id,
        model=model,
    )


@mcp.resource("knowledge://stats")
def knowledge_stats() -> dict:
    return get_stats()


@mcp.resource("knowledge://config")
def knowledge_config() -> dict:
    return {
        "chat_model": os.getenv("OPENROUTER_MODEL"),
        "embedding_provider": os.getenv("EMBEDDING_PROVIDER"),
        "embedding_model": os.getenv("EMBEDDING_MODEL"),
        "embedding_dim": os.getenv("EMBEDDING_DIM"),
        "vector_db": "PostgreSQL + pgvector",
        "rag_enabled": True,
        "agent_creation_enabled": True,
    }


@mcp.prompt()
def explain_concept(concept: str) -> str:
    return f"Explain '{concept}' in simple terms, assuming I'm new to MCP and AI agents."


if __name__ == "__main__":
    init_db()
    try:
        mcp.run()
    finally:
        close_pool()