"""LLM + embedding client with batching and provider switch."""
import os
from typing import Optional

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ---- Chat (OpenRouter) ----
_chat_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    timeout=120.0,
)
CHAT_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")

# ---- Embeddings (local by default; openai optional) ----
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

_local_model = None
_embed_client: Optional[OpenAI] = None


def _get_local_model():
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(EMBEDDING_MODEL)
    return _local_model


def _get_embed_client() -> OpenAI:
    global _embed_client
    if _embed_client is None:
        if EMBEDDING_PROVIDER == "openai":
            _embed_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=120.0)
        elif EMBEDDING_PROVIDER == "openrouter":
            _embed_client = OpenAI(
                base_url=os.getenv("EMBEDDING_BASE_URL", "https://openrouter.ai/api/v1"),
                api_key=os.getenv("OPENROUTER_API_KEY"),
                timeout=120.0,
            )
        else:
            raise RuntimeError(f"Unknown EMBEDDING_PROVIDER={EMBEDDING_PROVIDER}")
    return _embed_client


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Batch embed. One API/model call for N texts."""
    if not texts:
        return []
    if EMBEDDING_PROVIDER == "local":
        model = _get_local_model()
        # sentence-transformers batches internally
        vectors = model.encode(texts, batch_size=32, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    client = _get_embed_client()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in response.data]


def get_embedding(text: str) -> list[float]:
    """Single-text convenience wrapper."""
    return get_embeddings([text])[0]


def chat_completion(
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 2000,
) -> str:
    response = _chat_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_headers={
            "HTTP-Referer": "http://localhost",
            "X-OpenRouter-Title": "MCP RAG Agent",
        },
    )
    return response.choices[0].message.content


def rag_query(question: str, context_docs: list[dict]) -> str:
    context = "\n\n".join(
        f"[Source: {d['source']}]\n{d['content']}" for d in context_docs
    )
    messages = [
        {"role": "system",
         "content": "You are a knowledge assistant. Answer using ONLY the "
                    "provided reference material. If insufficient, say so."},
        {"role": "user",
         "content": f"Reference:\n{context}\n\nQuestion: {question}"},
    ]
    return chat_completion(messages, temperature=0.3)