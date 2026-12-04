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

# ---- Embeddings ----
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_local_model = None

def _get_local_model():
    global _local_model
    if _local_model is None:
        # मॉडल सिर्फ पहली बार अपलोड करने पर लोड होगा
        print(f"[INFO] Loading embedding model: {EMBEDDING_MODEL}")
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(EMBEDDING_MODEL)
        print("[INFO] Embedding model loaded successfully.")
    return _local_model

def get_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if EMBEDDING_PROVIDER == "local":
        model = _get_local_model()
        vectors = model.encode(texts, batch_size=32, show_progress_bar=False)
        return [v.tolist() for v in vectors]
    # (यहाँ openai वाला कोड रहेगा अगर आप कभी इस्तेमाल करें)
    raise RuntimeError("Only local embeddings are configured.")

def get_embedding(text: str) -> list[float]:
    return get_embeddings([text])[0]

def chat_completion(messages: list[dict], temperature: float = 0.7, max_tokens: int = 2000) -> str:
    response = _chat_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_headers={"HTTP-Referer": "http://localhost", "X-OpenRouter-Title": "MCP RAG Agent"},
    )
    return response.choices[0].message.content

def rag_query(question: str, context_docs: list[dict]) -> str:
    context = "\n\n".join(f"[Source: {d['source']}]\n{d['content']}" for d in context_docs)
    messages = [
        {"role": "system", "content": "You are a knowledge assistant. Answer using ONLY the provided reference material."},
        {"role": "user", "content": f"Reference:\n{context}\n\nQuestion: {question}"},
    ]
    return chat_completion(messages, temperature=0.3)