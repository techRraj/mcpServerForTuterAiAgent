"""LLM + embedding client.

Chat:       any OpenAI-compatible provider (Groq / OpenRouter / Ollama) via LLM_BASE_URL
Embeddings: local FastEmbed — zero API cost, runs on 512MB free-tier
"""
import os
import time

from openai import OpenAI, RateLimitError
from dotenv import load_dotenv
from fastembed import TextEmbedding

load_dotenv(override=True)

# ---------------- Chat client (provider-agnostic) ----------------
_chat_client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
    api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY"),
    timeout=120.0,
)

CHAT_MODEL = os.getenv("OPENROUTER_MODEL", "llama-3.1-8b-instant")

print(f"[LLM] {_chat_client.base_url} | model={CHAT_MODEL}")

# ---------------- Embeddings (local FastEmbed) ----------------
# 384-dim — db.py में EMBEDDING_DIM=384 से match करना ज़रूरी है
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

_local_model = None         
_extra_body = {}
if os.getenv("LLM_REASONING_EFFORT"):
    _extra_body["reasoning_effort"] = os.getenv("LLM_REASONING_EFFORT")


def _get_local_model():
    global _local_model
    if _local_model is None:
        print("[INFO] Loading FastEmbed model...")
        _local_model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME)
        print("[INFO] FastEmbed model loaded successfully.")
    return _local_model


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Batch-encode a list of texts."""
    if not texts:
        return []
    model = _get_local_model()
    return [emb.tolist() for emb in model.embed(texts)]


def get_embedding(text: str) -> list[float]:
    return get_embeddings([text])[0]


def chat_completion(messages: list[dict], temperature: float = 0.7,
                    max_tokens: int = 2000, retries: int = 4) -> str:
    """Chat completion with exponential-backoff retry on rate limits."""
    last_err = None
    for attempt in range(retries):
        try:
            response = _chat_client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                 extra_body=_extra_body or None,
            )
            return response.choices[0].message.content
        except RateLimitError as e:
            last_err = e
            wait = 2 ** attempt
            print(f"[rate-limit] attempt {attempt + 1}/{retries}, retry in {wait}s")
            time.sleep(wait)
    raise last_err


def rag_query(question: str, context_docs: list[dict]) -> str:
    """Generate an answer strictly grounded in retrieved context."""
    context = "\n\n".join(
        f"[Source: {d['source']}]\n{d['content']}" for d in context_docs
    )
    messages = [
        {"role": "system",
         "content": (
             "You are a knowledge assistant. Answer using ONLY the provided reference material. "
             "If the reference material does not contain the answer, reply exactly: "
             "'No relevant information found in the knowledge base.' "
             "Never use outside knowledge, even for common facts."
         )},
        {"role": "user", "content": f"Reference:\n{context}\n\nQuestion: {question}"},
    ]
    return chat_completion(messages, temperature=0.3)