"""LLM + embedding client with FastEmbed (lightweight) and OpenRouter chat."""
import os
from typing import Optional
from openai import OpenAI
from dotenv import load_dotenv
from fastembed import TextEmbedding

load_dotenv()

# ---- Chat (OpenRouter) ----
_chat_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    timeout=120.0,
)
CHAT_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")

# ---- Embeddings (FastEmbed) ----
# FastEmbed मॉडल (BAAI/bge-small-en-v1.5) 384 डायमेंशन का होता है
_local_model = None

def _get_local_model():
    global _local_model
    if _local_model is None:
        print("[INFO] Loading FastEmbed model...")
        # 'BAAI/bge-small-en-v1.5' बहुत हल्का और तेज़ मॉडल है
        _local_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        print("[INFO] FastEmbed model loaded successfully.")
    return _local_model

def get_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = _get_local_model()
    # FastEmbed जनरेटर रिटर्न करता है, हमें इसे लिस्ट में बदलना होगा
    embeddings = list(model.embed(texts))
    return [emb.tolist() for emb in embeddings]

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