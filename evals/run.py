"""RAG evaluation: Recall@k, faithfulness, hallucination rate.

Usage:
    python -m evals.run

Prints a report + writes evals/results.json.
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from db import init_db, search_similar, close_pool
from llm_client import get_embedding, rag_query, chat_completion

load_dotenv()

DATASET_PATH = Path(__file__).parent / "dataset.json"
RESULTS_PATH = Path(__file__).parent / "results.json"
TOP_K = 5


def load_dataset() -> list[dict]:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def recall_at_k(dataset: list[dict], k: int = TOP_K) -> dict:
    """For questions with expected_source != __NONE__, check if that source
    appears in the top-k retrieved docs."""
    hits = 0
    total = 0
    misses = []
    for row in dataset:
        if row["expected_source"] == "__NONE__":
            continue
        total += 1
        docs = search_similar(get_embedding(row["question"]), top_k=k)
        sources = [d["source"] for d in docs]
        if row["expected_source"] in sources:
            hits += 1
        else:
            misses.append({"question": row["question"],
                           "expected": row["expected_source"],
                           "got": sources})
    return {
        "recall_at_k": hits / total if total else 0.0,
        "hits": hits,
        "total": total,
        "k": k,
        "misses": misses,
    }


def hallucination_rate(dataset: list[dict]) -> dict:
    """For questions with expected_source == __NONE__, the system should
    retrieve nothing OR answer 'no relevant info'."""
    hallucinations = 0
    total = 0
    details = []
    for row in dataset:
        if row["expected_source"] != "__NONE__":
            continue
        total += 1
        docs = search_similar(get_embedding(row["question"]), top_k=TOP_K)
        if not docs:
            continue  # correctly returned nothing
        answer = rag_query(row["question"], docs).lower()
        # crude check: does the answer admit ignorance?
        admits = any(p in answer for p in [
            "no relevant", "not found", "insufficient", "don't have",
            "no information", "not available", "cannot answer",
        ])
        if not admits:
            hallucinations += 1
            details.append({"question": row["question"], "answer": answer[:200]})
    return {
        "hallucination_rate": hallucinations / total if total else 0.0,
        "hallucinations": hallucinations,
        "total": total,
        "details": details,
    }


def faithfulness(dataset: list[dict]) -> dict:
    """LLM-as-judge: is the answer grounded in retrieved context? Score 1-5."""
    scores = []
    details = []
    for row in dataset:
        if row["expected_source"] == "__NONE__":
            continue
        docs = search_similar(get_embedding(row["question"]), top_k=TOP_K ,min_score=0.35)
        if not docs:
            continue
        answer = rag_query(row["question"], docs)
        context = "\n\n".join(d["content"] for d in docs)
        judge_prompt = [
            {"role": "system",
             "content": "You are an evaluator. Score how well the ANSWER is "
                        "grounded in the CONTEXT, 1 (hallucinated) to 5 (fully "
                        "grounded). Reply with ONLY the integer."},
            {"role": "user",
             "content": f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nScore:"},
        ]
        try:
            raw = chat_completion(judge_prompt, temperature=0.0, max_tokens=128).strip()
            score = int(raw[0])
            score = max(1, min(5, score))
        except Exception:
            score = None
        if score is not None:
            scores.append(score)
        details.append({"question": row["question"], "score": score})
    return {
        "faithfulness_avg": sum(scores) / len(scores) if scores else 0.0,
        "n": len(scores),
        "details": details,
    }


def main():
    init_db()
    try:
        dataset = load_dataset()
        print(f"Loaded {len(dataset)} eval rows\n")

        print("→ Running Recall@k...")
        rec = recall_at_k(dataset)

        print("→ Running hallucination check...")
        hal = hallucination_rate(dataset)

        print("→ Running faithfulness (LLM-as-judge)...")
        faith = faithfulness(dataset)

        report = {"recall": rec, "hallucination": hal, "faithfulness": faith}

        print("\n" + "=" * 60)
        print(f"Recall@{rec['k']}:           {rec['recall_at_k']:.2%}  "
              f"({rec['hits']}/{rec['total']})")
        print(f"Hallucination rate:     {hal['hallucination_rate']:.2%}  "
              f"({hal['hallucinations']}/{hal['total']})")
        print(f"Faithfulness (1-5):     {faith['faithfulness_avg']:.2f}  "
              f"(n={faith['n']})")
        print("=" * 60)

        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n[OK] Full report written to {RESULTS_PATH}")
    finally:
        close_pool()


if __name__ == "__main__":
    main()