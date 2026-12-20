"""Retrieval metrics for the RAG eval set (eval/rag_qa.jsonl).

One object per line:
  {"id": "q001", "question": "...", "answer": "...",
   "type": "factual|procedural|multi|unanswerable",
   "gold": [{"doc_id": "faa_ac43", "page_start": 12, "page_end": 13}]}

Gold labels are page ranges instead of chunk ids so they stay valid when chunking changes.
"""

from __future__ import annotations


def overlaps(chunk: dict, gold: dict) -> bool:
    return (
        chunk["doc_id"] == gold["doc_id"]
        and chunk["page_start"] <= gold["page_end"]
        and gold["page_start"] <= chunk["page_end"]
    )


def first_hit_rank(retrieved: list[dict], golds: list[dict]) -> int | None:
    for rank, chunk in enumerate(retrieved, start=1):
        if any(overlaps(chunk, g) for g in golds):
            return rank
    return None


def hit_rate_and_mrr(ranks: list[int | None], k: int = 5) -> tuple[float, float]:
    if not ranks:
        return 0.0, 0.0
    hits = sum(1 for r in ranks if r is not None and r <= k)
    mrr = sum(1.0 / r for r in ranks if r is not None)
    return hits / len(ranks), mrr / len(ranks)


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
