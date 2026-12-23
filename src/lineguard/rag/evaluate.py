"""Retrieval metrics for the RAG eval set (eval/rag_qa.jsonl).

One object per line:
  {"id": "q001", "question": "...", "answer": "...",
   "type": "factual|procedural|multi|unanswerable",
   "gold": [{"doc_id": "faa_ac43", "page_start": 12, "page_end": 13}]}

Gold labels are page ranges instead of chunk ids so they stay valid when chunking changes.

    python -m lineguard.rag.evaluate                      # all modes, 600-token chunks
    python -m lineguard.rag.evaluate --chunk-sizes 300 600 1000 --modes hybrid_rerank
    python -m lineguard.rag.evaluate --eval eval/rag_qa_rephrased.csv --tag rephrased
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from lineguard.config import load_config
from lineguard.paths import CONFIGS_DIR, REPO_ROOT, data_dir, results_dir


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


def ndcg(retrieved: list[dict], golds: list[dict], n_relevant: int, k: int = 10) -> float:
    """Binary relevance: a chunk is relevant if it overlaps any gold range."""
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, c in enumerate(retrieved[:k])
        if any(overlaps(c, g) for g in golds)
    )
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg / ideal if ideal else 0.0


def gold_recall(retrieved: list[dict], golds: list[dict], k: int = 5) -> float:
    """Share of gold sections covered by the top k (matters for multi-section questions)."""
    return sum(any(overlaps(c, g) for c in retrieved[:k]) for g in golds) / len(golds)


def load_eval(path: Path, source: Path | None = None) -> list[dict]:
    """Load eval questions from the JSONL set, or rephrased ones from a CSV.

    A rephrased row (id, source_id, original_question, rephrased_question) keeps the answer,
    type and gold labels of its source question; rows left blank are skipped.
    """
    if path.suffix != ".csv":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    import csv

    base = {q["id"]: q for q in load_eval(source or path.with_name("rag_qa.jsonl"))}
    out = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            text = (row.get("rephrased_question") or "").strip()
            if not text:
                continue
            src = base[row["source_id"].strip()]
            out.append({**src, "id": row["id"].strip(), "source_id": src["id"], "question": text})
    return out


def evaluate_mode(retriever, questions: list[dict], all_chunks: list[dict], mode: str) -> dict:
    ranks, ndcgs, recalls, per_q = [], [], [], []
    for q in questions:
        hits = retriever.search(q["question"], k=10, mode=mode)
        retrieved = [vars(c) for c in hits]
        rank = first_hit_rank(retrieved, q["gold"])
        n_rel = sum(1 for c in all_chunks if any(overlaps(c, g) for g in q["gold"]))
        ranks.append(rank)
        ndcgs.append(ndcg(retrieved, q["gold"], n_rel))
        recalls.append(gold_recall(retrieved, q["gold"]))
        per_q.append({"id": q["id"], "rank": rank, "top5": [c["chunk_id"] for c in retrieved[:5]]})
    hit5, _ = hit_rate_and_mrr(ranks, k=5)
    _, mrr10 = hit_rate_and_mrr([r if r is not None and r <= 10 else None for r in ranks])
    return {
        "hit@5": hit5,
        "mrr@10": mrr10,
        "ndcg@10": sum(ndcgs) / len(ndcgs),
        "gold_recall@5": sum(recalls) / len(recalls),
        "n": len(questions),
        "per_question": per_q,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "rag.yaml")
    ap.add_argument("--eval", type=Path, default=REPO_ROOT / "eval" / "rag_qa.jsonl")
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=None)
    ap.add_argument("--modes", nargs="+", default=None)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. rephrased")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    import numpy as np

    from lineguard.rag.ingest import (
        build_chunks,
        chunks_path,
        embeddings_path,
        load_chunks,
        save_chunks,
    )
    from lineguard.rag.retriever import MODES, HybridRetriever

    questions = [q for q in load_eval(args.eval) if q["type"] != "unanswerable"]
    modes = args.modes or list(MODES)
    needs_dense = any(m != "bm25" for m in modes)
    needs_rerank = "hybrid_rerank" in modes
    out_dir = results_dir() / "rag"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for size in args.chunk_sizes or [cfg["chunking"]["max_tokens"]]:
        path = chunks_path(size)
        if not path.exists():
            cfg_s = {**cfg, "chunking": {**cfg["chunking"], "max_tokens": size}}
            save_chunks(build_chunks(cfg_s, data_dir() / "corpus"), path)
        chunks = load_chunks(path)
        emb_path = embeddings_path(path, cfg["embedding_model"])
        embeddings = np.load(emb_path) if emb_path.exists() else None

        retriever = HybridRetriever(
            chunks,
            embedding_model=cfg["embedding_model"] if needs_dense else None,
            reranker_model=cfg["reranker_model"] if needs_rerank else None,
            candidates=cfg["retrieval"]["candidates"],
            rrf_k=cfg["retrieval"]["rrf_k"],
            embeddings=embeddings,
            location=":memory:",
            collection=f"lineguard_{size}",
        )
        if needs_dense and embeddings is None:
            np.save(emb_path, retriever.embeddings)

        all_chunks = [vars(c) for c in chunks]
        for mode in modes:
            res = evaluate_mode(retriever, questions, all_chunks, mode)
            for qtype in sorted({q["type"] for q in questions}):
                sub = [q for q in questions if q["type"] == qtype]
                res[f"hit@5_{qtype}"] = evaluate_mode(retriever, sub, all_chunks, mode)["hit@5"]
            name = f"{mode}_{size}" + (f"_{args.tag}" if args.tag else "")
            (out_dir / f"retrieval_{name}.json").write_text(json.dumps(res, indent=1))
            row = {"mode": mode, "chunk_tokens": size, "chunks": len(chunks)}
            row.update({k: round(v, 4) for k, v in res.items() if k != "per_question"})
            rows.append(row)
            print(row)

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / ("retrieval" + (f"_{args.tag}" if args.tag else "") + ".csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
