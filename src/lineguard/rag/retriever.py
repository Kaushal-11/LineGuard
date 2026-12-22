"""Hybrid retrieval: BM25 + bge-m3, fused with RRF, then reranked."""

from __future__ import annotations

import re

import numpy as np

from lineguard.rag.ingest import Chunk

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_text(c: Chunk) -> str:
    return f"{c.title}\n{c.text}"


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.ids = [c.chunk_id for c in chunks]
        self.bm25 = BM25Okapi([tokenize(chunk_text(c)) for c in chunks])

    def search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        return [self.ids[i] for i in np.argsort(-scores)[:k]]


class DenseIndex:
    def __init__(self, chunks: list[Chunk], model_name: str, embeddings: np.ndarray | None = None):
        from sentence_transformers import SentenceTransformer

        self.ids = [c.chunk_id for c in chunks]
        self.model = SentenceTransformer(model_name)
        if embeddings is None:
            embeddings = self.encode([chunk_text(c) for c in chunks])
        self.embeddings = embeddings

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=len(texts) > 100
        )

    def search(self, query: str, k: int) -> list[str]:
        scores = self.embeddings @ self.encode([query])[0]
        return [self.ids[i] for i in np.argsort(-scores)[:k]]


class Reranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        # bge-reranker-v2-m3 takes long inputs, smaller cross-encoders stop at 512
        self.model.max_length = min(1024, self.model.tokenizer.model_max_length)

    def rerank(self, query: str, chunks: list[Chunk], k: int) -> list[str]:
        scores = self.model.predict([(query, chunk_text(c)) for c in chunks], batch_size=8)
        order = np.argsort(-np.asarray(scores))[:k]
        return [chunks[i].chunk_id for i in order]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        candidates: int = 20,
        rrf_k: int = 60,
        embeddings: np.ndarray | None = None,
    ):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks, embedding_model, embeddings) if embedding_model else None
        self.reranker = Reranker(reranker_model) if reranker_model else None

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank") -> list[Chunk]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "bm25":
            ids = self.bm25.search(query, k)
        elif mode == "dense":
            ids = self.dense.search(query, k)
        else:
            n = self.candidates
            fused = reciprocal_rank_fusion(
                [self.bm25.search(query, n), self.dense.search(query, n)], self.rrf_k
            )[:n]
            if mode == "hybrid":
                ids = fused[:k]
            else:
                ids = self.reranker.rerank(query, [self.chunks[i] for i in fused], k)
        return [self.chunks[i] for i in ids]
