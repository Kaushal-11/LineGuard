"""Hybrid retrieval on Qdrant: BM25 sparse + bge-m3 dense, fused with RRF, then reranked.

One Qdrant collection holds both indexes. Each point has a dense vector ("dense")
and a BM25 sparse vector ("bm25"). The document side stores the BM25 term-frequency
part and Qdrant applies IDF at query time (Modifier.IDF), so the sparse score is
standard BM25. Hybrid search is one Query API call: two prefetches fused with RRF.

`location` picks the backend: ":memory:" (evaluation), a folder (local mode) or a
Qdrant server URL such as http://localhost:6333 (docker/docker-compose.yml).
"""

from __future__ import annotations

import os
import re
import warnings
import zlib
from collections import Counter

import numpy as np

from lineguard.rag.ingest import Chunk

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
DENSE = "dense"
SPARSE = "bm25"
BM25_K1 = 1.2
BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_text(c: Chunk) -> str:
    return f"{c.title}\n{c.text}"


def term_id(token: str) -> int:
    return zlib.crc32(token.encode()) & 0x7FFFFFFF


def bm25_doc_vectors(texts: list[str], k1: float = BM25_K1, b: float = BM25_B) -> list[dict]:
    docs = [Counter(tokenize(t)) for t in texts]
    lengths = [sum(d.values()) for d in docs]
    avgdl = (sum(lengths) / len(lengths)) if lengths else 1.0
    out = []
    for d, dl in zip(docs, lengths, strict=True):
        norm = k1 * (1 - b + b * dl / avgdl)
        out.append({term_id(t): tf * (k1 + 1) / (tf + norm) for t, tf in d.items()})
    return out


def bm25_query_vector(query: str) -> dict[int, float]:
    return {term_id(t): float(n) for t, n in Counter(tokenize(query)).items()}


def make_client(location: str | None = None):
    from qdrant_client import QdrantClient

    location = location or os.environ.get("LINEGUARD_QDRANT", ":memory:")
    if location == ":memory:":
        return QdrantClient(location=":memory:")
    if location.startswith(("http://", "https://")):
        return QdrantClient(url=location, api_key=os.environ.get("LINEGUARD_QDRANT_API_KEY"))
    return QdrantClient(path=location)


def _sparse(vec: dict[int, float]):
    from qdrant_client import models

    return models.SparseVector(indices=list(vec), values=list(vec.values()))


class Encoder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=len(texts) > 100
        )


class QdrantIndex:
    def __init__(self, client, collection: str):
        self.client = client
        self.collection = collection

    def build(self, chunks: list[Chunk], embeddings: np.ndarray | None, batch: int = 128) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        dense = {}
        if embeddings is not None:
            dense[DENSE] = models.VectorParams(
                size=int(embeddings.shape[1]), distance=models.Distance.COSINE
            )
        self.client.create_collection(
            self.collection,
            vectors_config=dense,
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # local mode ignores payload indexes, servers use them
            self.client.create_payload_index(
                self.collection, "synthetic", models.PayloadSchemaType.BOOL
            )
            self.client.create_payload_index(
                self.collection, "doc_id", models.PayloadSchemaType.KEYWORD
            )
        sparse = bm25_doc_vectors([chunk_text(c) for c in chunks])
        for start in range(0, len(chunks), batch):
            points = []
            for i in range(start, min(start + batch, len(chunks))):
                vec = {SPARSE: _sparse(sparse[i])}
                if embeddings is not None:
                    vec[DENSE] = embeddings[i].tolist()
                points.append(models.PointStruct(id=i, vector=vec, payload=vars(chunks[i])))
            self.client.upsert(self.collection, points)

    def count(self) -> int:
        return self.client.count(self.collection).count

    def query(
        self,
        mode: str,
        query: str,
        k: int,
        dense_vec: np.ndarray | None = None,
        candidates: int = 20,
        rrf_k: int = 60,
        query_filter=None,
    ) -> list[Chunk]:
        from qdrant_client import models

        common = {"limit": k, "with_payload": True}
        if mode == "bm25":
            res = self.client.query_points(
                self.collection,
                query=_sparse(bm25_query_vector(query)),
                using=SPARSE,
                query_filter=query_filter,
                **common,
            )
        elif mode == "dense":
            res = self.client.query_points(
                self.collection,
                query=dense_vec.tolist(),
                using=DENSE,
                query_filter=query_filter,
                **common,
            )
        elif mode == "hybrid":
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(
                        query=_sparse(bm25_query_vector(query)),
                        using=SPARSE,
                        limit=candidates,
                        filter=query_filter,
                    ),
                    models.Prefetch(
                        query=dense_vec.tolist(), using=DENSE, limit=candidates, filter=query_filter
                    ),
                ],
                query=models.RrfQuery(rrf=models.Rrf(k=rrf_k)),
                **common,
            )
        else:
            raise ValueError(f"unknown mode {mode}")
        return [Chunk(**p.payload) for p in res.points]


class Reranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        # bge-reranker-v2-m3 takes long inputs, smaller cross-encoders stop at 512
        self.model.max_length = min(1024, self.model.tokenizer.model_max_length)

    def rerank(self, query: str, chunks: list[Chunk], k: int) -> list[Chunk]:
        if not chunks:
            return []
        scores = self.model.predict([(query, chunk_text(c)) for c in chunks], batch_size=8)
        return [chunks[i] for i in np.argsort(-np.asarray(scores))[:k]]


class HybridRetriever:
    """Indexes chunks into a Qdrant collection and searches it in four modes.

    Pass chunks=None to search a collection that already exists, for example one
    built on a Qdrant server with `python -m lineguard.rag.index`.
    """

    def __init__(
        self,
        chunks: list[Chunk] | None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        candidates: int = 20,
        rrf_k: int = 60,
        embeddings: np.ndarray | None = None,
        location: str | None = None,
        collection: str = "lineguard",
        client=None,
    ):
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.encoder = Encoder(embedding_model) if embedding_model else None
        self.reranker = Reranker(reranker_model) if reranker_model else None
        self.index = QdrantIndex(client or make_client(location), collection)
        self.embeddings = embeddings
        if chunks is not None:
            if self.encoder is not None and self.embeddings is None:
                self.embeddings = self.encoder.encode([chunk_text(c) for c in chunks])
            self.index.build(chunks, self.embeddings)

    @staticmethod
    def _filter(exclude_synthetic: bool):
        if not exclude_synthetic:
            return None
        from qdrant_client import models

        return models.Filter(
            must=[models.FieldCondition(key="synthetic", match=models.MatchValue(value=False))]
        )

    def search(
        self,
        query: str,
        k: int = 5,
        mode: str = "hybrid_rerank",
        exclude_synthetic: bool = False,
    ) -> list[Chunk]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        dense_vec = self.encoder.encode([query])[0] if mode != "bm25" else None
        flt = self._filter(exclude_synthetic)
        if mode != "hybrid_rerank":
            return self.index.query(mode, query, k, dense_vec, self.candidates, self.rrf_k, flt)
        pool = self.index.query(
            "hybrid", query, self.candidates, dense_vec, self.candidates, self.rrf_k, flt
        )
        return self.reranker.rerank(query, pool, k)
