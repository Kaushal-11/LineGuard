"""Load the chunks and their bge-m3 embeddings into a persistent Qdrant collection.

    docker compose -f docker/docker-compose.yml up -d qdrant
    python -m lineguard.rag.index --qdrant http://localhost:6333
    python -m lineguard.rag.index --qdrant data/qdrant          # local folder, no server
    python -m lineguard.rag.index --qdrant http://localhost:6333 --query "rolled-in scale causes"

Embeddings come from data/rag (written by the evaluation run); they are only computed
here if missing, which is slow without a GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lineguard.config import load_config
from lineguard.paths import CONFIGS_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "rag.yaml")
    ap.add_argument("--qdrant", required=True, help="server URL or local folder")
    ap.add_argument("--collection", default="lineguard")
    ap.add_argument("--query", default=None, help="run one hybrid search after indexing")
    ap.add_argument("--skip-build", action="store_true", help="only query an existing collection")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    import numpy as np

    from lineguard.rag.ingest import chunks_path, embeddings_path, load_chunks
    from lineguard.rag.retriever import HybridRetriever

    chunks = None
    embeddings = None
    if not args.skip_build:
        path = chunks_path(cfg["chunking"]["max_tokens"])
        chunks = load_chunks(path)
        emb_path = embeddings_path(path, cfg["embedding_model"])
        if emb_path.exists():
            embeddings = np.load(emb_path)
            if len(embeddings) != len(chunks):
                raise SystemExit(f"{emb_path} has {len(embeddings)} rows for {len(chunks)} chunks")

    retriever = HybridRetriever(
        chunks,
        embedding_model=cfg["embedding_model"],
        candidates=cfg["retrieval"]["candidates"],
        rrf_k=cfg["retrieval"]["rrf_k"],
        embeddings=embeddings,
        location=args.qdrant,
        collection=args.collection,
    )
    if chunks is not None and embeddings is None:
        np.save(emb_path, retriever.embeddings)
    print(f"collection '{args.collection}': {retriever.index.count()} points at {args.qdrant}")

    if args.query:
        for c in retriever.search(args.query, k=cfg["retrieval"]["top_k"], mode="hybrid"):
            print(f"  {c.chunk_id}  {c.doc_id} p.{c.page_start}-{c.page_end}  {c.text[:90]}")


if __name__ == "__main__":
    main()
