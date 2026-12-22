"""Parse the corpus in corpus/manifest.csv and split it into chunks with page ranges.

PDF pages, patent sections (form-feed separated) and SOP sections ("## " headings) are all
treated as pages, so every chunk can be cited as (doc_id, page_start, page_end).

    python -m lineguard.rag.ingest
    python -m lineguard.rag.ingest chunking.max_tokens=300
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from lineguard.config import load_config
from lineguard.paths import CONFIGS_DIR, REPO_ROOT, data_dir

# rough words -> tokens ratio for English technical text
TOKENS_PER_WORD = 1.3


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    page_start: int
    page_end: int
    text: str
    synthetic: bool


def read_pages(path: Path, kind: str) -> list[str]:
    if kind == "pdf":
        import pymupdf

        with pymupdf.open(path) as doc:
            return [page.get_text() for page in doc]
    text = path.read_text(encoding="utf-8")
    if kind == "synthetic":
        return [s for s in re.split(r"\n(?=## )", text) if s.strip()]
    return text.split("\f")


def clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)  # words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_document(
    doc_id: str,
    title: str,
    pages: list[str],
    max_tokens: int,
    overlap: float,
    synthetic: bool = False,
) -> list[Chunk]:
    """Sliding window over the words of the document, keeping track of page numbers."""
    words: list[tuple[str, int]] = []
    for page_no, page in enumerate(pages, start=1):
        words += [(w, page_no) for w in clean(page).split()]
    if not words:
        return []

    size = max(1, int(max_tokens / TOKENS_PER_WORD))
    step = max(1, int(size * (1 - overlap)))
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start : start + size]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{i:04d}",
                doc_id=doc_id,
                title=title,
                page_start=window[0][1],
                page_end=window[-1][1],
                text=" ".join(w for w, _ in window),
                synthetic=synthetic,
            )
        )
        if start + size >= len(words):
            break
    return chunks


def load_manifest(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def doc_path(row: dict, corpus_dir: Path) -> Path:
    if row["kind"] == "synthetic":
        return REPO_ROOT / row["url"]
    return corpus_dir / f"{row['doc_id']}.{'pdf' if row['kind'] == 'pdf' else 'txt'}"


def build_chunks(cfg: dict, corpus_dir: Path) -> list[Chunk]:
    chunks = []
    for row in load_manifest(REPO_ROOT / cfg["corpus_manifest"]):
        path = doc_path(row, corpus_dir)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing, run scripts/download_corpus.py")
        pages = read_pages(path, row["kind"])
        chunks += chunk_document(
            row["doc_id"],
            row["title"],
            pages,
            cfg["chunking"]["max_tokens"],
            cfg["chunking"]["overlap"],
            synthetic=row["kind"] == "synthetic",
        )
    return chunks


def chunks_path(max_tokens: int) -> Path:
    return data_dir() / "rag" / f"chunks_{max_tokens}.jsonl"


def embeddings_path(chunks_file: Path, model_name: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_")
    return chunks_file.with_name(f"{chunks_file.stem}.{slug}.npy")


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "rag.yaml")
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    chunks = build_chunks(cfg, args.corpus or data_dir() / "corpus")
    out = chunks_path(cfg["chunking"]["max_tokens"])
    save_chunks(chunks, out)
    docs = {c.doc_id for c in chunks}
    print(f"{len(chunks)} chunks from {len(docs)} documents -> {out}")


if __name__ == "__main__":
    main()
