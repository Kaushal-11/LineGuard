"""Download the RAG corpus listed in corpus/manifest.csv.

PDFs are saved as-is. Patents are taken from Google Patents as text (the USPTO PDFs are
scans) and split into numbered sections so they can be cited like pages.

    python scripts/download_corpus.py
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from lineguard.paths import REPO_ROOT, data_dir

UA = {"User-Agent": "Mozilla/5.0 (compatible; lineguard-corpus)"}
SECTION_CHARS = 2500


def fetch(url: str, attempts: int = 6) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            # Google Patents answers 429/503 when requests come too fast
            if e.code not in (429, 500, 502, 503) or i == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if i == attempts - 1:
                raise
        wait = 15 * 2**i
        print(f"  retry in {wait}s: {url}")
        time.sleep(wait)
    raise RuntimeError("unreachable")


def patent_text(page: str) -> str:
    parts = []
    for name in ("abstract", "description", "claims"):
        m = re.search(rf'<section itemprop="{name}".*?</section>', page, re.S)
        if not m:
            continue
        block = re.sub(r"<(br|/p|/div|/li|/h\d)[^>]*>", "\n", m.group(0))
        block = html.unescape(re.sub(r"<[^>]+>", " ", block))
        lines = [" ".join(line.split()) for line in block.splitlines()]
        parts.append(f"{name.upper()}\n" + "\n".join(line for line in lines if line))
    return "\n\n".join(parts)


def split_sections(text: str, size: int = SECTION_CHARS) -> list[str]:
    sections, cur = [], ""
    for para in text.split("\n"):
        if cur and len(cur) + len(para) > size:
            sections.append(cur.strip())
            cur = ""
        cur += para + "\n"
    if cur.strip():
        sections.append(cur.strip())
    return sections


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "corpus" / "manifest.csv")
    ap.add_argument("--out", type=Path, default=data_dir() / "corpus")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for row in csv.DictReader(args.manifest.open(encoding="utf-8")):
        doc_id, kind = row["doc_id"], row["kind"]
        if kind == "synthetic":  # stored in the repo
            continue
        dst = args.out / (f"{doc_id}.pdf" if kind == "pdf" else f"{doc_id}.txt")
        if dst.exists():
            print(f"[skip] {doc_id}")
            continue
        data = fetch(row["url"])
        if kind == "pdf":
            if not data.startswith(b"%PDF"):
                raise ValueError(f"{doc_id}: not a PDF")
            dst.write_bytes(data)
        else:
            sections = split_sections(patent_text(data.decode("utf-8", "replace")))
            if not sections:
                raise ValueError(f"{doc_id}: no text found")
            # form feed = section break, read as a page by the ingester
            dst.write_text("\f".join(sections), encoding="utf-8")
        print(f"{doc_id}: {dst.stat().st_size // 1024} KB")
        time.sleep(3)


if __name__ == "__main__":
    main()
