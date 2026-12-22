import pytest

from lineguard.rag.evaluate import gold_recall, ndcg
from lineguard.rag.ingest import chunk_document


def test_chunks_track_pages_and_overlap():
    pages = [" ".join(f"p1w{i}" for i in range(100)), " ".join(f"p2w{i}" for i in range(100))]
    chunks = chunk_document("doc", "Title", pages, max_tokens=65, overlap=0.2)  # 50 words
    assert chunks[0].chunk_id == "doc#0000"
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 1)
    assert any(c.page_start == 1 and c.page_end == 2 for c in chunks)
    assert chunks[-1].page_end == 2
    # consecutive chunks share words
    assert set(chunks[0].text.split()) & set(chunks[1].text.split())
    assert chunks[-1].text.split()[-1] == "p2w99"


def test_chunk_empty_document():
    assert chunk_document("doc", "T", ["", "  "], max_tokens=100, overlap=0.1) == []


def c(doc, a, b):
    return {"doc_id": doc, "page_start": a, "page_end": b}


def test_ndcg_perfect_and_miss():
    gold = [c("d", 3, 3)]
    assert ndcg([c("d", 3, 4), c("x", 1, 1)], gold, n_relevant=1) == pytest.approx(1.0)
    assert ndcg([c("x", 1, 1), c("d", 2, 3)], gold, n_relevant=1) == pytest.approx(1 / 1.585, 1e-3)
    assert ndcg([c("x", 1, 1)], gold, n_relevant=1) == 0.0


def test_gold_recall_counts_each_section():
    golds = [c("a", 1, 1), c("b", 5, 5)]
    assert gold_recall([c("a", 1, 2), c("z", 1, 1)], golds) == 0.5
    assert gold_recall([c("a", 1, 2), c("b", 4, 6)], golds) == 1.0


def test_extract_citations_dedupes_and_ignores_junk():
    from lineguard.rag.generate import extract_citations

    text = "Low pressure [us5235840#0003]. Worn nozzles [sop_scratches#0000] [us5235840#0003] [x]."
    assert extract_citations(text) == ["us5235840#0003", "sop_scratches#0000"]


class FakeRetriever:
    def search(self, query, k=5):
        from lineguard.rag.ingest import Chunk

        return [Chunk("d#0000", "d", "T", 1, 2, "text", False)]


class FakeGenerator:
    def report(self, query, chunks):
        return {"defect": "crazing", "citations": ["d#0000"], "invalid_citations": []}


def test_generate_report_warns_on_low_confidence():
    from lineguard.rag.report import Detection, generate_report

    low = generate_report(Detection("crazing", 0.3, 0, 0, 1, 1), FakeRetriever(), FakeGenerator())
    assert "manual verification" in low["warning"]
    assert low["sources"][0]["page_end"] == 2
    high = generate_report(Detection("crazing", 0.8, 0, 0, 1, 1), FakeRetriever(), FakeGenerator())
    assert "warning" not in high


def _chunk(i, text, synthetic=False):
    from lineguard.rag.ingest import Chunk

    return Chunk(f"d{i}#0000", f"d{i}", f"Doc {i}", 1, 1, text, synthetic)


class _FakeEncoder:
    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, texts):
        import numpy as np

        out = np.array(
            [[float(w in t.lower()) for w in self.vocab] for t in texts], dtype=np.float32
        )
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def qdrant_retriever():
    pytest.importorskip("qdrant_client")
    from lineguard.rag.retriever import HybridRetriever, chunk_text

    chunks = [
        _chunk(0, "scale pits on the strip after descaling with high pressure water"),
        _chunk(1, "work roll scratches from a stuck pinch roll"),
        _chunk(2, "lockout tagout before entering the mill stand", synthetic=True),
        _chunk(3, "inclusions come from slag carried into the mould"),
    ]
    enc = _FakeEncoder(["scale", "roll", "lockout", "slag", "water"])
    r = HybridRetriever(chunks, embeddings=enc.encode([chunk_text(c) for c in chunks]))
    r.encoder = enc
    return r


def test_qdrant_bm25_dense_and_hybrid(qdrant_retriever):
    r = qdrant_retriever
    assert r.index.count() == 4
    assert r.search("pinch roll scratches", k=1, mode="bm25")[0].doc_id == "d1"
    assert r.search("slag", k=1, mode="dense")[0].doc_id == "d3"
    top = r.search("descaling water scale", k=2, mode="hybrid")
    assert top[0].doc_id == "d0" and len(top) == 2


def test_qdrant_filter_drops_synthetic(qdrant_retriever):
    r = qdrant_retriever
    assert r.search("lockout tagout", k=1, mode="bm25")[0].synthetic
    hits = r.search("lockout tagout", k=4, mode="hybrid", exclude_synthetic=True)
    assert hits and not any(c.synthetic for c in hits)


def test_bm25_sparse_vectors_saturate_term_frequency():
    from lineguard.rag.retriever import bm25_doc_vectors, term_id

    one, many = bm25_doc_vectors(["rust here", "rust rust rust rust"])
    assert many[term_id("rust")] > one[term_id("rust")]
    assert many[term_id("rust")] < 2.2  # bounded by k1 + 1


def test_format_context_drops_dot_leaders_and_caps_tokens():
    from lineguard.rag.generate import compact, format_context

    assert compact("8-33. Fuel Tank Caps ........ 8-12") == "8-33. Fuel Tank Caps ... 8-12"
    assert compact("Section 2 . . . . . . 14") == "Section 2 ... 14"
    assert compact("Fig. 3. Use 1.5 mm.") == "Fig. 3. Use 1.5 mm."

    class WordTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return type("T", (), {"input_ids": text.split()})()

        def decode(self, ids):
            return " ".join(ids)

    chunk = _chunk(0, " ".join(f"w{i}" for i in range(50)))
    ctx = format_context([chunk], WordTokenizer(), max_tokens=10)
    assert ctx.endswith("w9 [...]") and "w10" not in ctx
    assert ctx.startswith("[d0#0000] Doc 0 (pages 1-1)")
