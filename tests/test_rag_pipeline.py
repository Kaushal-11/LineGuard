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
