import pytest

from lineguard.rag.evaluate import first_hit_rank, hit_rate_and_mrr
from lineguard.rag.report import Detection, detection_to_query, validate_citations
from lineguard.rag.retriever import reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert set(fused[:2]) == {"a", "b"}
    assert fused.index("c") > 1 and fused.index("d") > 1


def test_detection_to_query_uses_relative_size_and_position():
    q = detection_to_query(Detection("rolled_in_scale", 0.9, 0.0, 0.7, 0.3, 1.0))
    assert "rolled in scale" in q
    assert "lower-left" in q
    assert "9%" in q
    assert "cm" not in q


def test_validate_citations_flags_unretrieved_chunks():
    assert validate_citations(["c1", "c9"], ["c1", "c2"]) == ["c9"]


def test_hit_rank_uses_page_overlap():
    golds = [{"doc_id": "d1", "page_start": 10, "page_end": 12}]
    retrieved = [
        {"doc_id": "d2", "page_start": 10, "page_end": 12},  # wrong doc
        {"doc_id": "d1", "page_start": 1, "page_end": 3},    # wrong pages
        {"doc_id": "d1", "page_start": 12, "page_end": 14},  # overlaps page 12
    ]
    assert first_hit_rank(retrieved, golds) == 3


def test_hit_rate_and_mrr():
    hit5, mrr = hit_rate_and_mrr([1, 3, None, 6])
    assert hit5 == pytest.approx(0.5)
    assert mrr == pytest.approx((1 + 1 / 3 + 1 / 6) / 4)
