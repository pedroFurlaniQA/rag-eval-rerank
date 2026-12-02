import pytest

from rag.evaluate import hit_at_k, mrr, ndcg_at_k, recall_at_k, relevant_chunk_ids
from rag.ingest import Chunk, chunk, chunk_spans


def test_hit_at_k():
    assert hit_at_k(["x", "a"], ["a"], k=1) == 0.0
    assert hit_at_k(["x", "a"], ["a"], k=2) == 1.0


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "c"], k=2) == 0.5
    assert recall_at_k(["a", "b", "c"], ["a", "c"], k=3) == 1.0
    assert recall_at_k(["a"], [], k=1) == 0.0


def test_mrr():
    assert mrr(["x", "a"], ["a"]) == 0.5
    assert mrr(["x", "y"], ["a"]) == 0.0


def test_ndcg_rewards_higher_ranks():
    assert ndcg_at_k(["a", "x"], ["a"], k=2) == 1.0
    assert ndcg_at_k(["x", "a"], ["a"], k=2) == pytest.approx(0.6309, abs=1e-4)
    assert ndcg_at_k(["x", "y"], ["a"], k=2) == 0.0


def test_chunk_overlap():
    assert chunk("abcdefghij", size=4, overlap=2) == ["abcd", "cdef", "efgh", "ghij", "ij"]
    assert chunk_spans("abcdefghij", size=4, overlap=2)[-1] == (8, 10)
    with pytest.raises(ValueError):
        chunk("abc", size=2, overlap=2)


def test_relevant_chunk_ids():
    chunks = [
        Chunk("a#0", "a", 0, 10, ""),
        Chunk("a#1", "a", 8, 18, ""),
        Chunk("b#0", "b", 0, 10, ""),
    ]
    assert relevant_chunk_ids(chunks, "a", 2, 6) == ["a#0"]
    assert relevant_chunk_ids(chunks, "a", 8, 10) == ["a#0", "a#1"]
    # evidence straddles the boundary: no chunk contains it, so overlapping chunks count
    assert relevant_chunk_ids(chunks, "a", 6, 14) == ["a#0", "a#1"]
    assert relevant_chunk_ids(chunks, "c", 0, 5) == []
