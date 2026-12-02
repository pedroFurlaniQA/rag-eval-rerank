"""Guards the eval set: every label must point at text that really exists in the corpus."""
from pathlib import Path

import pytest

from rag.evaluate import evidence_span, load_dataset, relevant_chunk_ids
from rag.ingest import load_chunks

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "data" / "docs"
ROWS = load_dataset(ROOT / "eval" / "questions.jsonl")


@pytest.mark.parametrize("row", ROWS, ids=[r["question"] for r in ROWS])
def test_evidence_is_unique_in_its_source(row):
    text = (DOCS / row["source"]).read_text(encoding="utf-8")
    assert text.count(row["evidence"]) == 1


def test_every_question_has_a_relevant_chunk():
    chunks = load_chunks(DOCS)
    for row in ROWS:
        assert relevant_chunk_ids(chunks, row["source"], *evidence_span(row, DOCS)), row["question"]


def test_questions_are_unique():
    questions = [r["question"] for r in ROWS]
    assert len(questions) == len(set(questions))


UNANSWERABLE = load_dataset(ROOT / "eval" / "unanswerable.jsonl")


def test_unanswerable_questions_are_unique_and_unlabelled():
    questions = [r["question"] for r in UNANSWERABLE]
    assert len(questions) == len(set(questions))
    assert not set(questions) & {r["question"] for r in ROWS}
    assert all("evidence" not in r and r["kind"] in ("near-miss", "off-topic") for r in UNANSWERABLE)
