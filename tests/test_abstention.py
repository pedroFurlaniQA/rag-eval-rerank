import json

import pytest

from rag import pipeline
from rag.evaluate import best_gate, gate_sweep
from rag.generate import DONT_KNOW, is_dont_know
from rag.retrieve import Hit
from rag.trace import citations, write


def test_gate_sweep():
    points = gate_sweep(answerable=[1.0, 3.0, 5.0], unanswerable=[0.0, 2.0])
    assert [p.threshold for p in points] == [0.0, 1.0, 2.0, 3.0, 5.0]
    at_3 = points[3]
    assert at_3.coverage == pytest.approx(2 / 3)
    assert at_3.false_answer_rate == 0.0
    with pytest.raises(ValueError):
        gate_sweep([], [1.0])


def test_best_gate_separates_the_groups():
    assert best_gate(gate_sweep([4.0, 5.0], [1.0, 2.0])).threshold == 4.0
    # tie on coverage - false-answer rate goes to the higher coverage
    # thresholds 2.0 and 4.0 both score 0.5; 2.0 answers every answerable question
    assert best_gate(gate_sweep([2.0, 4.0], [1.0, 3.0])).threshold == 2.0


def test_citations():
    text = "Rotate keys every 90 days [security.md#2]. See also [security.md#2] and [faq.md#10]."
    assert citations(text) == ["security.md#2", "faq.md#10"]
    assert citations("no sources [here] or [a b#1]") == []


def test_is_dont_know():
    assert is_dont_know(DONT_KNOW)
    assert is_dont_know("  i don't know. The context only covers the Team plan.")
    assert not is_dont_know("It is 600 requests per minute [api-rate-limits.md#0].")


def test_write_appends_one_json_line_per_trace(tmp_path):
    trace = _trace_for("q", score=5.0, reply="ok")
    path = write(trace, tmp_path)
    write(trace, tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert path.name == f"{trace.timestamp[:10]}.jsonl"
    assert len(lines) == 2
    assert json.loads(lines[0])["question"] == "q"


def _trace_for(question, *, score, reply, min_score=0.0, calls=None, use_rerank=True):
    """Run the pipeline with stubbed retrieval, re-ranking and LLM."""
    hits = [Hit("a.md#0", "context text", score), Hit("a.md#1", "more", score - 1)]
    calls = [] if calls is None else calls
    mp = pytest.MonkeyPatch()
    mp.setattr(pipeline, "retrieve", lambda q, k: hits)
    mp.setattr(pipeline, "rerank", lambda q, found, top_n: found[:top_n])
    mp.setattr(pipeline, "answer", lambda q, h: calls.append(q) or reply)
    try:
        return pipeline.ask(question, min_score=min_score, use_rerank=use_rerank)
    finally:
        mp.undo()


def test_gate_abstains_without_calling_the_llm():
    calls = []
    trace = _trace_for("q", score=-3.0, reply="should not be used", min_score=1.0, calls=calls)
    assert calls == []
    assert trace.abstained == "score_gate"
    assert is_dont_know(trace.answer)
    assert "generate" not in trace.timings_ms
    assert trace.context  # the trace still shows what was retrieved


def test_gate_is_off_without_reranking():
    calls = []
    trace = _trace_for("q", score=-3.0, reply="answer [a.md#0]", min_score=1.0, calls=calls, use_rerank=False)
    assert calls == ["q"]
    assert trace.abstained is None
    assert trace.min_score is None


def test_answer_is_traced_with_citations():
    trace = _trace_for("q", score=5.0, reply="Yes [a.md#0], and also [b.md#7].", min_score=1.0)
    assert trace.abstained is None
    assert trace.citations == ["a.md#0", "b.md#7"]
    assert trace.invalid_citations == ["b.md#7"]
    assert set(trace.timings_ms) == {"retrieve", "rerank", "generate"}


def test_model_abstention_is_recorded():
    trace = _trace_for("q", score=5.0, reply=DONT_KNOW, min_score=1.0)
    assert trace.abstained == "model"
