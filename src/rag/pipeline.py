"""The full question-answering path: retrieve, re-rank, gate, generate, and trace."""
import time
import uuid
from datetime import UTC, datetime

from .config import settings
from .generate import DONT_KNOW, answer, is_dont_know
from .rerank import rerank
from .retrieve import retrieve
from .trace import Trace, citations

GATE_ANSWER = f"{DONT_KNOW} The indexed documents do not seem to cover this question."


def ask(
    question: str,
    *,
    use_rerank: bool = True,
    top: int = 5,
    candidates: int = 20,
    min_score: float | None = settings.abstain_min_score,
) -> Trace:
    """Answer the question and return the trace of how the answer was produced.

    When re-ranking is on and the best chunk's cross-encoder score is below min_score,
    the pipeline abstains without calling the LLM. The gate only applies to re-ranked
    scores: dense cosine similarities are on a different scale.
    """
    timings: dict[str, float] = {}

    def timed(stage, fn, *args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        timings[stage] = round((time.perf_counter() - start) * 1000, 1)
        return result

    gate = min_score if use_rerank else None
    found = timed("retrieve", retrieve, question, k=candidates if use_rerank else top)
    hits = timed("rerank", rerank, question, found, top_n=top) if use_rerank else found

    trace = Trace(
        id=uuid.uuid4().hex[:12],
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        question=question,
        model=settings.llm_model,
        rerank=use_rerank,
        min_score=gate,
        candidates=[{"chunk_id": h.chunk_id, "score": round(h.score, 4)} for h in found],
        context=[{"chunk_id": h.chunk_id, "score": round(h.score, 4), "text": h.text} for h in hits],
        timings_ms=timings,
    )

    if not hits or (gate is not None and hits[0].score < gate):
        trace.answer = GATE_ANSWER
        trace.abstained = "score_gate"
        return trace

    trace.answer = timed("generate", answer, question, hits)
    trace.citations = citations(trace.answer)
    context_ids = {h.chunk_id for h in hits}
    trace.invalid_citations = [c for c in trace.citations if c not in context_ids]
    if is_dont_know(trace.answer):
        trace.abstained = "model"
    return trace
