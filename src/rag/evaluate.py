"""Retrieval metrics and the evaluation runner (dense only vs. dense + re-ranking).

The dataset labels each question with an evidence sentence instead of chunk ids, so the
labels stay valid when the chunk size changes. A chunk is relevant when it contains the
evidence.
"""
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .ingest import Chunk


def hit_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    return 1.0 if set(retrieved[:k]) & set(relevant) else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(set(retrieved[:k]) & rel) / len(rel)


def mrr(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    rel = set(relevant)
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in rel:
            return 1 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    dcg = sum(1 / math.log2(rank + 1) for rank, c in enumerate(retrieved[:k], start=1) if c in rel)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal else 0.0


def load_dataset(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def evidence_span(row: dict, docs_dir: Path) -> tuple[int, int]:
    """Character offsets of the row's evidence inside its source document."""
    text = (Path(docs_dir) / row["source"]).read_text(encoding="utf-8")
    start = text.find(row["evidence"])
    if start == -1:
        raise ValueError(f"evidence not found in {row['source']}: {row['evidence']!r}")
    return start, start + len(row["evidence"])


def relevant_chunk_ids(chunks: Iterable[Chunk], source: str, start: int, end: int) -> list[str]:
    """Chunks of `source` that contain [start, end). If the span straddles a chunk
    boundary and none contains it fully, fall back to the chunks that overlap it."""
    same_doc = [c for c in chunks if c.source == source]
    containing = [c.id for c in same_doc if c.start <= start and end <= c.end]
    return containing or [c.id for c in same_doc if c.start < end and start < c.end]


@dataclass(frozen=True)
class EvalReport:
    questions: int
    k: int
    candidates: int
    candidate_recall: float  # recall of the first stage: the ceiling for the re-ranker
    results: dict[str, dict[str, float]]

    def table(self) -> str:
        metrics = list(next(iter(self.results.values())))
        labels = {"baseline": "Dense only", "reranked": "Dense + re-ranking"}
        lines = [
            "| Pipeline | " + " | ".join(metrics) + " |",
            "|---|" + "---|" * len(metrics),
        ]
        for name, scores in self.results.items():
            cells = " | ".join(f"{scores[m]:.3f}" for m in metrics)
            lines.append(f"| {labels.get(name, name)} | {cells} |")
        return "\n".join(lines)


def _score(retrieved: list[str], relevant: list[str], k: int) -> dict[str, float]:
    return {
        "Hit@1": hit_at_k(retrieved, relevant, 1),
        f"Recall@{k}": recall_at_k(retrieved, relevant, k),
        f"MRR@{k}": mrr(retrieved[:k], relevant),
        f"nDCG@{k}": ndcg_at_k(retrieved, relevant, k),
    }


@dataclass(frozen=True)
class GatePoint:
    threshold: float
    coverage: float  # share of answerable questions that pass the gate
    false_answer_rate: float  # share of unanswerable questions that pass the gate

    @property
    def youden(self) -> float:
        return self.coverage - self.false_answer_rate


def gate_sweep(answerable: Sequence[float], unanswerable: Sequence[float]) -> list[GatePoint]:
    """Coverage and false-answer rate at every threshold that changes the outcome
    (each observed score), lowest threshold first. A question passes when score >= threshold."""
    if not answerable or not unanswerable:
        raise ValueError("need scores for both answerable and unanswerable questions")
    points = []
    for t in sorted(set(answerable) | set(unanswerable)):
        points.append(
            GatePoint(
                threshold=t,
                coverage=sum(s >= t for s in answerable) / len(answerable),
                false_answer_rate=sum(s >= t for s in unanswerable) / len(unanswerable),
            )
        )
    return points


def best_gate(points: Sequence[GatePoint]) -> GatePoint:
    """The threshold that best separates the two groups (max coverage - false-answer rate);
    ties go to the higher coverage."""
    return max(points, key=lambda p: (round(p.youden, 9), p.coverage))


@dataclass(frozen=True)
class AbstentionReport:
    answerable: int
    unanswerable: int
    points: list[GatePoint]
    scores: dict[str, list[tuple[str, float]]]  # group -> (question, top score)

    @property
    def best(self) -> GatePoint:
        return best_gate(self.points)

    def table(self, rows: int = 8) -> str:
        """A readable subset of the sweep: evenly spaced points plus the best one."""
        step = max(1, len(self.points) // rows)
        shown = sorted(set(self.points[::step]) | {self.best}, key=lambda p: p.threshold)
        lines = [
            "| Threshold | Answerable answered | Unanswerable answered |",
            "|---|---|---|",
        ]
        for p in shown:
            mark = " <- best" if p == self.best else ""
            lines.append(f"| {p.threshold:.2f} | {p.coverage:.3f} | {p.false_answer_rate:.3f}{mark} |")
        return "\n".join(lines)


def run_abstention_eval(
    answerable_path: Path, unanswerable_path: Path, candidates: int = 20
) -> AbstentionReport:
    """Top re-ranked score for every question, and how well a score threshold separates
    questions the corpus answers from questions it does not."""
    from .rerank import rerank
    from .retrieve import retrieve

    def top_scores(rows: list[dict]) -> list[tuple[str, float]]:
        out = []
        for row in rows:
            hits = rerank(row["question"], retrieve(row["question"], k=candidates), top_n=1)
            out.append((row["question"], hits[0].score if hits else float("-inf")))
        return out

    scores = {
        "answerable": top_scores(load_dataset(answerable_path)),
        "unanswerable": top_scores(load_dataset(unanswerable_path)),
    }
    points = gate_sweep([s for _, s in scores["answerable"]], [s for _, s in scores["unanswerable"]])
    return AbstentionReport(
        answerable=len(scores["answerable"]),
        unanswerable=len(scores["unanswerable"]),
        points=points,
        scores=scores,
    )


def run_eval(dataset_path: Path, docs_dir: Path, k: int = 5, candidates: int = 20) -> EvalReport:
    """Score dense retrieval against dense retrieval followed by re-ranking."""
    from .rerank import rerank
    from .retrieve import retrieve
    from .store import indexed_chunks

    chunks = indexed_chunks()
    rows = load_dataset(dataset_path)
    scores: dict[str, list[dict[str, float]]] = {"baseline": [], "reranked": []}
    candidate_recalls = []
    for row in rows:
        relevant = relevant_chunk_ids(chunks, row["source"], *evidence_span(row, docs_dir))
        hits = retrieve(row["question"], k=candidates)
        dense = [h.chunk_id for h in hits]
        reranked = [h.chunk_id for h in rerank(row["question"], hits, top_n=k)]
        candidate_recalls.append(recall_at_k(dense, relevant, candidates))
        scores["baseline"].append(_score(dense, relevant, k))
        scores["reranked"].append(_score(reranked, relevant, k))

    results = {
        name: {metric: sum(s[metric] for s in per_q) / len(per_q) for metric in per_q[0]}
        for name, per_q in scores.items()
    }
    return EvalReport(
        questions=len(rows),
        k=k,
        candidates=candidates,
        candidate_recall=sum(candidate_recalls) / len(candidate_recalls),
        results=results,
    )
