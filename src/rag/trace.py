"""One JSON line per question, recording everything needed to tell a retrieval failure
from a generation failure: the candidates, the context the model saw, the answer, the
citations it made and how long each stage took."""
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

_CITATION = re.compile(r"\[([^\[\]\s]+#\d+)\]")


def citations(answer: str) -> list[str]:
    """Chunk ids cited as [file.md#3] in the answer, in order, without duplicates."""
    return list(dict.fromkeys(_CITATION.findall(answer)))


@dataclass
class Trace:
    id: str
    timestamp: str
    question: str
    model: str
    rerank: bool
    min_score: float | None
    # first-stage candidates: ids and similarity scores only, to keep the log small
    candidates: list[dict] = field(default_factory=list)
    # the chunks passed to the LLM, with their text, in prompt order
    context: list[dict] = field(default_factory=list)
    answer: str = ""
    # None when the pipeline answered; "score_gate" when the best chunk scored below
    # min_score and the LLM was never called; "model" when the LLM said it did not know
    abstained: str | None = None
    citations: list[str] = field(default_factory=list)
    # cited ids that were not in the context: the model invented a source
    invalid_citations: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def top_score(self) -> float | None:
        return self.context[0]["score"] if self.context else None


def write(trace: Trace, trace_dir: Path) -> Path:
    """Append the trace to <trace_dir>/<date>.jsonl and return that path."""
    path = Path(trace_dir) / f"{trace.timestamp[:10]}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(trace), ensure_ascii=False) + "\n")
    return path
