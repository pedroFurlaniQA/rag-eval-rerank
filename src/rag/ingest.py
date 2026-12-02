"""Load documents, split them into chunks and index them in the vector store."""
from dataclasses import dataclass
from pathlib import Path

from .config import settings


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    start: int
    end: int
    text: str


def chunk_spans(text: str, size: int = 800, overlap: int = 100) -> list[tuple[int, int]]:
    """Overlapping character windows over text, as (start, end) offsets."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    step = size - overlap
    spans = [(i, min(i + size, len(text))) for i in range(0, len(text), step)]
    return [(s, e) for s, e in spans if text[s:e].strip()]


def chunk(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    return [text[s:e] for s, e in chunk_spans(text, size, overlap)]


def load_chunks(docs_dir: Path, size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    """Chunk every .md and .txt file in docs_dir. Chunk ids are '<file name>#<index>'."""
    size = settings.chunk_size if size is None else size
    overlap = settings.chunk_overlap if overlap is None else overlap
    paths = sorted(p for p in Path(docs_dir).iterdir() if p.suffix in (".md", ".txt"))
    chunks = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for index, (start, end) in enumerate(chunk_spans(text, size, overlap)):
            chunks.append(Chunk(f"{path.name}#{index}", path.name, start, end, text[start:end]))
    return chunks


def ingest(docs_dir: Path) -> int:
    """Rebuild the index from docs_dir. Returns the number of chunks indexed."""
    from .models import embed
    from .store import fresh_collection

    chunks = load_chunks(docs_dir)
    if not chunks:
        raise ValueError(f"no .md or .txt documents found in {docs_dir}")
    fresh_collection().add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embed([c.text for c in chunks]),
        metadatas=[{"source": c.source, "start": c.start, "end": c.end} for c in chunks],
    )
    return len(chunks)
