"""First-stage retrieval: dense vector search."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    score: float


def retrieve(query: str, k: int = 20) -> list[Hit]:
    """The k chunks closest to the query by cosine similarity, best first."""
    from .models import embed
    from .store import collection

    result = collection().query(query_embeddings=embed([query]), n_results=k)
    return [
        Hit(chunk_id=i, text=d, score=1 - distance)
        for i, d, distance in zip(result["ids"][0], result["documents"][0], result["distances"][0])
    ]
