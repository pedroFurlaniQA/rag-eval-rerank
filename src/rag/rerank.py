"""Second-stage ranking: a cross-encoder rescores the retrieved candidates."""
from .retrieve import Hit


def rerank(query: str, hits: list[Hit], top_n: int = 5) -> list[Hit]:
    """Rescore each (query, chunk) pair jointly and keep the top_n, best first."""
    from .models import reranker

    if not hits:
        return []
    scores = reranker().predict([(query, h.text) for h in hits])
    ranked = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)[:top_n]
    return [Hit(chunk_id=h.chunk_id, text=h.text, score=float(s)) for h, s in ranked]
