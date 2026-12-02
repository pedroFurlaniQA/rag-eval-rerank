"""The Chroma collection that holds the chunk embeddings."""
from .config import settings
from .ingest import Chunk

COLLECTION = "docs"
_SPACE = {"hnsw:space": "cosine"}


def _client():
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    return chromadb.PersistentClient(
        path=settings.chroma_dir, settings=ChromaSettings(anonymized_telemetry=False)
    )


def fresh_collection():
    """Drop any existing index and return an empty collection."""
    client = _client()
    client.get_or_create_collection(COLLECTION)
    client.delete_collection(COLLECTION)
    return client.create_collection(COLLECTION, metadata=_SPACE)


def collection():
    return _client().get_collection(COLLECTION)


def indexed_chunks() -> list[Chunk]:
    """Every chunk currently in the index, with the span it covers in its source document."""
    data = collection().get(include=["documents", "metadatas"])
    return [
        Chunk(id=i, source=m["source"], start=m["start"], end=m["end"], text=d)
        for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])
    ]
