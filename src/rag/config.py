import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_model: str = os.getenv("LLM_MODEL", "anthropic/claude-sonnet-5-5")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    chroma_dir: str = os.getenv("CHROMA_DIR", ".chroma")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "400"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))
    # Cross-encoder score below which `ask` abstains without calling the LLM. Empty
    # disables the gate. Calibrate it with `python -m rag eval`.
    abstain_min_score: float | None = (
        float(os.environ["ABSTAIN_MIN_SCORE"]) if os.getenv("ABSTAIN_MIN_SCORE") else None
    )
    trace_dir: str = os.getenv("TRACE_DIR", "traces")


settings = Settings()
