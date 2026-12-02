"""Answer generation grounded in the retrieved context."""
from .llm import chat
from .retrieve import Hit

# The exact reply the model gives when the context lacks the answer, so abstentions can be
# counted instead of guessed from free text.
DONT_KNOW = "I don't know."

SYSTEM = (
    "Answer using only the provided context. Cite chunk ids in square brackets. "
    f"If the context does not contain the answer, reply exactly: {DONT_KNOW}"
)


def build_messages(query: str, hits: list[Hit]) -> list[dict]:
    context = "\n\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]


def answer(query: str, hits: list[Hit]) -> str:
    return chat(build_messages(query, hits))


def is_dont_know(text: str) -> bool:
    return text.strip().lower().startswith(DONT_KNOW.lower().rstrip("."))
