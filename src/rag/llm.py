"""Provider-agnostic LLM access. The provider is chosen by the LLM_MODEL env var."""
from litellm import completion

from .config import settings


def chat(messages: list[dict], *, model: str | None = None, **kwargs) -> str:
    response = completion(model=model or settings.llm_model, messages=messages, **kwargs)
    return response.choices[0].message.content
