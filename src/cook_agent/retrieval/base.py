from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from cook_agent.models import RetrievedRecipe


class RecipeRetrievalStrategy(ABC):
    name: str

    @abstractmethod
    async def retrieve(self, query: str) -> list[RetrievedRecipe]:
        raise NotImplementedError

    def is_available(self) -> bool:
        return True


def coerce_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        parts = [part for item in value if (part := coerce_text(item))]
        return "\n".join(parts) or None
    if isinstance(value, dict):
        for key in ("text", "content", "body", "snippet", "description", "value"):
            if key in value and (text := coerce_text(value[key])):
                return text
        return None
    return str(value).strip() or None


def build_retrieved_recipe(
    *,
    query: str,
    strategy_name: str,
    title: Any,
    url: Any,
    body: Any = None,
    snippet: Any = None,
) -> RetrievedRecipe:
    normalized_title = coerce_text(title)
    normalized_url = coerce_text(url)
    content = coerce_text(body) or coerce_text(snippet) or ""

    if not normalized_title:
        raise ValueError("Recipe title is required")
    if not normalized_url:
        raise ValueError("Recipe url is required")

    return RetrievedRecipe(
        source_query=query,
        source_strategy=strategy_name,
        title=normalized_title,
        source_url=normalized_url,
        instructions_or_snippet=content,
    )
