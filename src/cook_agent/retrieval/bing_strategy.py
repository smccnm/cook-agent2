from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from cook_agent.retrieval.base import RecipeRetrievalStrategy, build_retrieved_recipe, coerce_text

DEFAULT_TIMEOUT_SECONDS = 20.0


class BingRecipeStrategy(RecipeRetrievalStrategy):
    name = "Bing"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.api_key = _normalize_optional_text(api_key)
        self.endpoint = _normalize_optional_text(endpoint)
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self.unavailable_reason = self._build_unavailable_reason()

    def is_available(self) -> bool:
        return self.api_key is not None and self.endpoint is not None

    async def retrieve(self, query: str) -> list:
        if not self.is_available():
            raise RuntimeError(self.unavailable_reason)

        async with httpx.AsyncClient(timeout=self.timeout_seconds, transport=self._transport) as client:
            response = await client.get(
                self.endpoint,
                params={"q": _build_search_query(query)},
                headers={"Ocp-Apim-Subscription-Key": self.api_key or ""},
            )
            response.raise_for_status()
            payload = response.json()

        return _normalize_bing_results(query=query, payload=payload, source_strategy=self.name)

    def _build_unavailable_reason(self) -> str:
        missing: list[str] = []
        if not self.api_key:
            missing.append("BING_SEARCH_API_KEY")
        if not self.endpoint:
            missing.append("BING_SEARCH_ENDPOINT")
        if not missing:
            return ""
        return f"missing required Bing configuration: {', '.join(missing)}"


def _normalize_bing_results(*, query: str, payload: Any, source_strategy: str = "Bing") -> list:
    recipes: list = []
    seen: set[tuple[str, str]] = set()

    for candidate in _iter_bing_candidates(payload):
        title = _extract_candidate_field(candidate, ("name", "title"))
        url = _extract_candidate_field(candidate, ("url", "link", "webSearchUrl"))
        snippet = _extract_candidate_field(candidate, ("snippet", "description", "body"))
        if not title or not url:
            continue

        recipe = build_retrieved_recipe(
            query=query,
            strategy_name=source_strategy,
            title=title,
            url=url,
            snippet=snippet,
        )
        key = (recipe.title, str(recipe.source_url))
        if key in seen:
            continue
        seen.add(key)
        recipes.append(recipe)

    return recipes


async def run_smoke_query(*, query: str, api_key: str | None = None, endpoint: str | None = None) -> int:
    strategy = BingRecipeStrategy(
        api_key=api_key if api_key is not None else os.getenv("BING_SEARCH_API_KEY"),
        endpoint=endpoint if endpoint is not None else os.getenv("BING_SEARCH_ENDPOINT"),
    )
    print(f"query={query}")
    if not strategy.is_available():
        print(f"unavailable_reason={strategy.unavailable_reason}")
        return 1

    recipes = await strategy.retrieve(query)
    if not recipes:
        print("title=<none>")
        print("link=<none>")
        print("snippet=<none>")
        return 1

    first = recipes[0]
    print(f"title={first.title}")
    print(f"link={first.source_url}")
    print(f"snippet={first.instructions_or_snippet or '<none>'}")
    print(f"body_retrieved={bool(first.instructions_or_snippet.strip())}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Bing retrieval smoke test.")
    parser.add_argument("--query", required=True)
    args = parser.parse_args(argv)
    return asyncio.run(run_smoke_query(query=args.query))


def _normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _build_search_query(query: str) -> str:
    stripped = query.strip()
    if "site:" in stripped.casefold():
        return stripped
    return f"{stripped} site:xiaohongshu.com"


def _iter_bing_candidates(payload: Any) -> list[Mapping[str, Any]]:
    candidates: list[Mapping[str, Any]] = []
    if isinstance(payload, Mapping):
        if any(key in payload for key in ("name", "title", "url", "snippet", "description")):
            candidates.append(payload)
        for key in ("webPages", "value", "results", "items", "data"):
            value = payload.get(key)
            if isinstance(value, Mapping):
                candidates.extend(_iter_bing_candidates(value))
            elif isinstance(value, list):
                for item in value:
                    candidates.extend(_iter_bing_candidates(item))
        for value in payload.values():
            if isinstance(value, Mapping):
                candidates.extend(_iter_bing_candidates(value))
            elif isinstance(value, list):
                for item in value:
                    candidates.extend(_iter_bing_candidates(item))
    elif isinstance(payload, list):
        for item in payload:
            candidates.extend(_iter_bing_candidates(item))
    return candidates


def _extract_candidate_field(candidate: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        if key in candidate and (text := coerce_text(candidate[key])):
            return text
    return None


if __name__ == "__main__":
    raise SystemExit(main())
