from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus, urlparse

import httpx
from bs4 import BeautifulSoup

from cook_agent.models import RetrievedRecipe
from cook_agent.retrieval.base import RecipeRetrievalStrategy, coerce_text

DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_SITE_RULES = (
    ("xiachufang.com", "https://www.xiachufang.com/search/?keyword={query}"),
    ("meishij.net", "https://www.meishij.net/search/?q={query}"),
    ("douguo.com", "https://www.douguo.com/search?keyword={query}"),
)


@dataclass(slots=True)
class SchemaRecipeCard:
    title: str
    source_url: str
    ingredients_text: str = ""
    instructions_text: str = ""
    ingredients_extracted: bool = False
    instructions_extracted: bool = False

    @property
    def instructions_or_snippet(self) -> str:
        return _compose_recipe_body(self.ingredients_text, self.instructions_text)

    def to_retrieved_recipe(self, *, query: str, strategy_name: str) -> RetrievedRecipe:
        return RetrievedRecipe(
            source_query=query,
            source_strategy=strategy_name,
            title=self.title,
            source_url=self.source_url,
            instructions_or_snippet=self.instructions_or_snippet,
        )


class SchemaRecipeStrategy(RecipeRetrievalStrategy):
    name = "Schema"

    def __init__(
        self,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
        site_rules: Sequence[tuple[str, str]] = DEFAULT_SITE_RULES,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self.site_rules = tuple(site_rules)

    async def retrieve(self, query: str) -> list[RetrievedRecipe]:
        cards = await self.retrieve_cards(query)
        return [card.to_retrieved_recipe(query=query, strategy_name=self.name) for card in cards]

    async def retrieve_cards(self, query: str) -> list[SchemaRecipeCard]:
        async with httpx.AsyncClient(timeout=self.timeout_seconds, transport=self._transport) as client:
            for candidate_url in _candidate_urls(query, self.site_rules):
                html = await _fetch_html(client, candidate_url)
                if html is None:
                    continue
                cards = extract_recipe_cards_from_html(html, query, page_url=candidate_url)
                if cards:
                    return cards
        return []


def extract_recipe_from_ld_json(
    html: str,
    query: str,
    page_url: str | None = None,
) -> SchemaRecipeCard | None:
    cards = extract_recipe_cards_from_html(html, query, page_url=page_url)
    return cards[0] if cards else None


def extract_recipe_cards_from_html(
    html: str,
    query: str,
    *,
    page_url: str | None = None,
) -> list[SchemaRecipeCard]:
    soup = BeautifulSoup(html, "html.parser")
    head = soup.head
    if head is None:
        return []

    cards: list[SchemaRecipeCard] = []
    seen: set[tuple[str, str]] = set()

    for script in head.find_all("script", attrs={"type": "application/ld+json"}):
        text = script.string or script.get_text(strip=True)
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        for node in _iter_recipe_nodes(payload):
            card = _standardize_recipe_node(node, query=query, page_url=page_url)
            if card is None:
                continue
            key = (card.title.casefold(), card.source_url.casefold())
            if key in seen:
                continue
            seen.add(key)
            cards.append(card)

    return cards


async def run_smoke_query(*, query: str) -> int:
    strategy = SchemaRecipeStrategy()
    cards = await strategy.retrieve_cards(query)
    print(f"query={query}")
    if not cards:
        print("title=<none>")
        print("link=<none>")
        print("ingredients_extracted=False")
        print("instructions_extracted=False")
        return 1

    first = cards[0]
    print(f"title={first.title}")
    print(f"link={first.source_url}")
    print(f"ingredients_extracted={first.ingredients_extracted}")
    print(f"instructions_extracted={first.instructions_extracted}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Schema retrieval smoke test.")
    parser.add_argument("--query", required=True)
    args = parser.parse_args(argv)
    return asyncio.run(run_smoke_query(query=args.query))


def _candidate_urls(query: str, site_rules: Sequence[tuple[str, str]]) -> list[str]:
    if _looks_like_url(query):
        return [query]

    escaped_query = quote_plus(query.strip())
    candidates: list[str] = []
    for _, template in site_rules:
        candidates.append(template.format(query=escaped_query))
    return candidates


def _looks_like_url(value: str) -> bool:
    parsed = urlparse(value.strip())
    return bool(parsed.scheme and parsed.netloc)


async def _fetch_html(client: httpx.AsyncClient, url: str) -> str | None:
    try:
        response = await client.get(url, headers={"User-Agent": "cook-agent/0.1"})
        if response.status_code >= 400:
            return None
        return response.text
    except httpx.HTTPError:
        return None


def _iter_recipe_nodes(payload: Any) -> list[Mapping[str, Any]]:
    nodes: list[Mapping[str, Any]] = []
    if isinstance(payload, list):
        for item in payload:
            nodes.extend(_iter_recipe_nodes(item))
        return nodes
    if not isinstance(payload, Mapping):
        return nodes

    if _is_recipe_node(payload):
        nodes.append(payload)

    graph = payload.get("@graph")
    if isinstance(graph, list):
        for item in graph:
            nodes.extend(_iter_recipe_nodes(item))

    for value in payload.values():
        if isinstance(value, (Mapping, list)):
            nodes.extend(_iter_recipe_nodes(value))

    return nodes


def _is_recipe_node(node: Mapping[str, Any]) -> bool:
    value = node.get("@type")
    if isinstance(value, str):
        return value.casefold() == "recipe"
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        return any(isinstance(item, str) and item.casefold() == "recipe" for item in value)
    return False


def _standardize_recipe_node(
    node: Mapping[str, Any],
    *,
    query: str,
    page_url: str | None,
) -> SchemaRecipeCard | None:
    title = _extract_recipe_title(node)
    source_url = _extract_recipe_url(node) or page_url
    if not title or not source_url:
        return None

    ingredients = _normalize_recipe_block(
        node.get("recipeIngredient") or node.get("ingredients") or node.get("recipeIngredients")
    )
    instructions = _normalize_recipe_block(
        node.get("recipeInstructions") or node.get("instructions") or node.get("directions")
    )

    return SchemaRecipeCard(
        title=title,
        source_url=source_url,
        ingredients_text="\n".join(ingredients),
        instructions_text="\n".join(instructions),
        ingredients_extracted=bool(ingredients),
        instructions_extracted=bool(instructions),
    )


def _extract_recipe_title(node: Mapping[str, Any]) -> str | None:
    for key in ("name", "headline", "title"):
        if key in node and (text := coerce_text(node[key])):
            return text
    return None


def _extract_recipe_url(node: Mapping[str, Any]) -> str | None:
    for key in ("url", "@id", "canonicalUrl", "mainEntityOfPage"):
        if key not in node:
            continue
        value = node[key]
        if isinstance(value, Mapping):
            for nested_key in ("url", "@id"):
                if nested_key in value and (text := coerce_text(value[nested_key])):
                    return text
            continue
        if text := coerce_text(value):
            return text
    return None


def _normalize_recipe_block(value: Any) -> list[str]:
    items: list[str] = []
    for text in _flatten_recipe_text(value):
        if text not in items:
            items.append(text)
    return items


def _flatten_recipe_text(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = " ".join(value.split())
        return [text] if text else []
    if isinstance(value, Mapping):
        if "itemListElement" in value:
            return _flatten_recipe_text(value["itemListElement"])
        for key in ("text", "content", "value", "name", "description", "body", "step"):
            if key in value and (text := coerce_text(value[key])):
                return [" ".join(text.split())]
        collected: list[str] = []
        for key in ("recipeIngredient", "recipeInstructions", "instructions", "directions"):
            if key in value:
                collected.extend(_flatten_recipe_text(value[key]))
        return collected
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        collected: list[str] = []
        for item in value:
            collected.extend(_flatten_recipe_text(item))
        return collected
    text = coerce_text(value)
    if not text:
        return []
    normalized = " ".join(text.split())
    return [normalized] if normalized else []


def _compose_recipe_body(ingredients_text: str, instructions_text: str) -> str:
    parts: list[str] = []
    if ingredients_text.strip():
        parts.append("Ingredients:\n" + ingredients_text.strip())
    if instructions_text.strip():
        parts.append("Instructions:\n" + instructions_text.strip())
    return "\n\n".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())
