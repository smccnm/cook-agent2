from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from typing import Any

from cook_agent.models import RetrievedRecipe
from cook_agent.retrieval.base import RecipeRetrievalStrategy
from cook_agent.retrieval.utils import normalize_title, normalize_url


class RetrievalService:
    def __init__(self, strategies: Sequence[RecipeRetrievalStrategy]) -> None:
        self.strategies = list(strategies)
        self.last_updates: list[dict[str, Any]] = []

    def _ordered_strategies(self) -> list[RecipeRetrievalStrategy]:
        mcp_strategies: list[RecipeRetrievalStrategy] = []
        other_strategies: list[RecipeRetrievalStrategy] = []

        for strategy in self.strategies:
            if getattr(strategy, "name", "") == "MCP":
                mcp_strategies.append(strategy)
            else:
                other_strategies.append(strategy)

        return [*mcp_strategies, *other_strategies]

    def _dump_update(self, **payload: Any) -> dict[str, Any]:
        data = {
            "query": payload["query"],
            "strategy": payload["strategy"],
            "status": payload["status"],
        }
        for key in ("title", "source_url", "snippet", "body", "duplicate_skipped", "note"):
            if key in payload and payload[key] is not None:
                data[key] = payload[key]
        return data

    def _recipe_key(self, recipe: RetrievedRecipe) -> tuple[str, str]:
        return (normalize_title(recipe.title), normalize_url(str(recipe.source_url)))

    async def _retrieve_for_query(
        self,
        query: str,
        *,
        target_count: int = 1,
    ) -> tuple[list[RetrievedRecipe], list[dict[str, Any]]]:
        recipes: list[RetrievedRecipe] = []
        updates: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        for strategy in self._ordered_strategies():
            if len(recipes) >= target_count:
                break

            is_available = getattr(strategy, "is_available", lambda: True)
            try:
                if not is_available():
                    updates.append(
                        self._dump_update(
                            query=query,
                            strategy=getattr(strategy, "name", strategy.__class__.__name__),
                            status="unavailable",
                            note="strategy unavailable",
                        )
                    )
                    continue
            except Exception as exc:  # pragma: no cover - defensive
                updates.append(
                    self._dump_update(
                        query=query,
                        strategy=getattr(strategy, "name", strategy.__class__.__name__),
                        status="error",
                        note=str(exc),
                    )
                )
                continue

            try:
                candidates = list(await strategy.retrieve(query))
            except Exception as exc:
                updates.append(
                    self._dump_update(
                        query=query,
                        strategy=getattr(strategy, "name", strategy.__class__.__name__),
                        status="error",
                        note=str(exc),
                    )
                )
                continue

            for candidate in candidates:
                if len(recipes) >= target_count:
                    break

                key = self._recipe_key(candidate)
                strategy_name = getattr(strategy, "name", candidate.source_strategy)
                reported_title = candidate.title.strip()
                if key in seen:
                    updates.append(
                        self._dump_update(
                            query=query,
                            strategy=strategy_name,
                            status="duplicate",
                            title=reported_title,
                            source_url=str(candidate.source_url),
                            duplicate_skipped=True,
                        )
                    )
                    continue

                seen.add(key)
                recipes.append(candidate)
                updates.append(
                    self._dump_update(
                        query=query,
                        strategy=strategy_name,
                        status="success",
                        title=reported_title,
                        source_url=str(candidate.source_url),
                    )
                )

        return recipes, updates

    async def retrieve_with_fallback(
        self,
        query: str,
        *,
        target_count: int = 1,
    ) -> list[RetrievedRecipe]:
        recipes, updates = await self._retrieve_for_query(query, target_count=target_count)
        self.last_updates = updates
        return recipes

    async def batch_retrieve(
        self,
        queries: Iterable[str],
        *,
        target_count: int = 1,
    ) -> tuple[list[RetrievedRecipe], list[dict[str, Any]]]:
        query_list = list(queries)
        results = await asyncio.gather(
            *(self._retrieve_for_query(query, target_count=target_count) for query in query_list)
        )

        recipes: list[RetrievedRecipe] = []
        updates: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for query_recipes, query_updates in results:
            for recipe in query_recipes:
                key = self._recipe_key(recipe)
                if key in seen:
                    continue
                seen.add(key)
                recipes.append(recipe)
            updates.extend(query_updates)

        return recipes, updates
