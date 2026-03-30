import asyncio

import pytest

from cook_agent.models import RetrievedRecipe
from cook_agent.retrieval.service import RetrievalService


class FailingStrategy:
    name = "Schema"

    async def retrieve(self, query: str) -> list[RetrievedRecipe]:
        raise RuntimeError("boom")


class DuplicateThenUniqueStrategy:
    name = "Bing"

    async def retrieve(self, query: str) -> list[RetrievedRecipe]:
        return [
            RetrievedRecipe(
                source_query=query,
                source_strategy="Bing",
                title="番茄炒蛋",
                source_url="https://example.com/recipes/tomato-egg?utm_source=feed",
                instructions_or_snippet="duplicate",
            ),
            RetrievedRecipe(
                source_query=query,
                source_strategy="Bing",
                title="番茄炒蛋 ",
                source_url="https://example.com/recipes/tomato-egg/",
                instructions_or_snippet="still duplicate",
            ),
            RetrievedRecipe(
                source_query=query,
                source_strategy="Bing",
                title="青椒土豆丝",
                source_url="https://example.com/recipes/potato-pepper",
                instructions_or_snippet="unique",
            ),
        ]


class AnotherUniqueStrategy:
    name = "Playwright"

    async def retrieve(self, query: str) -> list[RetrievedRecipe]:
        return [
            RetrievedRecipe(
                source_query=query,
                source_strategy="Playwright",
                title="麻婆豆腐",
                source_url="https://example.com/recipes/mapo-tofu",
                instructions_or_snippet="unique",
            )
        ]


@pytest.mark.asyncio
async def test_retrieval_service_falls_back_and_skips_duplicates():
    service = RetrievalService([FailingStrategy(), DuplicateThenUniqueStrategy(), AnotherUniqueStrategy()])

    recipes = await service.retrieve_with_fallback("番茄 鸡蛋 家常", target_count=2)

    assert [recipe.source_strategy for recipe in recipes] == ["Bing", "Bing"]
    assert [recipe.title for recipe in recipes] == ["番茄炒蛋", "青椒土豆丝"]
    assert service.last_updates == [
        {
            "query": "番茄 鸡蛋 家常",
            "strategy": "Schema",
            "status": "error",
            "note": "boom",
        },
        {
            "query": "番茄 鸡蛋 家常",
            "strategy": "Bing",
            "status": "success",
            "title": "番茄炒蛋",
            "source_url": "https://example.com/recipes/tomato-egg?utm_source=feed",
        },
        {
            "query": "番茄 鸡蛋 家常",
            "strategy": "Bing",
            "status": "duplicate",
            "title": "番茄炒蛋",
            "source_url": "https://example.com/recipes/tomato-egg/",
            "duplicate_skipped": True,
        },
        {
            "query": "番茄 鸡蛋 家常",
            "strategy": "Bing",
            "status": "success",
            "title": "青椒土豆丝",
            "source_url": "https://example.com/recipes/potato-pepper",
        },
    ]


@pytest.mark.asyncio
async def test_batch_retrieve_runs_queries_concurrently():
    started: list[str] = []
    release = asyncio.Event()

    service = RetrievalService([])

    async def fake_retrieve_for_query(query: str, *, target_count: int = 1):
        started.append(query)
        await release.wait()
        return (
            [
                RetrievedRecipe(
                    source_query=query,
                    source_strategy="MCP",
                    title=f"{query} 结果",
                    source_url=f"https://example.com/{query}",
                    instructions_or_snippet="ok",
                )
            ],
            [{"query": query, "strategy": "MCP", "status": "success"}],
        )

    service._retrieve_for_query = fake_retrieve_for_query  # type: ignore[method-assign]
    task = asyncio.create_task(service.batch_retrieve(["q1", "q2"]))

    await asyncio.sleep(0.01)
    assert started == ["q1", "q2"]

    release.set()
    recipes, updates = await task

    assert [recipe.source_query for recipe in recipes] == ["q1", "q2"]
    assert len(updates) == 2
    assert {update["query"] for update in updates} == {"q1", "q2"}
