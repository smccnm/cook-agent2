from __future__ import annotations

import json
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, Query
from pydantic import BaseModel, ConfigDict
from sse_starlette.sse import EventSourceResponse

from cook_agent.agent import process_agent_stream
from cook_agent.config import Settings
from cook_agent.llm.chef import ChefService
from cook_agent.llm.planner import PlannerService
from cook_agent.llm.provider import GeminiProvider, MockProvider, OpenAIProvider
from cook_agent.retrieval.bing_strategy import BingRecipeStrategy
from cook_agent.retrieval.mcp_strategy import MCPRecipeStrategy, discover_default_command
from cook_agent.retrieval.playwright_strategy import PlaywrightRecipeStrategy
from cook_agent.retrieval.schema_strategy import SchemaRecipeStrategy
from cook_agent.retrieval.service import RetrievalService


class MealPlanStreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_input: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def _build_runtime() -> dict[str, object]:
    settings = get_settings()
    llm_provider = settings.llm_provider.strip().lower()
    if llm_provider == "mock":
        provider = MockProvider()
    elif llm_provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required to stream meal plans")
        provider = OpenAIProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.model_planner or settings.model_chef or "gpt-5.4",
            reasoning_effort=settings.model_reasoning_effort,
            store=False if settings.disable_response_storage else None,
        )
    else:
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required to stream meal plans")
        provider = GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.model_planner or settings.model_chef or "gemini-2.0-flash",
        )
    planner = PlannerService(provider, model=settings.model_planner)
    chef = ChefService(provider, model=settings.model_chef)

    strategies = []
    mcp_command = discover_default_command()
    if settings.mcp_base_url or mcp_command:
        strategies.append(
            MCPRecipeStrategy(
                base_url=settings.mcp_base_url,
                command=mcp_command if not settings.mcp_base_url else None,
                timeout_seconds=settings.request_timeout_seconds,
                force_list_feeds_fallback=True,
            )
        )
    strategies.append(SchemaRecipeStrategy(timeout_seconds=settings.request_timeout_seconds))
    strategies.append(
        BingRecipeStrategy(
            api_key=settings.bing_search_api_key,
            endpoint=settings.bing_search_endpoint,
            timeout_seconds=settings.request_timeout_seconds,
        )
    )
    strategies.append(
        PlaywrightRecipeStrategy(
            enable_playwright_fallback=settings.enable_playwright_fallback,
            timeout_seconds=settings.request_timeout_seconds,
        )
    )

    return {
        "planner": planner,
        "retrieval_service": RetrievalService(strategies),
        "chef": chef,
    }


def _get_runtime() -> dict[str, object]:
    try:
        return _build_runtime()
    except RuntimeError:
        return {}


def _serialize_sse_event(event: str, payload: dict[str, Any]) -> dict[str, str]:
    return {
        "event": event,
        "data": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    }


async def _stream_agent_events(user_input: str) -> AsyncIterator[dict[str, str]]:
    try:
        async for event in process_agent_stream(user_input, **_get_runtime()):
            yield _serialize_sse_event(str(event["event"]), dict(event.get("data", {})))
    except Exception as exc:
        yield _serialize_sse_event(
            "error",
            {
                "message": str(exc),
                "detail": exc.__class__.__name__,
            },
        )
    finally:
        yield _serialize_sse_event("done", {})


def _recipe_summary_payload(*, chain: str, query: str, recipes: list[Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "chain": chain,
        "query": query,
        "count": len(recipes),
        "title": None,
        "link": None,
        "body": None,
        "body_retrieved": False,
    }
    if recipes:
        first = recipes[0]
        body = str(getattr(first, "instructions_or_snippet", "") or "")
        payload.update(
            {
                "title": str(getattr(first, "title", "") or ""),
                "link": str(getattr(first, "source_url", "") or ""),
                "body": body or None,
                "body_retrieved": bool(body.strip()),
            }
        )
    if extra:
        payload.update(extra)
    return payload


async def run_schema_chain_test(query: str) -> dict[str, Any]:
    settings = get_settings()
    strategy = SchemaRecipeStrategy(timeout_seconds=settings.request_timeout_seconds)
    recipes = await strategy.retrieve(query)
    return _recipe_summary_payload(chain="schema", query=query, recipes=recipes)


async def run_mcp_chain_test(query: str) -> dict[str, Any]:
    settings = get_settings()
    command = discover_default_command()
    if not settings.mcp_base_url and not command:
        return {
            "chain": "mcp",
            "query": query,
            "available": False,
            "reason": "MCP transport is not configured",
            "count": 0,
            "title": None,
            "link": None,
            "body": None,
            "body_retrieved": False,
        }

    strategy = MCPRecipeStrategy(
        base_url=settings.mcp_base_url,
        command=command if not settings.mcp_base_url else None,
        timeout_seconds=settings.request_timeout_seconds,
        force_list_feeds_fallback=True,
    )
    recipes = await strategy.retrieve(query)
    return _recipe_summary_payload(
        chain="mcp",
        query=query,
        recipes=recipes,
        extra={"available": True, "path": strategy.last_retrieval_path},
    )


async def run_bing_chain_test(query: str) -> dict[str, Any]:
    settings = get_settings()
    strategy = BingRecipeStrategy(
        api_key=settings.bing_search_api_key,
        endpoint=settings.bing_search_endpoint,
        timeout_seconds=settings.request_timeout_seconds,
    )
    if not strategy.is_available():
        return {
            "chain": "bing",
            "query": query,
            "available": False,
            "reason": strategy.unavailable_reason,
            "count": 0,
            "title": None,
            "link": None,
            "body": None,
            "body_retrieved": False,
        }
    recipes = await strategy.retrieve(query)
    return _recipe_summary_payload(chain="bing", query=query, recipes=recipes, extra={"available": True})


async def run_playwright_chain_test(query: str) -> dict[str, Any]:
    settings = get_settings()
    strategy = PlaywrightRecipeStrategy(
        enable_playwright_fallback=settings.enable_playwright_fallback,
        timeout_seconds=settings.request_timeout_seconds,
    )
    if not strategy.is_available():
        return {
            "chain": "playwright",
            "query": query,
            "available": False,
            "reason": strategy.unavailable_reason,
            "count": 0,
            "title": None,
            "link": None,
            "body": None,
            "body_retrieved": False,
        }
    recipes = await strategy.retrieve(query)
    return _recipe_summary_payload(chain="playwright", query=query, recipes=recipes, extra={"available": True})


async def run_mcp_content_test(query: str) -> dict[str, Any]:
    payload = await run_mcp_chain_test(query)
    payload["content_body_retrievable"] = bool(payload.get("body_retrieved"))
    return payload


app = FastAPI(title="Cook Agent API")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/stream_meal_plan")
async def stream_meal_plan(request: MealPlanStreamRequest) -> EventSourceResponse:
    return EventSourceResponse(_stream_agent_events(request.user_input))


@app.get("/api/v1/test/schema")
async def test_schema_chain(query: str = Query(..., min_length=1)) -> dict[str, Any]:
    return await run_schema_chain_test(query)


@app.get("/api/v1/test/mcp")
async def test_mcp_chain(query: str = Query(..., min_length=1)) -> dict[str, Any]:
    return await run_mcp_chain_test(query)


@app.get("/api/v1/test/mcp/content")
async def test_mcp_content(query: str = Query(..., min_length=1)) -> dict[str, Any]:
    return await run_mcp_content_test(query)


@app.get("/api/v1/test/bing")
async def test_bing_chain(query: str = Query(..., min_length=1)) -> dict[str, Any]:
    return await run_bing_chain_test(query)


@app.get("/api/v1/test/playwright")
async def test_playwright_chain(query: str = Query(..., min_length=1)) -> dict[str, Any]:
    return await run_playwright_chain_test(query)
