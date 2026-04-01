from __future__ import annotations

import httpx
import pytest

from cook_agent.models import RetrievedRecipe
from cook_agent.retrieval.bing_strategy import BingRecipeStrategy, main


def test_bing_strategy_reports_unavailable_without_credentials():
    strategy = BingRecipeStrategy(api_key=None, endpoint=None)

    assert strategy.is_available() is False
    assert "BING_SEARCH_API_KEY" in strategy.unavailable_reason


@pytest.mark.asyncio
async def test_bing_strategy_parses_standard_search_results():
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        assert request.method == "GET"
        assert request.url.params["q"] == "beef potato site:xiaohongshu.com"
        assert request.headers["Ocp-Apim-Subscription-Key"] == "secret"
        return httpx.Response(
            200,
            json={
                "webPages": {
                    "value": [
                        {
                            "name": "Braised Potato Beef",
                            "url": "https://example.com/recipe",
                            "snippet": "Cut, stir fry, simmer.",
                        }
                    ]
                }
            },
        )

    transport = httpx.MockTransport(handler)
    strategy = BingRecipeStrategy(
        api_key="secret",
        endpoint="https://bing.example.test/search",
        transport=transport,
    )

    recipes = await strategy.retrieve("beef potato")

    assert len(seen_requests) == 1
    assert recipes == [
        RetrievedRecipe(
            source_query="beef potato",
            source_strategy="Bing",
            title="Braised Potato Beef",
            source_url="https://example.com/recipe",
            instructions_or_snippet="Cut, stir fry, simmer.",
        )
    ]


def test_bing_smoke_entrypoint_prints_unavailable_reason(monkeypatch, capsys):
    def fake_init(
        self,
        *,
        api_key=None,
        endpoint=None,
        transport=None,
        timeout_seconds=20.0,
    ):
        self.api_key = None
        self.endpoint = None
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self.unavailable_reason = "missing Bing credentials"

    monkeypatch.setattr(BingRecipeStrategy, "__init__", fake_init)

    exit_code = main(["--query", "beef potato"])

    assert exit_code == 1
    assert capsys.readouterr().out.strip().splitlines() == [
        "query=beef potato",
        "unavailable_reason=missing Bing credentials",
    ]


def test_bing_smoke_entrypoint_prints_summary(monkeypatch, capsys):
    class FakeStrategy:
        def __init__(self, *args, **kwargs):
            self.unavailable_reason = ""

        def is_available(self):
            return True

        async def retrieve(self, query: str):
            return [
                RetrievedRecipe(
                    source_query=query,
                    source_strategy="Bing",
                    title="Braised Potato Beef",
                    source_url="https://example.com/recipe",
                    instructions_or_snippet="Cut, stir fry, simmer.",
                )
            ]

    monkeypatch.setattr("cook_agent.retrieval.bing_strategy.BingRecipeStrategy", FakeStrategy)

    exit_code = main(["--query", "beef potato"])

    assert exit_code == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "query=beef potato",
        "title=Braised Potato Beef",
        "link=https://example.com/recipe",
        "snippet=Cut, stir fry, simmer.",
        "body_retrieved=True",
    ]
