import json

import pytest
import httpx

from cook_agent.models import RetrievedRecipe
from cook_agent.retrieval.base import build_retrieved_recipe
from cook_agent.retrieval.mcp_strategy import (
    MCP_PROTOCOL_VERSION,
    MCPRecipeStrategy,
    _post_jsonrpc_message,
    build_isolated_mcp_tool_caller,
    extract_feed_candidates,
    normalize_mcp_results,
    prepare_command_for_http_launch,
    retrieve_recipes_from_mcp_tools,
)


def test_build_retrieved_recipe_prefers_body_over_snippet():
    recipe = build_retrieved_recipe(
        query="土豆 茄子 少油",
        strategy_name="MCP",
        title="少油地三鲜",
        url="https://example.com/recipe",
        body="详细做法",
        snippet="摘要",
    )

    assert recipe == RetrievedRecipe(
        source_query="土豆 茄子 少油",
        source_strategy="MCP",
        title="少油地三鲜",
        source_url="https://example.com/recipe",
        instructions_or_snippet="详细做法",
    )


def test_mcp_strategy_requires_endpoint_or_command():
    with pytest.raises(ValueError):
        MCPRecipeStrategy()


def test_normalize_mcp_results_keeps_body_or_content_when_available():
    recipes = normalize_mcp_results(
        query="土豆 茄子 少油",
        payload={
            "cards": [
                {
                    "title": "少油地三鲜",
                    "link": "https://example.com/recipe",
                    "content": "先煎茄子再炒土豆",
                },
                {
                    "title": "家常茄子",
                    "url": "https://example.com/recipe-2",
                    "snippet": "快手做法",
                },
            ]
        },
    )

    assert [recipe.title for recipe in recipes] == ["少油地三鲜", "家常茄子"]
    assert str(recipes[0].source_url) == "https://example.com/recipe"
    assert recipes[0].instructions_or_snippet == "先煎茄子再炒土豆"
    assert recipes[1].instructions_or_snippet == "快手做法"


def test_prepare_command_for_http_launch_adds_port_when_missing():
    command, base_url = prepare_command_for_http_launch(
        ("xiaohongshu-mcp",),
        port=18123,
    )

    assert command == ("xiaohongshu-mcp", "-port", ":18123")
    assert base_url == "http://127.0.0.1:18123"


@pytest.mark.asyncio
async def test_post_jsonrpc_message_sends_streamable_http_headers():
    seen_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers["accept"] = request.headers["accept"]
        seen_headers["mcp-protocol-version"] = request.headers["mcp-protocol-version"]
        return httpx.Response(200, json={"jsonrpc": "2.0", "result": {}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        response, _ = await _post_jsonrpc_message(
            client=client,
            endpoint="http://example.test/mcp",
            message={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            session_id=None,
        )

    assert response["result"] == {}
    assert seen_headers["accept"] == "application/json, text/event-stream"
    assert seen_headers["mcp-protocol-version"] == MCP_PROTOCOL_VERSION


def test_extract_feed_candidates_filters_list_feeds_by_query_keywords():
    candidates = extract_feed_candidates(
        query="土豆 茄子 少油",
        payload={
            "content": [
                {
                    "type": "text",
                    "text": """
                    {
                      "feeds": [
                        {
                          "id": "feed-1",
                          "xsecToken": "token-1",
                          "noteCard": {
                            "displayTitle": "少油地三鲜",
                            "desc": "土豆茄子下饭菜"
                          }
                        },
                        {
                          "id": "feed-2",
                          "xsecToken": "token-2",
                          "noteCard": {
                            "displayTitle": "海边旅行日常",
                            "desc": "不是做饭内容"
                          }
                        }
                      ]
                    }
                    """,
                }
            ]
        },
    )

    assert len(candidates) == 1
    assert candidates[0]["feed_id"] == "feed-1"
    assert candidates[0]["xsec_token"] == "token-1"
    assert candidates[0]["title"] == "少油地三鲜"


@pytest.mark.asyncio
async def test_retrieve_recipes_falls_back_to_list_feeds_and_enriches_detail():
    tools = [
        {"name": "search_feeds", "inputSchema": {"type": "object", "properties": {"keyword": {"type": "string"}}}},
        {"name": "list_feeds", "inputSchema": {"type": "object"}},
        {
            "name": "get_feed_detail",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "feed_id": {"type": "string"},
                    "xsec_token": {"type": "string"},
                },
            },
        },
    ]

    async def fake_call_tool(name: str, arguments: dict) -> dict:
        if name == "search_feeds":
            raise httpx.ReadTimeout("timed out")
        if name == "list_feeds":
            return {
                "content": [
                    {
                        "type": "text",
                        "text": """
                        {
                          "feeds": [
                            {
                              "id": "feed-1",
                              "xsecToken": "token-1",
                              "noteCard": {
                                "displayTitle": "少油地三鲜",
                                "desc": "土豆茄子家常菜"
                              }
                            },
                            {
                              "id": "feed-2",
                              "xsecToken": "token-2",
                              "noteCard": {
                                "displayTitle": "海边旅行",
                                "desc": "看海"
                              }
                            }
                          ]
                        }
                        """,
                    }
                ]
            }
        if name == "get_feed_detail":
            assert arguments == {"feed_id": "feed-1", "xsec_token": "token-1"}
            return {
                "content": [
                    {
                        "type": "text",
                        "text": """
                        {
                          "data": {
                            "note": {
                              "title": "少油地三鲜",
                              "desc": "先煎茄子，再炒土豆和青椒"
                            }
                          }
                        }
                        """,
                    }
                ]
            }
        raise AssertionError(f"unexpected tool call: {name}")

    recipes, path = await retrieve_recipes_from_mcp_tools(
        query="土豆 茄子 少油",
        tools=tools,
        call_tool=fake_call_tool,
        source_strategy="MCP",
    )

    assert path == "list_feeds_fallback"
    assert [recipe.title for recipe in recipes] == ["少油地三鲜"]
    assert str(recipes[0].source_url).endswith("/discovery/item/feed-1")
    assert recipes[0].instructions_or_snippet == "先煎茄子，再炒土豆和青椒"


@pytest.mark.asyncio
async def test_retrieve_recipes_can_force_list_feeds_fallback_for_smoke_mode():
    tools = [
        {"name": "search_feeds", "inputSchema": {"type": "object", "properties": {"keyword": {"type": "string"}}}},
        {"name": "list_feeds", "inputSchema": {"type": "object"}},
    ]
    called_names = []

    async def fake_call_tool(name: str, arguments: dict) -> dict:
        called_names.append(name)
        assert name == "list_feeds"
        return {
            "content": [
                {
                    "type": "text",
                    "text": """
                    {
                      "feeds": [
                        {
                          "id": "feed-1",
                          "xsecToken": "token-1",
                          "noteCard": {
                            "displayTitle": "少油地三鲜",
                            "desc": "土豆茄子家常菜"
                          }
                        }
                      ]
                    }
                    """,
                }
            ]
        }

    recipes, path = await retrieve_recipes_from_mcp_tools(
        query="土豆 茄子 少油",
        tools=tools,
        call_tool=fake_call_tool,
        source_strategy="MCP",
        force_list_feeds_fallback=True,
    )

    assert path == "list_feeds_fallback"
    assert called_names == ["list_feeds"]
    assert recipes[0].title == "少油地三鲜"


@pytest.mark.asyncio
async def test_build_isolated_mcp_tool_caller_uses_fresh_session_per_tool_call():
    session_counter = 0
    seen_sessions = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal session_counter
        body = json.loads(request.content.decode("utf-8"))
        method = body["method"]
        if method == "initialize":
            session_counter += 1
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": f"session-{session_counter}"},
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"capabilities": {}, "protocolVersion": MCP_PROTOCOL_VERSION}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/call":
            seen_sessions.append(request.headers["mcp-session-id"])
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"ok": True}})
        raise AssertionError(method)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        call_tool = build_isolated_mcp_tool_caller(
            client=client,
            endpoint="http://example.test/mcp",
            protocol_version=MCP_PROTOCOL_VERSION,
        )
        await call_tool("search_feeds", {"keyword": "土豆 茄子"})
        await call_tool("list_feeds", {})

    assert seen_sessions == ["session-1", "session-2"]
