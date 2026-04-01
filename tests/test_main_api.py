import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import parse_sse_line


def _sse_messages(response) -> list[str]:
    return [line for line in response.iter_lines() if line]


def test_parse_sse_line_extracts_json_payload():
    raw = 'data: {"event":"recipe_stream","data":{"chunk":"你好"}}'

    payload = parse_sse_line(raw)

    assert payload == {
        "event": "recipe_stream",
        "data": {"chunk": "你好"},
    }


def test_parse_sse_line_ignores_non_data_lines():
    assert parse_sse_line("event: recipe_stream") is None
    assert parse_sse_line("") is None


def test_health_endpoint():
    from cook_agent.main import app

    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_build_runtime_supports_mock_provider(monkeypatch):
    from cook_agent import main
    from cook_agent.llm.provider import MockProvider

    main.get_settings.cache_clear()
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(main, "get_settings", lambda: main.Settings(_env_file=None))
    monkeypatch.setattr(main, "discover_default_command", lambda: None)

    runtime = main._build_runtime()

    assert isinstance(runtime["planner"]._provider, MockProvider)
    assert runtime["retrieval_service"] is not None


def test_build_runtime_supports_openai_provider(monkeypatch):
    from cook_agent import main
    from cook_agent.llm.provider import OpenAIProvider

    main.get_settings.cache_clear()
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com")
    monkeypatch.setenv("MODEL_REASONING_EFFORT", "xhigh")
    monkeypatch.setenv("DISABLE_RESPONSE_STORAGE", "true")
    monkeypatch.setattr(main, "get_settings", lambda: main.Settings(_env_file=None))
    monkeypatch.setattr(main, "discover_default_command", lambda: None)

    runtime = main._build_runtime()

    assert isinstance(runtime["planner"]._provider, OpenAIProvider)
    assert runtime["retrieval_service"] is not None


def test_stream_meal_plan_endpoint_serializes_sse_events(monkeypatch):
    from cook_agent import main

    async def fake_process_agent_stream(user_input: str, **kwargs):
        assert user_input == "three potatoes"
        assert kwargs == {}
        yield {"event": "recipe_stream", "data": {"chunk": "# Plan\n"}}
        yield {"event": "final_structured", "data": {"plan_summary": "Done"}}
        yield {"event": "done", "data": {}}

    monkeypatch.setattr(main, "process_agent_stream", fake_process_agent_stream)

    client = TestClient(main.app)
    with client.stream("POST", "/api/v1/stream_meal_plan", json={"user_input": "three potatoes"}) as response:
        body = "\n".join(_sse_messages(response))

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: recipe_stream" in body
    assert 'data: {"chunk":"# Plan\\n"}' in body
    assert "event: final_structured" in body
    assert 'data: {"plan_summary":"Done"}' in body
    assert "event: done" in body


def test_stream_meal_plan_endpoint_serializes_error_and_done(monkeypatch):
    from cook_agent import main

    async def fake_process_agent_stream(user_input: str, **kwargs):
        assert user_input == "boom"
        raise RuntimeError("planner unavailable")
        yield  # pragma: no cover

    monkeypatch.setattr(main, "process_agent_stream", fake_process_agent_stream)

    client = TestClient(main.app)
    with client.stream("POST", "/api/v1/stream_meal_plan", json={"user_input": "boom"}) as response:
        body = "\n".join(_sse_messages(response))

    assert response.status_code == 200
    assert "event: error" in body
    assert 'planner unavailable' in body
    assert "event: done" in body


def test_chain_test_endpoints_report_schema_mcp_bing_and_playwright(monkeypatch):
    from cook_agent import main

    async def fake_schema(query: str):
        assert query == "potato tofu"
        return {"chain": "schema", "query": query, "ok": True}

    async def fake_mcp(query: str):
        assert query == "potato tofu"
        return {"chain": "mcp", "query": query, "ok": True}

    async def fake_bing(query: str):
        assert query == "potato tofu"
        return {"chain": "bing", "query": query, "ok": True}

    async def fake_playwright(query: str):
        assert query == "potato tofu"
        return {"chain": "playwright", "query": query, "ok": True}

    monkeypatch.setattr(main, "run_schema_chain_test", fake_schema)
    monkeypatch.setattr(main, "run_mcp_chain_test", fake_mcp)
    monkeypatch.setattr(main, "run_bing_chain_test", fake_bing)
    monkeypatch.setattr(main, "run_playwright_chain_test", fake_playwright)

    client = TestClient(main.app)

    assert client.get("/api/v1/test/schema", params={"query": "potato tofu"}).json() == {
        "chain": "schema",
        "query": "potato tofu",
        "ok": True,
    }
    assert client.get("/api/v1/test/mcp", params={"query": "potato tofu"}).json() == {
        "chain": "mcp",
        "query": "potato tofu",
        "ok": True,
    }
    assert client.get("/api/v1/test/bing", params={"query": "potato tofu"}).json() == {
        "chain": "bing",
        "query": "potato tofu",
        "ok": True,
    }
    assert client.get("/api/v1/test/playwright", params={"query": "potato tofu"}).json() == {
        "chain": "playwright",
        "query": "potato tofu",
        "ok": True,
    }


def test_mcp_content_endpoint_proves_whether_body_is_retrievable(monkeypatch):
    from cook_agent import main

    async def fake_mcp_content(query: str):
        assert query == "potato tofu"
        return {
            "chain": "mcp",
            "query": query,
            "title": "Potato Tofu",
            "link": "https://example.com/potato-tofu",
            "body": "Slice and stir fry.",
            "body_retrieved": True,
        }

    monkeypatch.setattr(main, "run_mcp_content_test", fake_mcp_content)

    client = TestClient(main.app)
    response = client.get("/api/v1/test/mcp/content", params={"query": "potato tofu"})

    assert response.status_code == 200
    assert response.json() == {
        "chain": "mcp",
        "query": "potato tofu",
        "title": "Potato Tofu",
        "link": "https://example.com/potato-tofu",
        "body": "Slice and stir fry.",
        "body_retrieved": True,
    }
