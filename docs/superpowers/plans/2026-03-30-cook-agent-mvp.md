# Cook Agent MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个可本地运行的 Cook Agent MVP，包含 FastAPI SSE 后端、Streamlit 前端、详细 Prompt 的 Node 1/3、以及带降级与去重的多策略检索层，其中 MCP 链路必须优先实现并完成真实联通验证。

**Architecture:** 以 `agent.py` 作为三阶段编排核心，Node 1 和 Node 3 通过统一 LLM provider 层调用模型，Node 2 通过策略模式执行并发检索和降级。MCP 作为主检索链路，需要尽早接入真实服务并验证能拿到卡片正文而不是只拿标题；Schema、Bing、Playwright 作为降级和补充，且每条链路都需要独立测试入口。FastAPI 负责 SSE 输出和链路自测接口，Streamlit 负责完整展示输入、规划、检索、调试上下文和流式菜谱生成。

**Tech Stack:** Python 3.10+, FastAPI, sse-starlette, Streamlit, Pydantic v2, httpx, BeautifulSoup4, Playwright, fake-useragent, pytest, pytest-asyncio, Google Gemini API.

---

## File Map

- Create: `requirements.txt`
- Create: `.env.example`
- Create: `src/cook_agent/__init__.py`
- Create: `src/cook_agent/config.py`
- Create: `src/cook_agent/models.py`
- Create: `src/cook_agent/prompts.py`
- Create: `src/cook_agent/agent.py`
- Create: `src/cook_agent/main.py`
- Create: `src/cook_agent/llm/__init__.py`
- Create: `src/cook_agent/llm/provider.py`
- Create: `src/cook_agent/llm/planner.py`
- Create: `src/cook_agent/llm/chef.py`
- Create: `src/cook_agent/retrieval/__init__.py`
- Create: `src/cook_agent/retrieval/base.py`
- Create: `src/cook_agent/retrieval/service.py`
- Create: `src/cook_agent/retrieval/utils.py`
- Create: `src/cook_agent/retrieval/mcp_strategy.py`
- Create: `src/cook_agent/retrieval/schema_strategy.py`
- Create: `src/cook_agent/retrieval/bing_strategy.py`
- Create: `src/cook_agent/retrieval/playwright_strategy.py`
- Create: `app.py`
- Create: `tests/conftest.py`
- Create: `tests/test_models.py`
- Create: `tests/test_prompts.py`
- Create: `tests/retrieval/test_utils.py`
- Create: `tests/retrieval/test_service.py`
- Create: `tests/retrieval/test_mcp_integration.py`
- Create: `tests/retrieval/test_schema_integration.py`
- Create: `tests/retrieval/test_bing_integration.py`
- Create: `tests/retrieval/test_playwright_integration.py`
- Create: `tests/test_agent_stream.py`
- Create: `tests/test_main_api.py`

### Task 1: Bootstrap Project Skeleton And Dependencies

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `src/cook_agent/__init__.py`
- Create: `src/cook_agent/config.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: Write the failing bootstrap test**

```python
from cook_agent.config import Settings


def test_settings_defaults():
    settings = Settings()
    assert settings.request_timeout_seconds > 0
    assert settings.enable_playwright_fallback is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py::test_settings_defaults -v`
Expected: FAIL with import or module missing error

- [ ] **Step 3: Write minimal implementation**

Create the package structure, `Settings` model, `requirements.txt`, and `.env.example` with all required environment variables from the spec.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py::test_settings_defaults -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add requirements.txt .env.example src/cook_agent/__init__.py src/cook_agent/config.py tests/test_models.py
git commit -m "chore: bootstrap cook agent project"
```

### Task 2: Define Core Pydantic Models And Event Schemas

**Files:**
- Create: `src/cook_agent/models.py`
- Modify: `tests/test_models.py`

- [ ] **Step 1: Write the failing model tests**

```python
from cook_agent.models import IngredientItem, UserMenuConstraints, RetrievedRecipe


def test_user_menu_constraints_accepts_queries():
    model = UserMenuConstraints(
        available_ingredients=[IngredientItem(name="土豆", quantity="3个")],
        global_requests="两菜一汤",
        search_queries=["土豆 番茄 做法 清淡"],
    )
    assert model.portion_size == 1
    assert model.search_queries[0].endswith("清淡")


def test_retrieved_recipe_requires_strategy_and_url():
    recipe = RetrievedRecipe(
        source_query="土豆 茄子 做法",
        source_strategy="Schema",
        title="红烧茄子土豆",
        source_url="https://example.com/recipe",
        instructions_or_snippet="切块翻炒后焖煮。",
    )
    assert recipe.source_strategy == "Schema"
    assert recipe.source_url.startswith("https://")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py -v`
Expected: FAIL with missing classes

- [ ] **Step 3: Write minimal implementation**

Add all schema models from the spec and supplement:
- `source_url` on retrieval results
- `flavor_preferences` on Node 1 constraints
- `RetrievedCardView`
- `NodeDebugContext`
- `FinalMealPlan` with:
  - `plan_summary`
  - `recipes`
  - `inventory_audit`
  - `servings`
- SSE event payload models

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cook_agent/models.py tests/test_models.py
git commit -m "feat: add cook agent data models"
```

### Task 3: Add Detailed Prompts For Node 1 And Node 3

**Files:**
- Create: `src/cook_agent/prompts.py`
- Create: `tests/test_prompts.py`

- [ ] **Step 1: Write the failing prompt tests**

```python
from cook_agent.prompts import NODE1_SYSTEM_PROMPT, build_node3_prompt


def test_node1_prompt_mentions_query_expansion_and_red_lines():
    assert "4 到 8 个 search_queries" in NODE1_SYSTEM_PROMPT
    assert "绝不生成违背 allergies_and_dislikes" in NODE1_SYSTEM_PROMPT


def test_node3_prompt_contains_self_audit_section():
    prompt = build_node3_prompt("库存", 2, "两菜一汤", ["香菜"], "参考数据")
    assert "Zero Over-Allocation" in prompt
    assert "Self-Audit" in prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prompts.py -v`
Expected: FAIL with missing prompt constants or functions

- [ ] **Step 3: Write minimal implementation**

Create detailed Node 1 prompt constant and Node 3 prompt builder.
Prompt requirements:
- do not aggressively shorten the user-provided system prompts
- preserve the long-form rules, red lines, and output discipline
- Node 1 must explicitly require 4-8 queries, dish-name guessing, ingredient-combination expansion, and scene query补足
- Node 3 must explicitly preserve inventory audit, inspiration filtering, and macro alignment sections
- Node 3 must be designed for streaming Markdown as the primary user-facing output
- structured output from Node 3 should be optional as a final tail payload rather than the main streaming surface

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_prompts.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cook_agent/prompts.py tests/test_prompts.py
git commit -m "feat: add detailed planner and chef prompts"
```

### Task 4: Build Retrieval Utilities For Parsing And Deduplication

**Files:**
- Create: `src/cook_agent/retrieval/utils.py`
- Create: `tests/retrieval/test_utils.py`

- [ ] **Step 1: Write the failing utility tests**

```python
from cook_agent.retrieval.utils import normalize_title, dedupe_recipes
from cook_agent.models import RetrievedRecipe


def test_normalize_title_removes_spacing_noise():
    assert normalize_title("  干锅 土豆片  ") == "干锅土豆片"


def test_dedupe_recipes_dedupes_by_title_and_link():
    items = [
        RetrievedRecipe(source_query="q1", source_strategy="Schema", title="干锅土豆片", source_url="https://example.com/a", instructions_or_snippet="内容1"),
        RetrievedRecipe(source_query="q2", source_strategy="Bing", title="干锅 土豆片", source_url="https://example.com/a", instructions_or_snippet="内容2"),
    ]
    deduped = dedupe_recipes(items)
    assert len(deduped) == 1
    assert deduped[0].source_url == "https://example.com/a"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/retrieval/test_utils.py -v`
Expected: FAIL with missing functions

- [ ] **Step 3: Write minimal implementation**

Implement title normalization, URL normalization, and dedupe helpers.
Deduplication rule for MVP:
- same normalized title plus same normalized URL => duplicate
- no content-quality scoring in the primary dedupe path
- service should keep searching for new cards when duplicates consume slots

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/retrieval/test_utils.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cook_agent/retrieval/utils.py tests/retrieval/test_utils.py
git commit -m "feat: add retrieval normalization and dedupe utilities"
```

### Task 5: Implement MCP Strategy First And Verify Real Connectivity

**Files:**
- Create: `src/cook_agent/retrieval/base.py`
- Create: `src/cook_agent/retrieval/mcp_strategy.py`
- Create: `tests/retrieval/test_mcp_integration.py`

- [ ] **Step 1: Write the failing MCP contract test**

```python
import pytest

from cook_agent.retrieval.mcp_strategy import MCPRecipeStrategy


def test_mcp_strategy_requires_endpoint_or_command():
    with pytest.raises(ValueError):
        MCPRecipeStrategy()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/retrieval/test_mcp_integration.py::test_mcp_strategy_requires_endpoint_or_command -v`
Expected: FAIL with missing strategy class

- [ ] **Step 3: Write minimal implementation**

Implement:
- retrieval base contract
- MCP strategy client wrapper
- support for connecting to the local `xiaohongshu-mcp` service or launching against configured command/base URL
- standardization into `RetrievedRecipe`
- capture title, link, and card body/content when available

- [ ] **Step 4: Add a real MCP smoke test entrypoint**

Expose a callable integration test or script that hits the actual MCP chain and prints:
- query
- returned card title
- returned link
- whether body/content was retrieved

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/retrieval/test_mcp_integration.py::test_mcp_strategy_requires_endpoint_or_command -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/cook_agent/retrieval/base.py src/cook_agent/retrieval/mcp_strategy.py tests/retrieval/test_mcp_integration.py
git commit -m "feat: add mcp retrieval strategy"
```

### Task 6: Implement Retrieval Service And Fallback Orchestration

**Files:**
- Create: `src/cook_agent/retrieval/service.py`
- Create: `src/cook_agent/retrieval/__init__.py`
- Create: `tests/retrieval/test_service.py`

- [ ] **Step 1: Write the failing fallback service tests**

```python
import pytest

from cook_agent.models import RetrievedRecipe
from cook_agent.retrieval.service import RetrievalService


class FailingStrategy:
    name = "Schema"

    async def retrieve(self, query):
        raise RuntimeError("boom")


class SuccessStrategy:
    name = "Bing"

    async def retrieve(self, query):
        return [
            RetrievedRecipe(
                source_query=query,
                source_strategy="Bing",
                title="番茄炒蛋",
                source_url="https://example.com/tomato-egg",
                instructions_or_snippet="先炒蛋再炒番茄",
            )
        ]


@pytest.mark.asyncio
async def test_retrieval_service_falls_back_to_next_strategy():
    service = RetrievalService([FailingStrategy(), SuccessStrategy()])
    result = await service.retrieve_with_fallback("番茄 鸡蛋 家常")
    assert result[0].source_strategy == "Bing"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/retrieval/test_service.py -v`
Expected: FAIL with missing service types

- [ ] **Step 3: Write minimal implementation**

Add fallback retrieval orchestration, query-level status reporting, duplicate filtering by title+link, and async batch retrieval with `asyncio.gather`.
Service rules:
- MCP is always the first strategy
- schema/bing/playwright are allowed to fail without blocking the run
- if duplicates are detected, continue trying later results to fill target count

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/retrieval/test_service.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cook_agent/retrieval/base.py src/cook_agent/retrieval/service.py src/cook_agent/retrieval/__init__.py tests/retrieval/test_service.py
git commit -m "feat: add retrieval fallback service"
```

### Task 7: Implement Schema Retrieval Strategy And Independent Smoke Test

**Files:**
- Create: `src/cook_agent/retrieval/schema_strategy.py`
- Create: `tests/retrieval/test_schema_integration.py`
- Modify: `tests/retrieval/test_service.py`

- [ ] **Step 1: Write the failing schema parsing test**

```python
from cook_agent.retrieval.schema_strategy import extract_recipe_from_ld_json


def test_extract_recipe_from_ld_json_reads_ingredients_and_steps():
    html = """
    <html><head>
      <script type="application/ld+json">
      {"@type":"Recipe","name":"土豆炖牛肉","recipeIngredient":["土豆 2个"],"recipeInstructions":["切块","炖煮"],"url":"https://example.com/recipe"}
      </script>
    </head><body></body></html>
    """
    recipe = extract_recipe_from_ld_json(html, "土豆 牛肉 家常")
    assert recipe.title == "土豆炖牛肉"
    assert recipe.source_url == "https://example.com/recipe"
    assert "切块" in recipe.instructions_or_snippet
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/retrieval/test_schema_integration.py::test_extract_recipe_from_ld_json_reads_ingredients_and_steps -v`
Expected: FAIL with missing parser

- [ ] **Step 3: Write minimal implementation**

Implement:
- vertical site candidate generation
- HTTP fetch
- ld+json extraction via regex or BeautifulSoup head parsing
- recipe standardization
- graceful failure when no recipe schema exists

- [ ] **Step 4: Add a real Schema smoke test entrypoint**

Expose a callable integration test or script that prints:
- query
- returned card title
- returned link
- whether ingredients and instructions were extracted

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/retrieval/test_schema_integration.py::test_extract_recipe_from_ld_json_reads_ingredients_and_steps -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/cook_agent/retrieval/schema_strategy.py tests/retrieval/test_schema_integration.py tests/retrieval/test_service.py
git commit -m "feat: add schema retrieval strategy"
```

### Task 8: Add Bing And Playwright Strategy Stubs With Independent Smoke Tests

**Files:**
- Create: `src/cook_agent/retrieval/bing_strategy.py`
- Create: `src/cook_agent/retrieval/playwright_strategy.py`
- Create: `tests/retrieval/test_bing_integration.py`
- Create: `tests/retrieval/test_playwright_integration.py`
- Modify: `tests/retrieval/test_service.py`

- [ ] **Step 1: Write the failing availability tests**

```python
from cook_agent.retrieval.bing_strategy import BingRecipeStrategy
from cook_agent.retrieval.playwright_strategy import CaptchaDetectedError


def test_bing_strategy_reports_unavailable_without_api_key():
    strategy = BingRecipeStrategy(api_key=None, endpoint=None)
    assert strategy.is_available() is False


def test_captcha_error_is_specialized_exception():
    assert issubclass(CaptchaDetectedError, RuntimeError)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/retrieval/test_bing_integration.py tests/retrieval/test_playwright_integration.py -v`
Expected: FAIL with missing classes

- [ ] **Step 3: Write minimal implementation**

Implement stubs and safe runtime behavior for:
- Bing API strategy with disabled-by-default behavior
- Playwright strategy with captcha fuse, random sleep helper, and feature flag gate

- [ ] **Step 4: Add real Bing and Playwright smoke test entrypoints**

Expose callable integration tests or scripts that print:
- query
- unavailable reason when disabled or missing credentials
- returned title/link/snippet for Bing when configured
- captcha fuse result or extracted card summary for Playwright when enabled

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/retrieval/test_bing_integration.py tests/retrieval/test_playwright_integration.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/cook_agent/retrieval/bing_strategy.py src/cook_agent/retrieval/playwright_strategy.py tests/retrieval/test_bing_integration.py tests/retrieval/test_playwright_integration.py tests/retrieval/test_service.py
git commit -m "feat: add optional fallback retrieval strategies"
```

### Task 9: Build Unified LLM Provider Layer

**Files:**
- Create: `src/cook_agent/llm/provider.py`
- Create: `src/cook_agent/llm/__init__.py`
- Modify: `tests/test_models.py`

- [ ] **Step 1: Write the failing provider tests**

```python
import pytest

from cook_agent.llm.provider import GeminiProvider


def test_gemini_provider_requires_api_key():
    with pytest.raises(ValueError):
        GeminiProvider(api_key="")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py::test_gemini_provider_requires_api_key -v`
Expected: FAIL with missing provider class

- [ ] **Step 3: Write minimal implementation**

Implement provider initialization, structured planning call contract, and stream generation contract. Use simple adapter interfaces so planner and chef stay provider-agnostic.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py::test_gemini_provider_requires_api_key -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cook_agent/llm/provider.py src/cook_agent/llm/__init__.py tests/test_models.py
git commit -m "feat: add llm provider abstraction"
```

### Task 10: Implement Node 1 Planner And Node 3 Chef Services

**Files:**
- Create: `src/cook_agent/llm/planner.py`
- Create: `src/cook_agent/llm/chef.py`
- Modify: `tests/test_prompts.py`

- [ ] **Step 1: Write the failing service tests**

```python
import pytest

from cook_agent.llm.planner import PlannerService


class FakeProvider:
    async def generate_structured(self, **kwargs):
        return kwargs["response_model"](
            available_ingredients=[],
            global_requests="两菜一汤",
            search_queries=["土豆 茄子 少油"],
        )


@pytest.mark.asyncio
async def test_planner_service_returns_constraints():
    service = PlannerService(FakeProvider())
    result = await service.plan("三个土豆，做两菜一汤")
    assert result.global_requests == "两菜一汤"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prompts.py -v`
Expected: FAIL with missing planner or chef service

- [ ] **Step 3: Write minimal implementation**

Implement planner and chef services that:
- inject detailed prompts
- call provider interfaces
- return structured data or async text chunks
- ensure Node 1 expands to 4-8 search queries with dish-guessing coverage
- ensure Node 1 mixes ingredient combinations, guessed dish names, and macro meal-scene query generation
- include prompt support for `flavor_preferences`
- allow Node 3 to emit a final optional structured `FinalMealPlan` payload after Markdown streaming

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_prompts.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cook_agent/llm/planner.py src/cook_agent/llm/chef.py tests/test_prompts.py
git commit -m "feat: add planner and chef services"
```

### Task 11: Implement Agent Orchestration And SSE Event Stream

**Files:**
- Create: `src/cook_agent/agent.py`
- Create: `tests/test_agent_stream.py`

- [ ] **Step 1: Write the failing orchestration test**

```python
import pytest

from cook_agent.agent import process_agent_stream


class FakePlanner:
    async def plan(self, user_input):
        from cook_agent.models import UserMenuConstraints
        return UserMenuConstraints(
            available_ingredients=[],
            global_requests="两菜一汤",
            search_queries=["土豆 茄子 少油"],
        )


class FakeRetrieval:
    async def batch_retrieve(self, queries):
        from cook_agent.models import RetrievedRecipe
        return (
            [RetrievedRecipe(source_query=queries[0], source_strategy="Schema", title="地三鲜", source_url="https://example.com/dsx", instructions_or_snippet="少油版")],
            [{"query": queries[0], "status": "success"}],
        )


class FakeChef:
    async def stream_meal_plan(self, **kwargs):
        for chunk in ["第1段", "第2段"]:
            yield chunk


@pytest.mark.asyncio
async def test_process_agent_stream_emits_events_in_order():
    events = []
    async for event in process_agent_stream(
        "三个土豆",
        planner=FakePlanner(),
        retrieval_service=FakeRetrieval(),
        chef=FakeChef(),
    ):
        events.append(event["event"])
    assert events[:3] == ["planning_done", "retrieval_update", "debug_context"]
    assert events[-1] == "done"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_agent_stream.py -v`
Expected: FAIL with missing agent orchestrator

- [ ] **Step 3: Write minimal implementation**

Implement async generator orchestration, event payload assembly, query updates, debug context emission, recipe chunk streaming, and final done event.
Ensure `retrieval_update` payload can carry:
- query
- strategy
- status
- title
- url
- content snippet/body
- duplicate skipped flag
- fallback attempts summary
Ensure Node 3 event flow supports:
- `recipe_stream` for Markdown chunks
- optional `final_structured` for `FinalMealPlan` JSON

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_agent_stream.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cook_agent/agent.py tests/test_agent_stream.py
git commit -m "feat: add streaming agent orchestration"
```

### Task 12: Add FastAPI App And SSE Endpoints

**Files:**
- Create: `src/cook_agent/main.py`
- Create: `tests/test_main_api.py`

- [ ] **Step 1: Write the failing API test**

```python
from fastapi.testclient import TestClient

from cook_agent.main import app


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_main_api.py::test_health_endpoint -v`
Expected: FAIL with missing FastAPI app

- [ ] **Step 3: Write minimal implementation**

Implement:
- health endpoint
- `/api/v1/stream_meal_plan`
- chain test endpoints for schema, mcp, bing, and playwright
- SSE wrapper with `EventSourceResponse`
- an MCP-specific test endpoint that proves whether content body is retrievable
- SSE serialization that can emit `recipe_stream`, `final_structured`, and terminal `done`

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_main_api.py::test_health_endpoint -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cook_agent/main.py tests/test_main_api.py
git commit -m "feat: add fastapi sse endpoints"
```

### Task 13: Build Streamlit Frontend For Full Process Visibility

**Files:**
- Create: `app.py`
- Modify: `tests/test_main_api.py`

- [ ] **Step 1: Write the failing frontend helper test**

```python
from app import parse_sse_line


def test_parse_sse_line_extracts_json_payload():
    raw = 'data: {"event":"recipe_stream","data":{"chunk":"你好"}}'
    payload = parse_sse_line(raw)
    assert payload["event"] == "recipe_stream"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_main_api.py::test_parse_sse_line_extracts_json_payload -v`
Expected: FAIL with missing helper

- [ ] **Step 3: Write minimal implementation**

Implement Streamlit UI with:
- input box and submit action
- session history
- status panels for Node 1, Node 2, Node 3 context
- keyword list visibility for Node 1
- link rendering for card titles
- retrieved card body/content rendering
- duplicate-card skip visibility
- final model input record visibility
- streamed final output using `st.write_stream()`
- primary output area shows streamed Markdown meal plan
- optional structured result is shown in a separate expandable debug section

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_main_api.py::test_parse_sse_line_extracts_json_payload -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app.py tests/test_main_api.py
git commit -m "feat: add streamlit debug frontend"
```

### Task 14: Verification Pass And Developer Runbook

**Files:**
- Modify: `requirements.txt`
- Modify: `.env.example`

- [ ] **Step 1: Run targeted test suite**

Run: `pytest tests/test_models.py tests/test_prompts.py tests/retrieval/test_utils.py tests/retrieval/test_service.py tests/retrieval/test_mcp_integration.py tests/retrieval/test_schema_integration.py tests/retrieval/test_bing_integration.py tests/retrieval/test_playwright_integration.py tests/test_agent_stream.py tests/test_main_api.py -v`
Expected: PASS

- [ ] **Step 2: Run a lightweight import smoke check**

Run: `python -c "from cook_agent.main import app; print(app.title)"`
Expected: print FastAPI app title without traceback

- [ ] **Step 3: Run local backend smoke test**

Run: `uvicorn cook_agent.main:app --app-dir src --reload`
Expected: backend starts and exposes `/health`

- [ ] **Step 4: Run real MCP chain smoke test**

Run: `python -m cook_agent.retrieval.mcp_strategy --query "土豆 茄子 少油"`
Expected: prints at least one MCP result with title and link, and clearly indicates whether body content was fetched

- [ ] **Step 5: Run real Schema chain smoke test**

Run: `python -m cook_agent.retrieval.schema_strategy --query "土豆 茄子 少油"`
Expected: prints title, link, and whether ingredient/instruction fields were extracted

- [ ] **Step 6: Run real Bing chain smoke test**

Run: `python -m cook_agent.retrieval.bing_strategy --query "土豆 茄子 少油"`
Expected: prints unavailable reason when API key is missing, or title/link/snippet when configured

- [ ] **Step 7: Run real Playwright chain smoke test**

Run: `python -m cook_agent.retrieval.playwright_strategy --query "土豆 茄子 少油"`
Expected: prints disabled reason, captcha fuse result, or extracted card summary depending on config

- [ ] **Step 8: Run local frontend smoke test**

Run: `streamlit run app.py`
Expected: frontend opens and can connect to backend SSE endpoint

- [ ] **Step 9: Commit**

```bash
git add requirements.txt .env.example
git commit -m "chore: verify cook agent mvp locally"
```
