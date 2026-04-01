import pytest
from pydantic import BaseModel, ValidationError

from cook_agent.models import (
    DebugContextEventPayload,
    DoneEventPayload,
    ErrorEventPayload,
    FinalMealPlan,
    FinalStructuredEventPayload,
    IngredientItem,
    NodeDebugContext,
    PlanningDoneEventPayload,
    RecipeStreamEventPayload,
    RetrievedCardView,
    RetrievedRecipe,
    RetrievalUpdateEventPayload,
    UserMenuConstraints,
)
from cook_agent.config import Settings
from cook_agent.llm.provider import GeminiProvider, LLMProvider, MockProvider, OpenAIProvider


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "gemini"
    assert settings.request_timeout_seconds > 0
    assert settings.enable_playwright_fallback is False


def test_settings_parses_env_aliases_and_blank_strings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("MODEL_PLANNER", "gemini-2.0-flash")
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "45")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "mock"
    assert settings.gemini_api_key is None
    assert settings.openai_api_key == "openai-key"
    assert settings.openai_base_url is None
    assert settings.model_planner == "gemini-2.0-flash"
    assert settings.request_timeout_seconds == 45


def test_settings_parse_openai_runtime_options(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com")
    monkeypatch.setenv("MODEL_REASONING_EFFORT", "xhigh")
    monkeypatch.setenv("DISABLE_RESPONSE_STORAGE", "true")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "openai"
    assert settings.openai_api_key == "sk-test"
    assert settings.openai_base_url == "https://example.com"
    assert settings.model_reasoning_effort == "xhigh"
    assert settings.disable_response_storage is True


def test_user_menu_constraints_include_flavor_preferences():
    constraints = UserMenuConstraints(
        available_ingredients=[IngredientItem(name="土豆", quantity="3个")],
        allergies_and_dislikes=["花生"],
        flavor_preferences=["清淡", "少油"],
        global_requests="两菜一汤",
        search_queries=["土豆 番茄 清淡 做法"],
    )

    assert constraints.portion_size == 1
    assert constraints.flavor_preferences == ["清淡", "少油"]
    assert constraints.available_ingredients[0].name == "土豆"


def test_retrieved_recipe_and_card_view_keep_source_url():
    recipe = RetrievedRecipe(
        source_query="土豆 番茄 做法",
        source_strategy="Schema",
        title="番茄土豆片",
        source_url="https://example.com/recipe",
        instructions_or_snippet="先切片再翻炒。",
    )
    card = RetrievedCardView(
        title="番茄土豆片",
        source_url="https://example.com/recipe",
        snippet="家常做法",
    )

    assert str(recipe.source_url) == "https://example.com/recipe"
    assert str(card.source_url) == "https://example.com/recipe"


def test_debug_context_and_final_meal_plan_include_core_fields():
    card = RetrievedCardView(
        title="番茄土豆片",
        source_url="https://example.com/recipe",
        snippet="家常做法",
    )
    context = NodeDebugContext(
        user_input="土豆 番茄 做法",
        retrieved_cards=[card],
        planner_summary="清淡家常菜",
    )
    plan = FinalMealPlan(
        plan_summary="两菜一汤",
        recipes=[
            RetrievedRecipe(
                source_query="土豆 番茄 做法",
                source_strategy="Schema",
                title="番茄土豆片",
                source_url="https://example.com/recipe",
                instructions_or_snippet="先切片再翻炒。",
            )
        ],
        inventory_audit=["土豆足够", "番茄需要补充"],
        servings=2,
    )

    assert context.retrieved_cards[0].title == "番茄土豆片"
    assert plan.plan_summary == "两菜一汤"
    assert plan.inventory_audit == ["土豆足够", "番茄需要补充"]
    assert plan.servings == 2


def test_sse_event_payload_models_expose_expected_data():
    constraints = UserMenuConstraints(
        available_ingredients=[],
        allergies_and_dislikes=[],
        flavor_preferences=["清淡"],
        global_requests="两菜一汤",
        search_queries=["土豆 番茄 做法"],
    )
    debug_context = NodeDebugContext(
        user_input="土豆 番茄 做法",
        retrieved_cards=[],
        planner_summary="清淡家常菜",
    )
    final_plan = FinalMealPlan(
        plan_summary="两菜一汤",
        recipes=[],
        inventory_audit=[],
        servings=2,
    )

    planning = PlanningDoneEventPayload(constraints=constraints)
    retrieval = RetrievalUpdateEventPayload(
        query="土豆 番茄 做法",
        strategy="Schema",
        status="success",
        title="番茄土豆片",
        source_url="https://example.com/recipe",
        snippet="家常做法",
    )
    debug = DebugContextEventPayload(context=debug_context)
    stream = RecipeStreamEventPayload(chunk="### 两菜一汤")
    final = FinalStructuredEventPayload(final_meal_plan=final_plan)
    error = ErrorEventPayload(message="boom")
    done = DoneEventPayload()

    assert planning.constraints.flavor_preferences == ["清淡"]
    assert str(retrieval.source_url) == "https://example.com/recipe"
    assert debug.context.user_input == "土豆 番茄 做法"
    assert stream.chunk.startswith("###")
    assert final.final_meal_plan.servings == 2
    assert error.message == "boom"
    assert done.model_dump() == {}


def test_portion_size_and_servings_must_be_positive():
    with pytest.raises(ValidationError):
        UserMenuConstraints(portion_size=0)

    with pytest.raises(ValidationError):
        FinalMealPlan(plan_summary="两菜一汤", recipes=[], inventory_audit=[], servings=0)


def test_source_url_fields_reject_invalid_urls():
    with pytest.raises(ValidationError):
        RetrievedRecipe(
            source_query="土豆 番茄 做法",
            source_strategy="Schema",
            title="番茄土豆片",
            source_url="not-a-url",
            instructions_or_snippet="先切片再翻炒。",
        )

    with pytest.raises(ValidationError):
        RetrievedCardView(
            title="番茄土豆片",
            source_url="ftp://example.com/recipe",
            snippet="家常做法",
        )

    with pytest.raises(ValidationError):
        RetrievalUpdateEventPayload(
            query="土豆 番茄 做法",
            strategy="Schema",
            status="success",
            source_url="invalid-url",
        )


def test_retrieval_status_enum_rejects_unknown_values():
    with pytest.raises(ValidationError):
        RetrievalUpdateEventPayload(
            query="土豆 番茄 做法",
            strategy="Schema",
            status="maybe",
        )


def test_extra_fields_are_rejected_where_models_forbid_them():
    with pytest.raises(ValidationError):
        UserMenuConstraints(extra_field="nope")

    with pytest.raises(ValidationError):
        RetrievedRecipe(
            source_query="土豆 番茄 做法",
            source_strategy="Schema",
            title="番茄土豆片",
            source_url="https://example.com/recipe",
            instructions_or_snippet="先切片再翻炒。",
            extra_field="nope",
        )


class _FakeStructuredResponse:
    def __init__(self, parsed=None, text=None):
        self.parsed = parsed
        self.text = text


class _FakeStreamChunk:
    def __init__(self, text):
        self.text = text


class _FakeModelsClient:
    def __init__(self):
        self.generate_content_calls = []
        self.generate_content_stream_calls = []

    def generate_content(self, *, model, contents, config):
        self.generate_content_calls.append(
            {"model": model, "contents": contents, "config": config}
        )
        return _FakeStructuredResponse(parsed={"plan_summary": "ok", "count": 1})

    def generate_content_stream(self, *, model, contents, config):
        self.generate_content_stream_calls.append(
            {"model": model, "contents": contents, "config": config}
        )
        return iter([_FakeStreamChunk("one"), _FakeStreamChunk("two")])


class _FallbackFakeModelsClient(_FakeModelsClient):
    def __init__(self):
        super().__init__()
        self._first_call = True

    def generate_content(self, *, model, contents, config):
        self.generate_content_calls.append(
            {"model": model, "contents": contents, "config": config}
        )
        if self._first_call:
            self._first_call = False
            raise ValueError(
                "1 validation error for Schema properties.portion_size.exclusiveMinimum "
                "Extra inputs are not permitted"
            )
        return _FakeStructuredResponse(text='{"plan_summary":"fallback","count":2}')


class _FakeClient:
    def __init__(self):
        self.models = _FakeModelsClient()


class _FakeOpenAIResponses:
    def __init__(self):
        self.parse_calls = []
        self.stream_calls = []

    def parse(self, **kwargs):
        self.parse_calls.append(kwargs)

        class _Response:
            output_parsed = {"plan_summary": "openai-ok", "count": 3}
            output_text = '{"plan_summary":"openai-ok","count":3}'

        return _Response()

    def stream(self, **kwargs):
        self.stream_calls.append(kwargs)

        class _Event:
            def __init__(self, event_type, delta=None):
                self.type = event_type
                self.delta = delta

        class _Stream:
            def __enter__(self_inner):
                return iter(
                    [
                        _Event("response.created"),
                        _Event("response.output_text.delta", "alpha"),
                        _Event("response.output_text.delta", "beta"),
                    ]
                )

            def __exit__(self_inner, exc_type, exc, tb):
                return False

        return _Stream()


class _FakeOpenAIClient:
    def __init__(self):
        self.responses = _FakeOpenAIResponses()


class _DemoPlanModel(BaseModel):
    plan_summary: str
    count: int


def test_llm_provider_exposes_structured_and_stream_contracts():
    assert hasattr(LLMProvider, "generate_structured")
    assert hasattr(LLMProvider, "stream")


def test_gemini_provider_requires_api_key():
    with pytest.raises(ValueError):
        GeminiProvider(api_key="")


def test_openai_provider_requires_api_key():
    with pytest.raises(ValueError):
        OpenAIProvider(api_key="")


@pytest.mark.asyncio
async def test_gemini_provider_generate_structured_uses_response_schema():
    fake_client = _FakeClient()
    provider = GeminiProvider(api_key="test-key", client=fake_client)

    result = await provider.generate_structured(
        prompt="plan this",
        response_model=_DemoPlanModel,
        model="gemini-test",
    )

    assert result.plan_summary == "ok"
    assert result.count == 1
    call = fake_client.models.generate_content_calls[0]
    assert call["model"] == "gemini-test"
    assert call["contents"] == "plan this"
    assert call["config"].response_schema is _DemoPlanModel


@pytest.mark.asyncio
async def test_gemini_provider_stream_yields_text_chunks():
    fake_client = _FakeClient()
    provider = GeminiProvider(api_key="test-key", client=fake_client)

    chunks = []
    async for chunk in provider.stream(prompt="stream this", model="gemini-stream"):
        chunks.append(chunk)

    assert chunks == ["one", "two"]
    call = fake_client.models.generate_content_stream_calls[0]
    assert call["model"] == "gemini-stream"
    assert call["contents"] == "stream this"


@pytest.mark.asyncio
async def test_gemini_provider_falls_back_when_response_schema_is_rejected():
    fake_client = _FakeClient()
    fake_client.models = _FallbackFakeModelsClient()
    provider = GeminiProvider(api_key="test-key", client=fake_client)

    result = await provider.generate_structured(
        prompt="plan this",
        response_model=_DemoPlanModel,
        model="gemini-test",
    )

    assert result.plan_summary == "fallback"
    assert result.count == 2
    assert len(fake_client.models.generate_content_calls) == 2


@pytest.mark.asyncio
async def test_mock_provider_generates_queries_and_stream_chunks():
    provider = MockProvider()

    result = await provider.generate_structured(
        prompt="我有3个土豆、2个番茄，做两菜一汤，想清淡少油，2人吃",
        response_model=UserMenuConstraints,
    )

    assert result.portion_size == 2
    assert result.global_requests
    assert "清淡" in result.flavor_preferences
    assert len(result.search_queries) >= 4

    chunks = []
    async for chunk in provider.stream(prompt="我有3个土豆和2个番茄"):
        chunks.append(chunk)

    assert chunks
    assert any("本地演示菜单" in chunk for chunk in chunks)
