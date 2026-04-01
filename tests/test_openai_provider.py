import pytest
from pydantic import BaseModel

from cook_agent.config import Settings
from cook_agent.llm.provider import OpenAIProvider


class _DemoPlanModel(BaseModel):
    plan_summary: str
    count: int


class _FakeOpenAIResponses:
    def __init__(self):
        self.create_calls = []

    def create(self, **kwargs):
        self.create_calls.append(kwargs)

        if kwargs.get("stream"):
            class _Event:
                def __init__(self, event_type, delta=None):
                    self.type = event_type
                    self.delta = delta

            return iter(
                [
                    _Event("response.created"),
                    _Event("response.output_text.delta", "alpha"),
                    _Event("response.output_text.delta", "beta"),
                ]
            )

        class _Response:
            output_text = '```json\n{"plan_summary":"openai-ok","count":3}\n```'

        return _Response()


class _FakeOpenAIClient:
    def __init__(self):
        self.responses = _FakeOpenAIResponses()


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


def test_openai_provider_requires_api_key():
    with pytest.raises(ValueError):
        OpenAIProvider(api_key="")


@pytest.mark.asyncio
async def test_openai_provider_generate_structured_uses_responses_create():
    fake_client = _FakeOpenAIClient()
    provider = OpenAIProvider(
        api_key="sk-test",
        base_url="https://example.com",
        reasoning_effort="xhigh",
        store=False,
        client=fake_client,
    )

    result = await provider.generate_structured(
        prompt="plan this",
        response_model=_DemoPlanModel,
        model="gpt-5.4",
        system_instruction="be strict",
    )

    assert result.plan_summary == "openai-ok"
    assert result.count == 3
    call = fake_client.responses.create_calls[0]
    assert call["model"] == "gpt-5.4"
    assert call["input"] == "plan this"
    assert call["instructions"].startswith("be strict")
    assert "Return only valid JSON" in call["instructions"]
    assert call["reasoning"] == {"effort": "xhigh"}
    assert call["store"] is False


@pytest.mark.asyncio
async def test_openai_provider_stream_yields_text_deltas():
    fake_client = _FakeOpenAIClient()
    provider = OpenAIProvider(api_key="sk-test", client=fake_client)

    chunks = []
    async for chunk in provider.stream(prompt="stream this", model="gpt-5.4"):
        chunks.append(chunk)

    assert chunks == ["alpha", "beta"]
    call = fake_client.responses.create_calls[0]
    assert call["model"] == "gpt-5.4"
    assert call["input"] == "stream this"
    assert call["stream"] is True
