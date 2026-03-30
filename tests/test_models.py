from cook_agent.config import Settings


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.request_timeout_seconds > 0
    assert settings.enable_playwright_fallback is False


def test_settings_parses_env_aliases_and_blank_strings(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("MODEL_PLANNER", "gemini-2.0-flash")
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "45")

    settings = Settings(_env_file=None)

    assert settings.gemini_api_key is None
    assert settings.openai_api_key == "openai-key"
    assert settings.openai_base_url is None
    assert settings.model_planner == "gemini-2.0-flash"
    assert settings.request_timeout_seconds == 45
