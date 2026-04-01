from pydantic import Field, PositiveInt, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = Field(default="gemini", validation_alias="LLM_PROVIDER")
    gemini_api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")
    model_reasoning_effort: str | None = Field(
        default=None, validation_alias="MODEL_REASONING_EFFORT"
    )
    disable_response_storage: bool = Field(
        default=False, validation_alias="DISABLE_RESPONSE_STORAGE"
    )
    model_planner: str | None = Field(default=None, validation_alias="MODEL_PLANNER")
    model_chef: str | None = Field(default=None, validation_alias="MODEL_CHEF")
    mcp_base_url: str | None = Field(default=None, validation_alias="MCP_BASE_URL")
    bing_search_api_key: str | None = Field(default=None, validation_alias="BING_SEARCH_API_KEY")
    bing_search_endpoint: str | None = Field(default=None, validation_alias="BING_SEARCH_ENDPOINT")
    enable_playwright_fallback: bool = Field(
        default=False, validation_alias="ENABLE_PLAYWRIGHT_FALLBACK"
    )
    playwright_headless: bool = Field(default=True, validation_alias="PLAYWRIGHT_HEADLESS")
    xhs_cookie: str | None = Field(default=None, validation_alias="XHS_COOKIE")
    xcf_cookie: str | None = Field(default=None, validation_alias="XCF_COOKIE")
    request_timeout_seconds: PositiveInt = Field(
        default=30, validation_alias="REQUEST_TIMEOUT_SECONDS"
    )

    @field_validator(
        "llm_provider",
        "gemini_api_key",
        "openai_api_key",
        "openai_base_url",
        "model_reasoning_effort",
        "model_planner",
        "model_chef",
        "mcp_base_url",
        "bing_search_api_key",
        "bing_search_endpoint",
        "xhs_cookie",
        "xcf_cookie",
        mode="before",
    )
    @classmethod
    def empty_strings_become_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value
