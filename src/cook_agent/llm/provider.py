from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, TypeVar

from google import genai
from pydantic import BaseModel


ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


class LLMProvider(ABC):
    @abstractmethod
    async def generate_structured(
        self,
        *,
        prompt: str,
        response_model: type[ResponseModelT],
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> ResponseModelT:
        raise NotImplementedError

    @abstractmethod
    async def stream(
        self,
        *,
        prompt: str,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        raise NotImplementedError


class GeminiProvider(LLMProvider):
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-2.0-flash",
        client: Any | None = None,
    ) -> None:
        normalized_key = api_key.strip() if isinstance(api_key, str) else None
        if not normalized_key:
            raise ValueError("api_key is required")

        self._default_model = model
        self._client = client or genai.Client(api_key=normalized_key)

    async def generate_structured(
        self,
        *,
        prompt: str,
        response_model: type[ResponseModelT],
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> ResponseModelT:
        config_kwargs = {
            "response_mime_type": "application/json",
            "system_instruction": system_instruction,
            "temperature": temperature,
            **kwargs,
        }
        response = None
        try:
            response = self._client.models.generate_content(
                model=model or self._default_model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    response_schema=response_model,
                    **config_kwargs,
                ),
            )
        except Exception as exc:
            if not _is_schema_compatibility_error(exc):
                raise
            response = self._client.models.generate_content(
                model=model or self._default_model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(**config_kwargs),
            )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_model):
            return parsed
        if parsed is not None:
            return response_model.model_validate(parsed)
        text = getattr(response, "text", None)
        if text:
            return response_model.model_validate_json(text)
        raise ValueError("Gemini response did not include structured content")

    async def stream(
        self,
        *,
        prompt: str,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        config = genai.types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            **kwargs,
        )
        for chunk in self._client.models.generate_content_stream(
            model=model or self._default_model,
            contents=prompt,
            config=config,
        ):
            text = getattr(chunk, "text", None)
            if text:
                yield text


def _is_schema_compatibility_error(exc: Exception) -> bool:
    message = str(exc).casefold()
    markers = (
        "validation error for schema",
        "extra inputs are not permitted",
        "response_schema",
        "exclusiveminimum",
    )
    return any(marker in message for marker in markers)
