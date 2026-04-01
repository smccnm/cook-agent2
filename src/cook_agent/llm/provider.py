from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
import re
from typing import Any, TypeVar

from google import genai
from openai import OpenAI
from pydantic import BaseModel


ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)
_STREAM_END = object()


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
            response = await asyncio.to_thread(
                self._client.models.generate_content,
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
            response = await asyncio.to_thread(
                self._client.models.generate_content,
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
        iterator = await asyncio.to_thread(
            self._client.models.generate_content_stream,
            model=model or self._default_model,
            contents=prompt,
            config=config,
        )
        while True:
            chunk = await asyncio.to_thread(_next_or_sentinel, iterator)
            if chunk is _STREAM_END:
                break
            text = getattr(chunk, "text", None)
            if text:
                yield text


class OpenAIProvider(LLMProvider):
    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str | None = None,
        model: str = "gpt-5.4",
        reasoning_effort: str | None = None,
        store: bool | None = None,
        client: Any | None = None,
    ) -> None:
        normalized_key = api_key.strip() if isinstance(api_key, str) else None
        if not normalized_key:
            raise ValueError("api_key is required")

        normalized_base_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
        self._default_model = model
        self._reasoning_effort = reasoning_effort.strip() if isinstance(reasoning_effort, str) and reasoning_effort.strip() else None
        self._store = store
        self._client = client or OpenAI(api_key=normalized_key, base_url=normalized_base_url)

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
        json_instruction = (
            "\n\nReturn only valid JSON that matches the requested schema. "
            "Do not include markdown fences or any explanatory text."
        )
        response = await asyncio.to_thread(
            self._client.responses.create,
            model=model or self._default_model,
            input=prompt,
            **self._response_kwargs(
                system_instruction=(system_instruction or "") + json_instruction,
                temperature=temperature,
                **kwargs,
            ),
        )
        text = getattr(response, "output_text", None)
        if text:
            return response_model.model_validate_json(_extract_json_object(text))
        raise ValueError("OpenAI response did not include structured content")

    async def stream(
        self,
        *,
        prompt: str,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        stream = await asyncio.to_thread(
            self._client.responses.create,
            model=model or self._default_model,
            input=prompt,
            **self._response_kwargs(
                system_instruction=system_instruction,
                temperature=temperature,
                stream=True,
                **kwargs,
            ),
        )
        while True:
            event = await asyncio.to_thread(_next_or_sentinel, stream)
            if event is _STREAM_END:
                break
            if getattr(event, "type", None) != "response.output_text.delta":
                continue
            delta = getattr(event, "delta", None)
            if delta:
                yield delta

    def _response_kwargs(
        self,
        *,
        system_instruction: str | None,
        temperature: float | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if system_instruction:
            payload["instructions"] = system_instruction
        if temperature is not None:
            payload["temperature"] = temperature
        if self._reasoning_effort:
            payload["reasoning"] = {"effort": self._reasoning_effort}
        if self._store is not None:
            payload["store"] = self._store
        payload.update({key: value for key, value in kwargs.items() if value is not None})
        return payload


def _is_schema_compatibility_error(exc: Exception) -> bool:
    message = str(exc).casefold()
    markers = (
        "validation error for schema",
        "extra inputs are not permitted",
        "response_schema",
        "exclusiveminimum",
    )
    return any(marker in message for marker in markers)


def _extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            stripped = "\n".join(lines[1:-1]).strip()

    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]

    raise ValueError("OpenAI response did not contain a JSON object")


def _next_or_sentinel(iterator):
    try:
        return next(iterator)
    except StopIteration:
        return _STREAM_END


class MockProvider(LLMProvider):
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
        payload = {
            "available_ingredients": _extract_ingredients(prompt),
            "allergies_and_dislikes": _extract_preferences(prompt, ("不吃", "不要", "过敏", "讨厌")),
            "flavor_preferences": _extract_preferences(prompt, ("清淡", "减脂", "少油", "微辣", "不辣", "下饭")),
            "portion_size": _extract_servings(prompt),
            "global_requests": _extract_global_request(prompt),
            "search_queries": _build_mock_queries(prompt),
        }
        return response_model.model_validate(payload)

    async def stream(
        self,
        *,
        prompt: str,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        ingredient_names = [item["name"] for item in _extract_ingredients(prompt)]
        ingredient_text = "、".join(ingredient_names[:4]) if ingredient_names else "现有食材"
        sections = [
            "# 本地演示菜单\n\n",
            f"## 统筹思路\n围绕{ingredient_text}做一套家常套餐，优先消耗库存并保持步骤简单。\n\n",
            "## 菜单安排\n1. 主菜：快炒双拼，先处理耐炒食材，再补入调味。\n2. 配菜：清爽快手菜，控制油量和盐量。\n3. 汤品：用边角料做轻汤，提高食材利用率。\n\n",
            "## 烹饪步骤\n1. 所有主料切配备用，易熟食材后下锅。\n2. 先炒香基础调味，再按耐熟程度分批翻炒。\n3. 留出一部分食材煮汤，出锅前再校准咸淡。\n\n",
            "## 备注\n当前为本地 mock 输出，用于前端联调和 SSE 演示；切回 Gemini 后会输出真实模型结果。\n",
        ]
        for chunk in sections:
            yield chunk


def _extract_servings(prompt: str) -> int:
    match = re.search(r"(\d+)\s*人", prompt)
    if match:
        return max(1, int(match.group(1)))
    return 1


def _extract_global_request(prompt: str) -> str:
    match = re.search(r"([一二两三四五六七八九\d]+菜[一二两三四五六七八九\d]*汤?)", prompt)
    if match:
        return match.group(1)
    if "晚饭" in prompt or "晚上" in prompt:
        return "适合晚餐的家常套餐"
    return "做一套均衡家常套餐"


def _extract_ingredients(prompt: str) -> list[dict[str, str]]:
    patterns = [
        r"(?P<quantity>\d+\s*(?:个|斤|克|g|kg|ml|毫升|袋|盒|块|根|把|颗|只))\s*(?P<name>[\u4e00-\u9fa5A-Za-z]{1,12})",
        r"(?P<name>[\u4e00-\u9fa5A-Za-z]{1,12})\s*(?P<quantity>\d+\s*(?:个|斤|克|g|kg|ml|毫升|袋|盒|块|根|把|颗|只))",
    ]
    results: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pattern in patterns:
        for match in re.finditer(pattern, prompt):
            name = match.group("name").strip("，。,. ")
            quantity = match.group("quantity").replace(" ", "")
            pair = (name, quantity)
            if pair in seen:
                continue
            seen.add(pair)
            results.append({"name": name, "quantity": quantity})
    if results:
        return results

    fallback_names = ["土豆", "番茄", "鸡蛋", "豆腐", "青椒", "茄子", "五花肉"]
    for name in fallback_names:
        if name in prompt:
            results.append({"name": name, "quantity": "适量"})
    return results[:6]


def _extract_preferences(prompt: str, markers: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for marker in markers:
        if marker in prompt and marker not in found:
            found.append(marker)
    return found


def _build_mock_queries(prompt: str) -> list[str]:
    ingredients = [item["name"] for item in _extract_ingredients(prompt)]
    preferences = _extract_preferences(prompt, ("清淡", "减脂", "少油", "微辣", "不辣", "下饭"))
    suffix = " ".join(preferences[:2]).strip()

    queries: list[str] = []
    if len(ingredients) >= 2:
        queries.append(f"{ingredients[0]} {ingredients[1]} 家常做法 {suffix}".strip())
        queries.append(f"{ingredients[0]} {ingredients[1]} 经典菜 少油".strip())
    if len(ingredients) >= 3:
        queries.append(f"{ingredients[0]} {ingredients[1]} {ingredients[2]} 搭配做法".strip())
    if ingredients:
        queries.append(f"{ingredients[0]} 快手菜 {suffix}".strip())
        queries.append(f"{ingredients[0]} 汤 做法 清淡".strip())
    if not queries:
        queries = ["家常菜 快手 清淡", "两菜一汤 家常做法", "减脂 家常菜 搭配"]

    deduped: list[str] = []
    seen: set[str] = set()
    for query in queries:
        normalized = " ".join(query.split())
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduped.append(normalized)
    return deduped[:5]
