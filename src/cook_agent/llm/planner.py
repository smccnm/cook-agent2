from __future__ import annotations

import asyncio
import re

from cook_agent.models import UserMenuConstraints
from cook_agent.prompts import NODE1_SYSTEM_PROMPT


class PlannerService:
    def __init__(
        self,
        provider,
        *,
        model: str | None = None,
        temperature: float | None = None,
        system_instruction: str = NODE1_SYSTEM_PROMPT,
        timeout_seconds: float = 20.0,
    ) -> None:
        self._provider = provider
        self._model = model
        self._temperature = temperature
        self._system_instruction = system_instruction
        self._timeout_seconds = timeout_seconds

    async def plan(self, user_input: str) -> UserMenuConstraints:
        try:
            return await asyncio.wait_for(
                self._provider.generate_structured(
                    prompt=user_input,
                    response_model=UserMenuConstraints,
                    model=self._model,
                    system_instruction=self._system_instruction,
                    temperature=self._temperature,
                ),
                timeout=self._timeout_seconds,
            )
        except Exception:
            return _build_local_constraints(user_input)


def _build_local_constraints(user_input: str) -> UserMenuConstraints:
    ingredients = _extract_ingredients(user_input)
    allergies = _extract_markers(user_input, ("过敏", "不吃", "不要", "讨厌"))
    flavors = _extract_markers(user_input, ("清淡", "减脂", "少油", "不辣", "微辣", "下饭"))
    portion_size = _extract_portion_size(user_input)
    global_requests = _extract_global_request(user_input)
    search_queries = _build_queries(ingredients, flavors, global_requests)

    return UserMenuConstraints(
        available_ingredients=ingredients,
        allergies_and_dislikes=allergies,
        flavor_preferences=flavors,
        portion_size=portion_size,
        global_requests=global_requests,
        search_queries=search_queries,
    )


def _extract_ingredients(user_input: str):
    from cook_agent.models import IngredientItem

    units = r"(个|斤|克|g|kg|ml|毫升|袋|盒|块|根|把|颗|只)"
    patterns = (
        rf"(?P<quantity>\d+\s*{units})\s*(?P<name>[\u4e00-\u9fa5A-Za-z]{{1,12}})",
        rf"(?P<name>[\u4e00-\u9fa5A-Za-z]{{1,12}})\s*(?P<quantity>\d+\s*{units})",
    )
    results = []
    seen = set()
    for pattern in patterns:
        for match in re.finditer(pattern, user_input):
            name = match.group("name").strip("，。,. ")
            quantity = re.sub(r"\s+", "", match.group("quantity"))
            key = (name, quantity)
            if key in seen:
                continue
            seen.add(key)
            results.append(IngredientItem(name=name, quantity=quantity))

    if results:
        return results

    fallback_names = ("土豆", "番茄", "鸡蛋", "豆腐", "青椒", "茄子", "五花肉")
    for name in fallback_names:
        if name in user_input:
            results.append(IngredientItem(name=name, quantity="适量"))
    return results[:6]


def _extract_markers(user_input: str, markers: tuple[str, ...]) -> list[str]:
    found = []
    for marker in markers:
        if marker in user_input and marker not in found:
            found.append(marker)
    return found


def _extract_portion_size(user_input: str) -> int:
    match = re.search(r"(\d+)\s*人", user_input)
    if match:
        return max(1, int(match.group(1)))
    return 1


def _extract_global_request(user_input: str) -> str:
    match = re.search(r"([一二两三四五六七八九十\d]+菜[一二两三四五六七八九十\d]*汤?)", user_input)
    if match:
        return match.group(1)
    if "晚饭" in user_input or "晚上" in user_input:
        return "适合晚餐的家常套餐"
    return "做一套均衡家常套餐"


def _build_queries(ingredients, flavors: list[str], global_requests: str) -> list[str]:
    names = [item.name for item in ingredients]
    suffix = " ".join(flavors[:2]).strip()
    queries: list[str] = []

    if len(names) >= 2:
        queries.append(f"{names[0]} {names[1]} 家常做法 {suffix}".strip())
        queries.append(f"{names[0]} {names[1]} 经典菜 少油".strip())
    if len(names) >= 3:
        queries.append(f"{names[0]} {names[1]} {names[2]} 搭配做法".strip())
        queries.append(f"{names[0]} {names[2]} 快手菜 {suffix}".strip())
    if names:
        queries.append(f"{names[0]} 汤 做法 清淡".strip())
    if global_requests:
        queries.append(f"{global_requests} 家常菜 {suffix}".strip())
    if not queries:
        queries = ["家常菜 快手 清淡", "两菜一汤 家常做法", "减脂 家常菜 搭配", "清淡 晚餐 快手菜"]

    deduped = []
    seen = set()
    for query in queries:
        normalized = " ".join(query.split())
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduped.append(normalized)
    while len(deduped) < 4:
        deduped.append(["家常菜 快手 清淡", "两菜一汤 家常做法", "减脂 家常菜 搭配", "清淡 晚餐 快手菜"][len(deduped)])
    return deduped[:8]
