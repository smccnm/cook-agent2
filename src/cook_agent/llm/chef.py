from __future__ import annotations

from collections.abc import AsyncIterator

from pydantic import BaseModel

from cook_agent.models import FinalMealPlan
from cook_agent.prompts import build_node3_prompt


class ChefService:
    def __init__(
        self,
        provider,
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._temperature = temperature
        self.last_final_structured: FinalMealPlan | None = None

    def _capture_final_structured(self, item: object) -> None:
        if isinstance(item, FinalMealPlan):
            self.last_final_structured = item
            return

        if isinstance(item, dict):
            payload = item.get("final_meal_plan") or item.get("final_structured")
            if payload is not None:
                self.last_final_structured = FinalMealPlan.model_validate(payload)
            return

        payload = getattr(item, "final_meal_plan", None) or getattr(item, "final_structured", None)
        if payload is not None:
            self.last_final_structured = FinalMealPlan.model_validate(payload)
            return

        if isinstance(item, BaseModel) and item.__class__.__name__ == "FinalStructuredEventPayload":
            payload = getattr(item, "final_meal_plan", None)
            if payload is not None:
                self.last_final_structured = FinalMealPlan.model_validate(payload)

    async def stream_meal_plan(
        self,
        *,
        user_input: str,
        servings: int,
        global_requests: str,
        reference_cards: list[str],
        inventory_audit: str,
    ) -> AsyncIterator[str]:
        self.last_final_structured = None
        system_instruction = build_node3_prompt(
            user_input=user_input,
            servings=servings,
            global_requests=global_requests,
            reference_cards=reference_cards,
            inventory_audit=inventory_audit,
        )

        async for chunk in self._provider.stream(
            prompt=user_input,
            model=self._model,
            temperature=self._temperature,
            system_instruction=system_instruction,
        ):
            if isinstance(chunk, str):
                yield chunk
                continue

            self._capture_final_structured(chunk)

            text = getattr(chunk, "text", None)
            if isinstance(text, str) and text:
                yield text
