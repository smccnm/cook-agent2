from __future__ import annotations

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
    ) -> None:
        self._provider = provider
        self._model = model
        self._temperature = temperature
        self._system_instruction = system_instruction

    async def plan(self, user_input: str) -> UserMenuConstraints:
        return await self._provider.generate_structured(
            prompt=user_input,
            response_model=UserMenuConstraints,
            model=self._model,
            system_instruction=self._system_instruction,
            temperature=self._temperature,
        )
