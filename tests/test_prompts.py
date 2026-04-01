import pytest

from cook_agent.models import FinalMealPlan, UserMenuConstraints
from cook_agent.prompts import NODE1_SYSTEM_PROMPT, build_node3_prompt


def test_node1_prompt_preserves_red_lines_expansion_and_detail():
    assert "Expand the request into 4-8 search_queries" in NODE1_SYSTEM_PROMPT
    assert "Guess likely dish names when the user's request is vague or ingredient-driven." in (
        NODE1_SYSTEM_PROMPT
    )
    assert "Expand ingredient combinations into natural dish and recipe queries." in NODE1_SYSTEM_PROMPT
    assert "Preserve long-form" in NODE1_SYSTEM_PROMPT
    assert "red lines" in NODE1_SYSTEM_PROMPT
    assert "output discipline" in NODE1_SYSTEM_PROMPT
    assert "Never drop allergies, dislikes, or other safety constraints." in NODE1_SYSTEM_PROMPT
    assert "Never flatten the prompt into generic keywords when the user gave nuanced instructions." in (
        NODE1_SYSTEM_PROMPT
    )
    assert "Do not aggressively shorten the user-provided system prompts or instructions." in (
        NODE1_SYSTEM_PROMPT
    )
    assert "Favor completeness over brevity when the two are in tension." in NODE1_SYSTEM_PROMPT
    assert "Return structured planning data only." in NODE1_SYSTEM_PROMPT
    assert "Add scene queries" in NODE1_SYSTEM_PROMPT


def test_node3_prompt_requires_markdown_first_and_tail_only_structured_output():
    prompt = build_node3_prompt(
        user_input="three potatoes, make two dishes and one soup",
        servings=3,
        global_requests="two dishes and one soup",
        reference_cards=["tomato egg stir-fry", "potato stew"],
        inventory_audit="3 potatoes, tomatoes needed",
    )

    assert "Produce streaming Markdown as the main user-facing output." in prompt
    assert "Treat structured output as an optional final tail payload, not the primary surface." in (
        prompt
    )
    assert "If you emit a final structured payload, do it only after the Markdown stream is complete." in (
        prompt
    )
    assert "Stream the answer in Markdown." in prompt
    assert "Keep the streamed Markdown as the primary output channel." in prompt
    assert "Inventory audit:" in prompt
    assert "Inspiration filtering:" in prompt
    assert "Macro alignment:" in prompt
    assert "Self-Audit" in prompt
    assert "Zero Over-Allocation" in prompt
    assert "optional final tail payload" in prompt
    assert "main user-facing output" in prompt
    assert "three potatoes, make two dishes and one soup" in prompt
    assert "3 potatoes, tomatoes needed" in prompt


class _PlannerProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        response_model = kwargs["response_model"]
        assert response_model is UserMenuConstraints
        return response_model(
            available_ingredients=[],
            allergies_and_dislikes=[],
            flavor_preferences=[],
            portion_size=2,
            global_requests="two dishes and one soup",
            search_queries=[
                "potato tomato home cooking",
                "potato tomato braise",
                "tomato potato soup",
                "home style potato tomato dishes",
            ],
        )


@pytest.mark.asyncio
async def test_planner_service_delegates_to_structured_generation_with_node1_prompt():
    from cook_agent.llm.planner import PlannerService

    provider = _PlannerProvider()
    service = PlannerService(provider)

    result = await service.plan("three potatoes, make two dishes and one soup")

    assert isinstance(result, UserMenuConstraints)
    assert result.global_requests == "two dishes and one soup"
    assert provider.calls[0]["system_instruction"] == NODE1_SYSTEM_PROMPT
    assert provider.calls[0]["prompt"] == "three potatoes, make two dishes and one soup"
    assert provider.calls[0]["response_model"] is UserMenuConstraints


class _ChefProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def stream(self, **kwargs):
        self.calls.append(kwargs)
        yield "# Plan"
        yield " - Start with the potatoes"
        yield FinalMealPlan(
            plan_summary="done",
            recipes=[],
            inventory_audit=["potatoes used"],
            servings=2,
        )


@pytest.mark.asyncio
async def test_chef_service_streams_markdown_and_captures_optional_tail_payload():
    from cook_agent.llm.chef import ChefService

    provider = _ChefProvider()
    service = ChefService(provider)

    chunks = []
    async for chunk in service.stream_meal_plan(
        user_input="three potatoes, make two dishes and one soup",
        servings=2,
        global_requests="two dishes and one soup",
        reference_cards=["potato stew"],
        inventory_audit="3 potatoes",
    ):
        chunks.append(chunk)

    assert chunks == ["# Plan", " - Start with the potatoes"]
    assert provider.calls[0]["system_instruction"]
    assert "Produce streaming Markdown as the main user-facing output." in provider.calls[0][
        "system_instruction"
    ]
    assert service.last_final_structured == FinalMealPlan(
        plan_summary="done",
        recipes=[],
        inventory_audit=["potatoes used"],
        servings=2,
    )
