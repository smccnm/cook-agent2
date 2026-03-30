import pytest

from cook_agent.models import FinalMealPlan, RetrievedRecipe, UserMenuConstraints


class FakePlanner:
    async def plan(self, user_input):
        assert user_input == "three potatoes and tofu"
        return UserMenuConstraints(
            available_ingredients=[],
            global_requests="two dishes and one soup",
            search_queries=["potato tofu light", "tofu soup simple"],
        )


class FakeRetrieval:
    async def batch_retrieve(self, queries, *, target_count=1):
        assert queries == ["potato tofu light", "tofu soup simple"]
        assert target_count == 1
        return (
            [
                RetrievedRecipe(
                    source_query="potato tofu light",
                    source_strategy="Schema",
                    title="Home Style Potato Tofu",
                    source_url="https://example.com/potato-tofu",
                    instructions_or_snippet="Pan fry the potatoes first.",
                ),
                RetrievedRecipe(
                    source_query="tofu soup simple",
                    source_strategy="MCP",
                    title="Simple Tofu Soup",
                    source_url="https://example.com/tofu-soup",
                    instructions_or_snippet="Simmer tofu with stock.",
                ),
            ],
            [
                {
                    "query": "potato tofu light",
                    "strategy": "Schema",
                    "status": "success",
                    "title": "Home Style Potato Tofu",
                    "source_url": "https://example.com/potato-tofu",
                    "snippet": "Pan fry the potatoes first.",
                },
                {
                    "query": "potato tofu light",
                    "strategy": "Bing",
                    "status": "duplicate",
                    "title": "Home Style Potato Tofu",
                    "source_url": "https://example.com/potato-tofu?ref=dup",
                    "body": "Duplicate card body",
                    "duplicate_skipped": True,
                    "note": "matched earlier schema result",
                },
                {
                    "query": "tofu soup simple",
                    "strategy": "Playwright",
                    "status": "unavailable",
                    "note": "fallback disabled",
                },
            ],
        )


class FakeChef:
    def __init__(self):
        self.last_final_structured = FinalMealPlan(
            plan_summary="Two simple dishes",
            recipes=[],
            inventory_audit=["Use potatoes first"],
            servings=2,
        )

    async def stream_meal_plan(self, **kwargs):
        assert kwargs["user_input"] == "three potatoes and tofu"
        assert kwargs["servings"] == 1
        assert kwargs["global_requests"] == "two dishes and one soup"
        assert kwargs["reference_cards"] == [
            "Home Style Potato Tofu\nURL: https://example.com/potato-tofu\nSource: Schema\nQuery: potato tofu light\nContent: Pan fry the potatoes first.",
            "Simple Tofu Soup\nURL: https://example.com/tofu-soup\nSource: MCP\nQuery: tofu soup simple\nContent: Simmer tofu with stock.",
        ]
        assert "Use potatoes first" in kwargs["inventory_audit"]

        for chunk in ["# Plan\n", "- Dish 1\n", "- Soup 1\n"]:
            yield chunk


@pytest.mark.asyncio
async def test_process_agent_stream_emits_events_in_order():
    from cook_agent.agent import process_agent_stream

    events = []
    async for event in process_agent_stream(
        "three potatoes and tofu",
        planner=FakePlanner(),
        retrieval_service=FakeRetrieval(),
        chef=FakeChef(),
    ):
        events.append(event)

    assert [event["event"] for event in events] == [
        "planning_done",
        "retrieval_update",
        "retrieval_update",
        "retrieval_update",
        "debug_context",
        "recipe_stream",
        "recipe_stream",
        "recipe_stream",
        "final_structured",
        "done",
    ]

    assert events[0]["data"]["constraints"]["search_queries"] == [
        "potato tofu light",
        "tofu soup simple",
    ]

    assert events[1]["data"] == {
        "query": "potato tofu light",
        "strategy": "Schema",
        "status": "success",
        "title": "Home Style Potato Tofu",
        "source_url": "https://example.com/potato-tofu",
        "snippet": "Pan fry the potatoes first.",
        "body": None,
        "duplicate_skipped": False,
        "note": None,
    }
    assert events[2]["data"]["duplicate_skipped"] is True
    assert events[2]["data"]["body"] == "Duplicate card body"
    assert events[2]["data"]["note"] == "matched earlier schema result"
    assert events[3]["data"] == {
        "query": "tofu soup simple",
        "strategy": "Playwright",
        "status": "unavailable",
        "title": None,
        "source_url": None,
        "snippet": None,
        "body": None,
        "duplicate_skipped": False,
        "note": "fallback disabled",
    }

    debug_context = events[4]["data"]["context"]
    assert debug_context["user_input"] == "three potatoes and tofu"
    assert debug_context["planner_summary"] == "two dishes and one soup"
    assert debug_context["inventory_snapshot"] == []
    assert debug_context["notes"] == ["Use potatoes first"]
    assert debug_context["retrieved_cards"] == [
        {
            "title": "Home Style Potato Tofu",
            "source_url": "https://example.com/potato-tofu",
            "snippet": "Pan fry the potatoes first.",
            "body": None,
            "source_query": "potato tofu light",
            "source_strategy": "Schema",
        },
        {
            "title": "Simple Tofu Soup",
            "source_url": "https://example.com/tofu-soup",
            "snippet": "Simmer tofu with stock.",
            "body": None,
            "source_query": "tofu soup simple",
            "source_strategy": "MCP",
        },
    ]

    assert [event["data"]["chunk"] for event in events[5:8]] == [
        "# Plan\n",
        "- Dish 1\n",
        "- Soup 1\n",
    ]
    assert events[8]["data"]["final_meal_plan"]["plan_summary"] == "Two simple dishes"
    assert events[9]["data"] == {}
