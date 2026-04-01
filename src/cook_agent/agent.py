from __future__ import annotations

from collections.abc import AsyncIterator, Iterable

from cook_agent.models import (
    DebugContextEventPayload,
    DoneEventPayload,
    FinalStructuredEventPayload,
    NodeDebugContext,
    PlanningDoneEventPayload,
    RecipeStreamEventPayload,
    RetrievalUpdateEventPayload,
    RetrievedCardView,
    RetrievedRecipe,
)


def _ingredient_snapshot(ingredients: Iterable[object]) -> list[str]:
    snapshot: list[str] = []
    for ingredient in ingredients:
        name = str(getattr(ingredient, "name", "")).strip()
        quantity = str(getattr(ingredient, "quantity", "")).strip()
        if not name:
            continue
        snapshot.append(f"{name}: {quantity}" if quantity else name)
    return snapshot


def _inventory_audit_lines(constraints, chef) -> list[str]:
    last_final = getattr(chef, "last_final_structured", None)
    if last_final is not None:
        audit_lines = [str(item).strip() for item in getattr(last_final, "inventory_audit", []) if str(item).strip()]
        if audit_lines:
            return audit_lines

    lines = _ingredient_snapshot(getattr(constraints, "available_ingredients", []))
    global_requests = str(getattr(constraints, "global_requests", "")).strip()
    if global_requests:
        lines.append(global_requests)
    return lines


def _reference_card(recipe: RetrievedRecipe) -> str:
    return "\n".join(
        [
            recipe.title,
            f"URL: {recipe.source_url}",
            f"Source: {recipe.source_strategy}",
            f"Query: {recipe.source_query}",
            f"Content: {recipe.instructions_or_snippet}",
        ]
    )


def _build_retrieved_cards(recipes: Iterable[RetrievedRecipe]) -> list[RetrievedCardView]:
    return [
        RetrievedCardView(
            title=recipe.title,
            source_url=recipe.source_url,
            snippet=recipe.instructions_or_snippet,
            source_query=recipe.source_query,
            source_strategy=recipe.source_strategy,
        )
        for recipe in recipes
    ]


def _event(name: str, payload) -> dict[str, object]:
    return {"event": name, "data": payload.model_dump(mode="json")}


async def process_agent_stream(
    user_input: str,
    *,
    planner,
    retrieval_service,
    chef,
) -> AsyncIterator[dict[str, object]]:
    constraints = await planner.plan(user_input)
    yield _event("planning_done", PlanningDoneEventPayload(constraints=constraints))

    recipes, updates = await retrieval_service.batch_retrieve(constraints.search_queries, target_count=1)

    for update in updates:
        yield _event(
            "retrieval_update",
            RetrievalUpdateEventPayload(
                query=update["query"],
                strategy=update.get("strategy", ""),
                status=update["status"],
                title=update.get("title"),
                source_url=update.get("source_url"),
                snippet=update.get("snippet"),
                body=update.get("body"),
                duplicate_skipped=update.get("duplicate_skipped", False),
                note=update.get("note"),
            ),
        )

    inventory_audit_lines = _inventory_audit_lines(constraints, chef)
    debug_context = NodeDebugContext(
        user_input=user_input,
        retrieved_cards=_build_retrieved_cards(recipes),
        planner_summary=constraints.global_requests or None,
        inventory_snapshot=_ingredient_snapshot(constraints.available_ingredients),
        notes=inventory_audit_lines,
    )
    yield _event("debug_context", DebugContextEventPayload(context=debug_context))

    async for chunk in chef.stream_meal_plan(
        user_input=user_input,
        servings=constraints.portion_size,
        global_requests=constraints.global_requests,
        reference_cards=[_reference_card(recipe) for recipe in recipes],
        inventory_audit="\n".join(inventory_audit_lines),
    ):
        yield _event("recipe_stream", RecipeStreamEventPayload(chunk=chunk))

    final_structured = getattr(chef, "last_final_structured", None)
    if final_structured is not None:
        yield _event(
            "final_structured",
            FinalStructuredEventPayload(final_meal_plan=final_structured),
        )

    yield _event("done", DoneEventPayload())
