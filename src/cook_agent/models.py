from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveInt


class IngredientItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    quantity: str | None = None


class UserMenuConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available_ingredients: list[IngredientItem] = Field(default_factory=list)
    allergies_and_dislikes: list[str] = Field(default_factory=list)
    flavor_preferences: list[str] = Field(default_factory=list)
    portion_size: PositiveInt = 1
    global_requests: str = ""
    search_queries: list[str] = Field(default_factory=list)


class RetrievedRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_query: str
    source_strategy: str
    title: str
    source_url: HttpUrl
    instructions_or_snippet: str


class RetrievedCardView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    source_url: HttpUrl
    snippet: str | None = None
    body: str | None = None
    source_query: str | None = None
    source_strategy: str | None = None


class NodeDebugContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_input: str
    retrieved_cards: list[RetrievedCardView] = Field(default_factory=list)
    planner_summary: str | None = None
    inventory_snapshot: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class FinalMealPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_summary: str
    recipes: list[RetrievedRecipe] = Field(default_factory=list)
    inventory_audit: list[str] = Field(default_factory=list)
    servings: PositiveInt


class PlanningDoneEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    constraints: UserMenuConstraints


class RetrievalUpdateEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    strategy: str
    status: Literal["success", "duplicate", "unavailable", "error", "skipped"]
    title: str | None = None
    source_url: HttpUrl | None = None
    snippet: str | None = None
    body: str | None = None
    duplicate_skipped: bool = False
    note: str | None = None


class DebugContextEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context: NodeDebugContext


class RecipeStreamEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk: str


class FinalStructuredEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    final_meal_plan: FinalMealPlan


class ErrorEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str
    detail: str | None = None


class DoneEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pass


# Backwards-compatible aliases for the same payload shapes.
PlanningDoneEvent = PlanningDoneEventPayload
RetrievalUpdateEvent = RetrievalUpdateEventPayload
DebugContextEvent = DebugContextEventPayload
RecipeStreamEvent = RecipeStreamEventPayload
FinalStructuredEvent = FinalStructuredEventPayload
ErrorEvent = ErrorEventPayload
DoneEvent = DoneEventPayload
