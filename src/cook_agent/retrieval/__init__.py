from cook_agent.retrieval.base import RecipeRetrievalStrategy, build_retrieved_recipe, coerce_text
from cook_agent.retrieval.service import RetrievalService
from cook_agent.retrieval.utils import dedupe_recipes, normalize_title, normalize_url

__all__ = [
    "RecipeRetrievalStrategy",
    "RetrievalService",
    "build_retrieved_recipe",
    "coerce_text",
    "dedupe_recipes",
    "normalize_title",
    "normalize_url",
]
