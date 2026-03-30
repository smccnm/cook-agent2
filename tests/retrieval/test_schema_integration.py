from __future__ import annotations

import pytest

from cook_agent.retrieval.schema_strategy import (
    SchemaRecipeCard,
    SchemaRecipeStrategy,
    extract_recipe_from_ld_json,
    main,
)


def test_extract_recipe_from_ld_json_reads_ingredients_and_steps():
    html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@graph": [
            {
              "@type": "BreadcrumbList",
              "itemListElement": []
            },
            {
              "@type": "Recipe",
              "name": "Braised Potato Beef",
              "recipeIngredient": ["2 potatoes", "300g beef"],
              "recipeInstructions": [
                {"@type": "HowToStep", "text": "Cut ingredients"},
                {"@type": "HowToStep", "text": "Simmer until tender"}
              ],
              "url": "https://www.xiachufang.com/recipe/12345/"
            }
          ]
        }
        </script>
      </head>
      <body></body>
    </html>
    """

    recipe = extract_recipe_from_ld_json(html, "beef potato")

    assert recipe is not None
    assert recipe.title == "Braised Potato Beef"
    assert str(recipe.source_url) == "https://www.xiachufang.com/recipe/12345/"
    assert recipe.ingredients_extracted is True
    assert recipe.instructions_extracted is True
    assert recipe.ingredients_text == "2 potatoes\n300g beef"
    assert recipe.instructions_text == "Cut ingredients\nSimmer until tender"
    assert recipe.instructions_or_snippet == (
        "Ingredients:\n"
        "2 potatoes\n"
        "300g beef\n\n"
        "Instructions:\n"
        "Cut ingredients\n"
        "Simmer until tender"
    )


def test_extract_recipe_from_ld_json_standardizes_nested_values():
    html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@type": "Recipe",
          "headline": "Simple Soup",
          "recipeIngredient": {"text": "salt"},
          "recipeInstructions": {"@type": "HowToStep", "text": "Serve hot"},
          "mainEntityOfPage": {"@id": "https://www.meishij.net/recipe/1"}
        }
        </script>
      </head>
    </html>
    """

    recipe = extract_recipe_from_ld_json(html, "simple soup")

    assert recipe is not None
    assert recipe.title == "Simple Soup"
    assert str(recipe.source_url) == "https://www.meishij.net/recipe/1"
    assert recipe.ingredients_text == "salt"
    assert recipe.instructions_text == "Serve hot"
    assert recipe.ingredients_extracted is True
    assert recipe.instructions_extracted is True


@pytest.mark.asyncio
async def test_schema_strategy_converts_cards_to_retrieved_recipes():
    strategy = SchemaRecipeStrategy()

    async def fake_retrieve_cards(query: str) -> list[SchemaRecipeCard]:
        return [
            SchemaRecipeCard(
                title="Braised Potato Beef",
                source_url="https://www.douguo.com/cookbook/1",
                ingredients_text="2 potatoes",
                instructions_text="Simmer until tender",
                ingredients_extracted=True,
                instructions_extracted=True,
            )
        ]

    strategy.retrieve_cards = fake_retrieve_cards  # type: ignore[method-assign]

    recipes = await strategy.retrieve("beef potato")

    assert len(recipes) == 1
    assert recipes[0].title == "Braised Potato Beef"
    assert str(recipes[0].source_url) == "https://www.douguo.com/cookbook/1"
    assert "Simmer until tender" in recipes[0].instructions_or_snippet


def test_schema_smoke_entrypoint_prints_summary(monkeypatch, capsys):
    async def fake_retrieve_cards(self, query: str) -> list[SchemaRecipeCard]:
        assert query == "beef potato"
        return [
            SchemaRecipeCard(
                title="Braised Potato Beef",
                source_url="https://www.xiachufang.com/recipe/12345/",
                ingredients_text="2 potatoes",
                instructions_text="Simmer until tender",
                ingredients_extracted=True,
                instructions_extracted=False,
            )
        ]

    monkeypatch.setattr(SchemaRecipeStrategy, "retrieve_cards", fake_retrieve_cards)

    exit_code = main(["--query", "beef potato"])

    assert exit_code == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "query=beef potato",
        "title=Braised Potato Beef",
        "link=https://www.xiachufang.com/recipe/12345/",
        "ingredients_extracted=True",
        "instructions_extracted=False",
    ]
