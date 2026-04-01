from cook_agent.models import RetrievedRecipe
from cook_agent.retrieval.utils import dedupe_recipes, normalize_title, normalize_url


def test_normalize_title_removes_spacing_noise():
    assert normalize_title("  红烧  土豆  牛肉  ") == "红烧土豆牛肉"


def test_normalize_url_strips_query_noise_and_fragments():
    assert (
        normalize_url("https://example.com/recipe?utm_source=newsletter#section")
        == "https://example.com/recipe"
    )


def test_dedupe_recipes_dedupes_by_normalized_title_and_url():
    items = [
        RetrievedRecipe(
            source_query="q1",
            source_strategy="Schema",
            title="红烧土豆牛肉",
            source_url="https://example.com/a?utm_source=one",
            instructions_or_snippet="内容1",
        ),
        RetrievedRecipe(
            source_query="q2",
            source_strategy="Bing",
            title="红烧 土豆 牛肉",
            source_url="https://example.com/a#comments",
            instructions_or_snippet="内容2",
        ),
    ]

    deduped = dedupe_recipes(items)

    assert len(deduped) == 1
    assert deduped[0].source_query == "q1"
    assert str(deduped[0].source_url) == "https://example.com/a?utm_source=one"


def test_dedupe_recipes_keeps_same_title_when_url_differs():
    items = [
        RetrievedRecipe(
            source_query="q1",
            source_strategy="Schema",
            title="红烧土豆牛肉",
            source_url="https://example.com/a",
            instructions_or_snippet="内容1",
        ),
        RetrievedRecipe(
            source_query="q2",
            source_strategy="Schema",
            title="红烧 土豆 牛肉",
            source_url="https://example.com/b",
            instructions_or_snippet="内容2",
        ),
    ]

    deduped = dedupe_recipes(items)

    assert len(deduped) == 2
