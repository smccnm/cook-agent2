from __future__ import annotations

from collections.abc import Iterable
from posixpath import normpath
import unicodedata
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from cook_agent.models import RetrievedRecipe

_TRACKING_PREFIXES = (
    "utm_",
    "fbclid",
    "gclid",
    "yclid",
    "mc_cid",
    "mc_eid",
)


def normalize_title(title: str) -> str:
    normalized = unicodedata.normalize("NFKC", title)
    return "".join(normalized.split()).casefold()


def normalize_url(url: str) -> str:
    split = urlsplit(url.strip())
    scheme = split.scheme.lower()
    netloc = split.netloc.lower()

    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]

    path = normpath(split.path or "/")
    if path == ".":
        path = "/"
    elif path != "/":
        path = path.rstrip("/")

    query_parts = [
        (key, value)
        for key, value in parse_qsl(split.query, keep_blank_values=True)
        if not key.startswith(_TRACKING_PREFIXES)
    ]
    query_parts.sort()
    query = "&".join(
        f"{key}={value}" if value else key
        for key, value in query_parts
    )

    return urlunsplit((scheme, netloc, path, query, ""))


def dedupe_recipes(recipes: Iterable[RetrievedRecipe]) -> list[RetrievedRecipe]:
    deduped: list[RetrievedRecipe] = []
    seen: set[tuple[str, str]] = set()

    for recipe in recipes:
        key = (normalize_title(recipe.title), normalize_url(str(recipe.source_url)))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(recipe)

    return deduped
