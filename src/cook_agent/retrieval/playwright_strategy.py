from __future__ import annotations

import argparse
import asyncio
import os
import random
from collections.abc import Sequence
from typing import Any

from cook_agent.retrieval.base import RecipeRetrievalStrategy, build_retrieved_recipe, coerce_text

DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_CAPTCHA_FUSE_LIMIT = 1


class CaptchaDetectedError(RuntimeError):
    pass


class PlaywrightRecipeStrategy(RecipeRetrievalStrategy):
    name = "Playwright"

    def __init__(
        self,
        *,
        enable_playwright_fallback: bool | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        captcha_fuse_limit: int = DEFAULT_CAPTCHA_FUSE_LIMIT,
        sleep_range_seconds: tuple[float, float] = (0.3, 1.1),
    ) -> None:
        self.enable_playwright_fallback = _coerce_bool(
            enable_playwright_fallback,
            os.getenv("ENABLE_PLAYWRIGHT_FALLBACK"),
        )
        self.timeout_seconds = timeout_seconds
        self.captcha_fuse_limit = max(1, captcha_fuse_limit)
        self.sleep_range_seconds = sleep_range_seconds
        self.captcha_fuse_count = 0
        self.captcha_fused = False
        self.unavailable_reason = self._build_unavailable_reason()

    def is_available(self) -> bool:
        return self.enable_playwright_fallback and not self.captcha_fused

    async def retrieve(self, query: str) -> list:
        if not self.enable_playwright_fallback:
            raise RuntimeError(self.unavailable_reason)
        if self.captcha_fused:
            raise RuntimeError("playwright captcha fuse is open")

        await _random_sleep(self.sleep_range_seconds)

        try:
            return await self._retrieve_via_browser(query)
        except CaptchaDetectedError:
            self._trip_captcha_fuse()
            raise

    async def _retrieve_via_browser(self, query: str) -> list:
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("playwright is not installed") from exc

        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True)
            try:
                page = await browser.new_page()
                try:
                    await page.goto(_build_search_url(query), wait_until="domcontentloaded", timeout=self.timeout_seconds * 1000)
                    html = await page.content()
                    if _detect_captcha_text(html):
                        raise CaptchaDetectedError("captcha detected in page content")
                    return _extract_recipes_from_html(query=query, html=html)
                finally:
                    await page.close()
            finally:
                await browser.close()

    def _trip_captcha_fuse(self) -> None:
        self.captcha_fuse_count += 1
        if self.captcha_fuse_count >= self.captcha_fuse_limit:
            self.captcha_fused = True

    def _build_unavailable_reason(self) -> str:
        if not self.enable_playwright_fallback:
            return "ENABLE_PLAYWRIGHT_FALLBACK is disabled"
        if self.captcha_fused:
            return "playwright captcha fuse is open"
        return ""

    def _detect_captcha(self, text: str) -> bool:
        return _detect_captcha_text(text)


async def run_smoke_query(*, query: str, enable_playwright_fallback: bool | None = None) -> int:
    strategy = PlaywrightRecipeStrategy(enable_playwright_fallback=enable_playwright_fallback)
    print(f"query={query}")
    if not strategy.is_available():
        print(f"unavailable_reason={strategy.unavailable_reason}")
        return 1

    try:
        recipes = await strategy.retrieve(query)
    except CaptchaDetectedError:
        print("captcha_detected=True")
        return 2

    if not recipes:
        print("title=<none>")
        print("link=<none>")
        print("snippet=<none>")
        return 1

    first = recipes[0]
    print(f"title={first.title}")
    print(f"link={first.source_url}")
    print(f"snippet={first.instructions_or_snippet or '<none>'}")
    print(f"body_retrieved={bool(first.instructions_or_snippet.strip())}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Playwright retrieval smoke test.")
    parser.add_argument("--query", required=True)
    args = parser.parse_args(argv)
    return asyncio.run(run_smoke_query(query=args.query))


async def _random_sleep(range_seconds: tuple[float, float]) -> None:
    low, high = range_seconds
    if high < low:
        low, high = high, low
    await asyncio.sleep(random.uniform(low, high))


def _coerce_bool(value: bool | None, env_value: str | None) -> bool:
    if value is not None:
        return value
    if env_value is None:
        return False
    return env_value.strip().lower() in {"1", "true", "yes", "on"}


def _build_search_url(query: str) -> str:
    from urllib.parse import quote_plus

    return f"https://www.xiaohongshu.com/search_result?keyword={quote_plus(query.strip())}"


def _detect_captcha_text(text: str) -> bool:
    lowered = text.casefold()
    return "secsdk-captcha" in lowered or "verify-bar" in lowered


def _extract_recipes_from_html(*, query: str, html: str) -> list:
    if _detect_captcha_text(html):
        raise CaptchaDetectedError("captcha detected in page content")
    if not html.strip():
        return []
    title = _extract_between(html, "<title>", "</title>") or "Playwright result"
    return [
        build_retrieved_recipe(
            query=query,
            strategy_name="Playwright",
            title=title,
            url=_build_search_url(query),
            snippet=_extract_between(html, "<meta name=\"description\" content=\"", "\"")
            or _extract_between(html, "<meta property=\"og:description\" content=\"", "\"")
            or html[:200],
        )
    ]


def _extract_between(text: str, start: str, end: str) -> str | None:
    start_index = text.find(start)
    if start_index < 0:
        return None
    start_index += len(start)
    end_index = text.find(end, start_index)
    if end_index < 0:
        return None
    value = text[start_index:end_index].strip()
    return coerce_text(value)


if __name__ == "__main__":
    raise SystemExit(main())
