from __future__ import annotations

import pytest

from cook_agent.retrieval.playwright_strategy import (
    CaptchaDetectedError,
    PlaywrightRecipeStrategy,
    main,
)


def test_captcha_error_is_specialized_exception():
    assert issubclass(CaptchaDetectedError, RuntimeError)


def test_playwright_strategy_reports_unavailable_when_flag_disabled():
    strategy = PlaywrightRecipeStrategy(enable_playwright_fallback=False)

    assert strategy.is_available() is False
    assert "ENABLE_PLAYWRIGHT_FALLBACK" in strategy.unavailable_reason


def test_playwright_strategy_marks_captcha_detection():
    strategy = PlaywrightRecipeStrategy(enable_playwright_fallback=True)

    assert strategy._detect_captcha("hello secsdk-captcha world") is True
    assert strategy._detect_captcha("hello verify-bar world") is True
    assert strategy._detect_captcha("ordinary page") is False


@pytest.mark.asyncio
async def test_playwright_strategy_trips_captcha_fuse(monkeypatch):
    strategy = PlaywrightRecipeStrategy(enable_playwright_fallback=True)

    async def fake_retrieve_via_browser(query: str):
        raise CaptchaDetectedError("captcha")

    monkeypatch.setattr(strategy, "_retrieve_via_browser", fake_retrieve_via_browser)

    with pytest.raises(CaptchaDetectedError):
        await strategy.retrieve("beef potato")

    assert strategy.captcha_fused is True
    assert strategy.is_available() is False
    with pytest.raises(RuntimeError):
        await strategy.retrieve("beef potato")


def test_playwright_smoke_entrypoint_prints_captcha_detected(monkeypatch, capsys):
    class FakeStrategy:
        def __init__(self, *args, **kwargs):
            pass

        def is_available(self):
            return True

        async def retrieve(self, query: str):
            raise CaptchaDetectedError("captcha")

    monkeypatch.setattr("cook_agent.retrieval.playwright_strategy.PlaywrightRecipeStrategy", FakeStrategy)

    exit_code = main(["--query", "beef potato"])

    assert exit_code == 2
    assert capsys.readouterr().out.strip().splitlines() == [
        "query=beef potato",
        "captcha_detected=True",
    ]
