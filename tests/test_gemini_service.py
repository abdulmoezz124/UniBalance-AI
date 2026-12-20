"""Offline unit tests for services/gemini_service.py using mocked SDK transports."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
import pytest

from services.gemini_service import (
    DEFAULT_MODEL_PRIORITY,
    DEFAULT_TIMEOUT_MS,
    ExtractedSituation,
    GeminiService,
)


def _valid_extraction_json() -> str:
    return ExtractedSituation(
        decision_summary="Dinner vs deadlines",
        available_balance_pkr=3000,
        days_until_allowance=5,
        essential_daily_expense_pkr=500,
        proposed_activity_title="Dinner with friends",
        proposed_activity_cost_pkr=800,
        proposed_activity_duration_minutes=180,
    ).model_dump_json()


class _FakeModels:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._handler(model, contents, config)


class _FakeClient:
    def __init__(self, handler: Any) -> None:
        self.models = _FakeModels(handler)


def test_lazy_client_initialization_and_missing_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("services.gemini_service.load_dotenv", lambda **kwargs: False)

    factory_called = False

    def factory(key: str, timeout_ms: int) -> Any:
        nonlocal factory_called
        factory_called = True
        return _FakeClient(lambda *a: SimpleNamespace(text=_valid_extraction_json()))

    svc = GeminiService(client_factory=factory)
    assert factory_called is False  # lazy!

    res = svc.extract_situation(
        user_text="I have Rs 3000",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert factory_called is False
    assert res.ok is False
    assert res.error_code == "missing_credentials"
    assert res.request_count == 0
    assert "GEMINI_API_KEY" in (res.error_message or "")


def test_rate_limit_429_triggers_bounded_model_fallback() -> None:
    def handler(model: str, contents: str, config: Any) -> Any:
        if model == DEFAULT_MODEL_PRIORITY[0]:
            raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
        return SimpleNamespace(text=_valid_extraction_json())

    fake_client = _FakeClient(handler)
    svc = GeminiService(
        api_key="synthetic-test-key",
        client_factory=lambda key, timeout_ms: fake_client,
    )

    res = svc.extract_situation(
        user_text="Dinner test",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res.ok is True
    assert res.model_used == DEFAULT_MODEL_PRIORITY[1]
    assert res.models_attempted == list(DEFAULT_MODEL_PRIORITY)
    assert res.request_count == 2
    assert svc.total_request_count == 2
    assert res.data is not None
    assert res.data.available_balance_pkr == 3000


def test_both_models_unavailable_returns_safe_bounded_failure() -> None:
    def handler(model: str, contents: str, config: Any) -> Any:
        if model == DEFAULT_MODEL_PRIORITY[0]:
            raise genai_errors.APIError(429, {"error": {"message": "Too many requests"}})
        raise genai_errors.APIError(503, {"error": {"message": "Service overloaded"}})

    fake_client = _FakeClient(handler)
    svc = GeminiService(
        api_key="synthetic-secret-value-12345",
        client_factory=lambda key, timeout_ms: fake_client,
    )

    res = svc.extract_situation(
        user_text="Dinner test",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res.ok is False
    assert res.request_count == 2
    assert res.models_attempted == list(DEFAULT_MODEL_PRIORITY)
    assert res.error_code == "service_unavailable"
    assert "synthetic-secret-value-12345" not in (res.error_message or "")


def test_timeout_falls_back_to_secondary_model() -> None:
    def handler(model: str, contents: str, config: Any) -> Any:
        if model == DEFAULT_MODEL_PRIORITY[0]:
            raise TimeoutError("Read timed out")
        return SimpleNamespace(text=_valid_extraction_json())

    svc = GeminiService(
        api_key="synthetic-test-key",
        client_factory=lambda key, timeout_ms: _FakeClient(handler),
    )
    res = svc.extract_situation(
        user_text="Timeout test",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res.ok is True
    assert res.model_used == DEFAULT_MODEL_PRIORITY[1]
    assert res.request_count == 2


def test_malformed_json_response_fails_safely_in_one_request() -> None:
    fake_client = _FakeClient(lambda *a: SimpleNamespace(text="{not valid json!!!"))
    svc = GeminiService(
        api_key="synthetic-test-key",
        client_factory=lambda key, timeout_ms: fake_client,
    )

    res = svc.extract_situation(
        user_text="Malformed output test",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res.ok is False
    assert res.error_code == "malformed_response"
    assert res.request_count == 1


def test_auth_error_fails_fast_without_exposing_key() -> None:
    def handler(model: str, contents: str, config: Any) -> Any:
        raise genai_errors.APIError(
            403, {"error": {"message": "API key SECRET_LEAK_TOKEN invalid"}}
        )

    svc = GeminiService(
        api_key="SECRET_LEAK_TOKEN",
        client_factory=lambda key, timeout_ms: _FakeClient(handler),
    )
    res = svc.extract_situation(
        user_text="Auth test",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res.ok is False
    assert res.error_code == "auth_error"
    assert res.request_count == 1
    assert "SECRET_LEAK_TOKEN" not in (res.error_message or "")


def test_default_sdk_client_disables_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _SpyClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            captured["api_key"] = api_key
            captured["http_options"] = http_options
            self.models = _FakeModels(lambda *a: SimpleNamespace(text=_valid_extraction_json()))

    monkeypatch.setattr("services.gemini_service.genai.Client", _SpyClient)
    svc = GeminiService(api_key="synthetic-test-key", timeout_ms=15_000)
    res = svc.extract_situation(
        user_text="Retry config test",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res.ok is True
    assert captured["http_options"].timeout == 15_000
    assert captured["http_options"].retry_options.attempts == 1


def test_default_priority_timeout_thinking_config_and_session_deprioritization() -> None:
    assert DEFAULT_MODEL_PRIORITY == ("gemini-3.5-flash-lite", "gemini-3.6-flash")
    assert 10_000 <= DEFAULT_TIMEOUT_MS <= 15_000

    seen_models: list[str] = []
    seen_configs: list[Any] = []

    def handler(model: str, contents: str, config: Any) -> Any:
        seen_models.append(model)
        seen_configs.append(config)
        if model == DEFAULT_MODEL_PRIORITY[0]:
            raise genai_errors.APIError(404, {"error": {"message": "Not found"}})
        return SimpleNamespace(text=_valid_extraction_json())

    svc = GeminiService(
        api_key="synthetic-test-key",
        client_factory=lambda key, timeout_ms: _FakeClient(handler),
    )

    # First call hits primary (404), falls back to secondary (200) -> 2 requests
    res1 = svc.extract_situation(
        user_text="Call 1",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res1.ok is True
    assert res1.model_used == DEFAULT_MODEL_PRIORITY[1]
    assert res1.request_count == 2
    assert len(res1.attempts) == 2
    assert res1.attempts[0].error_code == "model_unavailable"
    assert res1.attempts[0].http_status == 404
    assert res1.attempts[1].ok is True

    # Verify minimal thinking config and bounded max_output_tokens were set
    cfg = seen_configs[0]
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert cfg.thinking_config.include_thoughts is False
    assert cfg.max_output_tokens == 1024

    # Second call on the same GeminiService skips the known-unavailable primary -> 1 request!
    res2 = svc.extract_situation(
        user_text="Call 2",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res2.ok is True
    assert res2.request_count == 1
    assert res2.models_attempted == [DEFAULT_MODEL_PRIORITY[1]]
    assert seen_models == [
        DEFAULT_MODEL_PRIORITY[0],
        DEFAULT_MODEL_PRIORITY[1],
        DEFAULT_MODEL_PRIORITY[1],
    ]

