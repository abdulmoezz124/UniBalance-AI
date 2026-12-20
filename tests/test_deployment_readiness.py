"""Phase 8 deployment-readiness regression tests (offline, zero live API calls)."""

from __future__ import annotations

from datetime import datetime
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import wave

import pytest
from streamlit.testing.v1 import AppTest

from core.agent import AgentStatus, run_decision_agent
from core.engine import load_demo_profiles
from core.schemas import PKT_TZ
from services.gemini_service import (
    ExtractedSituation,
    GeminiService,
    _load_configured_models,
    _resolve_api_key,
)
from services.voice_service import transcribe_audio_bytes
from ui.voice_input import (
    KEY_AGENT_RESULT,
    KEY_DECISION_TEXT,
    KEY_LAST_TRANSCRIPTION,
    handle_new_audio_recording,
    init_input_state,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_valid_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 4000)
    return buf.getvalue()


def test_missing_credentials_degrades_gracefully_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("services.gemini_service.load_dotenv", lambda **kwargs: False)
    monkeypatch.setattr("services.gemini_service._get_streamlit_secret", lambda name: None)

    profile = load_demo_profiles()[0]
    ref = datetime(2026, 12, 20, 16, 0, tzinfo=PKT_TZ)
    result = run_decision_agent(
        user_text="I have Rs. 3000 for 5 days. Should I go to dinner?",
        selected_profile=profile,
        reference_time=ref,
        gemini_service=GeminiService(),
    )
    assert result.status == AgentStatus.PYTHON_ONLY_FALLBACK
    assert result.metrics.python_only_mode is True
    assert result.metrics.actual_api_requests == 0
    assert result.metrics.gemini_error is not None
    assert "GEMINI_API_KEY" in result.metrics.gemini_error


def test_streamlit_cloud_secrets_fallback_for_key_and_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
    monkeypatch.setattr("services.gemini_service.load_dotenv", lambda **kwargs: False)

    fake_secrets = {
        "GEMINI_API_KEY": "synthetic-cloud-secret-placeholder",
        "GEMINI_MODELS": "gemini-3.5-flash-lite,gemini-3.6-flash",
    }
    monkeypatch.setattr(
        "services.gemini_service._get_streamlit_secret",
        lambda name: fake_secrets.get(name),
    )

    assert _resolve_api_key(None) == "synthetic-cloud-secret-placeholder"
    assert _load_configured_models() == ("gemini-3.5-flash-lite", "gemini-3.6-flash")

    # Verify GeminiService uses the secret key via injected client_factory
    seen: dict[str, Any] = {}

    def factory(key: str, timeout_ms: int) -> Any:
        seen["key"] = key
        payload = ExtractedSituation(
            decision_summary="Cloud secrets check",
            available_balance_pkr=3000,
            days_until_allowance=5,
        ).model_dump_json()
        return SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: SimpleNamespace(text=payload)
            )
        )

    svc = GeminiService(client_factory=factory)
    res = svc.extract_situation(
        user_text="Test",
        profile_context={},
        reference_time_iso="2026-12-20T16:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res.ok is True
    assert seen["key"] == "synthetic-cloud-secret-placeholder"


def test_unavailable_whisper_keeps_text_input_usable() -> None:
    state: dict[str, Any] = {}
    init_input_state(state)
    state[KEY_DECISION_TEXT] = "Typed fallback decision remains intact."

    def failing_loader() -> Any:
        raise RuntimeError("Simulated cloud OOM / download failure")

    tx_res = handle_new_audio_recording(
        state,
        _make_valid_wav(),
        transcriber=lambda b: transcribe_audio_bytes(b, model_loader=failing_loader),
    )
    assert tx_res is not None
    assert tx_res.ok is False
    assert tx_res.error_code == "model_unavailable"
    assert state[KEY_LAST_TRANSCRIPTION]["error_code"] == "model_unavailable"
    # Existing typed text must NEVER be erased when Whisper fails
    assert state[KEY_DECISION_TEXT] == "Typed fallback decision remains intact."


def test_zero_accidental_gemini_calls_during_startup_demos_and_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbid_live_client(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Accidental Gemini SDK Client initialization detected!")

    monkeypatch.setattr("services.gemini_service.genai.Client", forbid_live_client)

    at = AppTest.from_file(_REPO_ROOT / "app.py", default_timeout=15)
    at.run()
    assert not at.exception

    # Switch profile & run a demo & go back -> still ZERO Gemini SDK calls!
    at.selectbox[0].select("profile_day_scholar").run()
    assert not at.exception

    demo_btn = next(b for b in at.button if "Explore Purchase vs Survival" in b.label)
    demo_btn.click().run()
    assert not at.exception
    res = at.session_state[KEY_AGENT_RESULT]
    assert res is not None
    assert res.metrics.actual_api_requests == 0

    back_btn = next(b for b in at.button if b.label == "← Back to Home")
    back_btn.click().run()
    assert not at.exception


def test_deployment_manifests_and_gitignore_hygiene() -> None:
    req_lines = [
        line.strip()
        for line in (_REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    pkg_names = {line.split("==")[0].split(">=")[0].lower() for line in req_lines}

    # All direct runtime dependencies declared, no dev-only or Windows-only packages
    expected_runtime = {
        "streamlit",
        "google-genai",
        "pydantic",
        "faster-whisper",
        "av",
        "numpy",
        "pandas",
        "plotly",
        "python-dotenv",
        "tzdata",
    }
    assert expected_runtime.issubset(pkg_names)
    assert "pytest" not in pkg_names
    assert "pywin32" not in pkg_names
    assert "colorama" not in pkg_names

    # .env.example contains placeholder only (no actual secret value)
    env_example = (_REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for line in env_example.splitlines():
        stripped = line.strip()
        if stripped.startswith("GEMINI_API_KEY="):
            assert stripped == "GEMINI_API_KEY="

    # .gitignore covers all required secret/cache/model/log/audio patterns
    gitignore = (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", ".streamlit/secrets.toml", ".venv/", "*.bin", "*.wav", "*.log"):
        assert pattern in gitignore
