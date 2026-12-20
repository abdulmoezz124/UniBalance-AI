"""Offline tests for services/voice_service.py and ui/voice_input.py state management.

No live Gemini API calls are performed.
"""

from __future__ import annotations

from datetime import datetime
import io
from types import SimpleNamespace
from typing import Any
import wave

import numpy as np

from core.agent import AgentDecisionResult, AgentMetrics, AgentRecommendation, AgentStatus
from core.engine import load_demo_profiles
from core.schemas import PKT_TZ
from services.voice_service import (
    TranscriptionResult,
    compute_audio_hash,
    transcribe_audio_bytes,
)
from ui.voice_input import (
    KEY_AGENT_RESULT,
    KEY_ANALYSIS_ELAPSED_MS,
    KEY_AUDIO_WIDGET_VERSION,
    KEY_DECISION_TEXT,
    KEY_LAST_AUDIO_BYTES,
    KEY_LAST_AUDIO_HASH,
    KEY_LAST_TRANSCRIPTION,
    clear_input_state,
    handle_new_audio_recording,
    init_input_state,
    should_transcribe_audio,
    submit_decision_analysis,
)


def _make_wav_bytes(duration_seconds: float = 0.25, sample_rate: int = 16000) -> bytes:
    """Create a valid in-memory PCM WAV buffer (no disk writes)."""
    buf = io.BytesIO()
    n_frames = int(duration_seconds * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


class _MockWhisperModel:
    def __init__(self, texts: list[str], duration: float = 2.5, exc: Exception | None = None) -> None:
        self._texts = texts
        self._duration = duration
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[list[Any], Any]:
        self.calls.append({"audio_type": type(audio), "kwargs": kwargs})
        if self._exc is not None:
            raise self._exc
        segments = [SimpleNamespace(text=t) for t in self._texts]
        info = SimpleNamespace(duration=self._duration, language="en")
        return segments, info


# ---------------------------------------------------------------------------
# Voice Service Tests (Mocked Whisper)
# ---------------------------------------------------------------------------


def test_successful_transcription_with_mocked_whisper() -> None:
    wav = _make_wav_bytes()
    mock_model = _MockWhisperModel(["  I have Rs 3000 left ", " for five days. "], duration=3.2)

    res = transcribe_audio_bytes(wav, model=mock_model)

    assert res.ok is True
    assert res.transcript == "I have Rs 3000 left for five days."
    assert res.audio_hash == compute_audio_hash(wav)
    assert res.audio_duration_seconds == 3.2
    assert res.is_silent is False
    assert res.error_code is None
    assert len(mock_model.calls) == 1
    assert mock_model.calls[0]["audio_type"] is np.ndarray
    assert mock_model.calls[0]["kwargs"]["language"] == "en"
    assert mock_model.calls[0]["kwargs"]["beam_size"] == 1
    assert mock_model.calls[0]["kwargs"]["vad_filter"] is True


def test_empty_and_silent_recordings_handled_cleanly() -> None:
    loader_called = False

    def fail_if_called() -> Any:
        nonlocal loader_called
        loader_called = True
        return _MockWhisperModel([])

    # Empty bytes -> rejected before loading model (lazy loading preserved)
    res_empty = transcribe_audio_bytes(b"", model_loader=fail_if_called)
    assert res_empty.ok is False
    assert res_empty.error_code == "empty_audio"
    assert loader_called is False

    # Silent recording -> model returns no speech segments
    wav = _make_wav_bytes()
    silent_model = _MockWhisperModel(["   ", ""])
    res_silent = transcribe_audio_bytes(wav, model=silent_model)
    assert res_silent.ok is False
    assert res_silent.is_silent is True
    assert res_silent.error_code == "silent_audio"
    assert "No speech" in (res_silent.error_message or "")


def test_invalid_audio_and_transcription_and_model_failures() -> None:
    corrupt_bytes = b"not-a-real-audio-file-" * 10
    valid_wav = _make_wav_bytes()

    # Corrupt bytes fail fast during in-memory PyAV decoding without even loading Whisper
    res_corrupt = transcribe_audio_bytes(corrupt_bytes)
    assert res_corrupt.ok is False
    assert res_corrupt.error_code == "invalid_audio"

    runtime_err_model = _MockWhisperModel([], exc=RuntimeError("Unexpected inference crash"))
    res_fail = transcribe_audio_bytes(valid_wav, model=runtime_err_model)
    assert res_fail.ok is False
    assert res_fail.error_code == "transcription_failed"

    def broken_loader() -> Any:
        raise RuntimeError("Whisper weights missing")

    res_unavail = transcribe_audio_bytes(valid_wav, model_loader=broken_loader)
    assert res_unavail.ok is False
    assert res_unavail.error_code == "model_unavailable"


# ---------------------------------------------------------------------------
# Streamlit Session-State Flow Tests (Pure State Controller)
# ---------------------------------------------------------------------------


def test_duplicate_recording_prevention_and_edit_preservation() -> None:
    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id="profile_lahore_hostel")

    audio_1 = _make_wav_bytes(0.25)
    tx_calls = 0

    def fake_transcriber(b: bytes) -> TranscriptionResult:
        nonlocal tx_calls
        tx_calls += 1
        return TranscriptionResult(
            ok=True,
            transcript=f"Transcribed text #{tx_calls}",
            audio_hash=compute_audio_hash(b),
            processing_ms=120,
        )

    # First recording transcribes once and populates editable text box
    assert should_transcribe_audio(state, audio_1) is True
    res1 = handle_new_audio_recording(state, audio_1, transcriber=fake_transcriber)
    assert res1 is not None and res1.ok is True
    assert tx_calls == 1
    assert state[KEY_DECISION_TEXT] == "Transcribed text #1"

    # User edits the transcript
    state[KEY_DECISION_TEXT] = "User corrected: Rs. 3000 for 5 days, dinner Rs. 800."

    # Ordinary Streamlit rerun with identical recording MUST NOT retranscribe or overwrite edits
    assert should_transcribe_audio(state, audio_1) is False
    res_dup = handle_new_audio_recording(state, audio_1, transcriber=fake_transcriber)
    assert res_dup is None
    assert tx_calls == 1
    assert state[KEY_DECISION_TEXT] == "User corrected: Rs. 3000 for 5 days, dinner Rs. 800."

    # A brand-new recording (different bytes/hash) transcribes once cleanly
    audio_2 = _make_wav_bytes(0.35)
    assert should_transcribe_audio(state, audio_2) is True
    res2 = handle_new_audio_recording(state, audio_2, transcriber=fake_transcriber)
    assert res2 is not None and res2.ok is True
    assert tx_calls == 2
    assert state[KEY_DECISION_TEXT] == "Transcribed text #2"


def test_clear_reset_and_user_isolation() -> None:
    state_a: dict[str, Any] = {}
    state_b: dict[str, Any] = {}
    init_input_state(state_a)
    init_input_state(state_b)

    audio_a = _make_wav_bytes(0.2)
    handle_new_audio_recording(
        state_a,
        audio_a,
        transcriber=lambda b: TranscriptionResult(
            ok=True, transcript="User A private note", audio_hash=compute_audio_hash(b)
        ),
    )
    assert state_a[KEY_DECISION_TEXT] == "User A private note"
    assert state_b[KEY_DECISION_TEXT] == ""
    assert state_b[KEY_LAST_AUDIO_BYTES] is None

    prev_version = state_a[KEY_AUDIO_WIDGET_VERSION]
    clear_input_state(state_a)
    assert state_a[KEY_AUDIO_WIDGET_VERSION] == prev_version + 1
    assert state_a[KEY_DECISION_TEXT] == ""
    assert state_a[KEY_LAST_AUDIO_HASH] is None
    assert state_a[KEY_LAST_AUDIO_BYTES] is None
    assert state_a[KEY_LAST_TRANSCRIPTION] is None
    assert state_a[KEY_AGENT_RESULT] is None


def test_text_only_no_auto_gemini_and_explicit_submission_uses_edited_text() -> None:
    profile = load_demo_profiles()[0]
    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id=profile.id)

    agent_calls: list[dict[str, Any]] = []

    def spy_agent(**kwargs: Any) -> AgentDecisionResult:
        agent_calls.append(kwargs)
        return AgentDecisionResult(
            status=AgentStatus.COMPLETED,
            recommendation=AgentRecommendation(
                recommended_option_id="opt_1",
                recommended_option_title="Balanced Dinner",
                explanation="Verified feasible.",
            ),
            metrics=AgentMetrics(logical_gemini_calls=2, actual_api_requests=2),
        )

    # Empty input -> disabled / does NOT call agent
    assert submit_decision_analysis(state, profile=profile, agent_runner=spy_agent) is None
    assert len(agent_calls) == 0

    # Record & transcribe -> STILL zero agent calls
    audio = _make_wav_bytes(0.2)
    handle_new_audio_recording(
        state,
        audio,
        transcriber=lambda b: TranscriptionResult(
            ok=True,
            transcript="Raw transcript with typo Rs 300",
            audio_hash=compute_audio_hash(b),
        ),
    )
    assert len(agent_calls) == 0

    # User corrects typo before clicking Analyze
    state[KEY_DECISION_TEXT] = "Corrected text: I have Rs 3000 for 5 days."
    assert len(agent_calls) == 0

    # Explicit Analyze click submits the FINAL EDITED text
    ref = datetime(2026, 12, 20, 16, 0, tzinfo=PKT_TZ)
    res = submit_decision_analysis(
        state,
        profile=profile,
        reference_time=ref,
        agent_runner=spy_agent,
    )
    assert res is not None
    assert len(agent_calls) == 1
    assert agent_calls[0]["user_text"] == "Corrected text: I have Rs 3000 for 5 days."
    assert agent_calls[0]["selected_profile"].id == profile.id
    assert state[KEY_AGENT_RESULT] is res
    assert isinstance(state[KEY_ANALYSIS_ELAPSED_MS], int)
