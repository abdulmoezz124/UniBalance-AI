"""Offline English voice-to-text service powered by faster-whisper.

Design principles:
- Lazy model loading separated cleanly from transcription logic so Streamlit
  layers can cache the model with `@st.cache_resource` without loading it until
  voice input is actually used.
- In-memory audio decoding via `io.BytesIO` (never writes recordings to disk).
- Never transmits audio to Gemini or any external transcription API.
- Handles empty audio, silence, corrupt/unreadable audio, and model failures
  with safe, actionable messages so text input always remains functional.
"""

from __future__ import annotations

import hashlib
import io
import time
from typing import Any, Callable, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_WHISPER_MODEL_SIZE = "base"
DEFAULT_WHISPER_DEVICE = "cpu"
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"
MIN_VALID_AUDIO_BYTES = 44  # Minimum WAV header size


class TranscriptionResult(BaseModel):
    """Structured outcome of an offline Whisper transcription attempt."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    transcript: str = Field(default="")
    audio_hash: str = Field(default="")
    processing_ms: int = Field(default=0, ge=0)
    audio_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    language: str = Field(default="en")
    is_silent: bool = Field(default=False)
    error_code: Optional[str] = Field(default=None)
    error_message: Optional[str] = Field(default=None)


def compute_audio_hash(audio_bytes: bytes) -> str:
    """Return a stable SHA-256 hex digest for deduplicating recordings across reruns."""
    return hashlib.sha256(audio_bytes).hexdigest()


def load_whisper_model(
    model_size: str = DEFAULT_WHISPER_MODEL_SIZE,
    device: str = DEFAULT_WHISPER_DEVICE,
    compute_type: str = DEFAULT_WHISPER_COMPUTE_TYPE,
) -> Any:
    """Lazily import and initialize a CPU-efficient faster-whisper model.

    Uses the standard HuggingFace cache outside the repository with no
    hardcoded paths for local and Streamlit Community Cloud compatibility.
    """
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


def _is_decode_error(exc: Exception) -> bool:
    """Identify corrupt or unsupported audio container/codec errors."""
    mod = type(exc).__module__.lower()
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if mod.startswith("av"):
        return True
    return any(
        tok in name or tok in msg
        for tok in (
            "invaliddata",
            "invalid data",
            "eof",
            "decode",
            "corrupt",
            "format",
            "header",
            "not a valid",
            "no audio",
        )
    )


def decode_audio_to_pcm16k(audio_bytes: bytes, sampling_rate: int = 16000) -> np.ndarray:
    """Decode in-memory audio bytes (WAV, WebM, OGG, MP3, etc.) to 16 kHz mono float32 PCM.

    Uses PyAV directly without the deprecated `metadata_errors` kwarg so it stays
    compatible with both PyAV 19+ and older versions across local and cloud deploys.
    """
    import av

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=sampling_rate,
    )
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(audio_bytes), mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("No audio stream found in recording.")
        stream = audio_streams[0]
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    pcm_int16 = np.concatenate(chunks)
    return pcm_int16.astype(np.float32) / 32768.0


def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    model: Any = None,
    model_loader: Optional[Callable[[], Any]] = None,
    language: str = "en",
    beam_size: int = 1,
    vad_filter: bool = True,
) -> TranscriptionResult:
    """Transcribe in-memory English audio bytes using faster-whisper.

    Never persists audio to disk and never makes external network calls.
    """
    start_perf = time.perf_counter()

    if not audio_bytes or len(audio_bytes) < MIN_VALID_AUDIO_BYTES:
        elapsed = int((time.perf_counter() - start_perf) * 1000)
        return TranscriptionResult(
            ok=False,
            audio_hash=compute_audio_hash(audio_bytes) if audio_bytes else "",
            processing_ms=elapsed,
            language=language,
            error_code="empty_audio",
            error_message=(
                "No valid audio was captured. Please record again or type your "
                "decision directly below."
            ),
        )

    audio_hash = compute_audio_hash(audio_bytes)

    # Decode in memory before loading Whisper so corrupt audio fails fast without loading the model
    try:
        audio_pcm = decode_audio_to_pcm16k(audio_bytes, sampling_rate=16000)
    except Exception:
        elapsed = int((time.perf_counter() - start_perf) * 1000)
        return TranscriptionResult(
            ok=False,
            audio_hash=audio_hash,
            processing_ms=elapsed,
            language=language,
            error_code="invalid_audio",
            error_message=(
                "Could not decode the audio recording. Please record again or type your "
                "decision directly below."
            ),
        )

    if audio_pcm.size == 0:
        elapsed = int((time.perf_counter() - start_perf) * 1000)
        return TranscriptionResult(
            ok=False,
            audio_hash=audio_hash,
            processing_ms=elapsed,
            language=language,
            is_silent=True,
            error_code="silent_audio",
            error_message=(
                "No speech was detected in the recording. Please speak clearly closer to "
                "the microphone or type your decision below."
            ),
        )

    # Resolve model lazily only after audio bytes decode cleanly
    active_model = model
    if active_model is None:
        loader = model_loader if model_loader is not None else load_whisper_model
        try:
            active_model = loader()
        except Exception:
            elapsed = int((time.perf_counter() - start_perf) * 1000)
            return TranscriptionResult(
                ok=False,
                audio_hash=audio_hash,
                processing_ms=elapsed,
                language=language,
                error_code="model_unavailable",
                error_message=(
                    "Offline voice transcription is currently unavailable on this server. "
                    "You can still type your decision directly below."
                ),
            )

    def _run_transcribe(use_vad: bool) -> tuple[str, Optional[float]]:
        segments, info = active_model.transcribe(
            audio_pcm,
            language=language,
            task="transcribe",
            beam_size=beam_size,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=use_vad,
        )
        parts: list[str] = []
        for seg in segments:
            text = getattr(seg, "text", "")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        joined = " ".join(parts).strip()
        duration = getattr(info, "duration", None)
        if duration is not None:
            try:
                duration = max(0.0, round(float(duration), 2))
            except (TypeError, ValueError):
                duration = None
        return joined, duration

    try:
        transcript, duration_s = _run_transcribe(use_vad=vad_filter)
    except Exception as exc:
        # If VAD itself is unsupported in a minimal runtime, fall back once without VAD
        if vad_filter and ("vad" in str(exc).lower() or "onnx" in str(exc).lower()):
            try:
                transcript, duration_s = _run_transcribe(use_vad=False)
            except Exception as retry_exc:
                elapsed = int((time.perf_counter() - start_perf) * 1000)
                is_bad = _is_decode_error(retry_exc)
                return TranscriptionResult(
                    ok=False,
                    audio_hash=audio_hash,
                    processing_ms=elapsed,
                    language=language,
                    error_code="invalid_audio" if is_bad else "transcription_failed",
                    error_message=(
                        "Could not decode the audio recording. Please record again or type your decision below."
                        if is_bad
                        else "Voice transcription failed unexpectedly. Please try again or type your decision below."
                    ),
                )
        else:
            elapsed = int((time.perf_counter() - start_perf) * 1000)
            is_bad = _is_decode_error(exc)
            return TranscriptionResult(
                ok=False,
                audio_hash=audio_hash,
                processing_ms=elapsed,
                language=language,
                error_code="invalid_audio" if is_bad else "transcription_failed",
                error_message=(
                    "Could not decode the audio recording. Please record again or type your decision below."
                    if is_bad
                    else "Voice transcription failed unexpectedly. Please try again or type your decision below."
                ),
            )

    elapsed = int((time.perf_counter() - start_perf) * 1000)

    if not transcript:
        return TranscriptionResult(
            ok=False,
            transcript="",
            audio_hash=audio_hash,
            processing_ms=elapsed,
            audio_duration_seconds=duration_s,
            language=language,
            is_silent=True,
            error_code="silent_audio",
            error_message=(
                "No speech was detected in the recording. Please speak clearly closer to "
                "the microphone or type your decision below."
            ),
        )

    return TranscriptionResult(
        ok=True,
        transcript=transcript,
        audio_hash=audio_hash,
        processing_ms=elapsed,
        audio_duration_seconds=duration_s,
        language=language,
        is_silent=False,
    )
