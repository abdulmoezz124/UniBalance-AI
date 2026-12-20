"""External services package for UniBalance AI."""

from services.gemini_service import (
    AIProposalOption,
    AIRevisedOption,
    DEFAULT_MODEL_PRIORITY,
    ExtractedAssumption,
    ExtractedCommitment,
    ExtractedSituation,
    ExtractedTask,
    GeminiCallResult,
    GeminiService,
    ModelAttempt,
    ProposalBatch,
    RevisionBatch,
)
from services.voice_service import (
    DEFAULT_WHISPER_COMPUTE_TYPE,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_MODEL_SIZE,
    TranscriptionResult,
    compute_audio_hash,
    load_whisper_model,
    transcribe_audio_bytes,
)

__all__ = [
    "AIProposalOption",
    "AIRevisedOption",
    "DEFAULT_MODEL_PRIORITY",
    "DEFAULT_WHISPER_COMPUTE_TYPE",
    "DEFAULT_WHISPER_DEVICE",
    "DEFAULT_WHISPER_MODEL_SIZE",
    "ExtractedAssumption",
    "ExtractedCommitment",
    "ExtractedSituation",
    "ExtractedTask",
    "GeminiCallResult",
    "GeminiService",
    "ModelAttempt",
    "ProposalBatch",
    "RevisionBatch",
    "TranscriptionResult",
    "compute_audio_hash",
    "load_whisper_model",
    "transcribe_audio_bytes",
]
