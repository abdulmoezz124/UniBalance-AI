"""Agentic decision orchestration loop combining Gemini with Phase 3 Python verification.

Workflow:
- Stage A: Gemini extracts structured student facts from natural English.
- Stage B: Python calculates authoritative baseline financial and time constraints.
- Stage C: Gemini proposes exactly three meaningfully different decision options.
- Stage D: Python evaluates and independently verifies every proposal.
- Stage E: At most ONE combined AI revision round for repairable rejected proposals.
- Stage F: Deterministic Python fallback if no AI proposal passes verification.

Python owns all final scheduling, financial arithmetic, verification, and ranking.
Assumption edits recalculate deterministically with ZERO Gemini API calls.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta
import difflib
from enum import Enum
import re
import time
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.engine import (
    _parse_deadline_value,
    compute_horizon_end,
    evaluate_option,
    expand_protected_windows,
    forecast_finances,
    recalculate_with_assumptions,
    replan_after_disruption,
    schedule_tasks,
    subtract_intervals,
)
from core.profiles import PersonalProfileData
from core.timetable import (
    build_effective_commitments,
    deduplicate_commitments,
)
from core.schemas import (
    AcademicTask,
    Assumption,
    AssumptionSource,
    AuditEntry,
    CommitmentCategory,
    DeadlineRisk,
    DecisionOption,
    DecisionResult,
    DecisionScenario,
    FinancialState,
    FixedCommitment,
    OptionEvaluation,
    PKT_TZ,
    StudentProfile,
    VerificationStatus,
)
from core.verifier import (
    generate_deterministic_fallback,
    generate_deterministic_fallback_options,
)
from services.gemini_service import (
    AIProposalOption,
    AIRevisedOption,
    ExtractedSituation,
    GeminiService,
)

MAX_LOGICAL_GEMINI_CALLS = 3

_DEADLINE_RISK_SCORE: dict[DeadlineRisk, int] = {
    DeadlineRisk.LOW: 4,
    DeadlineRisk.MODERATE: 3,
    DeadlineRisk.HIGH: 2,
    DeadlineRisk.CRITICAL: 1,
    DeadlineRisk.IMPOSSIBLE: 0,
}

RANKING_CRITERIA_DOCS: list[str] = [
    "1. Hard constraints first: only independently VERIFIED options (all mandatory deadlines met, no financial shortfall, no protected sleep/commitment violations) are eligible.",
    "2. Reasonable safety margins: prefer verified options with >= 30 min mandatory deadline slack and a healthy cash cushion (min(Rs. 100, 20% of daily essential expense)).",
    "3. Balanced wellbeing & user preferences: among verified options with healthy margins, prefer fulfilling meaningful user/social activities over default postponement unless the student requests pure conservation.",
    "4. Risk & buffer tie-breakers: lower deadline risk tier, higher projected remaining balance (PKR), more remaining free time (minutes), then stable option ID.",
]


# ---------------------------------------------------------------------------
# Public Agent Models
# ---------------------------------------------------------------------------


class OptionSource(str, Enum):
    """Provenance of each evaluated option for UI transparency and audit logs."""

    USER_REQUEST = "user_request"
    AI = "ai"
    AI_REVISION = "ai_revision"
    PYTHON_FALLBACK = "python_fallback"
    SCENARIO_PRESET = "scenario_preset"


class AgentStatus(str, Enum):
    """High-level outcome of an agent decision run."""

    COMPLETED = "COMPLETED"
    NEEDS_INPUT = "NEEDS_INPUT"
    NO_FEASIBLE_SOLUTION = "NO_FEASIBLE_SOLUTION"
    PYTHON_ONLY_FALLBACK = "PYTHON_ONLY_FALLBACK"


class ResultOutcomeCategory(str, Enum):
    """Explicit user-facing classification separating AI failures from constraint infeasibility."""

    SUCCESSFUL_ANALYSIS = "successful_analysis"
    MISSING_REQUIRED_INFO = "missing_required_info"
    GENUINE_INFEASIBILITY = "genuine_infeasibility"
    AI_SERVICE_UNAVAILABLE = "ai_service_unavailable"
    INVALID_AI_RESPONSE = "invalid_ai_response"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"


class AgentRecommendation(BaseModel):
    """Transparent deterministic recommendation grounded strictly in verified facts."""

    model_config = ConfigDict(extra="forbid")

    recommended_option_id: Optional[str] = None
    recommended_option_title: Optional[str] = None
    source: Optional[OptionSource] = None
    explanation: str = Field(min_length=1)
    decision_factors: list[str] = Field(default_factory=list)
    ranking_criteria: list[str] = Field(default_factory=lambda: list(RANKING_CRITERIA_DOCS))
    ai_explanation_outdated: bool = Field(default=False)


class AgentMetrics(BaseModel):
    """Telemetry for Gemini calls, transport requests, stage timings, and fallback state."""

    model_config = ConfigDict(extra="forbid")

    logical_gemini_calls: int = Field(default=0, ge=0)
    actual_api_requests: int = Field(default=0, ge=0)
    models_used: list[str] = Field(default_factory=list)
    models_attempted: list[str] = Field(default_factory=list)
    total_gemini_elapsed_ms: int = Field(default=0, ge=0)
    extraction_ms: int = Field(default=0, ge=0)
    python_baseline_ms: int = Field(default=0, ge=0)
    proposal_generation_ms: int = Field(default=0, ge=0)
    verification_ms: int = Field(default=0, ge=0)
    revision_ms: int = Field(default=0, ge=0)
    total_elapsed_ms: int = Field(default=0, ge=0)
    request_log: list[dict[str, Any]] = Field(default_factory=list)
    python_only_mode: bool = Field(default=False)
    gemini_error: Optional[str] = None
    gemini_error_code: Optional[str] = None


class AgentDecisionResult(BaseModel):
    """UI-ready, JSON-serializable output of the full agentic decision workflow."""

    model_config = ConfigDict(extra="forbid")

    status: AgentStatus
    outcome_category: Optional[ResultOutcomeCategory] = None
    scenario: Optional[DecisionScenario] = None
    decision_result: Optional[DecisionResult] = None
    recommendation: Optional[AgentRecommendation] = None
    option_sources: dict[str, OptionSource] = Field(default_factory=dict)
    option_caveats: dict[str, list[str]] = Field(default_factory=dict)
    assumptions: list[Assumption] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    rejected_original_proposals: list[OptionEvaluation] = Field(default_factory=list)
    revision_attempted: bool = Field(default=False)
    revision_succeeded: bool = Field(default=False)
    fallback_used: bool = Field(default=False)
    manual_fallback_used: bool = Field(default=False)
    user_preferences: list[str] = Field(default_factory=list)
    audit_log: list[AuditEntry] = Field(default_factory=list)
    metrics: AgentMetrics = Field(default_factory=AgentMetrics)
    pending_draft: Optional[dict[str, Any]] = Field(default=None)


def classify_agent_outcome(result: AgentDecisionResult) -> ResultOutcomeCategory:
    """Classify an AgentDecisionResult cleanly without confusing AI errors with infeasibility."""
    if result.status == AgentStatus.NEEDS_INPUT:
        return ResultOutcomeCategory.MISSING_REQUIRED_INFO

    # Extraction / API failure before any deterministic scenario evaluation occurred
    if result.scenario is None and result.decision_result is None:
        if result.outcome_category in (
            ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE,
            ResultOutcomeCategory.INVALID_AI_RESPONSE,
        ):
            return result.outcome_category
        if result.metrics.gemini_error_code == "malformed_response":
            return ResultOutcomeCategory.INVALID_AI_RESPONSE
        return ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE

    if result.status == AgentStatus.NO_FEASIBLE_SOLUTION:
        return ResultOutcomeCategory.GENUINE_INFEASIBILITY

    if (
        result.manual_fallback_used
        or result.fallback_used
        or result.metrics.python_only_mode
    ):
        return ResultOutcomeCategory.DETERMINISTIC_FALLBACK

    return ResultOutcomeCategory.SUCCESSFUL_ANALYSIS


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _slugify(text: str, prefix: str, index: int) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    base = cleaned[:28] if cleaned else f"item_{index}"
    return f"{prefix}_{index}_{base}"


def _ensure_unique_id(candidate: str, used: set[str]) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", candidate.strip()).strip("_") or "opt"
    if cleaned not in used:
        used.add(cleaned)
        return cleaned
    suffix = 2
    while f"{cleaned}_{suffix}" in used:
        suffix += 1
    unique = f"{cleaned}_{suffix}"
    used.add(unique)
    return unique


def _parse_pkt_iso(raw: Optional[str]) -> Optional[datetime]:
    """Parse an ISO 8601 timestamp into whole-minute Asia/Karachi datetime."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        dt = dt.replace(tzinfo=PKT_TZ)
    else:
        dt = dt.astimezone(PKT_TZ)
    return dt.replace(second=0, microsecond=0)


def _format_minute_of_day(minute_of_day: int) -> str:
    return f"{minute_of_day // 60:02d}:{minute_of_day % 60:02d}"


def _profile_to_extraction_context(
    profile: StudentProfile,
    personal_profile: Optional[PersonalProfileData] = None,
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """Authoritative compact profile context for Stage A extraction."""
    ctx: dict[str, Any] = {
        "city": profile.city,
        "student_type": profile.student_type,
        "default_daily_essential_pkr": profile.default_daily_essential_pkr,
        "min_sleep_minutes": profile.min_sleep_minutes,
        "protected_windows": [
            {
                "label": w.label,
                "category": w.category,
                "start": _format_minute_of_day(w.start_minute_of_day),
                "duration_min": w.duration_minutes,
            }
            for w in profile.protected_windows
        ],
    }
    if personal_profile is not None:
        fs = personal_profile.financial_state
        ref_ctx = reference_time if reference_time is not None else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
        eff_comms = build_effective_commitments(
            personal_profile,
            reference_time=ref_ctx,
        )
        ctx["saved_profile"] = {
            "balance_pkr": fs.current_balance_pkr,
            "days_until_allowance": fs.days_until_allowance,
            "daily_essential_pkr": fs.essential_daily_expense_pkr,
            "reserved_pkr": fs.reserved_upcoming_payments_pkr,
            "tasks": [
                {
                    "id": t.id,
                    "title": t.title,
                    "remaining_minutes": t.remaining_minutes,
                    "deadline_iso": t.deadline.astimezone(PKT_TZ).isoformat(),
                }
                for t in personal_profile.tasks
            ],
            "fixed_commitments": [
                {
                    "title": c.title,
                    "category": c.category.value,
                    "start_iso": c.start_time.astimezone(PKT_TZ).isoformat(),
                    "end_iso": c.end_time.astimezone(PKT_TZ).isoformat(),
                }
                for c in eff_comms
            ],
        }
    return ctx


_SMALL_NUMBER_WORDS: dict[int, tuple[str, ...]] = {
    0: ("zero", "none", "no"),
    1: ("one", "a ", "single"),
    2: ("two",),
    3: ("three",),
    4: ("four",),
    5: ("five",),
    6: ("six",),
    7: ("seven", "a week", "one week"),
    8: ("eight",),
    9: ("nine",),
    10: ("ten",),
    12: ("twelve",),
    14: ("fourteen", "two weeks"),
    15: ("fifteen",),
    20: ("twenty",),
    30: ("thirty", "a month", "one month"),
}

_GENERIC_TASK_TOKENS: frozenset[str] = frozenset(
    {
        "assignment",
        "assignments",
        "assistant",
        "project",
        "homework",
        "course",
        "class",
        "study",
        "paper",
        "report",
        "exam",
        "quiz",
        "task",
        "tasks",
        "work",
        "prep",
        "preparation",
        "submission",
        "deadline",
        "final",
        "midterm",
    }
)


_CLOCK_TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b", re.IGNORECASE)


def _strip_clock_times(text: str) -> str:
    """Remove clock expressions like '7 PM' or '9:30 AM' so clock hours never mimic money or days."""
    return _CLOCK_TIME_RE.sub(" ", text)


def _text_explicitly_mentions_number(user_text: str, value: int) -> bool:
    """Return True if `user_text` explicitly states `value` (excluding clock times like '7 PM')."""
    if not user_text or not user_text.strip():
        return True
    low = _strip_clock_times(user_text).lower()
    if re.search(rf"(?<!\d){value}(?!\d)", low):
        return True
    comma_fmt = f"{value:,}"
    if comma_fmt != str(value) and re.search(rf"(?<!\d){re.escape(comma_fmt)}(?!\d)", low):
        return True
    if value >= 1000 and value % 100 == 0:
        k_val = value / 1000.0
        k_str = str(int(k_val)) if k_val.is_integer() else f"{k_val:g}"
        if re.search(rf"(?<!\d){re.escape(k_str)}\s*k\b", low):
            return True
    for word in _SMALL_NUMBER_WORDS.get(value, ()):
        if re.search(rf"\b{re.escape(word.strip())}\b", low):
            return True
    return False


def _text_explicitly_mentions_days(user_text: str, days: int) -> bool:
    """Return True if `user_text` explicitly states a day/week horizon matching `days`."""
    if not user_text or not user_text.strip():
        return True
    low = _strip_clock_times(user_text).lower()
    has_day_unit = bool(
        re.search(r"\b(?:day|days|week|weeks|month|months|allowance|payday|remaining|left)\b", low)
    )
    if not has_day_unit:
        return False
    return _text_explicitly_mentions_number(low, days)


def _text_explicitly_mentions_duration(user_text: str, minutes: int) -> bool:
    """Return True if `user_text` mentions a duration matching `minutes` (in mins or hours)."""
    if not user_text or not user_text.strip():
        return True
    low = user_text.lower()
    if _text_explicitly_mentions_number(low, minutes) and re.search(r"\b(?:min|mins|minute|minutes)\b", low):
        return True
    if minutes % 60 == 0:
        hrs = minutes // 60
        if _text_explicitly_mentions_number(low, hrs) and re.search(r"\b(?:h|hr|hrs|hour|hours)\b", low):
            return True
    if minutes % 30 == 0 and minutes % 60 != 0:
        hrs_half = minutes / 60.0
        if f"{hrs_half:g}" in low and re.search(r"\b(?:h|hr|hrs|hour|hours)\b", low):
            return True
    return False


def _match_saved_task(
    raw_title: str,
    saved_tasks: list[AcademicTask],
    already_matched_ids: set[str],
) -> Optional[AcademicTask]:
    """Match an extracted task title against saved personal profile tasks to prevent duplication."""
    clean_raw = re.sub(r"\s+", " ", raw_title.strip().lower())
    if not clean_raw:
        return None
    raw_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", clean_raw)
        if len(tok) >= 4 and tok not in _GENERIC_TASK_TOKENS
    }

    best_match: Optional[AcademicTask] = None
    best_score = 0.0
    for st in saved_tasks:
        if st.id in already_matched_ids:
            continue
        clean_saved = re.sub(r"\s+", " ", st.title.strip().lower())
        if clean_raw == clean_saved:
            return st
        if clean_raw in clean_saved or clean_saved in clean_raw:
            return st
        ratio = difflib.SequenceMatcher(None, clean_raw, clean_saved).ratio()
        saved_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", clean_saved)
            if len(tok) >= 4 and tok not in _GENERIC_TASK_TOKENS
        }
        shared_domain = raw_tokens & saved_tokens
        score = ratio + (0.25 if shared_domain else 0.0)
        if (ratio >= 0.72 or (shared_domain and ratio >= 0.45)) and score > best_score:
            best_score = score
            best_match = st
    return best_match


def _is_missing_item_already_resolved(
    text: str,
    *,
    has_balance: bool,
    has_days: bool,
    has_daily_essential: bool,
    has_reserved: bool,
    has_tasks: bool,
    has_sleep: bool,
    unresolved_task_titles: list[str],
) -> bool:
    """Reconcile AI missing-info/clarification text against already-known structured data.

    Never suppresses genuine missing details (such as an unresolved newly mentioned task,
    an unquantified expense/activity cost, or an explicit contradiction).
    """
    low = text.strip().lower()
    if not low:
        return True

    # Never suppress a question that specifically refers to an unresolved task
    for ut in unresolved_task_titles:
        if ut and ut.lower() in low:
            return False

    # Contradiction / ambiguity markers should never be silently suppressed
    if any(kw in low for kw in ("contradict", "conflict", "which one", "clarify whether")):
        return False

    if has_daily_essential and "essential" in low and ("daily" in low or "expense" in low or "living" in low):
        return True
    if has_balance and any(kw in low for kw in ("balance", "how much money", "available money", "available fund", "current budget", "cash available")):
        return True
    if has_days and any(kw in low for kw in ("days until", "next allowance", "allowance horizon", "days remain", "how many days")):
        return True
    if has_reserved and any(kw in low for kw in ("reserved expense", "reserved payment", "upcoming bill", "upcoming fee")):
        return True
    if has_sleep and any(kw in low for kw in ("sleep schedule", "bedtime", "wake-up", "sleep hours")):
        return True
    if has_tasks and any(
        kw in low
        for kw in (
            "pending assignment",
            "any assignment",
            "academic assignment",
            "pending deadline",
            "academic deadline",
            "upcoming assignment",
            "any upcoming deadline",
            "pending task",
            "coursework",
            "homework",
        )
    ):
        # Only suppress generic "do you have assignments/deadlines?" if not asking about a specific missing duration
        if not any(kw in low for kw in ("how long", "how many minutes", "how many hours", "duration", "effort")):
            return True
    return False


def _record_gemini_metrics(
    metrics: AgentMetrics, call_result: Any, stage: str
) -> None:
    metrics.logical_gemini_calls += 1
    metrics.actual_api_requests += call_result.request_count
    metrics.total_gemini_elapsed_ms += call_result.elapsed_ms
    if call_result.model_used and call_result.model_used not in metrics.models_used:
        metrics.models_used.append(call_result.model_used)
    for m_name in getattr(call_result, "models_attempted", []):
        if m_name and m_name not in metrics.models_attempted:
            metrics.models_attempted.append(m_name)
    if not call_result.ok:
        if call_result.error_message:
            metrics.gemini_error = call_result.error_message
        if getattr(call_result, "error_code", None):
            metrics.gemini_error_code = call_result.error_code
    for attempt in getattr(call_result, "attempts", []):
        if attempt.model and attempt.model not in metrics.models_attempted:
            metrics.models_attempted.append(attempt.model)
        metrics.request_log.append(
            {
                "stage": stage,
                "model": attempt.model,
                "outcome": "ok" if attempt.ok else "failed",
                "elapsed_ms": attempt.elapsed_ms,
                "ok": attempt.ok,
                "error_code": attempt.error_code,
                "http_status": attempt.http_status,
                "error_message": attempt.error_message,
                "fallback_reason": getattr(attempt, "fallback_reason", None),
            }
        )


def _is_fuzzy_deadline_phrase(deadline_text: str) -> bool:
    """Detect relative time-of-day phrases lacking an explicit clock hour."""
    low = deadline_text.strip().lower()
    if not low:
        return False
    has_clock_digit = bool(re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", low))
    if has_clock_digit:
        return False
    return any(
        tok in low
        for tok in ("morning", "afternoon", "evening", "night", "tonight", "tomorrow", "end of day", "eod")
    )


def _build_scenario_from_extraction(
    *,
    extracted: ExtractedSituation,
    profile: StudentProfile,
    reference_time: datetime,
    existing_commitments: Optional[list[FixedCommitment]] = None,
    personal_profile: Optional[PersonalProfileData] = None,
    user_text: str = "",
) -> tuple[
    Optional[DecisionScenario],
    Optional[DecisionOption],
    list[Assumption],
    list[str],
    list[str],
    Optional[dict[str, Any]],
]:
    """Merge Gemini extraction with StudentProfile using strict precedence.

    Precedence: Explicit user information > selected profile > AI estimate.
    Every task deadline is bound to a stable `task.<task_id>.deadline` assumption
    so users can confirm, edit, or add deadlines with zero Gemini calls.
    """
    ref_pkt = reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
    missing_info: list[str] = []
    questions: list[str] = []
    assumptions: list[Assumption] = []
    used_assumption_ids: set[str] = set()

    def _add_assumption(
        *,
        aid: str,
        key: str,
        label: str,
        value: int | float | str | bool,
        unit: str,
        source: AssumptionSource,
        justification: str,
        requires_confirmation: bool,
        editable: bool = True,
    ) -> None:
        unique_id = _ensure_unique_id(aid, used_assumption_ids)
        assumptions.append(
            Assumption(
                id=unique_id,
                key=key,
                label=label,
                value=value,
                unit=unit,
                source=source,
                justification=justification,
                requires_confirmation=requires_confirmation,
                editable=editable,
            )
        )

    # 1. Financial fields (explicit user > saved personal profile > demo profile default)
    saved_fs = personal_profile.financial_state if personal_profile is not None else None

    if extracted.available_balance_pkr is not None:
        balance: Optional[int] = extracted.available_balance_pkr
        echoed_saved_bal = (
            saved_fs is not None
            and balance == saved_fs.current_balance_pkr
            and bool(user_text.strip())
            and not _text_explicitly_mentions_number(user_text, saved_fs.current_balance_pkr)
        )
        balance_from_profile = echoed_saved_bal
    elif saved_fs is not None:
        balance = saved_fs.current_balance_pkr
        balance_from_profile = True
    else:
        balance = None
        balance_from_profile = False

    if balance is None:
        missing_info.append("current available balance (PKR)")
        questions.append("How much money (in PKR) do you currently have available?")
    elif balance < 0:
        missing_info.append("valid non-negative available balance (PKR)")
        questions.append("Please confirm a valid non-negative available balance in PKR.")
    else:
        _add_assumption(
            aid="asm_balance",
            key="financial.current_balance_pkr",
            label="Current Available Balance",
            value=balance,
            unit="PKR",
            source=AssumptionSource.PROFILE if balance_from_profile else AssumptionSource.USER,
            justification=(
                f"Loaded from {profile.name}'s saved profile (override in your text or Edit Assumptions)."
                if balance_from_profile
                else "Explicitly stated by the student."
            ),
            requires_confirmation=False,
        )

    if extracted.days_until_allowance is not None:
        days: Optional[int] = extracted.days_until_allowance
        echoed_saved_days = (
            saved_fs is not None
            and days == saved_fs.days_until_allowance
            and bool(user_text.strip())
            and not _text_explicitly_mentions_days(user_text, saved_fs.days_until_allowance)
        )
        days_from_profile = echoed_saved_days
    elif saved_fs is not None:
        days = saved_fs.days_until_allowance
        days_from_profile = True
    else:
        days = None
        days_from_profile = False

    if days is None:
        missing_info.append("days until next allowance")
        questions.append("How many days remain until your next allowance or income?")
    elif days < 0:
        missing_info.append("valid non-negative days until allowance")
        questions.append("Please confirm a valid non-negative number of days until allowance.")
    else:
        _add_assumption(
            aid="asm_days",
            key="financial.days_until_allowance",
            label="Days Until Next Allowance",
            value=days,
            unit="days",
            source=AssumptionSource.PROFILE if days_from_profile else AssumptionSource.USER,
            justification=(
                f"Loaded from {profile.name}'s saved profile."
                if days_from_profile
                else "Explicitly stated by the student."
            ),
            requires_confirmation=False,
        )

    if extracted.essential_daily_expense_pkr is not None and extracted.essential_daily_expense_pkr >= 0:
        daily_essential = extracted.essential_daily_expense_pkr
        echoed_saved_daily = (
            saved_fs is not None
            and daily_essential == saved_fs.essential_daily_expense_pkr
            and bool(user_text.strip())
            and not _text_explicitly_mentions_number(user_text, saved_fs.essential_daily_expense_pkr)
        )
        _add_assumption(
            aid="asm_daily_essential",
            key="financial.essential_daily_expense_pkr",
            label="Essential Daily Living Expense",
            value=daily_essential,
            unit="PKR",
            source=AssumptionSource.PROFILE if echoed_saved_daily else AssumptionSource.USER,
            justification=(
                f"Loaded from {profile.name}'s saved profile."
                if echoed_saved_daily
                else "Explicitly stated by the student (overrides profile default)."
            ),
            requires_confirmation=False,
        )
    else:
        daily_essential = (
            saved_fs.essential_daily_expense_pkr
            if saved_fs is not None
            else profile.default_daily_essential_pkr
        )
        _add_assumption(
            aid="asm_daily_essential",
            key="financial.essential_daily_expense_pkr",
            label="Essential Daily Living Expense",
            value=daily_essential,
            unit="PKR",
            source=AssumptionSource.PROFILE,
            justification=(
                f"Loaded from {profile.name}'s saved profile."
                if saved_fs is not None
                else f"Using default daily essential expense from {profile.name}'s profile."
            ),
            requires_confirmation=saved_fs is None,
        )

    if extracted.reserved_upcoming_payments_pkr is not None:
        reserved_base = max(0, extracted.reserved_upcoming_payments_pkr)
        echoed_saved_res = (
            saved_fs is not None
            and reserved_base == saved_fs.reserved_upcoming_payments_pkr
            and saved_fs.reserved_upcoming_payments_pkr > 0
            and bool(user_text.strip())
            and not _text_explicitly_mentions_number(user_text, saved_fs.reserved_upcoming_payments_pkr)
        )
        reserved_from_profile = echoed_saved_res
    elif saved_fs is not None:
        reserved_base = max(0, saved_fs.reserved_upcoming_payments_pkr)
        reserved_from_profile = saved_fs.reserved_upcoming_payments_pkr > 0
    else:
        reserved_base = 0
        reserved_from_profile = False

    extra_expense = max(0, extracted.additional_expense_pkr or 0)
    reserved_total = reserved_base + extra_expense
    if reserved_total > 0:
        _add_assumption(
            aid="asm_reserved",
            key="financial.reserved_upcoming_payments_pkr",
            label="Reserved & Unexpected Payments",
            value=reserved_total,
            unit="PKR",
            source=(
                AssumptionSource.PROFILE
                if (reserved_from_profile and extra_expense == 0)
                else AssumptionSource.USER
            ),
            justification=(
                f"Loaded Rs. {reserved_base} reserved expenses from {profile.name}'s saved profile."
                if (reserved_from_profile and extra_expense == 0)
                else (
                    f"Includes Rs. {reserved_base} reserved payments and Rs. {extra_expense} "
                    f"additional unexpected expense."
                )
            ),
            requires_confirmation=False,
        )

    # 2. Tasks — reconcile extracted tasks against saved personal profile tasks without duplication
    tasks: list[AcademicTask] = []
    draft_tasks: list[dict[str, Any]] = []
    used_task_ids: set[str] = set()
    matched_ai_assumption_indices: set[int] = set()
    matched_saved_task_ids: set[str] = set()
    unresolved_task_titles: list[str] = []
    saved_tasks = list(personal_profile.tasks) if personal_profile is not None else []

    for idx, raw_task in enumerate(extracted.tasks, start=1):
        title_clean = raw_task.title.strip()
        zero_based = idx - 1
        matched_saved = _match_saved_task(title_clean, saved_tasks, matched_saved_task_ids)
        if matched_saved is not None:
            matched_saved_task_ids.add(matched_saved.id)
            task_id = _ensure_unique_id(matched_saved.id, used_task_ids)
            resolved_title = matched_saved.title
        else:
            task_id = _ensure_unique_id(_slugify(title_clean, "task", idx), used_task_ids)
            resolved_title = title_clean

        # Match any AI-generated assumption referring to this task's deadline
        matched_deadline_asm = None
        for ai_idx, ai_asm in enumerate(extracted.assumptions):
            fname = ai_asm.field_name.lower()
            if "deadline" not in fname and "due" not in fname:
                continue
            title_match = title_clean.lower() in fname or any(
                tok in fname
                for tok in re.findall(r"[a-z]{4,}", title_clean.lower())
            )
            pos_match = (
                f"tasks[{zero_based}]" in fname
                or f"tasks_{zero_based}" in fname
                or f"task_{idx}" in fname
                or f"task {idx}" in fname
            )
            if title_match or pos_match:
                matched_deadline_asm = ai_asm
                matched_ai_assumption_indices.add(ai_idx)
                break

        # Duration precedence: explicit user duration > saved profile task remaining_minutes
        raw_dur = raw_task.remaining_minutes if (raw_task.remaining_minutes is not None and raw_task.remaining_minutes > 0) else None
        if raw_dur is not None:
            echoed_saved_dur = (
                matched_saved is not None
                and raw_dur == matched_saved.remaining_minutes
                and bool(user_text.strip())
                and not _text_explicitly_mentions_duration(user_text, raw_dur)
            )
            resolved_dur: Optional[int] = raw_dur
            dur_source = AssumptionSource.PROFILE if echoed_saved_dur else AssumptionSource.USER
            dur_just = (
                f"Loaded from {profile.name}'s saved profile."
                if echoed_saved_dur
                else "Task effort extracted from student input."
            )
        elif matched_saved is not None:
            resolved_dur = matched_saved.remaining_minutes
            dur_source = AssumptionSource.PROFILE
            dur_just = f"Preserved from {profile.name}'s saved profile."
        else:
            resolved_dur = None
            dur_source = AssumptionSource.USER
            dur_just = ""

        has_valid_dur = resolved_dur is not None and resolved_dur > 0
        if not has_valid_dur:
            unresolved_task_titles.append(resolved_title)
            missing_info.append(f"remaining duration for '{resolved_title}'")
            questions.append(
                f"Roughly how many minutes do you need to finish '{resolved_title}'?"
            )

        # Deadline precedence: explicit user clock deadline > saved profile task deadline > AI fuzzy estimate
        raw_dl_dt = _parse_pkt_iso(raw_task.deadline_iso)
        raw_dl_is_fuzzy = (
            (
                matched_deadline_asm is not None
                and (
                    matched_deadline_asm.source == "ai_estimate"
                    or matched_deadline_asm.requires_confirmation
                )
            )
            or _is_fuzzy_deadline_phrase(raw_task.deadline_text)
        )

        if matched_saved is not None and (
            raw_dl_dt is None
            or raw_dl_is_fuzzy
            or raw_dl_dt == matched_saved.deadline
        ):
            # Never overwrite an authoritative saved deadline with a fuzzy AI guess or null
            deadline_dt: Optional[datetime] = matched_saved.deadline
            dl_source = AssumptionSource.PROFILE
            dl_confirm = False
            dl_just = f"Saved deadline preserved from {profile.name}'s profile."
        elif raw_dl_dt is None:
            deadline_dt = None
            dl_source = AssumptionSource.AI_ESTIMATE
            dl_confirm = True
            dl_just = "Deadline was not provided; supply the exact PKT due date and time."
        elif raw_dl_is_fuzzy:
            deadline_dt = raw_dl_dt
            dl_source = AssumptionSource.AI_ESTIMATE
            dl_confirm = True
            dl_just = (
                matched_deadline_asm.justification.strip()
                if matched_deadline_asm is not None
                else f"Estimated from relative phrase '{raw_task.deadline_text.strip()}'."
            )
        else:
            deadline_dt = raw_dl_dt
            dl_source = AssumptionSource.USER
            dl_confirm = False
            dl_just = (
                f"Explicitly stated by student ('{raw_task.deadline_text.strip()}')."
                if raw_task.deadline_text.strip()
                else "Explicitly stated by student."
            )

        if deadline_dt is None:
            unresolved_task_titles.append(resolved_title)
            missing_info.append(f"deadline for '{resolved_title}'")
            questions.append(
                f"What is the exact deadline date and time (PKT) for '{resolved_title}'?"
            )
            _add_assumption(
                aid=f"asm_{task_id}_deadline",
                key=f"task.{task_id}.deadline",
                label=f"{resolved_title} Deadline",
                value="",
                unit="PKT ISO-8601",
                source=dl_source,
                justification=dl_just,
                requires_confirmation=True,
                editable=True,
            )
        else:
            _add_assumption(
                aid=f"asm_{task_id}_deadline",
                key=f"task.{task_id}.deadline",
                label=f"{resolved_title} Deadline",
                value=deadline_dt.isoformat(),
                unit="PKT ISO-8601",
                source=dl_source,
                justification=dl_just,
                requires_confirmation=dl_confirm,
                editable=True,
            )

        if has_valid_dur:
            assert resolved_dur is not None
            _add_assumption(
                aid=f"asm_{task_id}_dur",
                key=f"task.{task_id}.remaining_minutes",
                label=f"{resolved_title} Remaining Effort",
                value=resolved_dur,
                unit="minutes",
                source=dur_source,
                justification=dur_just,
                requires_confirmation=False,
            )

        draft_tasks.append(
            {
                "id": task_id,
                "title": resolved_title,
                "course": raw_task.course.strip() or (matched_saved.course if matched_saved else ""),
                "total_duration_minutes": resolved_dur,
                "completed_minutes": 0,
                "deadline": deadline_dt.isoformat() if deadline_dt is not None else None,
                "mandatory": matched_saved.mandatory if matched_saved else raw_task.mandatory,
                "splittable": matched_saved.splittable if matched_saved else raw_task.splittable,
                "min_chunk_minutes": (
                    min(profile.min_study_block_minutes, resolved_dur)
                    if has_valid_dur and resolved_dur is not None
                    else profile.min_study_block_minutes
                ),
                "priority": matched_saved.priority if matched_saved else min(5, idx),
            }
        )

        if has_valid_dur and deadline_dt is not None:
            assert resolved_dur is not None
            tasks.append(
                AcademicTask(
                    id=task_id,
                    title=resolved_title,
                    course=raw_task.course.strip() or (matched_saved.course if matched_saved else ""),
                    total_duration_minutes=resolved_dur,
                    completed_minutes=0,
                    deadline=deadline_dt,
                    mandatory=matched_saved.mandatory if matched_saved else raw_task.mandatory,
                    splittable=matched_saved.splittable if matched_saved else raw_task.splittable,
                    min_chunk_minutes=min(profile.min_study_block_minutes, resolved_dur),
                    priority=matched_saved.priority if matched_saved else min(5, idx),
                )
            )

    # Append all remaining unmatched saved personal profile tasks
    for saved_task in saved_tasks:
        if saved_task.id in matched_saved_task_ids:
            continue
        saved_tid = _ensure_unique_id(saved_task.id, used_task_ids)
        task_copy = saved_task.model_copy(update={"id": saved_tid})
        tasks.append(task_copy)
        draft_tasks.append(
            {
                "id": task_copy.id,
                "title": task_copy.title,
                "course": task_copy.course,
                "total_duration_minutes": task_copy.total_duration_minutes,
                "completed_minutes": task_copy.completed_minutes,
                "deadline": task_copy.deadline.isoformat(),
                "mandatory": task_copy.mandatory,
                "splittable": task_copy.splittable,
                "min_chunk_minutes": task_copy.min_chunk_minutes,
                "priority": task_copy.priority,
            }
        )
        _add_assumption(
            aid=f"asm_{task_copy.id}_dur",
            key=f"task.{task_copy.id}.remaining_minutes",
            label=f"{task_copy.title} Remaining Effort",
            value=task_copy.remaining_minutes,
            unit="minutes",
            source=AssumptionSource.PROFILE,
            justification=f"Loaded from {profile.name}'s saved profile.",
            requires_confirmation=False,
        )
        _add_assumption(
            aid=f"asm_{task_copy.id}_deadline",
            key=f"task.{task_copy.id}.deadline",
            label=f"{task_copy.title} Deadline",
            value=task_copy.deadline.isoformat(),
            unit="PKT ISO-8601",
            source=AssumptionSource.PROFILE,
            justification=f"Saved deadline from {profile.name}'s profile.",
            requires_confirmation=False,
        )

    # 3. Original proposed activity (if extracted)
    original_option: Optional[DecisionOption] = None
    if extracted.proposed_activity_title:
        opt_start = _parse_pkt_iso(extracted.proposed_activity_start_iso)
        opt_end = _parse_pkt_iso(extracted.proposed_activity_end_iso)
        opt_dur = extracted.proposed_activity_duration_minutes
        if opt_start is not None and opt_end is not None and opt_end > opt_start:
            computed_dur = int((opt_end - opt_start).total_seconds() // 60)
            opt_dur = computed_dur
        elif opt_start is not None and opt_dur and opt_dur > 0:
            opt_end = opt_start + timedelta(minutes=opt_dur)
        else:
            opt_start = None
            opt_end = None
            opt_dur = max(0, opt_dur or 0)

        opt_cost = max(0, extracted.proposed_activity_cost_pkr or 0)
        original_option = DecisionOption(
            id="opt_original_request",
            title=extracted.proposed_activity_title.strip(),
            description="Student's original requested activity.",
            cost_pkr=opt_cost,
            duration_minutes=opt_dur,
            start_time=opt_start,
            end_time=opt_end,
            is_postponement=False,
            source=AssumptionSource.USER,
        )

    # 4. Fixed commitments (saved personal profile + weekly timetable + caller-supplied + extracted)
    commitments: list[FixedCommitment] = []
    used_comm_ids: set[str] = set()
    if personal_profile is not None:
        base_comms = build_effective_commitments(
            personal_profile,
            reference_time=ref_pkt,
            tasks=tasks,
            extra_commitments=list(existing_commitments or []),
            option=original_option,
        )
    else:
        base_comms = list(existing_commitments or [])
    for base_comm in base_comms:
        cid = _ensure_unique_id(base_comm.id, used_comm_ids)
        commitments.append(base_comm.model_copy(update={"id": cid}))
    for idx, raw_comm in enumerate(extracted.fixed_commitments, start=1):
        start_dt = _parse_pkt_iso(raw_comm.start_iso)
        end_dt = _parse_pkt_iso(raw_comm.end_iso)
        if start_dt is None or end_dt is None or end_dt <= start_dt:
            continue
        # Guard: if AI accidentally placed the optional proposed activity inside fixed_commitments, skip it
        if (
            original_option is not None
            and original_option.start_time == start_dt
            and original_option.end_time == end_dt
            and (
                raw_comm.title.strip().lower() in original_option.title.lower()
                or original_option.title.lower() in raw_comm.title.strip().lower()
            )
        ):
            continue
        comm_id = _ensure_unique_id(_slugify(raw_comm.title, "comm", idx), used_comm_ids)
        commitments.append(
            FixedCommitment(
                id=comm_id,
                title=raw_comm.title.strip(),
                category=CommitmentCategory(raw_comm.category),
                start_time=start_dt,
                end_time=end_dt,
                is_protected=True,
            )
        )
    commitments = deduplicate_commitments(commitments)

    # 5. Carry over non-duplicate contextual AI assumptions (skip task deadlines already bound above)
    existing_keys = {a.key for a in assumptions}
    for ai_idx, ai_asm in enumerate(extracted.assumptions):
        if ai_idx in matched_ai_assumption_indices:
            continue
        normalized_field = re.sub(r"[^a-zA-Z0-9_.-]+", "_", ai_asm.field_name.strip()).strip("_")
        low_field = normalized_field.lower()
        if any(
            kw in low_field
            for kw in ("balance", "days_until_allowance", "essential_daily_expense", "deadline_iso")
        ):
            continue
        asm_key = f"context.{normalized_field or f'item_{ai_idx + 1}'}"
        if asm_key in existing_keys:
            continue
        existing_keys.add(asm_key)
        src_enum = AssumptionSource(ai_asm.source)
        _add_assumption(
            aid=f"asm_ai_{ai_idx + 1}",
            key=asm_key,
            label=ai_asm.field_name.strip(),
            value=ai_asm.value.strip(),
            unit=ai_asm.unit.strip(),
            source=src_enum,
            justification=ai_asm.justification.strip(),
            requires_confirmation=ai_asm.requires_confirmation or src_enum == AssumptionSource.AI_ESTIMATE,
            editable=True,
        )

    # 5b. Record reported unexpected delay if mentioned (transparency without double-penalizing past loss)
    if extracted.unexpected_delay_minutes is not None and extracted.unexpected_delay_minutes > 0:
        _add_assumption(
            aid="asm_unexpected_delay",
            key="context.unexpected_delay_minutes",
            label="Reported Time Already Lost",
            value=extracted.unexpected_delay_minutes,
            unit="minutes",
            source=AssumptionSource.USER,
            justification=(
                f"Student reported {extracted.unexpected_delay_minutes} min already lost; "
                f"remaining work is scheduled from {ref_pkt.strftime('%I:%M %p').lstrip('0')} PKT "
                f"without sacrificing protected sleep."
            ),
            requires_confirmation=False,
            editable=False,
        )

    # 6. Reconcile Gemini missing_critical_info & clarifying_questions against known structured data
    has_sleep_window = any(w.category == "sleep" for w in profile.protected_windows)
    reconcile_kwargs = {
        "has_balance": balance is not None and balance >= 0,
        "has_days": days is not None and days >= 0,
        "has_daily_essential": daily_essential is not None and daily_essential >= 0,
        "has_reserved": saved_fs is not None,
        "has_tasks": len(tasks) > 0,
        "has_sleep": has_sleep_window,
        "unresolved_task_titles": unresolved_task_titles,
    }
    for item in extracted.missing_critical_info:
        if _is_missing_item_already_resolved(item, **reconcile_kwargs):
            continue
        if item not in missing_info:
            missing_info.append(item)
    for q in extracted.clarifying_questions:
        if _is_missing_item_already_resolved(q, **reconcile_kwargs):
            continue
        if q not in questions:
            questions.append(q)

    if not tasks and original_option is None and not missing_info:
        missing_info.append("decision or task details")
        questions.append(
            "What specific activity, purchase, or deadline are you deciding between?"
        )

    if missing_info:
        pending_draft = {
            "id": "scenario_live_decision",
            "title": extracted.decision_summary.strip()[:100] or "Student Decision",
            "description": extracted.decision_summary.strip(),
            "reference_time": ref_pkt.isoformat(),
            "profile": profile.model_dump(mode="json"),
            "financial_state": {
                "current_balance_pkr": balance,
                "days_until_allowance": days,
                "essential_daily_expense_pkr": daily_essential,
                "reserved_upcoming_payments_pkr": reserved_total,
                "safety_buffer_pkr": 0,
            },
            "tasks": draft_tasks,
            "fixed_commitments": [c.model_dump(mode="json") for c in commitments],
            "options": [original_option.model_dump(mode="json")] if original_option is not None else [],
            "assumptions": [a.model_dump(mode="json") for a in assumptions],
        }
        return None, original_option, assumptions, missing_info, questions, pending_draft

    assert balance is not None and days is not None
    scenario = DecisionScenario(
        id="scenario_live_decision",
        title=extracted.decision_summary.strip()[:100] or "Student Decision",
        description=extracted.decision_summary.strip(),
        reference_time=ref_pkt,
        profile=profile,
        financial_state=FinancialState(
            current_balance_pkr=balance,
            days_until_allowance=days,
            essential_daily_expense_pkr=daily_essential,
            reserved_upcoming_payments_pkr=reserved_total,
            safety_buffer_pkr=0,
        ),
        tasks=tasks,
        fixed_commitments=commitments,
        options=[original_option] if original_option is not None else [],
        assumptions=assumptions,
    )
    return scenario, original_option, assumptions, [], [], None


def _compute_baseline_constraints(
    scenario: DecisionScenario,
    original_option: Optional[DecisionOption] = None,
) -> dict[str, Any]:
    """Stage B: Compute authoritative baseline finances, free windows, and workload."""
    base_fin = forecast_finances(scenario.financial_state, proposed_optional_spending_pkr=0)
    (
        _blocks,
        base_task_outcomes,
        base_conflicts,
        base_free_minutes,
        base_acad_feasible,
    ) = schedule_tasks(
        reference_time=scenario.reference_time,
        profile=scenario.profile,
        tasks=scenario.tasks,
        fixed_commitments=scenario.fixed_commitments,
        option=None,
    )

    horizon_end = compute_horizon_end(
        scenario.reference_time, scenario.tasks, scenario.fixed_commitments, original_option
    )
    protected = expand_protected_windows(
        scenario.profile.protected_windows, scenario.reference_time, horizon_end
    )
    blockers = [(pb.start_time, pb.end_time) for pb in protected]
    for c in scenario.fixed_commitments:
        if c.end_time > scenario.reference_time:
            blockers.append(
                (max(scenario.reference_time, c.start_time), min(horizon_end, c.end_time))
            )
    open_windows = subtract_intervals([(scenario.reference_time, horizon_end)], blockers)
    formatted_open_windows = [
        {
            "start_iso": s.isoformat(),
            "end_iso": e.isoformat(),
            "minutes": int((e - s).total_seconds() // 60),
        }
        for s, e in open_windows
    ]

    max_affordable_cost = max(
        0, base_fin.projected_remaining_balance_pkr - scenario.financial_state.safety_buffer_pkr
    )
    total_workload_minutes = sum(t.remaining_minutes for t in scenario.tasks)

    baseline: dict[str, Any] = {
        "reference_time_iso": scenario.reference_time.isoformat(),
        "financial_baseline": {
            "current_balance_pkr": base_fin.current_balance_pkr,
            "days_until_allowance": base_fin.days_until_allowance,
            "essential_daily_expense_pkr": base_fin.essential_daily_expense_pkr,
            "total_essential_expenses_pkr": base_fin.total_essential_expenses_pkr,
            "reserved_upcoming_payments_pkr": base_fin.reserved_upcoming_payments_pkr,
            "baseline_surplus_pkr": base_fin.surplus_pkr,
            "baseline_shortfall_pkr": base_fin.shortfall_pkr,
            "max_affordable_optional_cost_pkr": max_affordable_cost,
            "daily_affordable_spending_pkr": base_fin.daily_affordable_spending_pkr,
            "estimated_runway_days": base_fin.estimated_runway_days,
            "baseline_financial_feasible": base_fin.is_feasible,
        },
        "academic_baseline": {
            "total_remaining_task_minutes": total_workload_minutes,
            "baseline_academic_feasible": base_acad_feasible,
            "baseline_remaining_free_minutes_after_tasks": base_free_minutes,
            "baseline_conflicts": base_conflicts,
            "open_non_protected_windows": formatted_open_windows,
            "task_slack_minutes": {
                o.task_id: {
                    "title": o.title,
                    "required_minutes": o.required_minutes,
                    "deadline_iso": o.deadline.isoformat(),
                    "slack_minutes": o.slack_minutes,
                    "meets_deadline": o.meets_deadline,
                }
                for o in base_task_outcomes
            },
        },
        "protected_windows_in_horizon": [
            {
                "label": pb.title,
                "category": pb.block_type.value,
                "start_iso": pb.start_time.isoformat(),
                "end_iso": pb.end_time.isoformat(),
            }
            for pb in protected
        ],
    }

    if original_option is not None:
        orig_eval = evaluate_option(scenario, original_option, verify=True)
        baseline["original_request_baseline_check"] = {
            "title": original_option.title,
            "cost_pkr": original_option.cost_pkr,
            "duration_minutes": original_option.duration_minutes,
            "start_iso": original_option.start_time.isoformat() if original_option.start_time else None,
            "end_iso": original_option.end_time.isoformat() if original_option.end_time else None,
            "academic_feasible": orig_eval.academic_feasible,
            "financial_feasible": orig_eval.financial_feasible,
            "projected_balance_pkr": orig_eval.financial_forecast.projected_remaining_balance_pkr,
            "shortfall_pkr": orig_eval.financial_forecast.shortfall_pkr,
            "conflicts": orig_eval.conflicts,
            "minimum_changes_needed": orig_eval.minimum_changes_needed,
        }

    return baseline


def _scenario_to_prompt_context(scenario: DecisionScenario) -> dict[str, Any]:
    """Compact, non-redundant scenario header for Stage C/E prompts."""
    return {
        "summary": scenario.title,
        "ref_pkt": scenario.reference_time.isoformat(),
        "city": scenario.profile.city,
        "student_type": scenario.profile.student_type,
    }


def _compact_constraints_for_prompt(
    scenario: DecisionScenario, baseline: dict[str, Any]
) -> dict[str, Any]:
    """Single-source-of-truth compact constraints without duplicating tasks or windows."""
    fin = baseline["financial_baseline"]
    acad = baseline["academic_baseline"]
    blocked: list[dict[str, Any]] = [
        {
            "label": pb["label"],
            "start": pb["start_iso"],
            "end": pb["end_iso"],
        }
        for pb in baseline["protected_windows_in_horizon"]
    ]
    for c in scenario.fixed_commitments:
        if c.end_time > scenario.reference_time:
            blocked.append(
                {
                    "label": c.title,
                    "start": c.start_time.isoformat(),
                    "end": c.end_time.isoformat(),
                }
            )

    compact: dict[str, Any] = {
        "budget": {
            "balance_pkr": fin["current_balance_pkr"],
            "days": fin["days_until_allowance"],
            "daily_essential_pkr": fin["essential_daily_expense_pkr"],
            "reserved_pkr": fin["reserved_upcoming_payments_pkr"],
            "baseline_surplus_pkr": fin["baseline_surplus_pkr"],
            "max_optional_cost_pkr": fin["max_affordable_optional_cost_pkr"],
        },
        "tasks": [
            {
                "id": tid,
                "title": tinfo["title"],
                "min": tinfo["required_minutes"],
                "deadline": tinfo["deadline_iso"],
                "slack_min": tinfo["slack_minutes"],
            }
            for tid, tinfo in acad["task_slack_minutes"].items()
        ],
        "open_slots": [
            {"start": w["start_iso"], "end": w["end_iso"], "min": w["minutes"]}
            for w in acad["open_non_protected_windows"]
        ],
        "blocked": blocked,
    }
    if "original_request_baseline_check" in baseline:
        orig = baseline["original_request_baseline_check"]
        compact["original_request"] = {
            "title": orig["title"],
            "cost_pkr": orig["cost_pkr"],
            "duration_minutes": orig["duration_minutes"],
            "start_iso": orig["start_iso"],
            "end_iso": orig["end_iso"],
            "shortfall_pkr": orig["shortfall_pkr"],
            "conflicts": orig["conflicts"],
        }
    return compact


def _ai_option_to_decision_option(
    ai_opt: AIProposalOption | AIRevisedOption,
    used_ids: set[str],
    source: AssumptionSource,
) -> DecisionOption:
    """Convert compact AI option into a validated DecisionOption without crashing on minor timestamp drift."""
    opt_id = _ensure_unique_id(ai_opt.id, used_ids)
    dur = max(0, int(ai_opt.duration_minutes))
    cost = max(0, int(ai_opt.cost_pkr))

    start_dt = _parse_pkt_iso(ai_opt.start_iso)
    end_dt = _parse_pkt_iso(ai_opt.end_iso)

    if dur == 0:
        start_dt = None
        end_dt = None
    elif start_dt is not None:
        if end_dt is not None and end_dt > start_dt:
            computed = int((end_dt - start_dt).total_seconds() // 60)
            if computed != dur:
                end_dt = start_dt + timedelta(minutes=dur)
        else:
            end_dt = start_dt + timedelta(minutes=dur)
    else:
        end_dt = None

    return DecisionOption(
        id=opt_id,
        title=ai_opt.title.strip(),
        description=f"{ai_opt.actionable_summary.strip()} — {ai_opt.justification.strip()}",
        cost_pkr=cost,
        duration_minutes=dur,
        start_time=start_dt,
        end_time=end_dt,
        is_postponement=ai_opt.is_postponement or (cost == 0 and dur == 0),
        source=source,
    )


def _explain_unsolvable_honestly(
    scenario: DecisionScenario,
    evaluations: list[OptionEvaluation],
) -> str:
    """Explain why no verified plan was found without overclaiming mathematical impossibility."""
    base_fin = forecast_finances(scenario.financial_state, 0)
    reasons: list[str] = []
    if not base_fin.is_feasible:
        if base_fin.shortfall_pkr > 0:
            reasons.append(
                f"Essential expenses and reserved payments exceed current balance by Rs. {base_fin.shortfall_pkr} even at Rs. 0 optional spending."
            )
        else:
            reasons.append(
                f"Projected remaining balance (Rs. {base_fin.projected_remaining_balance_pkr}) is below the configured safety buffer (Rs. {base_fin.safety_buffer_pkr})."
            )

    _, base_outcomes, base_conflicts, _, base_acad_ok = schedule_tasks(
        scenario.reference_time,
        scenario.profile,
        scenario.tasks,
        scenario.fixed_commitments,
        option=None,
    )
    if not base_acad_ok:
        overdue = [o for o in base_outcomes if o.is_overdue_at_reference]
        if overdue:
            reasons.append(
                "One or more mandatory tasks are already past their deadline: "
                + ", ".join(f"'{o.title}'" for o in overdue)
                + "."
            )
        non_split_conflict = any("Non-splittable" in c for c in base_conflicts)
        unfinished_non_overdue = [
            o for o in base_outcomes if o.unfinished_minutes > 0 and not o.is_overdue_at_reference
        ]
        if non_split_conflict:
            reasons.append(
                "The deterministic EDF scheduler found no valid contiguous placement for a non-splittable task under current commitments and protected windows (splitting the task or requesting an extension may resolve this)."
            )
        elif unfinished_non_overdue:
            reasons.append(
                "Remaining mandatory workload exceeds available non-protected study time before deadlines: "
                + ", ".join(
                    f"'{o.title}' ({o.unfinished_minutes} min short)"
                    for o in unfinished_non_overdue
                )
                + "."
            )
        elif base_conflicts:
            reasons.append("; ".join(base_conflicts))

    if not reasons:
        reasons.append(
            "No evaluated option satisfied all academic, protected-rest, and financial constraints simultaneously."
        )
    return "No feasible verified plan was found. " + " ".join(reasons)


# ---------------------------------------------------------------------------
# Transparent Balanced Recommendation Ranking (Requirement 4)
# ---------------------------------------------------------------------------


def select_recommended_option(
    evaluations: list[OptionEvaluation],
    *,
    user_preferences: Optional[list[str]] = None,
    option_sources: Optional[dict[str, OptionSource]] = None,
    ai_explanation_outdated: bool = False,
    original_request_ids: Optional[set[str]] = None,
) -> AgentRecommendation:
    """Deterministically rank VERIFIED options balancing constraints and wellbeing.

    Never automatically recommends postponement when a verified active option
    satisfies all mandatory deadlines, protected rest, and reasonable safety margins.
    """
    verified = [
        ev for ev in evaluations if ev.verification.status == VerificationStatus.VERIFIED
    ]
    sources = option_sources or {}
    prefs = [p.lower() for p in (user_preferences or [])]
    prefers_strict_saving = any(
        kw in " ".join(prefs)
        for kw in ("save maximum", "spend zero", "avoid spending", "strictly postpone")
    )

    if not verified:
        return AgentRecommendation(
            recommended_option_id=None,
            recommended_option_title=None,
            source=None,
            explanation=(
                "No option passed independent Python verification. Review the "
                "conflicts and minimum changes needed for each alternative."
            ),
            decision_factors=[
                f"0 of {len(evaluations)} evaluated option(s) satisfied all hard constraints."
            ],
            ai_explanation_outdated=ai_explanation_outdated,
        )

    def _has_healthy_margins(ev: OptionEvaluation) -> bool:
        mandatory_outcomes = [o for o in ev.task_outcomes if o.mandatory]
        min_slack = (
            min(o.slack_minutes for o in mandatory_outcomes)
            if mandatory_outcomes
            else 999
        )
        deadline_margin_ok = min_slack >= 30
        f = ev.financial_forecast
        if f.days_until_allowance == 0 or f.essential_daily_expense_pkr == 0:
            min_cash_cushion = 0
        else:
            min_cash_cushion = min(100, f.essential_daily_expense_pkr // 5)
        cash_margin_ok = f.surplus_pkr >= min_cash_cushion
        return deadline_margin_ok and cash_margin_ok

    def _rank_key(ev: OptionEvaluation) -> tuple[int, int, int, int, int, str]:
        healthy = _has_healthy_margins(ev)
        is_active_choice = (not ev.option.is_postponement) and (
            ev.option.duration_minutes > 0 or ev.option.cost_pkr > 0
        )
        # Prefer active/social fulfillment ONLY when verified AND healthy (unless strict saving requested)
        activity_preference = 1 if (healthy and is_active_choice and not prefers_strict_saving) else 0
        return (
            1 if healthy else 0,
            activity_preference,
            _DEADLINE_RISK_SCORE[ev.deadline_risk],
            ev.financial_forecast.projected_remaining_balance_pkr,
            ev.remaining_free_minutes,
            ev.option.id,
        )

    best = max(verified, key=_rank_key)
    best_source = sources.get(best.option.id)
    f = best.financial_forecast
    mandatory_outcomes = [o for o in best.task_outcomes if o.mandatory]
    min_slack = (
        min(o.slack_minutes for o in mandatory_outcomes)
        if mandatory_outcomes
        else best.remaining_free_minutes
    )

    factors = [
        f"Verification: PASSED all independent checks (source: {best_source.value if best_source else 'verified'}).",
        f"Financial survival: Rs. {f.projected_remaining_balance_pkr} projected balance "
        f"(Rs. {f.surplus_pkr} surplus, Rs. {f.daily_affordable_spending_pkr}/day affordable, runway: {f.runway_note}).",
        f"Academic deadlines: all mandatory tasks complete on time (minimum deadline slack: {min_slack} min, risk: {best.deadline_risk.value}).",
        f"Protected rest & commitments: 0 overlaps; {best.remaining_free_minutes} min remaining free time.",
    ]
    if not best.option.is_postponement and (best.option.duration_minutes > 0 or best.option.cost_pkr > 0):
        factors.append(
            f"Balanced choice: fulfills the student's activity/social goal (Rs. {best.option.cost_pkr}, "
            f"{best.option.duration_minutes} min) while maintaining healthy financial and deadline margins."
        )
    else:
        factors.append(
            "Conservative protection: preserves maximum cash surplus and study buffer where active options lacked safe margins or were infeasible."
        )

    outdated_note = (
        " (Recalculated deterministically from edited assumptions without a new AI call; earlier AI text may be outdated.)"
        if ai_explanation_outdated
        else ""
    )

    # Identify original request (if any) to give a concrete, grounded comparison
    orig_ids = original_request_ids or set()
    orig_ev = next((ev for ev in evaluations if ev.option.id in orig_ids), None)
    if orig_ev is None and len(evaluations) > 1:
        # Fallback: longest/highest-cost active non-postponement option different from best
        other_active = [
            ev
            for ev in evaluations
            if ev.option.id != best.option.id
            and not ev.option.is_postponement
            and (ev.option.duration_minutes > 0 or ev.option.cost_pkr > 0)
        ]
        if other_active:
            orig_ev = max(
                other_active,
                key=lambda ev: (ev.option.duration_minutes, ev.option.cost_pkr),
            )

    comparison_clause = ""
    if orig_ev is not None and orig_ev.option.id != best.option.id:
        time_saved = orig_ev.option.duration_minutes - best.option.duration_minutes
        money_saved = orig_ev.option.cost_pkr - best.option.cost_pkr
        delta_parts: list[str] = []
        if time_saved > 0:
            delta_parts.append(f"{time_saved} more minutes")
        if money_saved > 0:
            delta_parts.append(f"Rs. {money_saved:,} more")
        delta_text = " and ".join(delta_parts)

        if orig_ev.verification.status == VerificationStatus.VERIFIED:
            if delta_text and best.option.duration_minutes > 0:
                comparison_clause = (
                    f" Gives you a {best.option.duration_minutes}-minute break/activity while "
                    f"preserving {delta_text} compared to '{orig_ev.option.title}'. "
                    f"Note: '{orig_ev.option.title}' is also verified feasible if you prefer it."
                )
            elif delta_text:
                comparison_clause = (
                    f" Preserves {delta_text} compared to '{orig_ev.option.title}' "
                    f"(which is also verified feasible if you prefer it)."
                )
            else:
                comparison_clause = (
                    f" Note: '{orig_ev.option.title}' is also verified feasible under current constraints."
                )
        else:
            comparison_clause = (
                f" Unlike '{orig_ev.option.title}' (rejected under current constraints), "
                f"this option keeps every mandatory deadline achievable."
            )

    explanation = (
        f"Recommended '{best.option.title}': independently verified to meet all mandatory "
        f"deadlines ({min_slack} min minimum slack) and essential living costs with a "
        f"Rs. {f.surplus_pkr} surplus while preserving protected sleep and commitments."
        f"{comparison_clause}{outdated_note}"
    )

    return AgentRecommendation(
        recommended_option_id=best.option.id,
        recommended_option_title=best.option.title,
        source=best_source,
        explanation=explanation,
        decision_factors=factors,
        ai_explanation_outdated=ai_explanation_outdated,
    )


# ---------------------------------------------------------------------------
# Shared Stages B -> F Pipeline
# ---------------------------------------------------------------------------


def _ensure_editable_core_assumptions(
    scenario: DecisionScenario,
    original_option_id: Optional[str] = None,
) -> list[Assumption]:
    """Ensure financial, task, and original-option assumptions are exposed for editing.

    Preserves all existing assumptions (including AI_ESTIMATE flags) and appends
    any missing authoritative keys so users can always inspect and correct the
    exact numbers UniBalance understood.
    """
    assumptions = list(scenario.assumptions)
    existing_keys = {a.key for a in assumptions}
    used_ids = {a.id for a in assumptions}

    def _ensure(
        aid: str,
        key: str,
        label: str,
        value: int | float | str | bool,
        unit: str,
        source: AssumptionSource,
        justification: str,
        requires_confirmation: bool = False,
    ) -> None:
        if key in existing_keys:
            return
        existing_keys.add(key)
        assumptions.append(
            Assumption(
                id=_ensure_unique_id(aid, used_ids),
                key=key,
                label=label,
                value=value,
                unit=unit,
                source=source,
                justification=justification,
                requires_confirmation=requires_confirmation,
                editable=True,
            )
        )

    fs = scenario.financial_state
    _ensure(
        "asm_balance",
        "financial.current_balance_pkr",
        "Available Money",
        fs.current_balance_pkr,
        "PKR",
        AssumptionSource.USER,
        "Current available balance before next allowance.",
    )
    _ensure(
        "asm_days",
        "financial.days_until_allowance",
        "Days Until Allowance",
        fs.days_until_allowance,
        "days",
        AssumptionSource.USER,
        "Number of days this balance must cover.",
    )
    _ensure(
        "asm_daily_essential",
        "financial.essential_daily_expense_pkr",
        "Essential Daily Expenses",
        fs.essential_daily_expense_pkr,
        "PKR",
        AssumptionSource.PROFILE,
        "Baseline daily essential living cost.",
    )
    if fs.reserved_upcoming_payments_pkr > 0:
        _ensure(
            "asm_reserved",
            "financial.reserved_upcoming_payments_pkr",
            "Reserved Upcoming Payments",
            fs.reserved_upcoming_payments_pkr,
            "PKR",
            AssumptionSource.USER,
            "Funds already committed to upcoming bills or fees.",
        )

    for task in scenario.tasks:
        _ensure(
            f"asm_{task.id}_dur",
            f"task.{task.id}.remaining_minutes",
            f"{task.title} Remaining Effort",
            task.remaining_minutes,
            "minutes",
            AssumptionSource.USER,
            "Remaining work required before deadline.",
        )
        _ensure(
            f"asm_{task.id}_deadline",
            f"task.{task.id}.deadline",
            f"{task.title} Deadline",
            task.deadline.isoformat(),
            "PKT ISO-8601",
            AssumptionSource.USER,
            "Authoritative task submission deadline (Asia/Karachi).",
        )

    target_opt = None
    if original_option_id is not None:
        target_opt = next(
            (o for o in scenario.options if o.id == original_option_id), None
        )
    if target_opt is None:
        target_opt = next(
            (o for o in scenario.options if not o.is_postponement), None
        )
    if target_opt is not None:
        _ensure(
            f"asm_{target_opt.id}_cost",
            f"option.{target_opt.id}.cost_pkr",
            f"Proposed Activity Cost ({target_opt.title})",
            target_opt.cost_pkr,
            "PKR",
            AssumptionSource.USER,
            "Interpreted spending amount for the originally proposed activity.",
        )
        _ensure(
            f"asm_{target_opt.id}_duration",
            f"option.{target_opt.id}.duration_minutes",
            f"Proposed Activity Duration ({target_opt.title})",
            target_opt.duration_minutes,
            "minutes",
            AssumptionSource.USER,
            "Interpreted duration for the originally proposed activity.",
        )

    return assumptions


_NEGATIVE_COORDINATION_PATTERNS: tuple[str, ...] = (
    "no coordination",
    "not required",
    "none required",
    "no external",
    "solo activity",
    "doesn't require",
    "does not require",
    "no agreement needed",
    "no rescheduling",
    "independent activity",
    "no one else",
    "on your own",
    "n/a",
    "none",
)


def _is_negative_coordination_note(note: str) -> bool:
    """Return True if a coordination note actually states that NO coordination is needed."""
    low = note.strip().lower()
    if not low:
        return True
    if low in ("none", "n/a", "no", "false"):
        return True
    return any(pat in low for pat in _NEGATIVE_COORDINATION_PATTERNS)


def _collect_option_caveats(
    ai_opt: AIProposalOption | AIRevisedOption,
    dec_opt: DecisionOption,
    original_option: Optional[DecisionOption],
    social_context: str = "",
) -> list[str]:
    """Collect genuine coordination and estimated-pricing caveats for an AI option.

    Suppresses negative/non-actionable coordination statements (e.g., "Solo activity,
    no coordination required.") so the UI never displays contradictory 'Needs coordination'
    badges. Retains genuine coordination requirements, window-shift safeguards, and
    estimated-price notices.
    """
    caveats: list[str] = []
    coord_note = getattr(ai_opt, "coordination_note", "").strip()
    req_coord = bool(getattr(ai_opt, "requires_coordination", False))
    est_cost = bool(getattr(ai_opt, "estimated_cost_assumption", False))

    if coord_note and not _is_negative_coordination_note(coord_note):
        if req_coord or any(
            kw in coord_note.lower()
            for kw in ("confirm", "agree", "friends", "reschedul", "availab", "book", "check with")
        ):
            caveats.append(coord_note)
    elif req_coord and not coord_note:
        caveats.append(
            "Requires rescheduling, agreement from others, or checking external availability."
        )

    # Deterministic check: detect rescheduling outside the user's requested window
    is_solo = any(
        tok in social_context.lower()
        for tok in ("solo", "alone", "by myself", "individual", "independent")
    )
    if (
        not is_solo
        and not dec_opt.is_postponement
        and original_option is not None
        and original_option.start_time is not None
        and original_option.end_time is not None
        and dec_opt.start_time is not None
        and dec_opt.end_time is not None
    ):
        shifted_outside = (
            dec_opt.start_time < original_option.start_time
            or dec_opt.end_time > original_option.end_time
        )
        if shifted_outside and not any(
            kw in " ".join(caveats).lower()
            for kw in ("reschedul", "agree", "availab", "window", "confirm")
        ):
            orig_span = (
                f"{original_option.start_time.strftime('%I:%M %p').lstrip('0')}–"
                f"{original_option.end_time.strftime('%I:%M %p').lstrip('0')}"
            )
            caveats.append(
                f"Scheduled outside your requested {orig_span} window — confirm availability "
                f"and agreement with anyone else involved."
            )

    if est_cost and dec_opt.cost_pkr > 0:
        if "estimate" not in " ".join(caveats).lower():
            caveats.append(
                f"Estimated price (Rs. {dec_opt.cost_pkr:,}) — confirm actual cost before committing."
            )

    return caveats


def _run_stages_b_to_f(
    *,
    scenario: DecisionScenario,
    gemini_service: Optional[GeminiService],
    user_preferences: list[str],
    original_option: Optional[DecisionOption],
    initial_audit_log: list[AuditEntry],
    metrics: AgentMetrics,
    use_existing_options_only: bool = False,
    social_context: str = "",
    flexibility_notes: Optional[list[str]] = None,
) -> AgentDecisionResult:
    """Run Stages B through F on an already-validated DecisionScenario."""
    ref_pkt = scenario.reference_time.astimezone(PKT_TZ)
    audit_log: list[AuditEntry] = list(initial_audit_log)
    option_sources: dict[str, OptionSource] = {}
    option_caveats: dict[str, list[str]] = {}
    rejected_original_proposals: list[OptionEvaluation] = []
    original_request_ids: set[str] = set()

    # ------------------------------------------------------------------
    # Stage B: Python baseline constraint calculations
    # ------------------------------------------------------------------
    b_start = time.perf_counter()
    baseline = _compute_baseline_constraints(scenario, original_option)
    metrics.python_baseline_ms += int((time.perf_counter() - b_start) * 1000)
    base_fin = baseline["financial_baseline"]
    base_acad = baseline["academic_baseline"]
    compact_constraints = _compact_constraints_for_prompt(scenario, baseline)

    audit_log.append(
        AuditEntry(
            timestamp=ref_pkt,
            stage="python_baseline",
            status="COMPLETED",
            summary=(
                f"Baseline calculated: Rs. {base_fin['baseline_surplus_pkr']} surplus "
                f"(max affordable optional cost Rs. {base_fin['max_affordable_optional_cost_pkr']}), "
                f"{base_acad['total_remaining_task_minutes']} min workload, "
                f"baseline academic feasible={base_acad['baseline_academic_feasible']}."
            ),
            details={
                "max_affordable_optional_cost_pkr": base_fin["max_affordable_optional_cost_pkr"],
                "baseline_financial_feasible": base_fin["baseline_financial_feasible"],
                "baseline_academic_feasible": base_acad["baseline_academic_feasible"],
                "baseline_remaining_free_minutes": base_acad["baseline_remaining_free_minutes_after_tasks"],
            },
        )
    )

    # ------------------------------------------------------------------
    # Stage C: Gemini proposes 3 options (or Python-only mode if unavailable)
    # ------------------------------------------------------------------
    active_options: list[DecisionOption] = []
    used_option_ids: set[str] = set()
    scenario_context = _scenario_to_prompt_context(scenario)
    if social_context:
        scenario_context["social_or_external_context"] = social_context
    if flexibility_notes:
        scenario_context["flexibility_notes"] = list(flexibility_notes)

    if use_existing_options_only or gemini_service is None:
        metrics.python_only_mode = True
        active_options = list(scenario.options)
        for opt in active_options:
            used_option_ids.add(opt.id)
            option_sources[opt.id] = OptionSource.SCENARIO_PRESET
        audit_log.append(
            AuditEntry(
                timestamp=ref_pkt,
                stage="ai_proposals",
                status="PYTHON_ONLY_FALLBACK",
                summary=(
                    f"Running in Python-only deterministic mode over {len(active_options)} "
                    f"structured option(s)."
                ),
            )
        )
    else:
        prop_res = gemini_service.generate_proposals(
            scenario_context=scenario_context,
            baseline_constraints=compact_constraints,
            user_preferences=user_preferences,
        )
        metrics.proposal_generation_ms += prop_res.elapsed_ms
        _record_gemini_metrics(metrics, prop_res, stage="proposal_generation")

        if not prop_res.ok or prop_res.data is None:
            metrics.python_only_mode = True
            audit_log.append(
                AuditEntry(
                    timestamp=ref_pkt,
                    stage="ai_proposals",
                    status="FAILED",
                    summary=(
                        f"Gemini proposal generation failed ({prop_res.error_code}): "
                        f"{prop_res.error_message} Switching to Python-only deterministic fallback."
                    ),
                    details={
                        "models_attempted": prop_res.models_attempted,
                        "request_count": prop_res.request_count,
                        "error_code": prop_res.error_code,
                    },
                )
            )
            active_options = list(scenario.options)
            for opt in active_options:
                used_option_ids.add(opt.id)
                if opt.source == AssumptionSource.USER or (
                    original_option is not None and opt.id == original_option.id
                ):
                    option_sources[opt.id] = OptionSource.USER_REQUEST
                    original_request_ids.add(opt.id)
                else:
                    option_sources[opt.id] = OptionSource.PYTHON_FALLBACK
        else:
            for ai_opt in prop_res.data.proposals:
                dec_opt = _ai_option_to_decision_option(
                    ai_opt, used_option_ids, AssumptionSource.AI_ESTIMATE
                )
                active_options.append(dec_opt)
                option_sources[dec_opt.id] = OptionSource.AI
                if ai_opt.category == "original_request":
                    original_request_ids.add(dec_opt.id)
                else:
                    caveats = _collect_option_caveats(
                        ai_opt, dec_opt, original_option, social_context=social_context
                    )
                    if caveats:
                        option_caveats[dec_opt.id] = caveats

            audit_log.append(
                AuditEntry(
                    timestamp=ref_pkt,
                    stage="ai_proposals",
                    status="COMPLETED",
                    summary=(
                        f"Gemini ({prop_res.model_used}) proposed {len(active_options)} options: "
                        + ", ".join(
                            f"'{o.title}' (Rs. {o.cost_pkr}, {o.duration_minutes}m)"
                            for o in active_options
                        )
                        + "."
                    ),
                    details={
                        "model_used": prop_res.model_used,
                        "request_count": prop_res.request_count,
                        "elapsed_ms": prop_res.elapsed_ms,
                        "option_ids": [o.id for o in active_options],
                        "original_request_ids": sorted(original_request_ids),
                    },
                )
            )

    # Preserve authoritative scenario data; ONLY replace scenario.options
    # (and bind original-activity cost/duration assumptions to the active option ID)
    primary_orig_id = (
        sorted(original_request_ids)[0]
        if original_request_ids
        else (active_options[0].id if active_options else None)
    )
    working_scenario = scenario.model_copy(update={"options": active_options})
    working_scenario = working_scenario.model_copy(
        update={
            "assumptions": _ensure_editable_core_assumptions(
                working_scenario, original_option_id=primary_orig_id
            )
        }
    )

    # ------------------------------------------------------------------
    # Stage D: Python evaluates and independently verifies every proposal
    # ------------------------------------------------------------------
    d_start = time.perf_counter()
    evaluations: list[OptionEvaluation] = []
    for opt in working_scenario.options:
        ev = evaluate_option(working_scenario, opt, verify=True)
        evaluations.append(ev)
        src_val = option_sources.get(opt.id, OptionSource.AI).value
        audit_log.append(
            AuditEntry(
                timestamp=ref_pkt,
                stage="verification",
                option_id=opt.id,
                status=ev.verification.status.value,
                summary=(
                    f"Option '{opt.title}' [source={src_val}] -> {ev.verification.status.value}. "
                    + (
                        f"Surplus Rs. {ev.financial_forecast.surplus_pkr}, free {ev.remaining_free_minutes}m."
                        if ev.verification.status == VerificationStatus.VERIFIED
                        else f"Rejected: {'; '.join(ev.verification.rejection_reasons)}"
                    )
                ),
                details={
                    "source": src_val,
                    "academic_feasible": ev.academic_feasible,
                    "financial_feasible": ev.financial_feasible,
                    "projected_balance_pkr": ev.financial_forecast.projected_remaining_balance_pkr,
                    "rejection_reasons": ev.verification.rejection_reasons,
                },
            )
        )
        if ev.verification.status != VerificationStatus.VERIFIED:
            rejected_original_proposals.append(ev)
    metrics.verification_ms += int((time.perf_counter() - d_start) * 1000)

    # ------------------------------------------------------------------
    # Stage E: ONE maximum AI revision round (only for repairable proposals)
    # ------------------------------------------------------------------
    revision_attempted = False
    revision_succeeded = False

    verified_evals = [
        ev for ev in evaluations if ev.verification.status == VerificationStatus.VERIFIED
    ]
    rejected_non_original = [
        ev
        for ev in evaluations
        if ev.verification.status != VerificationStatus.VERIFIED
        and ev.option.id not in original_request_ids
    ]
    baseline_potentially_feasible = (
        base_fin["baseline_financial_feasible"] and base_acad["baseline_academic_feasible"]
    )

    # Repair non-original rejected proposals, or repair if ZERO proposals passed verification
    # (while preserving the user's original infeasible option as a rejected reference).
    repair_targets: list[OptionEvaluation] = list(rejected_non_original)
    if not verified_evals and not repair_targets:
        repair_targets = [
            ev for ev in evaluations if ev.verification.status != VerificationStatus.VERIFIED
        ]

    can_run_revision = (
        (not metrics.python_only_mode)
        and (gemini_service is not None)
        and len(repair_targets) > 0
        and baseline_potentially_feasible
        and metrics.logical_gemini_calls < MAX_LOGICAL_GEMINI_CALLS
    )

    if can_run_revision:
        revision_attempted = True
        assert gemini_service is not None
        rejected_feedback = [
            {
                "option_id": ev.option.id,
                "title": ev.option.title,
                "cost_pkr": ev.option.cost_pkr,
                "duration_minutes": ev.option.duration_minutes,
                "start_iso": ev.option.start_time.isoformat() if ev.option.start_time else None,
                "rejection_reasons": ev.verification.rejection_reasons,
                "corrective_suggestions": ev.verification.corrective_suggestions,
            }
            for ev in repair_targets
        ]
        verified_summaries = [
            {
                "option_id": ev.option.id,
                "title": ev.option.title,
                "cost_pkr": ev.option.cost_pkr,
                "duration_minutes": ev.option.duration_minutes,
            }
            for ev in verified_evals
        ]

        rev_res = gemini_service.revise_proposals(
            scenario_context=scenario_context,
            baseline_constraints=compact_constraints,
            rejected_feedback=rejected_feedback,
            verified_option_summaries=verified_summaries,
            user_preferences=user_preferences,
        )
        metrics.revision_ms += rev_res.elapsed_ms
        _record_gemini_metrics(metrics, rev_res, stage="revision")

        if not rev_res.ok or rev_res.data is None:
            audit_log.append(
                AuditEntry(
                    timestamp=ref_pkt,
                    stage="ai_revision",
                    status="FAILED",
                    summary=(
                        f"AI revision call failed ({rev_res.error_code}): {rev_res.error_message}"
                    ),
                    details={
                        "models_attempted": rev_res.models_attempted,
                        "request_count": rev_res.request_count,
                    },
                )
            )
        else:
            audit_log.append(
                AuditEntry(
                    timestamp=ref_pkt,
                    stage="ai_revision",
                    status="ATTEMPTED",
                    summary=(
                        f"Gemini ({rev_res.model_used}) returned "
                        f"{len(rev_res.data.revised_proposals)} revised proposal(s)."
                    ),
                    details={
                        "model_used": rev_res.model_used,
                        "request_count": rev_res.request_count,
                        "elapsed_ms": rev_res.elapsed_ms,
                        "revision_notes": rev_res.data.revision_notes,
                    },
                )
            )

            # Build revised options while preserving already-verified options AND
            # preserving the user's original infeasible option as a rejected reference.
            replaced_non_original_ids: set[str] = set()
            revised_decision_options: list[DecisionOption] = []
            for ai_rev in rev_res.data.revised_proposals:
                if (
                    ai_rev.replaces_option_id in {e.option.id for e in repair_targets}
                    and ai_rev.replaces_option_id not in original_request_ids
                ):
                    replaced_non_original_ids.add(ai_rev.replaces_option_id)
                rev_opt = _ai_option_to_decision_option(
                    ai_rev, used_option_ids, AssumptionSource.AI_ESTIMATE
                )
                option_sources[rev_opt.id] = OptionSource.AI_REVISION
                rev_caveats = _collect_option_caveats(
                    ai_rev, rev_opt, original_option, social_context=social_context
                )
                if rev_caveats:
                    option_caveats[rev_opt.id] = rev_caveats
                revised_decision_options.append(rev_opt)

            kept_evaluations = [
                ev
                for ev in evaluations
                if ev.option.id not in replaced_non_original_ids
            ]
            updated_options = [ev.option for ev in kept_evaluations] + revised_decision_options
            working_scenario = scenario.model_copy(update={"options": updated_options})

            rev_ver_start = time.perf_counter()
            revised_evals: list[OptionEvaluation] = []
            for rev_opt in revised_decision_options:
                rev_ev = evaluate_option(working_scenario, rev_opt, verify=True)
                revised_evals.append(rev_ev)
                audit_log.append(
                    AuditEntry(
                        timestamp=ref_pkt,
                        stage="revision_verification",
                        option_id=rev_opt.id,
                        status=rev_ev.verification.status.value,
                        summary=(
                            f"Revised option '{rev_opt.title}' [source=ai_revision] -> "
                            f"{rev_ev.verification.status.value}."
                            + (
                                f" Surplus Rs. {rev_ev.financial_forecast.surplus_pkr}, "
                                f"free {rev_ev.remaining_free_minutes}m."
                                if rev_ev.verification.status == VerificationStatus.VERIFIED
                                else f" Still rejected: {'; '.join(rev_ev.verification.rejection_reasons)}"
                            )
                        ),
                        details={
                            "source": OptionSource.AI_REVISION.value,
                            "rejection_reasons": rev_ev.verification.rejection_reasons,
                        },
                    )
                )
            metrics.verification_ms += int((time.perf_counter() - rev_ver_start) * 1000)

            evaluations = kept_evaluations + revised_evals
            revision_succeeded = any(
                ev.verification.status == VerificationStatus.VERIFIED
                for ev in revised_evals
            )
    else:
        if metrics.python_only_mode:
            skip_reason = "Skipped AI revision: running in Python-only mode."
        elif not repair_targets:
            rejected_orig = [
                ev
                for ev in evaluations
                if ev.verification.status != VerificationStatus.VERIFIED
            ]
            if not rejected_orig:
                skip_reason = (
                    "Skipped AI revision: all proposals passed independent verification "
                    "and revision was unnecessary."
                )
            else:
                skip_reason = (
                    "Skipped AI revision: all alternative proposals passed verification "
                    "(original infeasible request preserved as rejected reference)."
                )
        elif not baseline_potentially_feasible:
            skip_reason = (
                "Skipped AI revision: baseline constraints already show no feasible budget or "
                "deadline margin even at Rs. 0 / 0 min."
            )
        else:
            skip_reason = "Skipped AI revision: maximum logical Gemini call limit reached."
        audit_log.append(
            AuditEntry(
                timestamp=ref_pkt,
                stage="ai_revision",
                status="SKIPPED",
                summary=skip_reason,
            )
        )

    # ------------------------------------------------------------------
    # Stage F: Deterministic Python fallback if no verified option exists
    # ------------------------------------------------------------------
    fallback_used = False
    fallback_eval: Optional[OptionEvaluation] = None
    verified_after_e = [
        ev for ev in evaluations if ev.verification.status == VerificationStatus.VERIFIED
    ]

    if not verified_after_e:
        primary_rejected_id = next(
            (
                ev.option.id
                for ev in evaluations
                if ev.verification.status != VerificationStatus.VERIFIED
                and not ev.option.is_postponement
            ),
            evaluations[0].option.id if evaluations else None,
        )
        fb_evals, fb_caveats, fb_audits, fb_msg = generate_deterministic_fallback_options(
            working_scenario, rejected_option_id=primary_rejected_id
        )
        if fb_evals:
            fallback_used = True
            fallback_eval = max(
                fb_evals,
                key=lambda ev: (
                    ev.financial_forecast.projected_remaining_balance_pkr,
                    ev.remaining_free_minutes,
                    ev.option.id,
                ),
            )
            for fb_ev in fb_evals:
                if all(ev.option.id != fb_ev.option.id for ev in evaluations):
                    option_sources[fb_ev.option.id] = OptionSource.PYTHON_FALLBACK
                    evaluations.append(fb_ev)
                else:
                    option_sources[fb_ev.option.id] = OptionSource.PYTHON_FALLBACK
                if fb_ev.option.id in fb_caveats:
                    option_caveats[fb_ev.option.id] = list(fb_caveats[fb_ev.option.id])
            working_scenario = working_scenario.model_copy(
                update={"options": [ev.option for ev in evaluations]}
            )
            audit_log.append(
                AuditEntry(
                    timestamp=ref_pkt,
                    stage="deterministic_fallback",
                    option_id=fallback_eval.option.id,
                    status=VerificationStatus.VERIFIED.value,
                    summary=(
                        f"Deterministic Python fallback verified {len(fb_evals)} option(s): "
                        + ", ".join(
                            f"'{ev.option.title}' (surplus Rs. {ev.financial_forecast.surplus_pkr}, "
                            f"free {ev.remaining_free_minutes}m)"
                            for ev in fb_evals
                        )
                        + "."
                    ),
                    details={
                        "source": OptionSource.PYTHON_FALLBACK.value,
                        "fallback_option_ids": [ev.option.id for ev in fb_evals],
                    },
                )
            )
        else:
            honest_msg = _explain_unsolvable_honestly(working_scenario, evaluations)
            audit_log.append(
                AuditEntry(
                    timestamp=ref_pkt,
                    stage="deterministic_fallback",
                    status="NO_FEASIBLE_SOLUTION",
                    summary=honest_msg,
                    details={"verifier_note": fb_msg, "fallback_checks": len(fb_audits)},
                )
            )

    # ------------------------------------------------------------------
    # Final Deterministic Recommendation & Result Assembly
    # ------------------------------------------------------------------
    verified_final = [
        ev for ev in evaluations if ev.verification.status == VerificationStatus.VERIFIED
    ]
    has_feasible = len(verified_final) > 0

    if has_feasible:
        recommendation = select_recommended_option(
            evaluations,
            user_preferences=user_preferences,
            option_sources=option_sources,
            ai_explanation_outdated=False,
            original_request_ids=original_request_ids,
        )
        final_status = (
            AgentStatus.PYTHON_ONLY_FALLBACK
            if metrics.python_only_mode
            else AgentStatus.COMPLETED
        )
    else:
        honest_explanation = _explain_unsolvable_honestly(working_scenario, evaluations)
        recommendation = AgentRecommendation(
            recommended_option_id=None,
            recommended_option_title=None,
            source=None,
            explanation=honest_explanation,
            decision_factors=[
                f"0 of {len(evaluations)} evaluated option(s) passed independent verification."
            ],
        )
        final_status = AgentStatus.NO_FEASIBLE_SOLUTION

    audit_log.append(
        AuditEntry(
            timestamp=ref_pkt,
            stage="final_recommendation",
            option_id=recommendation.recommended_option_id,
            status=final_status.value,
            summary=recommendation.explanation,
            details={
                "recommended_option_id": recommendation.recommended_option_id,
                "recommended_source": (
                    recommendation.source.value if recommendation.source else None
                ),
                "verified_count": len(verified_final),
                "total_options": len(evaluations),
                "fallback_used": fallback_used,
                "python_only_mode": metrics.python_only_mode,
            },
        )
    )

    decision_result = DecisionResult(
        scenario_id=working_scenario.id,
        reference_time=working_scenario.reference_time,
        recommended_option_id=recommendation.recommended_option_id,
        has_feasible_option=has_feasible,
        option_evaluations=evaluations,
        assumptions=list(working_scenario.assumptions),
        fallback_evaluation=fallback_eval,
        audit_log=audit_log,
        summary=recommendation.explanation,
    )

    return AgentDecisionResult(
        status=final_status,
        scenario=working_scenario,
        decision_result=decision_result,
        recommendation=recommendation,
        option_sources=option_sources,
        option_caveats=option_caveats,
        assumptions=list(working_scenario.assumptions),
        rejected_original_proposals=rejected_original_proposals,
        revision_attempted=revision_attempted,
        revision_succeeded=revision_succeeded,
        fallback_used=fallback_used,
        user_preferences=list(user_preferences),
        audit_log=audit_log,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def run_decision_agent(
    user_text: str,
    selected_profile: StudentProfile,
    reference_time: Optional[datetime] = None,
    gemini_service: Optional[GeminiService] = None,
    existing_commitments: Optional[list[FixedCommitment]] = None,
    personal_profile: Optional[PersonalProfileData] = None,
) -> AgentDecisionResult:
    """Run the full Stages A-F agentic decision loop from natural English input."""
    if not user_text or not user_text.strip():
        ref_now = (
            reference_time.astimezone(PKT_TZ)
            if reference_time is not None
            else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
        )
        return AgentDecisionResult(
            status=AgentStatus.NEEDS_INPUT,
            missing_information=["student decision description"],
            clarifying_questions=[
                "Please describe your decision, available balance, days until allowance, and deadlines."
            ],
            audit_log=[
                AuditEntry(
                    timestamp=ref_now,
                    stage="extraction",
                    status="NEEDS_INPUT",
                    summary="Empty user input provided; requested student scenario details.",
                )
            ],
        )

    workflow_start = time.perf_counter()
    ref_pkt = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    service = gemini_service if gemini_service is not None else GeminiService()
    metrics = AgentMetrics()
    audit_log: list[AuditEntry] = []

    # ------------------------------------------------------------------
    # Stage A: Gemini extracts structured information
    # ------------------------------------------------------------------
    ext_res = service.extract_situation(
        user_text=user_text,
        profile_context=_profile_to_extraction_context(
            selected_profile,
            personal_profile=personal_profile,
            reference_time=ref_pkt,
        ),
        reference_time_iso=ref_pkt.isoformat(),
        reference_weekday=ref_pkt.strftime("%A"),
    )
    metrics.extraction_ms = ext_res.elapsed_ms
    _record_gemini_metrics(metrics, ext_res, stage="extraction")

    if not ext_res.ok or ext_res.data is None:
        metrics.python_only_mode = True
        metrics.total_elapsed_ms = int((time.perf_counter() - workflow_start) * 1000)
        audit_log.append(
            AuditEntry(
                timestamp=ref_pkt,
                stage="extraction",
                status="FAILED",
                summary=(
                    f"Gemini extraction unavailable ({ext_res.error_code}): "
                    f"{ext_res.error_message}"
                ),
                details={
                    "models_attempted": ext_res.models_attempted,
                    "request_count": ext_res.request_count,
                    "error_code": ext_res.error_code,
                },
            )
        )
        failure_category = (
            ResultOutcomeCategory.INVALID_AI_RESPONSE
            if ext_res.error_code == "malformed_response"
            else ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE
        )
        return AgentDecisionResult(
            status=AgentStatus.PYTHON_ONLY_FALLBACK,
            outcome_category=failure_category,
            missing_information=[
                "decision details (balance, daily essentials, remaining days, unexpected loss/delays, and tasks)"
            ],
            clarifying_questions=[
                "AI analysis is temporarily unavailable. Retry AI Analysis or confirm your numbers in Manual Planning below to calculate locally with 0 AI calls."
            ],
            audit_log=audit_log,
            metrics=metrics,
        )

    extracted = ext_res.data
    scenario, original_option, assumptions, missing_info, questions, pending_draft = (
        _build_scenario_from_extraction(
            extracted=extracted,
            profile=selected_profile,
            reference_time=ref_pkt,
            existing_commitments=existing_commitments,
            personal_profile=personal_profile,
            user_text=user_text,
        )
    )

    if scenario is None or missing_info:
        metrics.total_elapsed_ms = int((time.perf_counter() - workflow_start) * 1000)
        audit_log.append(
            AuditEntry(
                timestamp=ref_pkt,
                stage="extraction",
                status="NEEDS_INPUT",
                summary=(
                    f"Extraction via {ext_res.model_used} identified missing essential "
                    f"information: {', '.join(missing_info)}."
                ),
                details={
                    "model_used": ext_res.model_used,
                    "request_count": ext_res.request_count,
                    "missing_information": missing_info,
                },
            )
        )
        return AgentDecisionResult(
            status=AgentStatus.NEEDS_INPUT,
            assumptions=assumptions,
            missing_information=missing_info,
            clarifying_questions=questions,
            user_preferences=list(extracted.preferences),
            audit_log=audit_log,
            metrics=metrics,
            pending_draft=pending_draft,
        )

    audit_log.append(
        AuditEntry(
            timestamp=ref_pkt,
            stage="extraction",
            status="COMPLETED",
            summary=(
                f"Extracted via {ext_res.model_used}: Rs. {scenario.financial_state.current_balance_pkr} "
                f"for {scenario.financial_state.days_until_allowance} day(s) "
                f"(Rs. {scenario.financial_state.essential_daily_expense_pkr}/day essentials), "
                f"{len(scenario.tasks)} task(s), {len(scenario.fixed_commitments)} commitment(s)."
            ),
            details={
                "model_used": ext_res.model_used,
                "request_count": ext_res.request_count,
                "elapsed_ms": ext_res.elapsed_ms,
                "assumption_count": len(assumptions),
            },
        )
    )

    final_result = _run_stages_b_to_f(
        scenario=scenario,
        gemini_service=service,
        user_preferences=list(extracted.preferences),
        original_option=original_option,
        initial_audit_log=audit_log,
        metrics=metrics,
        use_existing_options_only=False,
        social_context=extracted.social_or_external_context.strip(),
        flexibility_notes=list(extracted.flexibility_notes),
    )
    final_result.metrics.total_elapsed_ms = int(
        (time.perf_counter() - workflow_start) * 1000
    )
    return final_result


def run_structured_scenario_agent(
    scenario: DecisionScenario,
    *,
    gemini_service: Optional[GeminiService] = None,
    user_preferences: Optional[list[str]] = None,
    python_only: bool = False,
) -> AgentDecisionResult:
    """Evaluate a pre-structured DecisionScenario (e.g., demo scenarios or form input).

    Works cleanly with or without Gemini availability. When `python_only=True` or
    `gemini_service=None`, completes all calculations deterministically with zero API calls.
    """
    metrics = AgentMetrics(python_only_mode=python_only or gemini_service is None)
    initial_audit = [
        AuditEntry(
            timestamp=scenario.reference_time,
            stage="extraction",
            status="SKIPPED",
            summary=(
                f"Using structured scenario '{scenario.title}' directly "
                f"({len(scenario.options)} preset option(s))."
            ),
        )
    ]
    return _run_stages_b_to_f(
        scenario=scenario,
        gemini_service=None if python_only else gemini_service,
        user_preferences=list(user_preferences or []),
        original_option=scenario.options[0] if scenario.options else None,
        initial_audit_log=initial_audit,
        metrics=metrics,
        use_existing_options_only=python_only or (gemini_service is None),
    )


def _complete_pending_draft_with_assumptions(
    previous_result: AgentDecisionResult,
    updated_assumptions: list[Assumption],
) -> AgentDecisionResult:
    """Resolve a NEEDS_INPUT draft (e.g., adding a missing deadline) with zero Gemini calls."""
    assert previous_result.pending_draft is not None
    draft = copy.deepcopy(previous_result.pending_draft)
    merged_assumptions = [dict(a) for a in draft.get("assumptions", [])]

    for upd in updated_assumptions:
        upd_dict = upd.model_dump(mode="json")
        key = upd.key.strip()
        val = upd.value

        if key.startswith("financial."):
            field_name = key.split(".", 1)[1]
            if field_name in draft["financial_state"]:
                draft["financial_state"][field_name] = int(val)
        elif key.startswith("option."):
            parts = key.split(".")
            if len(parts) == 3:
                _, opt_id, field_name = parts
                matched_opt = next(
                    (o for o in draft.get("options", []) if o["id"] == opt_id), None
                )
                if matched_opt is not None:
                    if field_name == "cost_pkr":
                        matched_opt["cost_pkr"] = int(val)
                    elif field_name == "duration_minutes":
                        new_dur = int(val)
                        matched_opt["duration_minutes"] = new_dur
                        if matched_opt.get("start_time"):
                            if new_dur == 0:
                                matched_opt["start_time"] = None
                                matched_opt["end_time"] = None
                            else:
                                st_dt = _parse_deadline_value(matched_opt["start_time"])
                                matched_opt["end_time"] = (
                                    st_dt + timedelta(minutes=new_dur)
                                ).isoformat()
        elif key.startswith("task."):
            parts = key.split(".")
            if len(parts) == 3:
                _, task_id, field_name = parts
                matched = next((t for t in draft["tasks"] if t["id"] == task_id), None)
                if matched is not None:
                    if field_name in ("deadline", "deadline_iso"):
                        parsed_dl = _parse_deadline_value(val)
                        matched["deadline"] = parsed_dl.isoformat()
                        upd_dict["value"] = parsed_dl.isoformat()
                    elif field_name in ("remaining_minutes", "total_duration_minutes"):
                        dur = int(val)
                        matched["total_duration_minutes"] = dur
                        matched["min_chunk_minutes"] = min(
                            int(draft["profile"].get("min_study_block_minutes", 30)),
                            max(1, dur),
                        )

        replaced = False
        for idx, existing in enumerate(merged_assumptions):
            if existing["id"] == upd.id or existing["key"] == upd.key:
                merged_assumptions[idx] = upd_dict
                replaced = True
                break
        if not replaced:
            merged_assumptions.append(upd_dict)

    draft["assumptions"] = merged_assumptions

    # Verify whether all critical draft fields are now supplied
    still_missing: list[str] = []
    if draft["financial_state"].get("current_balance_pkr") is None:
        still_missing.append("current available balance (PKR)")
    if draft["financial_state"].get("days_until_allowance") is None:
        still_missing.append("days until next allowance")
    for t in draft["tasks"]:
        if not t.get("total_duration_minutes") or int(t["total_duration_minutes"]) <= 0:
            still_missing.append(f"remaining duration for '{t['title']}'")
        if not t.get("deadline"):
            still_missing.append(f"deadline for '{t['title']}'")

    if still_missing:
        return previous_result.model_copy(
            update={
                "assumptions": [Assumption.model_validate(a) for a in merged_assumptions],
                "missing_information": still_missing,
                "pending_draft": draft,
            }
        )

    scenario = DecisionScenario.model_validate(draft)
    metrics_copy = previous_result.metrics.model_copy(deep=True)
    recalc_audit = AuditEntry(
        timestamp=scenario.reference_time,
        stage="assumption_recalculation",
        status="COMPLETED",
        summary=(
            f"Supplied missing input(s) via assumption edit with 0 Gemini calls: "
            f"{', '.join(a.key for a in updated_assumptions)}."
        ),
        details={"gemini_calls_made": 0, "edited_keys": [a.key for a in updated_assumptions]},
    )
    result = _run_stages_b_to_f(
        scenario=scenario,
        gemini_service=None,
        user_preferences=list(previous_result.user_preferences),
        original_option=scenario.options[0] if scenario.options else None,
        initial_audit_log=[*previous_result.audit_log, recalc_audit],
        metrics=metrics_copy,
        use_existing_options_only=True,
    )
    return result.model_copy(update={"pending_draft": None})


def _refresh_scenario_timetable_commitments(
    scenario: DecisionScenario,
    personal_profile: Optional[PersonalProfileData],
    *,
    reference_time: Optional[datetime] = None,
) -> DecisionScenario:
    """Re-expand weekly timetable rules cleanly for a scenario's updated tasks/reference time."""
    if personal_profile is None or not personal_profile.weekly_timetable:
        return scenario
    if scenario.profile.id != personal_profile.profile.id:
        return scenario
    ref_dt = reference_time if reference_time is not None else scenario.reference_time
    non_tt_comms = [
        c for c in scenario.fixed_commitments if not c.id.startswith("ttocc_")
    ]
    refreshed = build_effective_commitments(
        personal_profile,
        reference_time=ref_dt,
        tasks=list(scenario.tasks),
        extra_commitments=non_tt_comms,
        option=scenario.options[0] if scenario.options else None,
    )
    return scenario.model_copy(update={"fixed_commitments": refreshed})


def recalculate_decision_with_assumptions(
    previous_result: AgentDecisionResult,
    updated_assumptions: list[Assumption],
    *,
    personal_profile: Optional[PersonalProfileData] = None,
) -> AgentDecisionResult:
    """Deterministically recalculate an existing AgentDecisionResult after assumption edits.

    Supports editing financial assumptions, option cost/duration, task effort,
    AI-estimated or user-supplied task deadlines, and supplying missing deadlines
    on a NEEDS_INPUT draft — all with strictly ZERO Gemini API calls.
    """
    if previous_result.scenario is None:
        if previous_result.pending_draft is not None:
            return _complete_pending_draft_with_assumptions(
                previous_result, updated_assumptions
            )
        raise ValueError(
            "Cannot recalculate assumptions on a result that has no validated DecisionScenario."
        )

    scenario_for_recalc = previous_result.scenario
    if personal_profile is not None and personal_profile.weekly_timetable:
        temp_res = recalculate_with_assumptions(scenario_for_recalc, updated_assumptions)
        temp_sc = _rebuild_updated_scenario(scenario_for_recalc, updated_assumptions, temp_res)
        refreshed_sc = _refresh_scenario_timetable_commitments(temp_sc, personal_profile)
        scenario_for_recalc = scenario_for_recalc.model_copy(
            update={"fixed_commitments": refreshed_sc.fixed_commitments}
        )

    # Reuse Phase 3 deterministic recalculation (zero Gemini calls)
    phase3_result = recalculate_with_assumptions(
        scenario_for_recalc, updated_assumptions
    )

    # Rebuild updated scenario matching the mutated assumptions & parameters
    recalculated_scenario = _rebuild_updated_scenario(
        scenario_for_recalc, updated_assumptions, phase3_result
    )
    evaluations = list(phase3_result.option_evaluations)
    option_sources = dict(previous_result.option_sources)
    fallback_used = previous_result.fallback_used

    # Include fallback evaluation if Phase 3 synthesized one because all existing options failed
    if phase3_result.fallback_evaluation is not None:
        fb = phase3_result.fallback_evaluation
        if all(ev.option.id != fb.option.id for ev in evaluations):
            evaluations.append(fb)
            option_sources[fb.option.id] = OptionSource.PYTHON_FALLBACK
            fallback_used = True

    has_ai_origin = any(
        src in (OptionSource.AI, OptionSource.AI_REVISION)
        for src in option_sources.values()
    )

    verified = [
        ev for ev in evaluations if ev.verification.status == VerificationStatus.VERIFIED
    ]
    if verified:
        recommendation = select_recommended_option(
            evaluations,
            user_preferences=previous_result.user_preferences,
            option_sources=option_sources,
            ai_explanation_outdated=has_ai_origin,
        )
        new_status = (
            AgentStatus.PYTHON_ONLY_FALLBACK
            if previous_result.metrics.python_only_mode
            else AgentStatus.COMPLETED
        )
    else:
        honest_msg = _explain_unsolvable_honestly(recalculated_scenario, evaluations)
        recommendation = AgentRecommendation(
            recommended_option_id=None,
            recommended_option_title=None,
            source=None,
            explanation=honest_msg,
            decision_factors=[
                f"0 of {len(evaluations)} option(s) remain verified after assumption edits."
            ],
            ai_explanation_outdated=has_ai_origin,
        )
        new_status = AgentStatus.NO_FEASIBLE_SOLUTION

    # Count only assumptions whose value or confirmation state actually changed
    prev_by_key = {a.key: a for a in previous_result.scenario.assumptions}
    prev_by_id = {a.id: a for a in previous_result.scenario.assumptions}
    actually_changed: list[Assumption] = []
    for upd in updated_assumptions:
        prev = prev_by_key.get(upd.key) or prev_by_id.get(upd.id)
        if (
            prev is None
            or str(prev.value) != str(upd.value)
            or prev.requires_confirmation != upd.requires_confirmation
        ):
            actually_changed.append(upd)

    changed_count = len(actually_changed)
    edited_keys = [a.key for a in actually_changed]
    recalc_entry = AuditEntry(
        timestamp=recalculated_scenario.reference_time,
        stage="assumption_recalculation",
        option_id=recommendation.recommended_option_id,
        status=new_status.value,
        summary=(
            f"Zero-cost deterministic recalculation with {changed_count} edited "
            f"assumption(s) (0 Gemini calls). New recommendation: "
            f"{recommendation.recommended_option_title or 'None (no feasible option)'}."
        ),
        details={
            "gemini_calls_made": 0,
            "edited_count": changed_count,
            "edited_keys": edited_keys,
            "ai_explanation_outdated": has_ai_origin,
            "recommended_option_id": recommendation.recommended_option_id,
        },
    )

    # Preserve complete prior audit log and append recalculation event
    combined_audit = [*previous_result.audit_log, recalc_entry]

    updated_decision_result = phase3_result.model_copy(
        update={
            "recommended_option_id": recommendation.recommended_option_id,
            "has_feasible_option": len(verified) > 0,
            "option_evaluations": evaluations,
            "audit_log": combined_audit,
            "summary": recommendation.explanation,
        }
    )

    return previous_result.model_copy(
        update={
            "status": new_status,
            "scenario": recalculated_scenario,
            "decision_result": updated_decision_result,
            "recommendation": recommendation,
            "option_sources": option_sources,
            "assumptions": list(phase3_result.assumptions),
            "fallback_used": fallback_used,
            "audit_log": combined_audit,
        }
    )


def _rebuild_updated_scenario(
    original_scenario: DecisionScenario,
    updated_assumptions: list[Assumption],
    phase3_result: DecisionResult,
) -> DecisionScenario:
    """Reconstruct the updated DecisionScenario reflecting applied assumption values."""
    data = original_scenario.model_dump()
    for upd in updated_assumptions:
        key = upd.key.strip()
        val = upd.value
        if key.startswith("financial."):
            field_name = key.split(".", 1)[1]
            if field_name in data["financial_state"]:
                data["financial_state"][field_name] = int(val)
        elif key.startswith("option."):
            parts = key.split(".")
            if len(parts) == 3:
                _, opt_id, field_name = parts
                matched = next((o for o in data["options"] if o["id"] == opt_id), None)
                if matched is not None:
                    if field_name == "cost_pkr":
                        matched["cost_pkr"] = int(val)
                    elif field_name == "duration_minutes":
                        new_dur = int(val)
                        matched["duration_minutes"] = new_dur
                        if matched.get("start_time") is not None:
                            if new_dur == 0:
                                matched["start_time"] = None
                                matched["end_time"] = None
                            else:
                                start_dt = matched["start_time"]
                                if isinstance(start_dt, str):
                                    start_dt = datetime.fromisoformat(start_dt)
                                matched["end_time"] = start_dt + timedelta(minutes=new_dur)
        elif key.startswith("task."):
            parts = key.split(".")
            if len(parts) == 3:
                _, task_id, field_name = parts
                matched = next((t for t in data["tasks"] if t["id"] == task_id), None)
                if matched is not None:
                    if field_name == "total_duration_minutes":
                        matched["total_duration_minutes"] = int(val)
                    elif field_name == "completed_minutes":
                        matched["completed_minutes"] = int(val)
                    elif field_name == "remaining_minutes":
                        matched["total_duration_minutes"] = matched["completed_minutes"] + int(val)
                    elif field_name in ("deadline", "deadline_iso"):
                        matched["deadline"] = _parse_deadline_value(val)
        elif key == "profile.min_sleep_minutes":
            new_sleep = int(val)
            data["profile"]["min_sleep_minutes"] = new_sleep
            for win in data["profile"]["protected_windows"]:
                if win["category"] == "sleep":
                    win["duration_minutes"] = new_sleep
                    break
    data["assumptions"] = [a.model_dump() for a in phase3_result.assumptions]
    return DecisionScenario.model_validate(data)


def apply_recovery_replan(
    base_result: AgentDecisionResult,
    *,
    lost_minutes: int = 0,
    additional_expense_pkr: int = 0,
    disruption_reason: str = "Unexpected schedule or expense disruption",
    personal_profile: Optional[PersonalProfileData] = None,
) -> AgentDecisionResult:
    """Apply Phase 3 deterministic recovery replanning with ZERO Gemini calls.

    Always computes from the supplied `base_result` (never mutating it) so
    reruns or repeated edits never double-count lost time or extra expenses.
    Never invents completed work.
    """
    if base_result.scenario is None:
        raise ValueError("Cannot replan without a validated DecisionScenario.")
    if lost_minutes < 0 or additional_expense_pkr < 0:
        raise ValueError("lost_minutes and additional_expense_pkr must be non-negative.")

    updated_ref = base_result.scenario.reference_time + timedelta(minutes=lost_minutes)
    scenario_for_recovery = _refresh_scenario_timetable_commitments(
        base_result.scenario, personal_profile, reference_time=updated_ref
    )

    phase3_recovered = replan_after_disruption(
        scenario_for_recovery,
        lost_minutes=lost_minutes,
        additional_expense_pkr=additional_expense_pkr,
        completed_task_minutes=None,
        disruption_reason=disruption_reason,
    )

    updated_financial = scenario_for_recovery.financial_state.model_copy(
        update={
            "reserved_upcoming_payments_pkr": (
                scenario_for_recovery.financial_state.reserved_upcoming_payments_pkr
                + additional_expense_pkr
            )
        }
    )
    recovered_scenario = scenario_for_recovery.model_copy(
        update={
            "reference_time": updated_ref,
            "financial_state": updated_financial,
        }
    )

    evaluations = list(phase3_recovered.option_evaluations)
    option_sources = dict(base_result.option_sources)
    fallback_used = base_result.fallback_used

    if phase3_recovered.fallback_evaluation is not None:
        fb = phase3_recovered.fallback_evaluation
        if all(ev.option.id != fb.option.id for ev in evaluations):
            evaluations.append(fb)
            option_sources[fb.option.id] = OptionSource.PYTHON_FALLBACK
            fallback_used = True

    has_ai_origin = any(
        src in (OptionSource.AI, OptionSource.AI_REVISION)
        for src in option_sources.values()
    )
    verified = [
        ev for ev in evaluations if ev.verification.status == VerificationStatus.VERIFIED
    ]

    if verified:
        recommendation = select_recommended_option(
            evaluations,
            user_preferences=base_result.user_preferences,
            option_sources=option_sources,
            ai_explanation_outdated=has_ai_origin,
        )
        new_status = (
            AgentStatus.PYTHON_ONLY_FALLBACK
            if base_result.metrics.python_only_mode
            else AgentStatus.COMPLETED
        )
    else:
        honest_msg = _explain_unsolvable_honestly(recovered_scenario, evaluations)
        recommendation = AgentRecommendation(
            recommended_option_id=None,
            recommended_option_title=None,
            source=None,
            explanation=honest_msg,
            decision_factors=[
                f"0 of {len(evaluations)} option(s) remain verified after the disruption."
            ],
            ai_explanation_outdated=has_ai_origin,
        )
        new_status = AgentStatus.NO_FEASIBLE_SOLUTION

    recovery_entry = AuditEntry(
        timestamp=updated_ref,
        stage="recovery_replan",
        option_id=recommendation.recommended_option_id,
        status=new_status.value,
        summary=(
            f"Adaptive recovery replan ({disruption_reason}): +{lost_minutes} min lost, "
            f"+Rs. {additional_expense_pkr} unexpected expense (0 Gemini calls). "
            f"Updated recommendation: {recommendation.recommended_option_title or 'None'}."
        ),
        details={
            "gemini_calls_made": 0,
            "lost_minutes": lost_minutes,
            "additional_expense_pkr": additional_expense_pkr,
            "previous_reference_time": base_result.scenario.reference_time.isoformat(),
            "new_reference_time": updated_ref.isoformat(),
        },
    )

    combined_audit = [*base_result.audit_log, recovery_entry]
    updated_decision = phase3_recovered.model_copy(
        update={
            "recommended_option_id": recommendation.recommended_option_id,
            "has_feasible_option": len(verified) > 0,
            "option_evaluations": evaluations,
            "audit_log": combined_audit,
            "summary": recommendation.explanation,
        }
    )

    return base_result.model_copy(
        update={
            "status": new_status,
            "scenario": recovered_scenario,
            "decision_result": updated_decision,
            "recommendation": recommendation,
            "option_sources": option_sources,
            "assumptions": list(recovered_scenario.assumptions),
            "fallback_used": fallback_used,
            "audit_log": combined_audit,
        }
    )


def run_manual_fallback_plan(
    *,
    profile: StudentProfile,
    current_balance_pkr: int,
    essential_daily_expense_pkr: int,
    days_until_allowance: int,
    reserved_upcoming_payments_pkr: int = 0,
    unexpected_loss_pkr: int = 0,
    unexpected_time_lost_minutes: int = 0,
    tasks: Optional[list[AcademicTask]] = None,
    fixed_commitments: Optional[list[FixedCommitment]] = None,
    proposed_activity_title: str = "",
    proposed_activity_cost_pkr: int = 0,
    proposed_activity_duration_minutes: int = 0,
    reference_time: Optional[datetime] = None,
    prior_result: Optional[AgentDecisionResult] = None,
) -> AgentDecisionResult:
    """Compute a deterministic manual fallback plan locally with ZERO Gemini calls.

    Applies unexpected monetary losses directly against current balance (clamped at 0,
    with any overflow carried into reserved dues) so losses are NEVER double-counted.
    Preserves full academic scheduling and financial forecasts even when finances are
    infeasible (e.g., cash shortfall), and retains prior failed AI audit entries.
    """
    if current_balance_pkr < 0 or essential_daily_expense_pkr < 0 or days_until_allowance < 0:
        raise ValueError("Balance, daily essentials, and days until allowance must be non-negative.")
    if reserved_upcoming_payments_pkr < 0 or unexpected_loss_pkr < 0 or unexpected_time_lost_minutes < 0:
        raise ValueError("Reserved expenses, unexpected loss, and lost time must be non-negative.")

    base_ref = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    effective_ref = base_ref + timedelta(minutes=unexpected_time_lost_minutes)

    # Apply unexpected monetary loss ONCE (remaining cash = balance - loss; overflow only if loss > balance)
    remaining_cash = max(0, current_balance_pkr - unexpected_loss_pkr)
    loss_overflow = max(0, unexpected_loss_pkr - current_balance_pkr)
    effective_reserved = reserved_upcoming_payments_pkr + loss_overflow

    financial_state = FinancialState(
        current_balance_pkr=remaining_cash,
        days_until_allowance=days_until_allowance,
        essential_daily_expense_pkr=essential_daily_expense_pkr,
        reserved_upcoming_payments_pkr=effective_reserved,
    )

    options: list[DecisionOption] = []
    option_sources: dict[str, OptionSource] = {}

    clean_act_title = proposed_activity_title.strip()
    if clean_act_title or proposed_activity_cost_pkr > 0 or proposed_activity_duration_minutes > 0:
        act_opt = DecisionOption(
            id="opt_manual_activity",
            title=clean_act_title or "Proposed Activity",
            description="Manually entered activity option.",
            cost_pkr=max(0, int(proposed_activity_cost_pkr)),
            duration_minutes=max(0, int(proposed_activity_duration_minutes)),
            is_postponement=False,
            source=AssumptionSource.USER,
        )
        options.append(act_opt)
        option_sources[act_opt.id] = OptionSource.PYTHON_FALLBACK

    focus_opt = DecisionOption(
        id="opt_manual_focus",
        title="Focus on Deadlines & Essential Budget",
        description="Local manual fallback plan prioritizing mandatory deadlines and essential living expenses.",
        cost_pkr=0,
        duration_minutes=0,
        is_postponement=True,
        source=AssumptionSource.CALCULATED,
    )
    options.append(focus_opt)
    option_sources[focus_opt.id] = OptionSource.PYTHON_FALLBACK

    scenario_assumptions: list[Assumption] = []
    if unexpected_loss_pkr > 0:
        scenario_assumptions.append(
            Assumption(
                id="asm_manual_balance",
                key="financial.current_balance_pkr",
                label="Remaining Cash After Unexpected Loss",
                value=remaining_cash,
                unit="PKR",
                source=AssumptionSource.USER,
                justification=(
                    f"Rs. {current_balance_pkr:,} starting balance minus Rs. {unexpected_loss_pkr:,} "
                    f"unexpected loss entered manually (not double-counted in reserved expenses)."
                ),
                requires_confirmation=False,
                editable=True,
            )
        )

    scenario = DecisionScenario(
        id="manual_fallback_scenario",
        title=f"{profile.name}'s Manual Fallback Plan",
        description="Locally calculated decision plan (Python-only manual fallback, 0 AI calls).",
        reference_time=effective_ref,
        profile=profile,
        financial_state=financial_state,
        tasks=list(tasks or []),
        fixed_commitments=list(fixed_commitments or []),
        options=options,
        assumptions=scenario_assumptions,
    )
    scenario = scenario.model_copy(
        update={"assumptions": _ensure_editable_core_assumptions(scenario)}
    )

    evaluations = [evaluate_option(scenario, opt, verify=True) for opt in scenario.options]
    verified = [
        ev for ev in evaluations if ev.verification.status == VerificationStatus.VERIFIED
    ]

    if verified:
        recommendation = select_recommended_option(
            evaluations,
            user_preferences=[],
            option_sources=option_sources,
        )
        final_status = AgentStatus.PYTHON_ONLY_FALLBACK
        outcome_cat = ResultOutcomeCategory.DETERMINISTIC_FALLBACK
    else:
        focus_eval = evaluations[-1]
        fc = focus_eval.financial_forecast
        parts: list[str] = []
        if not focus_eval.financial_feasible:
            parts.append(
                f"Financial shortfall of Rs. {fc.shortfall_pkr:,} before allowance "
                f"(remaining cash Rs. {fc.current_balance_pkr:,} vs Rs. {fc.total_essential_expenses_pkr:,} "
                f"essentials + Rs. {fc.reserved_upcoming_payments_pkr:,} reserved)."
            )
        if focus_eval.academic_feasible:
            if focus_eval.task_outcomes:
                min_slack = min(o.slack_minutes for o in focus_eval.task_outcomes)
                parts.append(
                    f"Academic schedule is feasible: all {len(focus_eval.task_outcomes)} task(s) "
                    f"can finish on time ({min_slack} min minimum slack). Check My Schedule and Financial Outlook below."
                )
            else:
                parts.append("No academic deadline conflicts detected.")
        else:
            parts.append(_explain_unsolvable_honestly(scenario, evaluations))

        recommendation = AgentRecommendation(
            recommended_option_id=None,
            recommended_option_title=None,
            source=OptionSource.PYTHON_FALLBACK,
            explanation=" ".join(parts),
            decision_factors=[
                "Calculated locally via Python manual fallback (0 AI calls).",
                f"Remaining cash: Rs. {fc.current_balance_pkr:,}; Essentials: Rs. {fc.total_essential_expenses_pkr:,}; "
                f"Reserved: Rs. {fc.reserved_upcoming_payments_pkr:,}; Shortfall: Rs. {fc.shortfall_pkr:,}.",
                "Academic deadlines: feasible." if focus_eval.academic_feasible else "Academic deadlines: conflict detected.",
            ],
        )
        final_status = AgentStatus.NO_FEASIBLE_SOLUTION
        outcome_cat = ResultOutcomeCategory.GENUINE_INFEASIBILITY

    prior_audit = list(prior_result.audit_log) if prior_result is not None else []
    prior_metrics = (
        prior_result.metrics.model_copy(update={"python_only_mode": True})
        if prior_result is not None
        else AgentMetrics(python_only_mode=True)
    )

    manual_entry = AuditEntry(
        timestamp=effective_ref,
        stage="manual_fallback",
        option_id=recommendation.recommended_option_id,
        status="COMPLETED" if verified else "INFEASIBLE",
        summary=(
            f"Manual local calculation (0 AI calls): remaining cash Rs. {remaining_cash:,} "
            f"(starting Rs. {current_balance_pkr:,} − Rs. {unexpected_loss_pkr:,} unexpected loss), "
            f"essentials Rs. {essential_daily_expense_pkr * days_until_allowance:,}, "
            f"reserved Rs. {effective_reserved:,}, {len(scenario.tasks)} task(s)."
        ),
        details={
            "gemini_calls_made": 0,
            "starting_balance_pkr": current_balance_pkr,
            "unexpected_loss_pkr": unexpected_loss_pkr,
            "remaining_cash_pkr": remaining_cash,
            "unexpected_time_lost_minutes": unexpected_time_lost_minutes,
            "task_count": len(scenario.tasks),
        },
    )
    audit_log = [*prior_audit, manual_entry]

    decision_result = DecisionResult(
        scenario_id=scenario.id,
        reference_time=scenario.reference_time,
        recommended_option_id=recommendation.recommended_option_id,
        has_feasible_option=len(verified) > 0,
        option_evaluations=evaluations,
        assumptions=list(scenario.assumptions),
        audit_log=audit_log,
        summary=recommendation.explanation,
    )

    return AgentDecisionResult(
        status=final_status,
        outcome_category=outcome_cat,
        scenario=scenario,
        decision_result=decision_result,
        recommendation=recommendation,
        option_sources=option_sources,
        assumptions=list(scenario.assumptions),
        fallback_used=True,
        manual_fallback_used=True,
        audit_log=audit_log,
        metrics=prior_metrics,
    )
