"""Deterministic validation, before/after preview, and atomic commit for confirmed voice/text updates.

Security & correctness guarantees:
- Pure Python module (zero Streamlit imports, zero generated code, zero arbitrary field paths).
- Treats every Gemini `VoiceCommandIntent` strictly as untrusted proposed data.
- Supports exactly 7 allowlisted single-command actions against the active custom profile only.
- Blocks questions, hypothetical spending, negated requests, multi-action requests, ambiguity,
  invalid AI responses, API failures, stale previews, replay/reruns, excess task progress,
  negative balances, and demo-profile mutations.
- Never persists raw transcripts or API keys.
- Never auto-subtracts historical transactions a second time in financial forecasts.
"""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta
import hashlib
import json
import re
from typing import Any, Literal, Optional
import uuid

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.behavior_learning import add_activity_record
from core.daily_planner import build_daily_plan
from core.engine import forecast_finances
from core.profiles import (
    CUSTOM_PROFILE_ID,
    PersonalProfileData,
    ProfileValidationError,
    check_profile_storage_capacity,
    compute_sleep_duration_minutes,
    make_stable_slug,
)
from core.schemas import (
    ACTIVITY_CATEGORY_LABELS,
    AcademicTask,
    ActivityCategory,
    ActivityInputSource,
    DailyWindow,
    PKT_TZ,
    TRANSACTION_CATEGORY_LABELS,
    TransactionCategory,
    TransactionRecord,
    TransactionType,
)
from core.timetable import (
    format_minute_of_day_pkt,
    validate_weekly_timetable_rules,
)
from services.gemini_service import (
    GeminiService,
    VoiceCommandAction,
    VoiceCommandIntent,
)


# ---------------------------------------------------------------------------
# Preview Models (Pydantic v2)
# ---------------------------------------------------------------------------


class BeforeAfterItem(BaseModel):
    """Single plain-language row showing a field before and after applying a command."""

    model_config = ConfigDict(extra="forbid")

    field: str
    before: str
    after: str


class CommandPreview(BaseModel):
    """Immutable validated preview of one proposed profile update (0 mutation until confirmed)."""

    model_config = ConfigDict(extra="forbid")

    command_id: str
    preview_source: Literal["voice", "manual_expense"] = "voice"
    source_text_hash: str
    profile_id: str
    profile_fingerprint: str
    status: Literal["ready", "needs_clarification", "rejected", "ai_unavailable"]
    action: VoiceCommandAction
    title: str
    summary: str
    before_after_rows: list[BeforeAfterItem] = Field(default_factory=list)
    consequences: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    error_message: Optional[str] = None
    candidate_profile: Optional[PersonalProfileData] = None
    model_used: Optional[str] = None
    request_count: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)


# ---------------------------------------------------------------------------
# Hashing, Fingerprinting & Minimal Context Builders
# ---------------------------------------------------------------------------


def _normalize_pkt(reference_time: Optional[datetime]) -> datetime:
    if reference_time is None:
        return datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    if reference_time.tzinfo is None:
        return reference_time.replace(tzinfo=PKT_TZ).replace(second=0, microsecond=0)
    return reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)


def hash_command_text(user_text: str) -> str:
    """Return SHA-256 hex digest of normalized input text without persisting raw transcript."""
    normalized = " ".join(user_text.strip().split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_profile_fingerprint(personal: PersonalProfileData) -> str:
    """Return deterministic SHA-256 fingerprint of the active profile's current data."""
    payload = json.dumps(
        personal.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_minimal_command_context(personal: PersonalProfileData) -> dict[str, Any]:
    """Build the minimum context sent to Gemini for single-command parsing.

    Includes only current balance and compact task references — never raw transcripts,
    API keys, personal bios, or historical activity/transaction logs.
    """
    return {
        "current_balance_pkr": personal.financial_state.current_balance_pkr,
        "tasks": [
            {
                "id": t.id,
                "title": t.title,
                "remaining_minutes": t.remaining_minutes,
                "priority": t.priority,
                "deadline_iso": t.deadline.astimezone(PKT_TZ).isoformat(),
            }
            for t in personal.tasks
        ],
    }


def _format_minutes_short(minutes: int) -> str:
    sign = "-" if minutes < 0 else ""
    total = abs(int(minutes))
    hrs, mins = divmod(total, 60)
    if hrs and mins:
        return f"{sign}{hrs}h {mins}m"
    if hrs:
        return f"{sign}{hrs}h"
    return f"{sign}{mins}m"


def _format_pkr_plain(amount: int, *, signed: bool = False) -> str:
    if amount < 0:
        return f"-Rs. {abs(amount):,}"
    if signed and amount > 0:
        return f"+Rs. {amount:,}"
    return f"Rs. {amount:,}"


def _format_surplus_shortfall(surplus_pkr: int, shortfall_pkr: int) -> str:
    if shortfall_pkr > 0:
        return f"-Rs. {shortfall_pkr:,} shortfall"
    return f"+Rs. {surplus_pkr:,} surplus"


def _format_pkt_dt(dt: datetime) -> str:
    pkt = dt.astimezone(PKT_TZ)
    hour_12 = pkt.hour % 12 or 12
    ampm = "AM" if pkt.hour < 12 else "PM"
    return f"{pkt.strftime('%b')} {pkt.day}, {hour_12}:{pkt.minute:02d} {ampm} PKT"


# ---------------------------------------------------------------------------
# Defense-in-Depth Non-Mutating Text & Entity Resolution Helpers
# ---------------------------------------------------------------------------

_QUESTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(can|could|should|would|may|might|shall|do|does|is|are|will)\s+i\b", re.I),
    re.compile(r"^\s*(what\s+if|suppose|assuming|hypothetically)\b", re.I),
    re.compile(r"\b(should\s+i|can\s+i\s+afford|could\s+i\s+afford|is\s+it\s+okay\s+to|would\s+it\s+hurt)\b", re.I),
)

_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(don't|do\s+not|didn't|did\s+not|haven't|have\s+not|won't|will\s+not)\b", re.I),
    re.compile(r"\b(never\s+mind|nevermind|cancel\s+that|not\s+actually|no\s+need\s+to|forget\s+that)\b", re.I),
)

_TASK_FILLER_TOKENS: frozenset[str] = frozenset(
    {"my", "the", "a", "an", "for", "of", "to", "on", "in", "task", "prep", "preparation", "studying", "study"}
)


def _detect_non_mutating_text(user_text: str) -> Optional[tuple[str, str]]:
    """Defense-in-depth check blocking questions, hypotheticals, and negated requests."""
    cleaned = " ".join(user_text.strip().split())
    if not cleaned:
        return ("empty", "Enter or record an update before previewing.")

    for pat in _NEGATION_PATTERNS:
        if pat.search(cleaned):
            return (
                "negated",
                "No profile change was proposed because your message negates or cancels the update.",
            )

    if cleaned.endswith("?"):
        return (
            "question_or_hypothetical",
            "This looks like a question or hypothetical scenario. Use Analyze Decision to "
            "evaluate it without changing your profile.",
        )

    for pat in _QUESTION_PATTERNS:
        if pat.search(cleaned):
            return (
                "question_or_hypothetical",
                "This looks like a question or hypothetical scenario. Use Analyze Decision to "
                "evaluate it without changing your profile.",
            )

    return None


def _tokenize_task_text(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _TASK_FILLER_TOKENS]


def _match_unique_task(
    tasks: list[AcademicTask],
    query: str,
) -> tuple[Optional[AcademicTask], list[AcademicTask]]:
    """Resolve a user task reference strictly to one unique task or report ambiguity."""
    q_norm = " ".join(query.strip().lower().split())
    if not q_norm or not tasks:
        return (None, [])

    # 1. Exact ID or normalized exact title match
    exact = [
        t
        for t in tasks
        if t.id.lower() == q_norm or " ".join(t.title.lower().split()) == q_norm
    ]
    if len(exact) == 1:
        return (exact[0], [])
    if len(exact) > 1:
        return (None, exact)

    # 2. Meaningful token-subset match (handles "database quiz preparation" -> "Database Quiz")
    q_tokens = set(_tokenize_task_text(q_norm))
    if not q_tokens:
        return (None, [])

    matches: list[tuple[float, AcademicTask]] = []
    for task in tasks:
        t_norm = " ".join(task.title.lower().split())
        t_tokens = set(_tokenize_task_text(t_norm))
        if not t_tokens:
            continue
        if q_norm in t_norm or t_norm in q_norm or q_tokens <= t_tokens or t_tokens <= q_tokens:
            overlap = len(q_tokens & t_tokens)
            score = overlap / max(len(q_tokens | t_tokens), 1)
            matches.append((score, task))

    if not matches:
        # 3. Partial overlap fallback (>= 1 meaningful shared token) for ambiguity reporting
        partial = [
            t for t in tasks if len(q_tokens & set(_tokenize_task_text(t.title))) >= 1
        ]
        if len(partial) == 1:
            return (partial[0], [])
        return (None, partial)

    if len(matches) == 1:
        return (matches[0][1], [])

    matches.sort(key=lambda item: item[0], reverse=True)
    # If strictly one candidate has a much stronger score (exact token match vs broader subset), prefer it
    if matches[0][0] >= 0.99 and matches[1][0] < 0.99:
        return (matches[0][1], [])
    return (None, [t for _, t in matches])


def _find_likely_duplicate_task(
    tasks: list[AcademicTask],
    title: str,
    deadline: datetime,
) -> Optional[AcademicTask]:
    """Detect likely duplicate academic task by normalized title similarity and nearby deadline."""
    norm_new = " ".join(title.strip().lower().split())
    new_tokens = set(_tokenize_task_text(norm_new))
    if not norm_new:
        return None

    dl_pkt = deadline.astimezone(PKT_TZ)
    for task in tasks:
        norm_old = " ".join(task.title.strip().lower().split())
        if norm_old == norm_new:
            return task
        old_tokens = set(_tokenize_task_text(norm_old))
        if not new_tokens or not old_tokens:
            continue
        jaccard = len(new_tokens & old_tokens) / max(len(new_tokens | old_tokens), 1)
        hours_apart = abs((task.deadline.astimezone(PKT_TZ) - dl_pkt).total_seconds()) / 3600.0
        if (jaccard >= 0.7 or new_tokens <= old_tokens or old_tokens <= new_tokens) and hours_apart <= 24.0:
            return task
    return None


def _parse_pkt_date(raw: Optional[str], fallback: date) -> date:
    if not raw or not raw.strip():
        return fallback
    text = raw.strip()
    try:
        if "T" in text:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=PKT_TZ)
            return dt.astimezone(PKT_TZ).date()
        return date.fromisoformat(text)
    except ValueError:
        return fallback


def _parse_pkt_datetime(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        dt = dt.replace(tzinfo=PKT_TZ)
    return dt.astimezone(PKT_TZ).replace(second=0, microsecond=0)


def _map_activity_category(raw: Optional[str], activity_name: str) -> ActivityCategory:
    if raw:
        cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
        for cat in ActivityCategory:
            if cat.value == cleaned:
                return cat
    low = activity_name.lower()
    if any(k in low for k in ("lunch", "breakfast", "dinner", "meal", "snack", "chai", "tea")):
        return ActivityCategory.MEALS
    if any(k in low for k in ("commute", "bus", "transport", "travel", "shuttle", "uber", "indrive")):
        return ActivityCategory.TRANSPORTATION
    if any(k in low for k in ("game", "gaming", "fifa", "valorant", "pubg")):
        return ActivityCategory.GAMING
    if any(k in low for k in ("study", "quiz", "assignment", "exam", "lab", "homework", "prep")):
        return ActivityCategory.ACADEMIC_STUDY
    if any(k in low for k in ("class", "lecture")):
        return ActivityCategory.UNIVERSITY_CLASSES
    if any(k in low for k in ("nap", "rest", "relax", "break", "walk")):
        return ActivityCategory.REST_RELAXATION
    if any(k in low for k in ("friend", "hangout", "movie", "party", "social")):
        return ActivityCategory.SOCIAL_ACTIVITIES
    return ActivityCategory.OTHER


def _map_transaction_category(
    raw: Optional[str],
    tx_type: TransactionType,
    description: str,
) -> TransactionCategory:
    if tx_type == TransactionType.BALANCE_ADJUSTMENT:
        return TransactionCategory.BALANCE_CORRECTION
    if raw:
        cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
        for cat in TransactionCategory:
            if cat.value == cleaned:
                return cat
    low = description.lower()
    if tx_type == TransactionType.INCOME:
        if any(k in low for k in ("allowance", "stipend", "pocket", "salary", "freelance", "received", "gift")):
            return TransactionCategory.ALLOWANCE
        return TransactionCategory.OTHER
    if any(k in low for k in ("lunch", "dinner", "breakfast", "food", "meal", "tea", "chai", "coffee", "burger", "pizza")):
        return TransactionCategory.FOOD
    if any(k in low for k in ("bus", "uber", "careem", "indrive", "fuel", "petrol", "transport", "commute", "fare")):
        return TransactionCategory.TRANSPORT
    if any(k in low for k in ("book", "print", "notebook", "tuition", "fee", "course", "stationery", "exam")):
        return TransactionCategory.ACADEMICS
    if any(k in low for k in ("bill", "rent", "hostel", "wifi", "internet", "mobile", "load", "electricity", "dues")):
        return TransactionCategory.BILLS_DUES
    if any(k in low for k in ("movie", "cinema", "game", "gaming", "netflix", "concert", "outing")):
        return TransactionCategory.ENTERTAINMENT
    return TransactionCategory.OTHER


# ---------------------------------------------------------------------------
# Internal Preview Constructors
# ---------------------------------------------------------------------------


def _base_preview_kwargs(
    *,
    command_id: str,
    user_text: str,
    personal: PersonalProfileData,
    action: VoiceCommandAction,
    model_used: Optional[str],
    request_count: int,
    elapsed_ms: int,
) -> dict[str, Any]:
    return {
        "command_id": command_id,
        "source_text_hash": hash_command_text(user_text),
        "profile_id": personal.profile.id,
        "profile_fingerprint": compute_profile_fingerprint(personal),
        "action": action,
        "model_used": model_used,
        "request_count": request_count,
        "elapsed_ms": elapsed_ms,
    }


def _finalize_candidate_preview(
    *,
    base: dict[str, Any],
    candidate: PersonalProfileData,
    title: str,
    summary: str,
    before_after_rows: list[BeforeAfterItem],
    consequences: list[str],
    warnings: list[str],
    reference_time: datetime,
) -> CommandPreview:
    """Re-validate full candidate profile and enforce 256 KB storage capacity before ready."""
    try:
        validated = PersonalProfileData.model_validate(candidate.model_dump())
    except ValidationError as exc:
        first_msg = exc.errors()[0].get("msg", "Invalid profile update.").replace("Value error, ", "")
        return CommandPreview(
            **base,
            status="rejected",
            title="Update Could Not Be Validated",
            summary=f"The proposed update failed validation and was not applied: {first_msg}",
        )

    within_limit, size_bytes, max_bytes = check_profile_storage_capacity(
        validated, exported_at=reference_time
    )
    if not within_limit:
        return CommandPreview(
            **base,
            status="rejected",
            title="Storage Limit Reached",
            summary=(
                f"This update would push your saved profile to {(size_bytes + 1023) // 1024} KB "
                f"(limit: {max_bytes // 1024} KB). Download a JSON backup or remove older history "
                "records before adding more entries."
            ),
        )

    return CommandPreview(
        **base,
        status="ready",
        title=title,
        summary=summary,
        before_after_rows=before_after_rows,
        consequences=consequences,
        warnings=warnings,
        candidate_profile=validated,
    )


# ---------------------------------------------------------------------------
# Public Preview Builder (Pure Python — Treats AI Intent as Untrusted Data)
# ---------------------------------------------------------------------------


def build_update_preview(
    personal: PersonalProfileData,
    *,
    user_text: str,
    intent: VoiceCommandIntent,
    reference_time: Optional[datetime] = None,
    command_id: Optional[str] = None,
    model_used: Optional[str] = None,
    request_count: int = 0,
    elapsed_ms: int = 0,
) -> CommandPreview:
    """Validate an untrusted VoiceCommandIntent against `personal` and return a CommandPreview."""
    ref_pkt = _normalize_pkt(reference_time)
    cmd_id = command_id or f"cmd_{uuid.uuid4().hex[:12]}"
    base = _base_preview_kwargs(
        command_id=cmd_id,
        user_text=user_text,
        personal=personal,
        action=intent.action,
        model_used=model_used,
        request_count=request_count,
        elapsed_ms=elapsed_ms,
    )

    # 1. Demo profiles are strictly read-only
    if personal.profile.id != CUSTOM_PROFILE_ID:
        return CommandPreview(
            **base,
            status="rejected",
            title="Demo Profiles Are Read-Only",
            summary="Select or create My Profile before applying updates. Demo data cannot be modified.",
        )

    # 2. Defense-in-depth text check (questions, hypotheticals, negations)
    non_mut = _detect_non_mutating_text(user_text)
    if non_mut is not None:
        kind, reason = non_mut
        title = (
            "Question / Hypothetical — No Change"
            if kind == "question_or_hypothetical"
            else ("Request Negated — No Change" if kind == "negated" else "No Update Provided")
        )
        return CommandPreview(
            **base,
            status="rejected",
            title=title,
            summary=reason,
        )

    # 3. Untrusted intent safety flags
    if intent.is_question_or_hypothetical:
        return CommandPreview(
            **base,
            status="rejected",
            title="Question / Hypothetical — No Change",
            summary=(
                "This looks like a question or hypothetical scenario. Use Analyze Decision "
                "to evaluate it without changing your profile."
            ),
        )
    if intent.is_negated:
        return CommandPreview(
            **base,
            status="rejected",
            title="Request Negated — No Change",
            summary="No profile change was proposed because your message negates or cancels the update.",
        )
    if intent.contains_multiple_actions:
        q = (
            intent.clarification_question.strip()
            if intent.clarification_question and intent.clarification_question.strip()
            else "Your message includes multiple updates. Which single update would you like to apply first?"
        )
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="One Update at a Time",
            summary="To keep every change safe and transparent, Preview Update handles one action per confirmation.",
            clarification_question=q,
        )
    if intent.action == VoiceCommandAction.NO_OP or intent.clarification_needed:
        q = (
            intent.clarification_question.strip()
            if intent.clarification_question and intent.clarification_question.strip()
            else (
                f"Please clarify: {', '.join(intent.missing_fields)}."
                if intent.missing_fields
                else "Which profile update would you like to make (activity, task, priority, progress, or money)?"
            )
        )
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need One Quick Detail",
            summary="No profile changes were made yet. Edit your text with the missing detail and click Preview Update again.",
            clarification_question=q,
        )

    # 4. Strict allowlist dispatch (7 actions)
    if intent.action == VoiceCommandAction.LOG_ACTIVITY:
        return _preview_log_activity(personal, intent, ref_pkt, cmd_id, base)
    if intent.action == VoiceCommandAction.ADD_TASK:
        return _preview_add_task(personal, intent, ref_pkt, cmd_id, base)
    if intent.action == VoiceCommandAction.UPDATE_TASK_PRIORITY:
        return _preview_update_task_priority(personal, intent, ref_pkt, base)
    if intent.action == VoiceCommandAction.LOG_TASK_PROGRESS:
        return _preview_log_task_progress(personal, intent, ref_pkt, cmd_id, base)
    if intent.action == VoiceCommandAction.LOG_EXPENSE:
        return _preview_log_expense(personal, intent, ref_pkt, cmd_id, base)
    if intent.action == VoiceCommandAction.LOG_INCOME:
        return _preview_log_income(personal, intent, ref_pkt, cmd_id, base)
    if intent.action == VoiceCommandAction.SET_BALANCE:
        return _preview_set_balance(personal, intent, ref_pkt, cmd_id, base)
    if intent.action == VoiceCommandAction.UPDATE_SLEEP_SCHEDULE:
        return _preview_update_sleep_schedule(personal, intent, ref_pkt, base)

    return CommandPreview(
        **base,
        status="rejected",
        title="Unsupported Action",
        summary="That update type is not supported. Edit your text and try again.",
    )


def _preview_log_activity(
    personal: PersonalProfileData,
    intent: VoiceCommandIntent,
    ref_pkt: datetime,
    cmd_id: str,
    base: dict[str, Any],
) -> CommandPreview:
    name = (intent.activity_name or "").strip()
    if not name:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need Activity Name",
            summary="Could not tell which activity to log.",
            clarification_question="Which activity did you complete, and for how many minutes?",
        )
    actual = intent.actual_duration_minutes
    if actual is None or actual <= 0 or actual > 1440:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need Actual Duration",
            summary=f"Could not determine a valid duration for '{name}' (must be 1–1,440 minutes).",
            clarification_question=f"How many minutes did you actually spend on {name}?",
        )

    planned: Optional[int] = intent.planned_duration_minutes
    if planned is not None and (planned <= 0 or planned > 1440):
        planned = None

    cat = _map_activity_category(intent.activity_category, name)
    act_date = _parse_pkt_date(intent.activity_date_iso, ref_pkt.date())
    notes = (intent.notes or "").strip()[:200]

    try:
        candidate, rec, _ = add_activity_record(
            personal,
            activity_name=name,
            category=cat,
            actual_duration_minutes=int(actual),
            activity_date=act_date,
            planned_duration_minutes=int(planned) if planned is not None else None,
            linked_task_id=None,
            apply_task_progress=False,
            notes=notes,
            input_source=ActivityInputSource.VOICE_CONFIRMED,
            submission_token=cmd_id,
            reference_time=ref_pkt,
        )
    except ProfileValidationError as exc:
        return CommandPreview(
            **base,
            status="rejected",
            title="Activity Could Not Be Logged",
            summary=str(exc),
        )

    before_count = len(personal.activity_history)
    planned_label = (
        _format_minutes_short(rec.planned_duration_minutes)
        if rec.planned_duration_minutes is not None
        else "Not provided (not invented)"
    )
    rows = [
        BeforeAfterItem(field="Activity", before="Not yet logged", after=rec.activity_name),
        BeforeAfterItem(field="Category", before="—", after=ACTIVITY_CATEGORY_LABELS[rec.category]),
        BeforeAfterItem(field="Planned Duration", before="—", after=planned_label),
        BeforeAfterItem(field="Actual Duration", before="—", after=_format_minutes_short(rec.actual_duration_minutes)),
        BeforeAfterItem(field="Date (PKT)", before="—", after=rec.activity_date.strftime("%b %d, %Y")),
        BeforeAfterItem(field="Activity History", before=f"{before_count} record(s)", after=f"{before_count + 1} record(s)"),
    ]
    consequences = ["Adds one confirmed entry to your activity history for future behavior learning."]
    if rec.planned_duration_minutes is not None:
        diff = rec.actual_duration_minutes - rec.planned_duration_minutes
        if diff > 0:
            consequences.append(f"Records a {_format_minutes_short(diff)} overrun versus your planned duration.")
        elif diff < 0:
            consequences.append(f"Records finishing {_format_minutes_short(abs(diff))} under your planned duration.")
        else:
            consequences.append("Matches your planned duration exactly.")

    return _finalize_candidate_preview(
        base=base,
        candidate=candidate,
        title=f"Log Activity: {rec.activity_name}",
        summary=f"Add one {ACTIVITY_CATEGORY_LABELS[rec.category].lower()} record ({_format_minutes_short(rec.actual_duration_minutes)} actual).",
        before_after_rows=rows,
        consequences=consequences,
        warnings=[],
        reference_time=ref_pkt,
    )


def _preview_add_task(
    personal: PersonalProfileData,
    intent: VoiceCommandIntent,
    ref_pkt: datetime,
    cmd_id: str,
    base: dict[str, Any],
) -> CommandPreview:
    title = (intent.task_title or "").strip()
    duration = intent.task_duration_minutes
    deadline = _parse_pkt_datetime(intent.task_deadline_iso)

    missing: list[str] = []
    if not title:
        missing.append("task title")
    if duration is None or duration <= 0 or duration > 2400:
        missing.append("estimated duration")
    if deadline is None:
        missing.append("deadline date/time")

    if missing:
        q = (
            intent.clarification_question.strip()
            if intent.clarification_question and intent.clarification_question.strip()
            else f"To add this task, please provide the {' and '.join(missing)}."
        )
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Missing Task Details",
            summary=f"Need {', '.join(missing)} before adding the task.",
            clarification_question=q,
        )

    assert duration is not None and deadline is not None
    dup_task = _find_likely_duplicate_task(personal.tasks, title, deadline)
    if dup_task is not None:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Possible Duplicate Task",
            summary=(
                f"A similar task '{dup_task.title}' (due {_format_pkt_dt(dup_task.deadline)}) "
                "already exists in your profile."
            ),
            clarification_question=(
                f"Do you want to update '{dup_task.title}' instead, or give this new task a distinct title?"
            ),
        )

    priority = intent.task_priority if (intent.task_priority is not None and 1 <= intent.task_priority <= 5) else 2
    existing_ids = {t.id for t in personal.tasks}
    task_id = make_stable_slug("task", title, existing_ids)
    new_task = AcademicTask(
        id=task_id,
        title=title,
        course=(intent.task_course or "").strip(),
        total_duration_minutes=int(duration),
        completed_minutes=0,
        deadline=deadline,
        mandatory=True if intent.task_mandatory is None else bool(intent.task_mandatory),
        splittable=True,
        min_chunk_minutes=min(30, int(duration)),
        priority=int(priority),
    )

    candidate = personal.model_copy(
        update={
            "tasks": [*personal.tasks, new_task],
            "updated_at": ref_pkt,
        }
    )

    before_plan = build_daily_plan(personal, reference_time=ref_pkt)
    after_plan = build_daily_plan(candidate, reference_time=ref_pkt)
    rows = [
        BeforeAfterItem(field="New Task", before="Not in task list", after=new_task.title),
        BeforeAfterItem(field="Required Effort", before="—", after=_format_minutes_short(new_task.total_duration_minutes)),
        BeforeAfterItem(field="Deadline (PKT)", before="—", after=_format_pkt_dt(new_task.deadline)),
        BeforeAfterItem(field="Priority", before="—", after=f"Priority {new_task.priority}"),
        BeforeAfterItem(
            field="Pending Workload",
            before=_format_minutes_short(before_plan.pending_workload_minutes),
            after=_format_minutes_short(after_plan.pending_workload_minutes),
        ),
    ]
    consequences = [
        f"Total active tasks: {len(personal.tasks)} → {len(candidate.tasks)}.",
        f"Remaining buffer before bedtime: {_format_minutes_short(before_plan.remaining_buffer_minutes)} → {_format_minutes_short(after_plan.remaining_buffer_minutes)}.",
    ]
    warnings: list[str] = []
    if deadline <= ref_pkt:
        warnings.append("This deadline is already past or right now (it will be flagged as overdue).")
    if after_plan.total_unfinished_minutes > before_plan.total_unfinished_minutes:
        warnings.append(
            f"Adding this task creates {_format_minutes_short(after_plan.total_unfinished_minutes)} of unfinished work before bedtime."
        )

    return _finalize_candidate_preview(
        base=base,
        candidate=candidate,
        title=f"Add Task: {new_task.title}",
        summary=f"Add '{new_task.title}' ({_format_minutes_short(new_task.total_duration_minutes)}, due {_format_pkt_dt(new_task.deadline)}).",
        before_after_rows=rows,
        consequences=consequences,
        warnings=warnings,
        reference_time=ref_pkt,
    )


def _preview_update_task_priority(
    personal: PersonalProfileData,
    intent: VoiceCommandIntent,
    ref_pkt: datetime,
    base: dict[str, Any],
) -> CommandPreview:
    query = (intent.task_query or intent.task_title or "").strip()
    new_prio = intent.task_priority
    if not query:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Which Task?",
            summary="Could not tell which task's priority to update.",
            clarification_question="Which task should I update the priority for?",
        )
    if new_prio is None or not (1 <= int(new_prio) <= 5):
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need Priority Level (1–5)",
            summary="Task priority must be an integer from 1 (highest) to 5 (lowest).",
            clarification_question=f"What priority (1–5) should I set for '{query}'?",
        )

    matched, ambiguous = _match_unique_task(personal.tasks, query)
    if ambiguous:
        names = ", ".join(f"'{t.title}'" for t in ambiguous[:4])
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Multiple Matching Tasks",
            summary=f"'{query}' matches more than one task: {names}.",
            clarification_question=f"Which task did you mean: {names}?",
        )
    if matched is None:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Task Not Found",
            summary=f"No existing task matched '{query}'.",
            clarification_question="Please use the exact task name from your task list.",
        )

    if matched.priority == int(new_prio):
        return CommandPreview(
            **base,
            status="rejected",
            title="No Change Needed",
            summary=f"'{matched.title}' is already set to Priority {matched.priority}.",
        )

    updated_tasks = [
        t.model_copy(update={"priority": int(new_prio)}) if t.id == matched.id else t
        for t in personal.tasks
    ]
    candidate = personal.model_copy(update={"tasks": updated_tasks, "updated_at": ref_pkt})
    rows = [
        BeforeAfterItem(field="Task", before=matched.title, after=matched.title),
        BeforeAfterItem(field="Priority", before=f"Priority {matched.priority}", after=f"Priority {int(new_prio)}"),
        BeforeAfterItem(field="Deadline (PKT)", before=_format_pkt_dt(matched.deadline), after=_format_pkt_dt(matched.deadline)),
        BeforeAfterItem(field="Remaining Effort", before=_format_minutes_short(matched.remaining_minutes), after=_format_minutes_short(matched.remaining_minutes)),
    ]
    consequences = [
        "All other task fields (title, deadline, effort, completion) remain unchanged.",
        "Updates scheduling tie-breaking and Eisenhower Priority Matrix placement locally.",
    ]
    return _finalize_candidate_preview(
        base=base,
        candidate=candidate,
        title=f"Update Priority: {matched.title}",
        summary=f"Change '{matched.title}' from Priority {matched.priority} to Priority {int(new_prio)}.",
        before_after_rows=rows,
        consequences=consequences,
        warnings=[],
        reference_time=ref_pkt,
    )


def _preview_log_task_progress(
    personal: PersonalProfileData,
    intent: VoiceCommandIntent,
    ref_pkt: datetime,
    cmd_id: str,
    base: dict[str, Any],
) -> CommandPreview:
    query = (intent.task_query or intent.task_title or "").strip()
    delta = intent.task_duration_minutes or intent.actual_duration_minutes
    if not query:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Which Task?",
            summary="Could not tell which task you worked on.",
            clarification_question="Which task did you make progress on?",
        )
    if delta is None or delta <= 0 or delta > 1440:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need Completed Duration",
            summary="Completed study time must be between 1 and 1,440 minutes.",
            clarification_question=f"How many minutes did you complete on '{query}'?",
        )

    matched, ambiguous = _match_unique_task(personal.tasks, query)
    if ambiguous:
        names = ", ".join(f"'{t.title}'" for t in ambiguous[:4])
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Multiple Matching Tasks",
            summary=f"'{query}' matches more than one task: {names}.",
            clarification_question=f"Which task did you make progress on: {names}?",
        )
    if matched is None:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Task Not Found",
            summary=f"No existing task matched '{query}'.",
            clarification_question="Please specify the exact task name from your task list.",
        )

    if matched.remaining_minutes <= 0:
        return CommandPreview(
            **base,
            status="rejected",
            title="Task Already Completed",
            summary=f"'{matched.title}' already has 0 minutes remaining.",
        )
    if int(delta) > matched.remaining_minutes:
        return CommandPreview(
            **base,
            status="rejected",
            title="Progress Exceeds Remaining Workload",
            summary=(
                f"Cannot log {_format_minutes_short(int(delta))} on '{matched.title}' because only "
                f"{_format_minutes_short(matched.remaining_minutes)} remain. Edit the task or enter a smaller duration."
            ),
        )

    try:
        candidate, rec, _ = add_activity_record(
            personal,
            activity_name=matched.title,
            category=ActivityCategory.ACADEMIC_STUDY,
            actual_duration_minutes=int(delta),
            activity_date=ref_pkt.date(),
            planned_duration_minutes=None,
            linked_task_id=matched.id,
            apply_task_progress=True,
            notes="Confirmed study progress update",
            input_source=ActivityInputSource.VOICE_CONFIRMED,
            submission_token=cmd_id,
            reference_time=ref_pkt,
        )
    except ProfileValidationError as exc:
        return CommandPreview(
            **base,
            status="rejected",
            title="Progress Could Not Be Logged",
            summary=str(exc),
        )

    updated_task = next(t for t in candidate.tasks if t.id == matched.id)
    before_plan = build_daily_plan(personal, reference_time=ref_pkt)
    after_plan = build_daily_plan(candidate, reference_time=ref_pkt)
    rows = [
        BeforeAfterItem(field="Task", before=matched.title, after=matched.title),
        BeforeAfterItem(
            field="Completed Work",
            before=_format_minutes_short(matched.completed_minutes),
            after=_format_minutes_short(updated_task.completed_minutes),
        ),
        BeforeAfterItem(
            field="Remaining Workload",
            before=_format_minutes_short(matched.remaining_minutes),
            after=_format_minutes_short(updated_task.remaining_minutes),
        ),
        BeforeAfterItem(
            field="Linked Study Entry",
            before=f"{len(personal.activity_history)} record(s)",
            after=f"{len(candidate.activity_history)} record(s) (+{_format_minutes_short(rec.actual_duration_minutes)})",
        ),
    ]
    consequences = [
        "Updates remaining task workload and adds ONE linked study activity entry atomically (no double counting).",
        f"Total pending workload: {_format_minutes_short(before_plan.pending_workload_minutes)} → {_format_minutes_short(after_plan.pending_workload_minutes)}.",
    ]
    return _finalize_candidate_preview(
        base=base,
        candidate=candidate,
        title=f"Log Progress: {matched.title}",
        summary=f"Record {_format_minutes_short(int(delta))} completed on '{matched.title}'.",
        before_after_rows=rows,
        consequences=consequences,
        warnings=[],
        reference_time=ref_pkt,
    )


def _preview_log_expense(
    personal: PersonalProfileData,
    intent: VoiceCommandIntent,
    ref_pkt: datetime,
    cmd_id: str,
    base: dict[str, Any],
) -> CommandPreview:
    amount = intent.amount_pkr
    if amount is None or amount <= 0 or amount > 10_000_000:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need Expense Amount",
            summary="Expense amount must be a positive whole PKR amount.",
            clarification_question="How much (in PKR) did you spend, and what was it for?",
        )

    cur_bal = personal.financial_state.current_balance_pkr
    new_bal = cur_bal - int(amount)
    if new_bal < 0:
        return CommandPreview(
            **base,
            status="rejected",
            title="Insufficient Balance",
            summary=(
                f"Spending {_format_pkr_plain(int(amount))} exceeds your current balance of "
                f"{_format_pkr_plain(cur_bal)}. Negative balances are not supported — correct your balance first if needed."
            ),
        )

    desc = (intent.transaction_description or "Expense").strip()[:160]
    cat = _map_transaction_category(intent.transaction_category, TransactionType.EXPENSE, desc)
    tx_date = _parse_pkt_date(intent.transaction_date_iso, ref_pkt.date())
    existing_ids = {t.id for t in personal.transaction_history}
    tx_id = make_stable_slug(f"tx_{tx_date.strftime('%Y%m%d')}", desc, existing_ids)
    tx = TransactionRecord(
        id=tx_id,
        transaction_date=tx_date,
        transaction_type=TransactionType.EXPENSE,
        category=cat,
        amount_pkr=int(amount),
        balance_delta_pkr=-int(amount),
        resulting_balance_pkr=new_bal,
        description=desc,
        created_at=ref_pkt,
        command_id=cmd_id,
    )

    new_fin = personal.financial_state.model_copy(update={"current_balance_pkr": new_bal})
    candidate = personal.model_copy(
        update={
            "financial_state": new_fin,
            "transaction_history": [*personal.transaction_history, tx],
            "updated_at": ref_pkt,
        }
    )

    before_fc = forecast_finances(personal.financial_state, proposed_optional_spending_pkr=0)
    after_fc = forecast_finances(candidate.financial_state, proposed_optional_spending_pkr=0)
    rows = [
        BeforeAfterItem(field="Transaction", before="None", after=f"Expense · {tx.description} ({TRANSACTION_CATEGORY_LABELS[tx.category]})"),
        BeforeAfterItem(field="Amount", before="—", after=_format_pkr_plain(-tx.amount_pkr)),
        BeforeAfterItem(field="Current Balance", before=_format_pkr_plain(cur_bal), after=_format_pkr_plain(new_bal)),
        BeforeAfterItem(
            field="Forecast Surplus / Shortfall",
            before=_format_surplus_shortfall(before_fc.surplus_pkr, before_fc.shortfall_pkr),
            after=_format_surplus_shortfall(after_fc.surplus_pkr, after_fc.shortfall_pkr),
        ),
        BeforeAfterItem(field="Date (PKT)", before="—", after=tx.transaction_date.strftime("%b %d, %Y")),
    ]
    consequences = [
        "Applies this expense once to your current balance; forecasts will never subtract historical transactions again.",
        "Daily essential expenses, allowance horizon, and reserved payments stay unchanged.",
    ]
    warnings: list[str] = []
    if after_fc.shortfall_pkr > 0:
        warnings.append(
            f"This expense creates or worsens a projected shortfall of {_format_pkr_plain(after_fc.shortfall_pkr)}."
        )
    return _finalize_candidate_preview(
        base=base,
        candidate=candidate,
        title=f"Log Expense: {_format_pkr_plain(tx.amount_pkr)}",
        summary=f"Record {_format_pkr_plain(tx.amount_pkr)} spent on {tx.description} and update balance to {_format_pkr_plain(new_bal)}.",
        before_after_rows=rows,
        consequences=consequences,
        warnings=warnings,
        reference_time=ref_pkt,
    )


def _preview_log_income(
    personal: PersonalProfileData,
    intent: VoiceCommandIntent,
    ref_pkt: datetime,
    cmd_id: str,
    base: dict[str, Any],
) -> CommandPreview:
    amount = intent.amount_pkr
    if amount is None or amount <= 0 or amount > 10_000_000:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need Income Amount",
            summary="Income amount must be a positive whole PKR amount.",
            clarification_question="How much (in PKR) did you receive?",
        )

    cur_bal = personal.financial_state.current_balance_pkr
    new_bal = cur_bal + int(amount)
    desc = (intent.transaction_description or "Income received").strip()[:160]
    cat = _map_transaction_category(intent.transaction_category, TransactionType.INCOME, desc)
    tx_date = _parse_pkt_date(intent.transaction_date_iso, ref_pkt.date())
    existing_ids = {t.id for t in personal.transaction_history}
    tx_id = make_stable_slug(f"tx_{tx_date.strftime('%Y%m%d')}", desc, existing_ids)
    tx = TransactionRecord(
        id=tx_id,
        transaction_date=tx_date,
        transaction_type=TransactionType.INCOME,
        category=cat,
        amount_pkr=int(amount),
        balance_delta_pkr=int(amount),
        resulting_balance_pkr=new_bal,
        description=desc,
        created_at=ref_pkt,
        command_id=cmd_id,
    )

    new_fin = personal.financial_state.model_copy(update={"current_balance_pkr": new_bal})
    candidate = personal.model_copy(
        update={
            "financial_state": new_fin,
            "transaction_history": [*personal.transaction_history, tx],
            "updated_at": ref_pkt,
        }
    )

    before_fc = forecast_finances(personal.financial_state, proposed_optional_spending_pkr=0)
    after_fc = forecast_finances(candidate.financial_state, proposed_optional_spending_pkr=0)
    rows = [
        BeforeAfterItem(field="Transaction", before="None", after=f"Income · {tx.description} ({TRANSACTION_CATEGORY_LABELS[tx.category]})"),
        BeforeAfterItem(field="Amount", before="—", after=_format_pkr_plain(tx.amount_pkr, signed=True)),
        BeforeAfterItem(field="Current Balance", before=_format_pkr_plain(cur_bal), after=_format_pkr_plain(new_bal)),
        BeforeAfterItem(
            field="Forecast Surplus / Shortfall",
            before=_format_surplus_shortfall(before_fc.surplus_pkr, before_fc.shortfall_pkr),
            after=_format_surplus_shortfall(after_fc.surplus_pkr, after_fc.shortfall_pkr),
        ),
        BeforeAfterItem(field="Date (PKT)", before="—", after=tx.transaction_date.strftime("%b %d, %Y")),
    ]
    consequences = [
        "Adds this income once to your current balance.",
        "Daily essential expenses, allowance horizon, and reserved payments stay unchanged.",
    ]
    return _finalize_candidate_preview(
        base=base,
        candidate=candidate,
        title=f"Log Income: {_format_pkr_plain(tx.amount_pkr, signed=True)}",
        summary=f"Record {_format_pkr_plain(tx.amount_pkr)} received ({tx.description}) and update balance to {_format_pkr_plain(new_bal)}.",
        before_after_rows=rows,
        consequences=consequences,
        warnings=[],
        reference_time=ref_pkt,
    )


_SLEEP_KEYWORDS_RE = re.compile(r"\b(sleep|sleeping|bedtime|wake(?:\s*-?\s*up)?)\b", re.I)
_SLEEP_TEMP_RE = re.compile(
    r"\b(tonight\s+only|just\s+tonight|only\s+tonight|for\s+tonight|one\s+night|this\s+night\s+only|temporarily|temporary)\b",
    re.I,
)
_SLEEP_PERM_RE = re.compile(
    r"\b(permanently|permanent|daily|every\s+day|everyday|recurring|every\s+night|sleep\s+schedule|sleeping\s+hours|change\s+my\s+sleep|update\s+my\s+sleep|set\s+my\s+bedtime|set\s+my\s+sleep)\b",
    re.I,
)
_UNRELATED_ACTION_RE = re.compile(
    r"\b(i\s+spent|spent\s+rs|paid\s+rs|i\s+received|received\s+rs|actual\s+balance|add\s+a\s+|add\s+task|set\s+.*priority|log\s+lunch|log\s+gaming|log\s+commute|i\s+completed\s+\d+)\b",
    re.I,
)
_TIME_TOKEN_RE = re.compile(
    r"\b(?P<hour>\d{1,2})(?::(?P<min>\d{2}))?\s*(?P<mer>am|pm)?\b",
    re.I,
)
_BARE_RANGE_RE = re.compile(
    r"\b(?P<h1>\d{1,2})(?::(?P<m1>\d{2}))?\s*(?:to|-|until)\s*(?P<h2>\d{1,2})(?::(?P<m2>\d{2}))?\b",
    re.I,
)


def _normalize_sleep_text(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"\bp\.?\s*m\.?(?=\s|$|[,.;:])", "pm", s)
    s = re.sub(r"\ba\.?\s*m\.?(?=\s|$|[,.;:])", "am", s)
    s = re.sub(r"\bin\s+the\s+morning\b", "am", s)
    s = re.sub(r"\bat\s+night\b", "pm", s)
    s = re.sub(r"\bin\s+the\s+evening\b", "pm", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _to_24h_hhmm(hour: int, minute: int, mer: Optional[str]) -> Optional[str]:
    if minute < 0 or minute > 59:
        return None
    if mer:
        m_low = mer.lower()
        if hour < 1 or hour > 12:
            return None
        if m_low == "am":
            h24 = 0 if hour == 12 else hour
        else:
            h24 = 12 if hour == 12 else hour + 12
    else:
        if hour < 0 or hour > 23:
            return None
        h24 = hour
    return f"{h24:02d}:{minute:02d}"


def _parse_hhmm_to_minute(raw: Optional[str]) -> Optional[int]:
    if not raw or not raw.strip():
        return None
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", raw.strip())
    if not m:
        return None
    h, mn = int(m.group(1)), int(m.group(2))
    if not (0 <= h <= 23 and 0 <= mn <= 59):
        return None
    return h * 60 + mn


def parse_explicit_sleep_command(user_text: str) -> Optional[VoiceCommandIntent]:
    """Deterministically parse explicit recurring sleep-window updates (0 Gemini calls).

    Returns None when the message does not appear to be about sleep hours so ordinary
    commands continue through the existing Gemini command parser.
    """
    raw = user_text.strip()
    if not raw or not _SLEEP_KEYWORDS_RE.search(raw):
        return None

    norm = _normalize_sleep_text(raw)

    # Do not intercept unrelated second mutations bundled with sleep
    if _UNRELATED_ACTION_RE.search(norm):
        return VoiceCommandIntent(
            action=VoiceCommandAction.NO_OP,
            contains_multiple_actions=True,
            clarification_needed=True,
            clarification_question=(
                "Please submit your daily sleep schedule change separately from other updates."
            ),
        )

    # Temporary one-night request must NEVER change the recurring profile rule
    if _SLEEP_TEMP_RE.search(norm):
        return VoiceCommandIntent(
            action=VoiceCommandAction.NO_OP,
            clarification_needed=True,
            clarification_question=(
                "Saved sleep settings apply every day. Do you want to update your daily sleep "
                "schedule permanently, or use Analyze Decision / Plans changed? Replan my day for tonight only?"
            ),
        )

    # Collect explicit clock tokens (with AM/PM or colon-separated 24h HH:MM)
    tokens: list[tuple[int, int, Optional[str], bool]] = []
    for mt in _TIME_TOKEN_RE.finditer(norm):
        h = int(mt.group("hour"))
        mn_str = mt.group("min")
        mn = int(mn_str) if mn_str is not None else 0
        mer = mt.group("mer")
        has_explicit_fmt = bool(mer) or (mn_str is not None and h >= 13) or (mn_str is not None and mt.group("hour").startswith("0"))
        if has_explicit_fmt:
            # Avoid matching duplicate overlapping numbers
            tokens.append((h, mn, mer, True))

    if len(tokens) > 2:
        return VoiceCommandIntent(
            action=VoiceCommandAction.NO_OP,
            clarification_needed=True,
            clarification_question=(
                "I noticed more than two sleep times. Please state one bedtime and one wake-up time "
                "(for example, 10:00 PM to 6:00 AM)."
            ),
        )

    if len(tokens) < 2:
        # Check for bare ambiguous range like "10 to 6"
        bare = _BARE_RANGE_RE.search(norm)
        if bare:
            return VoiceCommandIntent(
                action=VoiceCommandAction.NO_OP,
                clarification_needed=True,
                clarification_question=(
                    "Please clarify AM/PM or 24-hour times for your daily sleep schedule "
                    "(for example, 10:00 PM to 6:00 AM or 22:00 to 06:00)."
                ),
            )
        # Missing one or both endpoints -> clarify instead of guessing
        return VoiceCommandIntent(
            action=VoiceCommandAction.NO_OP,
            clarification_needed=True,
            clarification_question=(
                "Please provide both your daily bedtime and wake-up time with AM/PM "
                "(for example, 10:00 PM to 6:00 AM)."
            ),
        )

    if not _SLEEP_PERM_RE.search(norm):
        return VoiceCommandIntent(
            action=VoiceCommandAction.NO_OP,
            clarification_needed=True,
            clarification_question=(
                "Do you want to make this your permanent daily sleep schedule? "
                "Reply with e.g. 'Set my daily sleep schedule to 10 PM to 6 AM.'"
            ),
        )

    bed_hhmm = _to_24h_hhmm(tokens[0][0], tokens[0][1], tokens[0][2])
    wake_hhmm = _to_24h_hhmm(tokens[1][0], tokens[1][1], tokens[1][2])
    if bed_hhmm is None or wake_hhmm is None:
        return VoiceCommandIntent(
            action=VoiceCommandAction.NO_OP,
            clarification_needed=True,
            clarification_question="Please provide valid clock times (e.g., 10:00 PM to 6:00 AM or 22:00 to 06:00).",
        )

    return VoiceCommandIntent(
        action=VoiceCommandAction.UPDATE_SLEEP_SCHEDULE,
        bedtime_hhmm=bed_hhmm,
        wake_hhmm=wake_hhmm,
        is_permanent_sleep_change=True,
    )


def _sleep_window_day_intervals(start_min: int, duration_min: int) -> list[tuple[int, int]]:
    end = start_min + duration_min
    if end <= 1440:
        return [(start_min, end)]
    return [(start_min, 1440), (0, end - 1440)]


def _preview_update_sleep_schedule(
    personal: PersonalProfileData,
    intent: VoiceCommandIntent,
    ref_pkt: datetime,
    base: dict[str, Any],
) -> CommandPreview:
    if intent.is_permanent_sleep_change is False:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Temporary Sleep Change?",
            summary="Saved sleep rules apply every day across your schedule.",
            clarification_question=(
                "Do you want to update your daily sleep schedule permanently, or use Analyze Decision for tonight only?"
            ),
        )

    new_bed_min = _parse_hhmm_to_minute(intent.bedtime_hhmm)
    new_wake_min = _parse_hhmm_to_minute(intent.wake_hhmm)
    if new_bed_min is None or new_wake_min is None:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need Both Sleep Times",
            summary="Could not determine valid bedtime and wake-up times.",
            clarification_question=(
                "Please provide both bedtime and wake-up time with AM/PM (for example, 10:00 PM to 6:00 AM)."
            ),
        )

    new_span = compute_sleep_duration_minutes(new_bed_min, new_wake_min)
    if new_span < 240 or new_span > 720:
        return CommandPreview(
            **base,
            status="rejected",
            title="Invalid Sleep Duration",
            summary=(
                f"Sleep duration between {format_minute_of_day_pkt(new_bed_min)} and "
                f"{format_minute_of_day_pkt(new_wake_min)} is {_format_minutes_short(new_span)}. "
                "Daily sleep must be between 4 hours and 12 hours."
            ),
        )

    if personal.profile.min_sleep_minutes > new_span:
        return CommandPreview(
            **base,
            status="rejected",
            title="Shorter Than Protected Sleep Minimum",
            summary=(
                f"Your protected sleep minimum is {_format_minutes_short(personal.profile.min_sleep_minutes)}, "
                f"so UniBalance will not silently shorten it to {_format_minutes_short(new_span)}. "
                "Adjust Protected Sleep explicitly in Edit Profile if intended."
            ),
        )

    old_bed_min = personal.bedtime_minute_of_day
    old_wake_min = personal.wake_minute_of_day
    old_span = compute_sleep_duration_minutes(old_bed_min, old_wake_min)
    if old_bed_min == new_bed_min and old_wake_min == new_wake_min:
        return CommandPreview(
            **base,
            status="rejected",
            title="No Change Needed",
            summary=(
                f"Your daily sleep schedule is already {format_minute_of_day_pkt(old_bed_min)} – "
                f"{format_minute_of_day_pkt(old_wake_min)} PKT."
            ),
        )

    # Update the single sleep protected_window without creating duplicates
    new_windows: list[DailyWindow] = []
    replaced_sleep = False
    for win in personal.profile.protected_windows:
        if win.category == "sleep":
            if not replaced_sleep:
                new_windows.append(
                    win.model_copy(
                        update={
                            "start_minute_of_day": new_bed_min,
                            "duration_minutes": new_span,
                        }
                    )
                )
                replaced_sleep = True
        else:
            new_windows.append(win)
    if not replaced_sleep:
        new_windows.insert(
            0,
            DailyWindow(
                id="sleep_custom",
                label="Night Sleep",
                category="sleep",
                start_minute_of_day=new_bed_min,
                duration_minutes=new_span,
            ),
        )

    # Check conflicts without moving deadlines, classes, or meals
    conflicts: list[str] = []
    conflicts.extend(
        validate_weekly_timetable_rules(
            personal.weekly_timetable, protected_windows=new_windows
        )
    )
    sleep_spans = _sleep_window_day_intervals(new_bed_min, new_span)
    for win in new_windows:
        if win.category == "meal":
            meal_spans = _sleep_window_day_intervals(win.start_minute_of_day, win.duration_minutes)
            if any(s1 < e2 and s2 < e1 for s1, e1 in sleep_spans for s2, e2 in meal_spans):
                conflicts.append(
                    f"New sleep window conflicts with protected meal '{win.label}' "
                    f"({format_minute_of_day_pkt(win.start_minute_of_day)}–"
                    f"{format_minute_of_day_pkt((win.start_minute_of_day + win.duration_minutes) % 1440)}). "
                    "Adjust your meal time or sleep hours first."
                )

    for comm in personal.fixed_commitments:
        if comm.end_time <= ref_pkt:
            continue
        cs = comm.start_time.astimezone(PKT_TZ)
        ce = comm.end_time.astimezone(PKT_TZ)
        day_base = datetime.combine(cs.date(), dt_time(0, 0), tzinfo=PKT_TZ)
        for day_shift in (-1, 0, 1):
            ws = day_base + timedelta(days=day_shift, minutes=new_bed_min)
            we = ws + timedelta(minutes=new_span)
            if ws < ce and cs < we:
                conflicts.append(
                    f"New sleep window conflicts with one-off commitment '{comm.title}' "
                    f"({_format_pkt_dt(cs)}). Move or remove that commitment first."
                )
                break

    if conflicts:
        return CommandPreview(
            **base,
            status="rejected",
            title="Sleep Schedule Conflict",
            summary=" ".join(conflicts[:2]),
        )

    updated_profile = personal.profile.model_copy(
        update={"protected_windows": new_windows}
    )
    candidate = personal.model_copy(
        update={
            "profile": updated_profile,
            "bedtime_minute_of_day": new_bed_min,
            "wake_minute_of_day": new_wake_min,
            "updated_at": ref_pkt,
        }
    )

    # Preview Today and Tomorrow effects using the real daily planner
    before_today = build_daily_plan(personal, reference_time=ref_pkt)
    after_today = build_daily_plan(candidate, reference_time=ref_pkt)

    tomorrow_ref = datetime.combine(
        ref_pkt.date() + timedelta(days=1),
        dt_time(new_wake_min // 60, new_wake_min % 60),
        tzinfo=PKT_TZ,
    )
    before_tmrw = build_daily_plan(personal, reference_time=tomorrow_ref)
    after_tmrw = build_daily_plan(candidate, reference_time=tomorrow_ref)

    old_window_txt = f"{format_minute_of_day_pkt(old_bed_min)}–{format_minute_of_day_pkt(old_wake_min)} PKT"
    new_window_txt = f"{format_minute_of_day_pkt(new_bed_min)}–{format_minute_of_day_pkt(new_wake_min)} PKT"

    rows = [
        BeforeAfterItem(field="Daily Sleep Window", before=old_window_txt, after=new_window_txt),
        BeforeAfterItem(
            field="Sleep Duration",
            before=_format_minutes_short(old_span),
            after=_format_minutes_short(new_span),
        ),
        BeforeAfterItem(
            field="Today's Free Time Before Bed",
            before=_format_minutes_short(before_today.remaining_productive_minutes),
            after=_format_minutes_short(after_today.remaining_productive_minutes),
        ),
        BeforeAfterItem(
            field="Today's Scheduled Work",
            before=_format_minutes_short(before_today.scheduled_before_bedtime_minutes),
            after=_format_minutes_short(after_today.scheduled_before_bedtime_minutes),
        ),
        BeforeAfterItem(
            field="Tomorrow's Free Time Before Bed",
            before=_format_minutes_short(before_tmrw.remaining_productive_minutes),
            after=_format_minutes_short(after_tmrw.remaining_productive_minutes),
        ),
    ]
    consequences = [
        "Applies as a recurring daily profile rule (permanent in your profile; device storage remains opt-in).",
        "Preserves all task deadlines, progress, weekly timetable rules, one-offs, balance, and both histories.",
        "Recomputes Today and tomorrow immediately after confirmation (0 extra AI calls).",
    ]
    warnings: list[str] = []
    if after_today.total_unfinished_minutes > before_today.total_unfinished_minutes:
        warnings.append(
            f"Under the new sleep window, {_format_minutes_short(after_today.total_unfinished_minutes)} of "
            "mandatory work cannot finish before its deadline without cutting sleep."
        )
    elif after_today.total_unfinished_minutes > 0:
        warnings.append(
            f"{_format_minutes_short(after_today.total_unfinished_minutes)} of mandatory work remains short of its deadline."
        )

    return _finalize_candidate_preview(
        base=base,
        candidate=candidate,
        title=f"Update Daily Sleep: {new_window_txt}",
        summary=(
            f"Change recurring sleep hours from {old_window_txt} ({_format_minutes_short(old_span)}) "
            f"to {new_window_txt} ({_format_minutes_short(new_span)}) and replan Today & tomorrow."
        ),
        before_after_rows=rows,
        consequences=consequences,
        warnings=warnings,
        reference_time=ref_pkt,
    )


def _preview_set_balance(
    personal: PersonalProfileData,
    intent: VoiceCommandIntent,
    ref_pkt: datetime,
    cmd_id: str,
    base: dict[str, Any],
) -> CommandPreview:
    target = intent.amount_pkr
    if target is None:
        return CommandPreview(
            **base,
            status="needs_clarification",
            title="Need Actual Balance",
            summary="Could not determine your actual balance amount.",
            clarification_question="What is your actual current balance in PKR?",
        )
    if target < 0 or target > 10_000_000:
        return CommandPreview(
            **base,
            status="rejected",
            title="Invalid Balance Amount",
            summary="Balance correction must be a non-negative whole PKR amount (0 to Rs. 10,000,000).",
        )

    cur_bal = personal.financial_state.current_balance_pkr
    delta = int(target) - cur_bal
    if delta == 0:
        return CommandPreview(
            **base,
            status="rejected",
            title="No Change Needed",
            summary=f"Your balance is already {_format_pkr_plain(cur_bal)}.",
        )

    desc = (intent.transaction_description or f"Balance correction to {_format_pkr_plain(int(target))}").strip()[:160]
    tx_date = _parse_pkt_date(intent.transaction_date_iso, ref_pkt.date())
    existing_ids = {t.id for t in personal.transaction_history}
    tx_id = make_stable_slug(f"tx_{tx_date.strftime('%Y%m%d')}", "balance_correction", existing_ids)
    tx = TransactionRecord(
        id=tx_id,
        transaction_date=tx_date,
        transaction_type=TransactionType.BALANCE_ADJUSTMENT,
        category=TransactionCategory.BALANCE_CORRECTION,
        amount_pkr=abs(delta),
        balance_delta_pkr=delta,
        resulting_balance_pkr=int(target),
        description=desc,
        created_at=ref_pkt,
        command_id=cmd_id,
    )

    new_fin = personal.financial_state.model_copy(update={"current_balance_pkr": int(target)})
    candidate = personal.model_copy(
        update={
            "financial_state": new_fin,
            "transaction_history": [*personal.transaction_history, tx],
            "updated_at": ref_pkt,
        }
    )

    before_fc = forecast_finances(personal.financial_state, proposed_optional_spending_pkr=0)
    after_fc = forecast_finances(candidate.financial_state, proposed_optional_spending_pkr=0)
    rows = [
        BeforeAfterItem(field="Adjustment Type", before="—", after="Balance Correction (separate from income/spending)"),
        BeforeAfterItem(field="Adjustment Delta", before="—", after=_format_pkr_plain(delta, signed=True)),
        BeforeAfterItem(field="Current Balance", before=_format_pkr_plain(cur_bal), after=_format_pkr_plain(int(target))),
        BeforeAfterItem(
            field="Forecast Surplus / Shortfall",
            before=_format_surplus_shortfall(before_fc.surplus_pkr, before_fc.shortfall_pkr),
            after=_format_surplus_shortfall(after_fc.surplus_pkr, after_fc.shortfall_pkr),
        ),
        BeforeAfterItem(field="Date (PKT)", before="—", after=tx.transaction_date.strftime("%b %d, %Y")),
    ]
    consequences = [
        "Recorded explicitly as a Balance Correction so it is never confused with income or spending.",
        "Daily essential expenses, allowance horizon, and reserved payments stay unchanged.",
    ]
    warnings: list[str] = []
    if after_fc.shortfall_pkr > 0:
        warnings.append(
            f"At this corrected balance, your forecast shows a shortfall of {_format_pkr_plain(after_fc.shortfall_pkr)}."
        )
    return _finalize_candidate_preview(
        base=base,
        candidate=candidate,
        title=f"Set Actual Balance: {_format_pkr_plain(int(target))}",
        summary=f"Correct current balance from {_format_pkr_plain(cur_bal)} to {_format_pkr_plain(int(target))} ({_format_pkr_plain(delta, signed=True)}).",
        before_after_rows=rows,
        consequences=consequences,
        warnings=warnings,
        reference_time=ref_pkt,
    )


# ---------------------------------------------------------------------------
# Gemini Orchestration, Staleness Detection & Atomic Commit Guard
# ---------------------------------------------------------------------------


def generate_update_preview(
    personal: PersonalProfileData,
    *,
    user_text: str,
    gemini_service: Optional[GeminiService] = None,
    reference_time: Optional[datetime] = None,
) -> CommandPreview:
    """Parse natural-language update via Gemini (once) and build a validated preview."""
    ref_pkt = _normalize_pkt(reference_time)
    cmd_id = f"cmd_{uuid.uuid4().hex[:12]}"
    base = _base_preview_kwargs(
        command_id=cmd_id,
        user_text=user_text,
        personal=personal,
        action=VoiceCommandAction.NO_OP,
        model_used=None,
        request_count=0,
        elapsed_ms=0,
    )

    if personal.profile.id != CUSTOM_PROFILE_ID:
        return CommandPreview(
            **base,
            status="rejected",
            title="Demo Profiles Are Read-Only",
            summary="Select or create My Profile before applying updates. Demo data cannot be modified.",
        )

    non_mut = _detect_non_mutating_text(user_text)
    if non_mut is not None:
        kind, reason = non_mut
        title = (
            "Question / Hypothetical — No Change"
            if kind == "question_or_hypothetical"
            else ("Request Negated — No Change" if kind == "negated" else "No Update Provided")
        )
        return CommandPreview(
            **base,
            status="rejected",
            title=title,
            summary=reason,
        )

    det_sleep = parse_explicit_sleep_command(user_text)
    if det_sleep is not None:
        return build_update_preview(
            personal,
            user_text=user_text,
            intent=det_sleep,
            reference_time=ref_pkt,
            command_id=cmd_id,
            model_used="local-sleep-parser",
            request_count=0,
            elapsed_ms=0,
        )

    svc = gemini_service if gemini_service is not None else GeminiService()
    call_result = svc.parse_profile_update_command(
        user_text=user_text,
        minimal_context=build_minimal_command_context(personal),
        reference_time_iso=ref_pkt.isoformat(),
        reference_weekday=ref_pkt.strftime("%A"),
    )

    if not call_result.ok or call_result.data is None:
        fail_base = {
            **base,
            "model_used": call_result.model_used,
            "request_count": call_result.request_count,
            "elapsed_ms": call_result.elapsed_ms,
        }
        return CommandPreview(
            **fail_base,
            status="ai_unavailable",
            title="Could Not Preview Update Right Now",
            summary=(
                "AI command parsing is temporarily unavailable. Your input has been preserved "
                "and no changes were made to your profile."
            ),
            error_message=call_result.error_message,
        )

    return build_update_preview(
        personal,
        user_text=user_text,
        intent=call_result.data,
        reference_time=ref_pkt,
        command_id=cmd_id,
        model_used=call_result.model_used,
        request_count=call_result.request_count,
        elapsed_ms=call_result.elapsed_ms,
    )


def is_preview_stale(
    preview: CommandPreview,
    *,
    personal: PersonalProfileData,
    current_text: str,
) -> tuple[bool, Optional[str]]:
    """Return `(True, reason)` if input text, active profile, or underlying data changed."""
    if personal.profile.id != preview.profile_id:
        return (True, "The active profile changed since this preview was generated.")
    if hash_command_text(current_text) != preview.source_text_hash:
        return (True, "Your text changed since this preview was generated.")
    if compute_profile_fingerprint(personal) != preview.profile_fingerprint:
        return (True, "Your profile data changed since this preview was generated.")
    return (False, None)


MANUAL_EXPENSE_CATEGORIES: tuple[TransactionCategory, ...] = (
    TransactionCategory.FOOD,
    TransactionCategory.TRANSPORT,
    TransactionCategory.ACADEMICS,
    TransactionCategory.BILLS_DUES,
    TransactionCategory.ENTERTAINMENT,
    TransactionCategory.OTHER,
)


def manual_expense_input_key(
    *,
    amount_pkr: int,
    category: TransactionCategory | str,
    note: str = "",
    expense_date: date,
) -> str:
    """Canonical fingerprint key for manual expense form fields (staleness detection)."""
    cat_val = category.value if isinstance(category, TransactionCategory) else str(category).strip().lower()
    clean_note = " ".join(note.strip().split()).lower()
    return f"manual_expense|{amount_pkr}|{cat_val}|{clean_note}|{expense_date.isoformat()}"


def build_manual_expense_preview(
    personal: PersonalProfileData,
    *,
    amount_pkr: Any,
    category: TransactionCategory | str,
    note: str = "",
    expense_date: Optional[date] = None,
    reference_time: Optional[datetime] = None,
    command_id: Optional[str] = None,
) -> CommandPreview:
    """Validate structured manual expense input and build a CommandPreview (0 AI calls).

    Reuses `_preview_log_expense` and `_finalize_candidate_preview` with strict channel
    isolation (`preview_source='manual_expense'`) and no future dates in Asia/Karachi.
    """
    ref_pkt = _normalize_pkt(reference_time)
    today_pkt = ref_pkt.date()
    exp_date = expense_date if isinstance(expense_date, date) else today_pkt
    cmd_id = command_id or f"cmd_{uuid.uuid4().hex[:12]}"

    # Validate category safely first
    try:
        cat_enum = (
            category
            if isinstance(category, TransactionCategory)
            else TransactionCategory(str(category))
        )
    except ValueError:
        cat_enum = TransactionCategory.OTHER
        invalid_cat = True
    else:
        invalid_cat = cat_enum not in MANUAL_EXPENSE_CATEGORIES

    raw_amt_int = amount_pkr if (isinstance(amount_pkr, int) and not isinstance(amount_pkr, bool)) else 0
    input_key = manual_expense_input_key(
        amount_pkr=raw_amt_int,
        category=cat_enum,
        note=note or "",
        expense_date=exp_date,
    )
    base = {
        **_base_preview_kwargs(
            command_id=cmd_id,
            user_text=input_key,
            personal=personal,
            action=VoiceCommandAction.LOG_EXPENSE,
            model_used=None,
            request_count=0,
            elapsed_ms=0,
        ),
        "preview_source": "manual_expense",
    }

    if personal.profile.id != CUSTOM_PROFILE_ID:
        return CommandPreview(
            **base,
            status="rejected",
            title="Demo Profiles Are Read-Only",
            summary="Select or create My Profile before logging expenses. Demo data cannot be modified.",
        )

    if isinstance(amount_pkr, bool) or not isinstance(amount_pkr, int) or amount_pkr <= 0 or amount_pkr > 10_000_000:
        return CommandPreview(
            **base,
            status="rejected",
            title="Invalid Expense Amount",
            summary="Enter a positive whole PKR amount between Rs. 1 and Rs. 10,000,000.",
        )

    if invalid_cat:
        return CommandPreview(
            **base,
            status="rejected",
            title="Invalid Expense Category",
            summary="Choose an expense category (Food, Transport, Academics, Bills & Dues, Entertainment, or Other).",
        )

    if exp_date > today_pkt:
        return CommandPreview(
            **base,
            status="rejected",
            title="Future Date Not Allowed",
            summary=(
                f"Expense date ({exp_date.strftime('%b %d, %Y')}) cannot be after today "
                f"({today_pkt.strftime('%b %d, %Y')} PKT)."
            ),
        )

    clean_note = " ".join((note or "").strip().split())[:160]
    description = clean_note or TRANSACTION_CATEGORY_LABELS[cat_enum]

    intent = VoiceCommandIntent(
        action=VoiceCommandAction.LOG_EXPENSE,
        amount_pkr=int(amount_pkr),
        transaction_category=cat_enum.value,
        transaction_description=description,
        transaction_date_iso=exp_date.isoformat(),
    )
    return _preview_log_expense(personal, intent, ref_pkt, cmd_id, base)


def validate_and_commit_preview(
    personal: PersonalProfileData,
    preview: CommandPreview,
    *,
    current_text: str,
    applied_command_ids: set[str] | frozenset[str],
    expected_source: Optional[Literal["voice", "manual_expense"]] = None,
) -> PersonalProfileData:
    """Validate preview freshness, channel match, replay protection, and capacity (0 AI calls)."""
    if personal.profile.id != CUSTOM_PROFILE_ID:
        raise ProfileValidationError(
            "Demo profiles are read-only and cannot be updated."
        )
    if expected_source is not None and preview.preview_source != expected_source:
        raise ProfileValidationError(
            "Preview source mismatch — confirm each update from the matching preview card."
        )
    if preview.status != "ready" or preview.candidate_profile is None:
        raise ProfileValidationError(
            "This preview is not ready to confirm. Generate a valid preview first."
        )
    if (
        preview.command_id in applied_command_ids
        or any(r.submission_token == preview.command_id for r in personal.activity_history)
        or any(tx.command_id == preview.command_id for tx in personal.transaction_history)
    ):
        raise ProfileValidationError(
            "This update was already applied (duplicate confirmation prevented)."
        )

    stale, reason = is_preview_stale(
        preview, personal=personal, current_text=current_text
    )
    if stale:
        raise ProfileValidationError(
            f"Preview is out of date: {reason} Click Preview Update again."
        )

    validated = PersonalProfileData.model_validate(preview.candidate_profile.model_dump())
    within_limit, size_bytes, max_bytes = check_profile_storage_capacity(validated)
    if not within_limit:
        raise ProfileValidationError(
            f"Profile exceeds the {max_bytes // 1024} KB storage limit "
            f"({(size_bytes + 1023) // 1024} KB). Update was not applied."
        )
    return validated
