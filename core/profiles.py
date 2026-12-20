"""Personal student profile models, deterministic baseline evaluation, and portable JSON I/O.

Reuses existing Pydantic v2 domain models from `core.schemas` and deterministic
engine functions from `core.engine`. All operations require zero external API calls
and never write personal student data to the repository or shared server storage.
"""

from __future__ import annotations

from datetime import datetime
import json
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from core.engine import forecast_finances, schedule_tasks
from core.schemas import (
    AcademicTask,
    ActivityRecord,
    AwarePKTDatetime,
    DailyWindow,
    DecisionScenario,
    FinancialState,
    FixedCommitment,
    PKT_TZ,
    StudentProfile,
    TransactionRecord,
    WeeklyTimetableRule,
)
from core.timetable import (
    build_effective_commitments,
    validate_weekly_timetable_rules,
)

CUSTOM_PROFILE_ID = "profile_custom_user"
PROFILE_EXPORT_SCHEMA_VERSION = "1.0"
PROFILE_EXPORT_FILENAME = "unibalance_profile.json"
MAX_PROFILE_UPLOAD_BYTES = 256 * 1024  # 256 KB safety limit

STUDENT_TYPE_OPTIONS: list[tuple[str, str]] = [
    ("hostel_student", "Hostel Student"),
    ("day_scholar", "Day Scholar"),
    ("freelancer_student", "Freelancer"),
    ("other_student", "Other"),
]

STUDENT_TYPE_LABELS: dict[str, str] = dict(STUDENT_TYPE_OPTIONS)


class ProfileValidationError(ValueError):
    """Raised when custom profile fields or imported JSON fail validation."""


class PersonalProfileData(BaseModel):
    """Complete session-scoped custom student profile with finances, tasks, and commitments."""

    model_config = ConfigDict(extra="forbid")

    profile: StudentProfile
    financial_state: FinancialState
    tasks: list[AcademicTask] = Field(default_factory=list)
    fixed_commitments: list[FixedCommitment] = Field(default_factory=list)
    weekly_timetable: list[WeeklyTimetableRule] = Field(default_factory=list)
    activity_history: list[ActivityRecord] = Field(default_factory=list)
    transaction_history: list[TransactionRecord] = Field(default_factory=list)
    bedtime_minute_of_day: int = Field(default=1410, ge=0, lt=1440)  # 23:30
    wake_minute_of_day: int = Field(default=390, ge=0, lt=1440)  # 06:30
    created_at: AwarePKTDatetime
    updated_at: AwarePKTDatetime

    @model_validator(mode="after")
    def _validate_consistency(self) -> PersonalProfileData:
        task_ids = [t.id for t in self.tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Academic tasks must have unique IDs.")
        comm_ids = [c.id for c in self.fixed_commitments]
        if len(comm_ids) != len(set(comm_ids)):
            raise ValueError("Fixed commitments must have unique IDs.")
        tt_errors = validate_weekly_timetable_rules(
            self.weekly_timetable,
            protected_windows=self.profile.protected_windows,
        )
        if tt_errors:
            raise ValueError(tt_errors[0])
        activity_ids = [a.id for a in self.activity_history]
        if len(activity_ids) != len(set(activity_ids)):
            raise ValueError("Activity history records must have unique IDs.")
        tx_ids = [tx.id for tx in self.transaction_history]
        if len(tx_ids) != len(set(tx_ids)):
            raise ValueError("Transaction history records must have unique IDs.")
        sleep_span = compute_sleep_duration_minutes(
            self.bedtime_minute_of_day, self.wake_minute_of_day
        )
        if sleep_span < 240 or sleep_span > 720:
            raise ValueError(
                "Sleep window between bedtime and wake-up time must be between 4 and 12 hours."
            )
        if self.profile.min_sleep_minutes > sleep_span:
            raise ValueError(
                f"Protected sleep ({self.profile.min_sleep_minutes // 60}h "
                f"{self.profile.min_sleep_minutes % 60}m) cannot exceed the bedtime-to-wake window "
                f"({sleep_span // 60}h {sleep_span % 60}m)."
            )
        return self


class PortableProfileDocument(BaseModel):
    """Versioned portable JSON envelope for saving and loading a student's custom profile."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = PROFILE_EXPORT_SCHEMA_VERSION
    app: Literal["UniBalance AI"] = "UniBalance AI"
    exported_at: AwarePKTDatetime
    data: PersonalProfileData


# ---------------------------------------------------------------------------
# Pure Construction & Routine Helpers
# ---------------------------------------------------------------------------


def compute_sleep_duration_minutes(bedtime_minute: int, wake_minute: int) -> int:
    """Return positive duration in minutes from bedtime to wake-up across midnight."""
    return (wake_minute - bedtime_minute) % 1440


def make_stable_slug(prefix: str, title: str, existing_ids: set[str]) -> str:
    """Create a deterministic unique identifier for user-added tasks or commitments."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", title.strip().lower()).strip("_")[:24] or "item"
    base = f"{prefix}_{cleaned}"
    candidate = base
    idx = 2
    while candidate in existing_ids:
        candidate = f"{base}_{idx}"
        idx += 1
    existing_ids.add(candidate)
    return candidate


def build_protected_windows(
    *,
    bedtime_minute_of_day: int,
    wake_minute_of_day: int,
    routine_windows: Optional[list[DailyWindow]] = None,
) -> list[DailyWindow]:
    """Assemble the sleep window plus any optional user-selected meal/break windows.

    Never inherits default windows from any synthetic demo profile.
    """
    sleep_minutes = compute_sleep_duration_minutes(
        bedtime_minute_of_day, wake_minute_of_day
    )
    if sleep_minutes < 240 or sleep_minutes > 720:
        raise ProfileValidationError(
            "Time between bedtime and wake-up must be between 4 hours and 12 hours."
        )
    windows: list[DailyWindow] = [
        DailyWindow(
            id="sleep_custom",
            label="Night Sleep",
            category="sleep",
            start_minute_of_day=bedtime_minute_of_day,
            duration_minutes=sleep_minutes,
        )
    ]
    used_ids = {"sleep_custom"}
    for win in routine_windows or []:
        if win.category == "sleep":
            continue
        wid = win.id if win.id not in used_ids else make_stable_slug("win", win.label, used_ids)
        used_ids.add(wid)
        windows.append(
            DailyWindow(
                id=wid,
                label=win.label.strip(),
                category=win.category,
                start_minute_of_day=win.start_minute_of_day,
                duration_minutes=win.duration_minutes,
            )
        )
    return windows


def build_custom_profile(
    *,
    name: str,
    student_type: str,
    city: str,
    university_year: str = "",
    bio: str = "",
    current_balance_pkr: int,
    essential_daily_expense_pkr: int,
    days_until_allowance: int,
    reserved_upcoming_payments_pkr: int = 0,
    monthly_allowance_pkr: Optional[int] = None,
    bedtime_minute_of_day: int = 1410,
    wake_minute_of_day: int = 390,
    min_sleep_minutes: int = 420,
    routine_windows: Optional[list[DailyWindow]] = None,
    tasks: Optional[list[AcademicTask]] = None,
    fixed_commitments: Optional[list[FixedCommitment]] = None,
    weekly_timetable: Optional[list[WeeklyTimetableRule]] = None,
    activity_history: Optional[list[ActivityRecord]] = None,
    transaction_history: Optional[list[TransactionRecord]] = None,
    reference_time: Optional[datetime] = None,
    created_at: Optional[datetime] = None,
) -> PersonalProfileData:
    """Validate and construct a fresh or updated PersonalProfileData in Asia/Karachi time."""
    now_pkt = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    created_pkt = (
        created_at.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if created_at is not None
        else now_pkt
    )

    cleaned_name = name.strip()
    if not cleaned_name:
        raise ProfileValidationError("Please enter your name or nickname.")
    cleaned_city = city.strip() or "Pakistan"
    cleaned_type = student_type.strip() or "other_student"

    sleep_span = compute_sleep_duration_minutes(bedtime_minute_of_day, wake_minute_of_day)
    if sleep_span < 240 or sleep_span > 720:
        raise ProfileValidationError(
            "Bedtime to wake-up duration must be between 4 hours and 12 hours."
        )
    if min_sleep_minutes < 240 or min_sleep_minutes > 720:
        raise ProfileValidationError("Protected sleep must be between 4 and 12 hours.")
    if min_sleep_minutes > sleep_span:
        raise ProfileValidationError(
            f"Protected sleep ({min_sleep_minutes // 60}h {min_sleep_minutes % 60}m) cannot exceed "
            f"your bedtime-to-wake window ({sleep_span // 60}h {sleep_span % 60}m). "
            "Adjust bedtime/wake-up time or protected sleep."
        )

    protected = build_protected_windows(
        bedtime_minute_of_day=bedtime_minute_of_day,
        wake_minute_of_day=wake_minute_of_day,
        routine_windows=routine_windows,
    )

    est_monthly = (
        monthly_allowance_pkr
        if monthly_allowance_pkr is not None
        else max(current_balance_pkr, essential_daily_expense_pkr * 30)
    )

    try:
        student_profile = StudentProfile(
            id=CUSTOM_PROFILE_ID,
            name=cleaned_name,
            city=cleaned_city,
            student_type=cleaned_type,
            university_year=university_year.strip(),
            bio=bio.strip(),
            monthly_allowance_pkr=est_monthly,
            default_daily_essential_pkr=essential_daily_expense_pkr,
            min_sleep_minutes=min_sleep_minutes,
            protected_windows=protected,
            min_study_block_minutes=30,
        )
        fin_state = FinancialState(
            current_balance_pkr=current_balance_pkr,
            days_until_allowance=days_until_allowance,
            essential_daily_expense_pkr=essential_daily_expense_pkr,
            reserved_upcoming_payments_pkr=reserved_upcoming_payments_pkr,
        )
        return PersonalProfileData(
            profile=student_profile,
            financial_state=fin_state,
            tasks=list(tasks or []),
            fixed_commitments=list(fixed_commitments or []),
            weekly_timetable=list(weekly_timetable or []),
            activity_history=list(activity_history or []),
            transaction_history=list(transaction_history or []),
            bedtime_minute_of_day=bedtime_minute_of_day,
            wake_minute_of_day=wake_minute_of_day,
            created_at=created_pkt,
            updated_at=now_pkt,
        )
    except ValidationError as exc:
        raise ProfileValidationError(_format_pydantic_error(exc)) from exc


# ---------------------------------------------------------------------------
# Portable JSON Export & Import (Strict Validation, No Disk Writes)
# ---------------------------------------------------------------------------


def export_profile_json(
    personal: PersonalProfileData,
    *,
    exported_at: Optional[datetime] = None,
) -> str:
    """Serialize a student's custom profile to a versioned, portable UTF-8 JSON string.

    Contains strictly personal profile, financial state, tasks, commitments, and routine
    windows — never API keys, secrets, audio bytes, AI responses, or session internals.
    """
    ts = (
        exported_at.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if exported_at is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    doc = PortableProfileDocument(
        schema_version=PROFILE_EXPORT_SCHEMA_VERSION,
        app="UniBalance AI",
        exported_at=ts,
        data=personal,
    )
    return json.dumps(doc.model_dump(mode="json"), indent=2, ensure_ascii=False)


def check_profile_storage_capacity(
    personal: PersonalProfileData,
    *,
    exported_at: Optional[datetime] = None,
) -> tuple[bool, int, int]:
    """Return (within_limit, serialized_utf8_bytes, max_bytes) for storage safety checks."""
    payload = export_profile_json(personal, exported_at=exported_at)
    size_bytes = len(payload.encode("utf-8"))
    return (size_bytes <= MAX_PROFILE_UPLOAD_BYTES, size_bytes, MAX_PROFILE_UPLOAD_BYTES)


def import_profile_json(raw_payload: bytes | str) -> PersonalProfileData:
    """Validate and deserialize an uploaded profile JSON file into PersonalProfileData.

    Enforces size limit, UTF-8 decoding, version check, and strict Pydantic validation.
    Never executes uploaded content or touches the filesystem.
    """
    if isinstance(raw_payload, str):
        raw_bytes = raw_payload.encode("utf-8")
    else:
        raw_bytes = bytes(raw_payload)

    if not raw_bytes or not raw_bytes.strip():
        raise ProfileValidationError("The uploaded file is empty.")
    if len(raw_bytes) > MAX_PROFILE_UPLOAD_BYTES:
        limit_kb = MAX_PROFILE_UPLOAD_BYTES // 1024
        raise ProfileValidationError(
            f"Profile file is too large (limit: {limit_kb} KB)."
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProfileValidationError(
            "Profile file must be valid UTF-8 JSON text."
        ) from exc

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProfileValidationError(
            f"Invalid JSON format (line {exc.lineno}, column {exc.colno})."
        ) from exc

    if not isinstance(parsed, dict):
        raise ProfileValidationError("Profile JSON must be a JSON object.")

    version = parsed.get("schema_version")
    if version != PROFILE_EXPORT_SCHEMA_VERSION:
        raise ProfileValidationError(
            f"Unsupported or missing profile schema_version ({version!r}). "
            f"Expected '{PROFILE_EXPORT_SCHEMA_VERSION}'."
        )

    try:
        doc = PortableProfileDocument.model_validate(parsed)
    except ValidationError as exc:
        raise ProfileValidationError(_format_pydantic_error(exc)) from exc

    # Normalize custom profile ID and ensure daily essentials remain synchronized
    normalized_profile = doc.data.profile.model_copy(
        update={
            "id": CUSTOM_PROFILE_ID,
            "default_daily_essential_pkr": doc.data.financial_state.essential_daily_expense_pkr,
        }
    )
    return doc.data.model_copy(update={"profile": normalized_profile})


def _format_pydantic_error(exc: ValidationError) -> str:
    """Convert Pydantic validation errors into concise, student-friendly messages."""
    parts: list[str] = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(x) for x in err.get("loc", ()) if x not in ("data",))
        msg = str(err.get("msg", "Invalid value")).replace("Value error, ", "")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "Invalid profile data — " + "; ".join(parts)


# ---------------------------------------------------------------------------
# Deterministic Baseline Summary (Zero Gemini Calls)
# ---------------------------------------------------------------------------


def evaluate_custom_profile_baseline(
    personal: PersonalProfileData,
    *,
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """Compute baseline financial survival and academic schedule status using core.engine.

    Uses zero external API calls and never mixes demo profile data.
    """
    ref_pkt = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    forecast = forecast_finances(
        personal.financial_state, proposed_optional_spending_pkr=0
    )

    effective_commitments = build_effective_commitments(
        personal,
        reference_time=ref_pkt,
    )
    _, task_outcomes, _, remaining_free_minutes, academic_feasible = schedule_tasks(
        ref_pkt,
        personal.profile,
        list(personal.tasks),
        effective_commitments,
        option=None,
    )
    mandatory = [o for o in task_outcomes if o.mandatory]
    min_slack = min((o.slack_minutes for o in mandatory), default=None)
    overdue_count = sum(1 for o in task_outcomes if o.is_overdue_at_reference)
    total_unfinished = sum(o.unfinished_minutes for o in task_outcomes)

    return {
        "reference_time": ref_pkt,
        "financial_forecast": forecast,
        "academic_feasible": academic_feasible,
        "remaining_free_minutes": remaining_free_minutes,
        "total_unfinished_minutes": total_unfinished,
        "min_slack_minutes": min_slack,
        "overdue_count": overdue_count,
        "task_count": len(personal.tasks),
        "total_remaining_task_minutes": sum(t.remaining_minutes for t in personal.tasks),
        "commitment_count": len(personal.fixed_commitments),
    }
