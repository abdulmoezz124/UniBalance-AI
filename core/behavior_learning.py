"""Deterministic historical behavior learning, validated activity CRUD, and adaptive routine planning.

Design guarantees:
- Pure Python deterministic statistical learning (no ML model claims, zero Gemini API calls,
  zero external dependencies).
- Operates strictly on student-confirmed `ActivityRecord` entries stored on `PersonalProfileData`.
- Never claims automatic screen-time monitoring or background device tracking.
- Never auto-completes tasks when scheduled time passes; never reduces academic task workload
  unless the student explicitly confirms `apply_task_progress=True`.
- Never mixes demo records into personal profiles (`CUSTOM_PROFILE_ID`).
- Never auto-inflates entertainment allowances or shortens protected sleep/meals.
- Exposes reusable voice-ready functions for adding, editing, removing activities,
  calculating behavioral insights, and previewing/applying approved routine suggestions.
"""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta
import math
import re
import statistics
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.daily_planner import DailyPlanResult, build_daily_plan
from core.profiles import (
    CUSTOM_PROFILE_ID,
    MAX_PROFILE_UPLOAD_BYTES,
    PersonalProfileData,
    ProfileValidationError,
    check_profile_storage_capacity,
    make_stable_slug,
)
from core.schemas import (
    ACTIVITY_CATEGORY_LABELS,
    AcademicTask,
    ActivityCategory,
    ActivityInputSource,
    ActivityRecord,
    CommitmentCategory,
    DailyWindow,
    FinancialState,
    FixedCommitment,
    PKT_TZ,
    StudentProfile,
)
from core.timetable import (
    build_effective_commitments,
    validate_weekly_timetable_rules,
)

# Bounded recent window & minimum observation threshold for duration suggestions
DEFAULT_RECENT_WINDOW = 10
MIN_OBSERVATIONS_FOR_SUGGESTION = 3

# Isolated synthetic demo identifiers (never equal to CUSTOM_PROFILE_ID)
BEHAVIOR_DEMO_ID = "demo_behavior_learning"
BEHAVIOR_DEMO_PROFILE_ID = "profile_demo_behavior_learning"

_ENTERTAINMENT_CATEGORIES = frozenset(
    {ActivityCategory.GAMING, ActivityCategory.SOCIAL_ACTIVITIES}
)
_ROUTINE_APPLY_CATEGORIES = frozenset(
    {
        ActivityCategory.MEALS,
        ActivityCategory.REST_RELAXATION,
        ActivityCategory.TRANSPORTATION,
    }
)

_UNSET: Any = object()


# ---------------------------------------------------------------------------
# Structured Output Models (Pydantic v2)
# ---------------------------------------------------------------------------


class ScheduledPrefillOption(BaseModel):
    """One scheduled routine, commitment, or task item available to prefill quick logging."""

    model_config = ConfigDict(extra="forbid")

    option_id: str
    label: str
    activity_name: str
    category: ActivityCategory
    planned_duration_minutes: Optional[int] = Field(default=None, gt=0)
    linked_task_id: Optional[str] = None


class ActivityPatternStats(BaseModel):
    """Deterministic statistical summary for one comparable recurring activity."""

    model_config = ConfigDict(extra="forbid")

    activity_key: str
    display_name: str
    category: ActivityCategory
    category_label: str
    observation_count: int = Field(ge=1)
    total_observations: int = Field(ge=1)
    mean_actual_minutes: float = Field(gt=0.0)
    median_actual_minutes: float = Field(gt=0.0)
    planned_observation_count: int = Field(ge=0)
    mean_planned_minutes: Optional[float] = None
    mean_overrun_minutes: Optional[float] = None
    total_actual_minutes: int = Field(ge=1)
    recent_trend: Literal["increasing", "decreasing", "stable", "insufficient_data"]
    suggested_duration_minutes: Optional[int] = None
    is_entertainment: bool = False
    matched_target_type: Optional[Literal["daily_window", "fixed_commitment"]] = None
    matched_target_id: Optional[str] = None
    matched_target_label: Optional[str] = None
    matched_current_minutes: Optional[int] = None
    can_apply_routine_update: bool = False


class BehaviorInsight(BaseModel):
    """One data-backed personalized recommendation derived strictly from recorded history."""

    model_config = ConfigDict(extra="forbid")

    id: str
    headline: str
    detail: str
    tone: Literal["green", "amber", "red", "blue", "neutral"] = "blue"
    insight_type: Literal[
        "routine_overrun",
        "commute_buffer",
        "entertainment_overrun",
        "study_summary",
        "pattern_note",
    ]
    activity_key: Optional[str] = None
    suggested_duration_minutes: Optional[int] = None
    current_duration_minutes: Optional[int] = None
    can_apply: bool = False
    apply_target_type: Optional[Literal["daily_window", "fixed_commitment"]] = None
    apply_target_id: Optional[str] = None
    apply_target_label: Optional[str] = None


class PlannedVsActualRow(BaseModel):
    """Comparable planned-vs-actual aggregation row for analytics charts and tables."""

    model_config = ConfigDict(extra="forbid")

    activity_key: str
    display_name: str
    category_label: str
    observations_with_plan: int = Field(ge=1)
    mean_planned_minutes: float = Field(gt=0.0)
    mean_actual_minutes: float = Field(gt=0.0)
    mean_overrun_minutes: float


class RecordedDistributionSlice(BaseModel):
    """One category slice of student-recorded time (distinct from Planned Time Distribution)."""

    model_config = ConfigDict(extra="forbid")

    category: str
    category_key: ActivityCategory
    minutes: int = Field(ge=1)
    percentage: float = Field(ge=0.0, le=100.0)


class PeriodActivitySummary(BaseModel):
    """Activity analytics for a bounded calendar window ('Today' or 'Last 7 Days')."""

    model_config = ConfigDict(extra="forbid")

    period_label: str
    start_date: date
    end_date: date
    records: list[ActivityRecord] = Field(default_factory=list)
    total_recorded_minutes: int = Field(default=0, ge=0)
    study_minutes: int = Field(default=0, ge=0)
    entertainment_minutes: int = Field(default=0, ge=0)
    records_without_plan_count: int = Field(default=0, ge=0)
    planned_vs_actual_rows: list[PlannedVsActualRow] = Field(default_factory=list)
    recorded_distribution: list[RecordedDistributionSlice] = Field(default_factory=list)


class RoutineUpdatePreview(BaseModel):
    """Pre-apply scheduling consequence preview verified through `build_daily_plan`."""

    model_config = ConfigDict(extra="forbid")

    insight_id: str
    target_type: Literal["daily_window", "fixed_commitment"]
    target_id: str
    target_label: str
    current_duration_minutes: int = Field(gt=0)
    suggested_duration_minutes: int = Field(gt=0)
    duration_delta_minutes: int
    sleep_preserved: bool
    commitments_conflict_free: bool
    commitment_conflicts: list[str] = Field(default_factory=list)
    deadlines_still_feasible: bool
    productive_minutes_before: int = Field(ge=0)
    productive_minutes_after: int = Field(ge=0)
    productive_delta_minutes: int
    unfinished_minutes_before: int = Field(ge=0)
    unfinished_minutes_after: int = Field(ge=0)
    newly_at_risk_tasks: list[str] = Field(default_factory=list)
    safe_to_apply: bool
    summary_message: str


class BehaviorLearningSummary(BaseModel):
    """Complete deterministic historical learning report for a student profile."""

    model_config = ConfigDict(extra="forbid")

    reference_time: datetime
    total_records: int = Field(default=0, ge=0)
    recent_window_size: int = Field(default=DEFAULT_RECENT_WINDOW, ge=1)
    min_observations_threshold: int = Field(
        default=MIN_OBSERVATIONS_FOR_SUGGESTION, ge=1
    )
    patterns: list[ActivityPatternStats] = Field(default_factory=list)
    insights: list[BehaviorInsight] = Field(default_factory=list)
    today_summary: PeriodActivitySummary
    last_7_days_summary: PeriodActivitySummary
    is_demo: bool = False


# ---------------------------------------------------------------------------
# Pure Math, Normalization & Separation Helpers
# ---------------------------------------------------------------------------


def _normalize_pkt(reference_time: Optional[datetime]) -> datetime:
    if reference_time is None:
        return datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    if reference_time.tzinfo is None:
        return reference_time.replace(tzinfo=PKT_TZ).replace(second=0, microsecond=0)
    return reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)


def round_up_to_5_minutes(minutes: float) -> int:
    """Round a positive duration upward to practical 5-minute planning intervals."""
    if minutes <= 0:
        raise ValueError("Duration must be positive.")
    cleaned = round(float(minutes), 6)
    return max(5, int(math.ceil(cleaned / 5.0) * 5))


def _format_minutes_plain(minutes: int) -> str:
    sign = "-" if minutes < 0 else ""
    abs_m = abs(int(minutes))
    hrs, mins = divmod(abs_m, 60)
    if hrs and mins:
        return f"{sign}{hrs}h {mins}m"
    if hrs:
        return f"{sign}{hrs}h"
    return f"{sign}{mins}m"


def _format_avg_minutes(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))} minutes"
    return f"{value:.1f} minutes"


def comparable_activity_key(
    activity_name: str,
    category: ActivityCategory,
    linked_task_id: Optional[str] = None,
) -> tuple[str, str]:
    """Map an activity to a strict comparable key + readable display name.

    Separation guarantees:
    - Breakfast, lunch, dinner, and snacks NEVER collapse into one meal group.
    - Unrelated academic assignments/subjects NEVER combine into one effort group.
    - Equivalent phrasings (e.g., 'Lunch' & 'Lunch break', 'Gaming' & 'Gaming session',
      'Commute' & 'University commute') group cleanly for reliable median estimation.
    """
    raw = " ".join(activity_name.strip().split())
    low = raw.lower()
    tokens = re.findall(r"[a-z0-9]+", low)

    if category == ActivityCategory.MEALS:
        if "breakfast" in tokens or "nashta" in tokens:
            return ("meals::breakfast", "Breakfast")
        if "lunch" in tokens:
            return ("meals::lunch", "Lunch")
        if "dinner" in tokens or "supper" in tokens:
            return ("meals::dinner", "Dinner")
        if "snack" in tokens or "snacks" in tokens or "tea" in tokens or "chai" in tokens:
            return ("meals::snack", "Snack / Tea")
        slug = "_".join(t for t in tokens if t not in {"break", "time", "meal"}) or "meal"
        return (f"meals::{slug}", raw)

    if category == ActivityCategory.TRANSPORTATION:
        commute_words = {"commute", "transport", "transportation", "bus", "shuttle", "travel"}
        if any(w in tokens for w in commute_words):
            return ("transportation::commute", "Commute")
        slug = "_".join(tokens) or "transportation"
        return (f"transportation::{slug}", raw)

    if category == ActivityCategory.GAMING:
        gaming_words = {"game", "games", "gaming", "esports", "valorant", "fifa", "pubg"}
        if any(w in tokens for w in gaming_words):
            return ("gaming::gaming", "Gaming")
        slug = "_".join(t for t in tokens if t not in {"session", "time"}) or "gaming"
        return (f"gaming::{slug}", raw)

    if category == ActivityCategory.ACADEMIC_STUDY:
        # Keep distinct assignments/subjects strictly separated
        filtered = [t for t in tokens if t not in {"studied", "studying", "study", "session"}]
        slug = "_".join(filtered) or "_".join(tokens) or "study"
        if linked_task_id:
            return (f"academic_study::{linked_task_id}::{slug}", raw)
        return (f"academic_study::{slug}", raw)

    # Rest & relaxation, university classes, social activities, other:
    # Strip trailing filler tokens only when meaningful words remain.
    trimmed = [t for t in tokens if t not in {"session", "time", "activity"}]
    if len(trimmed) > 1 and trimmed[-1] == "break":
        trimmed = trimmed[:-1]
    slug = "_".join(trimmed or tokens) or category.value
    return (f"{category.value}::{slug}", raw)


def _match_profile_routine_target(
    personal: PersonalProfileData,
    activity_key: str,
    category: ActivityCategory,
) -> tuple[Optional[Literal["daily_window", "fixed_commitment"]], Optional[str], Optional[str], Optional[int]]:
    """Find a safe, comparable routine target on the profile (NEVER protected sleep)."""
    if category in _ENTERTAINMENT_CATEGORIES or category not in _ROUTINE_APPLY_CATEGORIES:
        return (None, None, None, None)

    if category in (ActivityCategory.MEALS, ActivityCategory.REST_RELAXATION):
        exact_match: Optional[DailyWindow] = None
        fallback_match: Optional[DailyWindow] = None
        for win in personal.profile.protected_windows:
            if win.category == "sleep":
                continue
            win_cat = (
                ActivityCategory.MEALS
                if win.category == "meal"
                else ActivityCategory.REST_RELAXATION
            )
            win_key, _ = comparable_activity_key(win.label, win_cat)
            if win_key == activity_key:
                # Prefer pure window match over composite label like "Lunch & Relaxation"
                if "&" not in win.label:
                    exact_match = win
                    break
                if fallback_match is None:
                    fallback_match = win
        chosen = exact_match or fallback_match
        if chosen is not None:
            return ("daily_window", chosen.id, chosen.label, chosen.duration_minutes)

    if category == ActivityCategory.TRANSPORTATION:
        for comm in personal.fixed_commitments:
            if comm.category == CommitmentCategory.COMMUTE:
                comm_key, _ = comparable_activity_key(
                    comm.title, ActivityCategory.TRANSPORTATION
                )
                if comm_key == activity_key:
                    return (
                        "fixed_commitment",
                        comm.id,
                        comm.title,
                        comm.duration_minutes,
                    )

    return (None, None, None, None)


# ---------------------------------------------------------------------------
# Reusable Voice-Ready Activity CRUD (Zero Gemini Calls)
# ---------------------------------------------------------------------------


def build_scheduled_prefill_options(
    personal: PersonalProfileData,
    *,
    reference_time: Optional[datetime] = None,
) -> list[ScheduledPrefillOption]:
    """Return scheduled routines, commitments, and tasks that can prefill quick activity logging.

    Does NOT mark any item completed when its scheduled time passes.
    """
    ref = _normalize_pkt(reference_time)
    today = ref.date()
    options: list[ScheduledPrefillOption] = []

    for win in personal.profile.protected_windows:
        if win.category == "sleep":
            continue
        cat = (
            ActivityCategory.MEALS
            if win.category == "meal"
            else ActivityCategory.REST_RELAXATION
        )
        options.append(
            ScheduledPrefillOption(
                option_id=f"win::{win.id}",
                label=f"{win.label} (Routine · Planned {win.duration_minutes}m)",
                activity_name=win.label,
                category=cat,
                planned_duration_minutes=win.duration_minutes,
            )
        )

    day_end = datetime.combine(today + timedelta(days=1), dt_time(0, 0), tzinfo=PKT_TZ)
    effective_comms = build_effective_commitments(
        personal,
        reference_time=datetime.combine(today, dt_time(0, 0), tzinfo=PKT_TZ),
        horizon_end=day_end,
    )
    for comm in effective_comms:
        if comm.start_time.astimezone(PKT_TZ).date() != today:
            continue
        if comm.category == CommitmentCategory.CLASS:
            cat = ActivityCategory.UNIVERSITY_CLASSES
        elif comm.category == CommitmentCategory.COMMUTE:
            cat = ActivityCategory.TRANSPORTATION
        elif comm.category == CommitmentCategory.MEAL:
            cat = ActivityCategory.MEALS
        elif comm.category == CommitmentCategory.BREAK:
            cat = ActivityCategory.REST_RELAXATION
        else:
            cat = ActivityCategory.OTHER
        options.append(
            ScheduledPrefillOption(
                option_id=f"comm::{comm.id}",
                label=f"{comm.title} (Scheduled · Planned {comm.duration_minutes}m)",
                activity_name=comm.title,
                category=cat,
                planned_duration_minutes=comm.duration_minutes,
            )
        )

    for task in personal.tasks:
        if task.remaining_minutes <= 0:
            continue
        options.append(
            ScheduledPrefillOption(
                option_id=f"task::{task.id}",
                label=(
                    f"{task.title} (Task · {_format_minutes_plain(task.remaining_minutes)} left)"
                ),
                activity_name=task.title,
                category=ActivityCategory.ACADEMIC_STUDY,
                planned_duration_minutes=min(task.remaining_minutes, 180),
                linked_task_id=task.id,
            )
        )

    return options


def add_activity_record(
    personal: PersonalProfileData,
    *,
    activity_name: str,
    category: ActivityCategory | str,
    actual_duration_minutes: int,
    activity_date: Optional[date] = None,
    planned_duration_minutes: Optional[int] = None,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    linked_task_id: Optional[str] = None,
    apply_task_progress: bool = False,
    notes: str = "",
    input_source: ActivityInputSource | str = ActivityInputSource.MANUAL,
    submission_token: Optional[str] = None,
    reference_time: Optional[datetime] = None,
) -> tuple[PersonalProfileData, ActivityRecord, bool]:
    """Validate and append one confirmed historical activity record to `PersonalProfileData`.

    Returns `(updated_personal, record, was_duplicate)`.

    Guardrails:
    - Never mutates the input `personal` object in place.
    - Rejects demo records (`ActivityInputSource.DEMO`) on a real personal profile.
    - Prevents duplicate submissions across Streamlit reruns via `submission_token`.
    - Only updates a linked academic task's `completed_minutes` when `apply_task_progress=True`
      is explicitly confirmed by the student.
    - Enforces the 256 KB portable/browser storage capacity limit gracefully without discarding history.
    """
    ref = _normalize_pkt(reference_time)
    try:
        cat_enum = (
            category
            if isinstance(category, ActivityCategory)
            else ActivityCategory(str(category))
        )
    except ValueError as exc:
        raise ProfileValidationError(f"Unsupported activity category: {category!r}.") from exc

    try:
        src_enum = (
            input_source
            if isinstance(input_source, ActivityInputSource)
            else ActivityInputSource(str(input_source))
        )
    except ValueError as exc:
        raise ProfileValidationError(f"Unsupported input source: {input_source!r}.") from exc

    if personal.profile.id == CUSTOM_PROFILE_ID and src_enum == ActivityInputSource.DEMO:
        raise ProfileValidationError(
            "Demo activity records cannot be saved into a personal student profile."
        )

    cleaned_token = submission_token.strip() if isinstance(submission_token, str) else None
    if cleaned_token == "":
        cleaned_token = None

    if cleaned_token is not None:
        for existing in personal.activity_history:
            if existing.submission_token == cleaned_token:
                return (personal, existing, True)

    cleaned_linked_id = linked_task_id.strip() if isinstance(linked_task_id, str) else None
    if cleaned_linked_id == "":
        cleaned_linked_id = None

    task_map = {t.id: t for t in personal.tasks}
    if cleaned_linked_id is not None and cleaned_linked_id not in task_map:
        if apply_task_progress:
            raise ProfileValidationError(
                f"Linked academic task '{cleaned_linked_id}' was not found in this profile."
            )
        cleaned_linked_id = None

    existing_ids = {r.id for r in personal.activity_history}
    act_date = activity_date or ref.date()
    new_id = make_stable_slug(
        f"act_{act_date.strftime('%Y%m%d')}",
        activity_name or cat_enum.value,
        existing_ids,
    )

    try:
        record = ActivityRecord(
            id=new_id,
            activity_name=activity_name,
            category=cat_enum,
            activity_date=act_date,
            start_time=start_time,
            end_time=end_time,
            planned_duration_minutes=planned_duration_minutes,
            actual_duration_minutes=actual_duration_minutes,
            linked_task_id=cleaned_linked_id,
            notes=notes,
            input_source=src_enum,
            created_at=ref,
            submission_token=cleaned_token,
        )
    except ValidationError as exc:
        first_msg = exc.errors()[0].get("msg", "Invalid activity details.").replace(
            "Value error, ", ""
        )
        raise ProfileValidationError(f"Could not log activity: {first_msg}") from exc

    updated_tasks = list(personal.tasks)
    if apply_task_progress and cleaned_linked_id is not None:
        updated_tasks = []
        for t in personal.tasks:
            if t.id == cleaned_linked_id:
                new_completed = min(
                    t.total_duration_minutes,
                    t.completed_minutes + record.actual_duration_minutes,
                )
                updated_tasks.append(t.model_copy(update={"completed_minutes": new_completed}))
            else:
                updated_tasks.append(t)

    updated_personal = personal.model_copy(
        update={
            "tasks": updated_tasks,
            "activity_history": [*personal.activity_history, record],
            "updated_at": ref,
        }
    )

    within_limit, size_bytes, max_bytes = check_profile_storage_capacity(
        updated_personal, exported_at=ref
    )
    if not within_limit:
        raise ProfileValidationError(
            f"Storage limit reached ({(size_bytes + 1023) // 1024} KB / "
            f"{max_bytes // 1024} KB). Download a JSON backup or delete older activity records "
            "before logging additional entries."
        )

    return (updated_personal, record, False)


def edit_activity_record(
    personal: PersonalProfileData,
    activity_id: str,
    *,
    activity_name: Any = _UNSET,
    category: Any = _UNSET,
    actual_duration_minutes: Any = _UNSET,
    planned_duration_minutes: Any = _UNSET,
    activity_date: Any = _UNSET,
    start_time: Any = _UNSET,
    end_time: Any = _UNSET,
    linked_task_id: Any = _UNSET,
    notes: Any = _UNSET,
    reference_time: Optional[datetime] = None,
) -> tuple[PersonalProfileData, ActivityRecord]:
    """Validate and update an existing activity record by ID without mutating input state."""
    ref = _normalize_pkt(reference_time)
    idx_found: Optional[int] = None
    for idx, rec in enumerate(personal.activity_history):
        if rec.id == activity_id:
            idx_found = idx
            break
    if idx_found is None:
        raise ProfileValidationError(f"Activity record '{activity_id}' was not found.")

    orig = personal.activity_history[idx_found]
    cat_val = orig.category if category is _UNSET else (
        category if isinstance(category, ActivityCategory) else ActivityCategory(str(category))
    )

    try:
        updated_rec = ActivityRecord(
            id=orig.id,
            activity_name=orig.activity_name if activity_name is _UNSET else activity_name,
            category=cat_val,
            activity_date=orig.activity_date if activity_date is _UNSET else activity_date,
            start_time=orig.start_time if start_time is _UNSET else start_time,
            end_time=orig.end_time if end_time is _UNSET else end_time,
            planned_duration_minutes=(
                orig.planned_duration_minutes
                if planned_duration_minutes is _UNSET
                else planned_duration_minutes
            ),
            actual_duration_minutes=(
                orig.actual_duration_minutes
                if actual_duration_minutes is _UNSET
                else actual_duration_minutes
            ),
            linked_task_id=(
                orig.linked_task_id if linked_task_id is _UNSET else linked_task_id
            ),
            notes=orig.notes if notes is _UNSET else notes,
            input_source=orig.input_source,
            created_at=orig.created_at,
            submission_token=orig.submission_token,
        )
    except (ValidationError, ValueError) as exc:
        msg = (
            exc.errors()[0].get("msg", "Invalid updated activity.").replace("Value error, ", "")
            if isinstance(exc, ValidationError)
            else str(exc)
        )
        raise ProfileValidationError(f"Could not update activity: {msg}") from exc

    new_history = list(personal.activity_history)
    new_history[idx_found] = updated_rec
    updated_personal = personal.model_copy(
        update={"activity_history": new_history, "updated_at": ref}
    )

    within_limit, size_bytes, max_bytes = check_profile_storage_capacity(
        updated_personal, exported_at=ref
    )
    if not within_limit:
        raise ProfileValidationError(
            f"Updated record exceeds the {max_bytes // 1024} KB storage limit "
            f"({(size_bytes + 1023) // 1024} KB)."
        )

    return (updated_personal, updated_rec)


def remove_activity_record(
    personal: PersonalProfileData,
    activity_id: str,
    *,
    reference_time: Optional[datetime] = None,
) -> tuple[PersonalProfileData, ActivityRecord]:
    """Remove one confirmed activity record by ID without modifying unrelated profile data."""
    ref = _normalize_pkt(reference_time)
    removed: Optional[ActivityRecord] = None
    remaining: list[ActivityRecord] = []
    for rec in personal.activity_history:
        if rec.id == activity_id and removed is None:
            removed = rec
        else:
            remaining.append(rec)

    if removed is None:
        raise ProfileValidationError(f"Activity record '{activity_id}' was not found.")

    updated_personal = personal.model_copy(
        update={"activity_history": remaining, "updated_at": ref}
    )
    return (updated_personal, removed)


# ---------------------------------------------------------------------------
# Automatic Deterministic Statistical Learning Engine (Zero Gemini Calls)
# ---------------------------------------------------------------------------


def _build_period_summary(
    records: list[ActivityRecord],
    *,
    period_label: str,
    start_date: date,
    end_date: date,
) -> PeriodActivitySummary:
    """Compute totals, planned-vs-actual comparison, and recorded category distribution."""
    in_period = [r for r in records if start_date <= r.activity_date <= end_date]
    in_period_sorted = sorted(
        in_period,
        key=lambda r: (r.activity_date, r.created_at, r.id),
        reverse=True,
    )

    total_min = sum(r.actual_duration_minutes for r in in_period_sorted)
    study_min = sum(
        r.actual_duration_minutes
        for r in in_period_sorted
        if r.category == ActivityCategory.ACADEMIC_STUDY
    )
    ent_min = sum(
        r.actual_duration_minutes
        for r in in_period_sorted
        if r.category in _ENTERTAINMENT_CATEGORIES
    )
    without_plan = sum(
        1 for r in in_period_sorted if r.planned_duration_minutes is None
    )

    # Recorded category distribution (strictly recorded activities — never unrecorded time)
    cat_totals: dict[ActivityCategory, int] = {}
    for rec in in_period_sorted:
        cat_totals[rec.category] = cat_totals.get(rec.category, 0) + rec.actual_duration_minutes

    dist_slices: list[RecordedDistributionSlice] = []
    if total_min > 0:
        for cat_enum, mins in sorted(
            cat_totals.items(), key=lambda kv: (-kv[1], kv[0].value)
        ):
            dist_slices.append(
                RecordedDistributionSlice(
                    category=ACTIVITY_CATEGORY_LABELS[cat_enum],
                    category_key=cat_enum,
                    minutes=mins,
                    percentage=round((mins / total_min) * 100.0, 1),
                )
            )

    # Planned vs Actual strictly across records that include planned_duration_minutes
    grouped_planned: dict[str, tuple[str, str, list[ActivityRecord]]] = {}
    for rec in in_period_sorted:
        if rec.planned_duration_minutes is None:
            continue
        key, disp = comparable_activity_key(
            rec.activity_name, rec.category, rec.linked_task_id
        )
        cat_label = ACTIVITY_CATEGORY_LABELS[rec.category]
        if key not in grouped_planned:
            grouped_planned[key] = (disp, cat_label, [])
        grouped_planned[key][2].append(rec)

    pva_rows: list[PlannedVsActualRow] = []
    for key, (disp, cat_label, items) in grouped_planned.items():
        planned_vals = [int(r.planned_duration_minutes) for r in items if r.planned_duration_minutes is not None]
        actual_vals = [r.actual_duration_minutes for r in items]
        mean_p = round(sum(planned_vals) / len(planned_vals), 1)
        mean_a = round(sum(actual_vals) / len(actual_vals), 1)
        mean_over = round(
            sum(a - p for a, p in zip(actual_vals, planned_vals)) / len(planned_vals), 1
        )
        pva_rows.append(
            PlannedVsActualRow(
                activity_key=key,
                display_name=disp,
                category_label=cat_label,
                observations_with_plan=len(planned_vals),
                mean_planned_minutes=mean_p,
                mean_actual_minutes=mean_a,
                mean_overrun_minutes=mean_over,
            )
        )
    pva_rows.sort(key=lambda row: (-abs(row.mean_overrun_minutes), row.display_name))

    return PeriodActivitySummary(
        period_label=period_label,
        start_date=start_date,
        end_date=end_date,
        records=in_period_sorted,
        total_recorded_minutes=total_min,
        study_minutes=study_min,
        entertainment_minutes=ent_min,
        records_without_plan_count=without_plan,
        planned_vs_actual_rows=pva_rows,
        recorded_distribution=dist_slices,
    )


def analyze_behavior_history(
    personal: PersonalProfileData,
    *,
    reference_time: Optional[datetime] = None,
    recent_window: int = DEFAULT_RECENT_WINDOW,
    min_observations: int = MIN_OBSERVATIONS_FOR_SUGGESTION,
) -> BehaviorLearningSummary:
    """Compute transparent deterministic behavioral statistics and recommendations (0 AI calls)."""
    ref = _normalize_pkt(reference_time)
    today = ref.date()
    week_start = today - timedelta(days=6)
    records = list(personal.activity_history)

    today_summary = _build_period_summary(
        records, period_label="Today", start_date=today, end_date=today
    )
    week_summary = _build_period_summary(
        records, period_label="Last 7 Days", start_date=week_start, end_date=today
    )

    # Group strictly by comparable activity key
    groups: dict[str, tuple[str, ActivityCategory, list[ActivityRecord]]] = {}
    for rec in records:
        key, disp = comparable_activity_key(
            rec.activity_name, rec.category, rec.linked_task_id
        )
        if key not in groups:
            groups[key] = (disp, rec.category, [])
        groups[key][2].append(rec)

    patterns: list[ActivityPatternStats] = []
    for key, (disp, cat, all_items) in groups.items():
        ordered = sorted(all_items, key=lambda r: (r.activity_date, r.created_at, r.id))
        recent = ordered[-recent_window:]
        actuals = [r.actual_duration_minutes for r in recent]
        obs_n = len(recent)

        mean_actual = round(sum(actuals) / obs_n, 1)
        median_actual = float(statistics.median(actuals))
        total_actual = sum(r.actual_duration_minutes for r in ordered)

        with_plan = [r for r in recent if r.planned_duration_minutes is not None]
        if with_plan:
            mean_planned: Optional[float] = round(
                sum(int(r.planned_duration_minutes) for r in with_plan if r.planned_duration_minutes is not None)
                / len(with_plan),
                1,
            )
            mean_overrun: Optional[float] = round(
                sum(
                    r.actual_duration_minutes - int(r.planned_duration_minutes)
                    for r in with_plan
                    if r.planned_duration_minutes is not None
                )
                / len(with_plan),
                1,
            )
        else:
            mean_planned = None
            mean_overrun = None

        if obs_n >= 4:
            mid = obs_n // 2
            first_med = float(statistics.median(actuals[:mid]))
            second_med = float(statistics.median(actuals[mid:]))
            diff_med = second_med - first_med
            if diff_med >= 5.0:
                trend: Literal["increasing", "decreasing", "stable", "insufficient_data"] = "increasing"
            elif diff_med <= -5.0:
                trend = "decreasing"
            else:
                trend = "stable"
        else:
            trend = "insufficient_data"

        is_ent = cat in _ENTERTAINMENT_CATEGORIES
        suggested: Optional[int] = (
            round_up_to_5_minutes(median_actual) if obs_n >= min_observations else None
        )

        t_type, t_id, t_label, t_cur = _match_profile_routine_target(personal, key, cat)

        # Apply eligibility guardrails:
        # - Requires >= min_observations (3)
        # - NEVER auto-inflates entertainment allowances
        # - NEVER shortens protected sleep or meals
        can_apply = False
        if (
            suggested is not None
            and not is_ent
            and t_type is not None
            and t_id is not None
            and t_cur is not None
            and suggested != t_cur
        ):
            if cat == ActivityCategory.MEALS:
                # Never shorten meals to compensate for overruns; only propose updating longer realistic meals
                can_apply = suggested > t_cur
            elif cat in (ActivityCategory.REST_RELAXATION, ActivityCategory.TRANSPORTATION):
                can_apply = abs(suggested - t_cur) >= 5

        patterns.append(
            ActivityPatternStats(
                activity_key=key,
                display_name=disp,
                category=cat,
                category_label=ACTIVITY_CATEGORY_LABELS[cat],
                observation_count=obs_n,
                total_observations=len(ordered),
                mean_actual_minutes=mean_actual,
                median_actual_minutes=median_actual,
                planned_observation_count=len(with_plan),
                mean_planned_minutes=mean_planned,
                mean_overrun_minutes=mean_overrun,
                total_actual_minutes=total_actual,
                recent_trend=trend,
                suggested_duration_minutes=suggested,
                is_entertainment=is_ent,
                matched_target_type=t_type,
                matched_target_id=t_id,
                matched_target_label=t_label,
                matched_current_minutes=t_cur,
                can_apply_routine_update=can_apply,
            )
        )

    patterns.sort(
        key=lambda p: (
            0 if p.can_apply_routine_update else 1,
            -p.observation_count,
            -p.total_actual_minutes,
            p.display_name,
        )
    )

    insights = _generate_personalized_insights(
        patterns=patterns,
        week_summary=week_summary,
        min_observations=min_observations,
    )

    return BehaviorLearningSummary(
        reference_time=ref,
        total_records=len(records),
        recent_window_size=recent_window,
        min_observations_threshold=min_observations,
        patterns=patterns,
        insights=insights,
        today_summary=today_summary,
        last_7_days_summary=week_summary,
        is_demo=(personal.profile.id == BEHAVIOR_DEMO_PROFILE_ID),
    )


def _generate_personalized_insights(
    *,
    patterns: list[ActivityPatternStats],
    week_summary: PeriodActivitySummary,
    min_observations: int,
) -> list[BehaviorInsight]:
    """Generate grounded, plain-language insights calculated strictly from recorded history."""
    insights: list[BehaviorInsight] = []

    for pat in patterns:
        # 1. Entertainment overruns -> realistic cap & time trade-off (NEVER increase allowance)
        if pat.is_entertainment and pat.observation_count >= min_observations:
            if pat.mean_overrun_minutes is not None and pat.mean_overrun_minutes >= 5.0:
                over_str = _format_avg_minutes(pat.mean_overrun_minutes)
                planned_ref = (
                    int(round(pat.mean_planned_minutes))
                    if pat.mean_planned_minutes is not None
                    else 30
                )
                cap_min = max(15, round_up_to_5_minutes(planned_ref))
                insights.append(
                    BehaviorInsight(
                        id=f"insight_ent_{pat.activity_key}",
                        headline=(
                            f"Your last {pat.observation_count} {pat.display_name.lower()} sessions "
                            f"exceeded your planned duration by an average of {over_str}."
                        ),
                        detail=(
                            f"Actual median: {_format_avg_minutes(pat.median_actual_minutes)} "
                            f"(mean {_format_avg_minutes(pat.mean_actual_minutes)}) vs planned "
                            f"{_format_avg_minutes(pat.mean_planned_minutes or 0)}. "
                            f"UniBalance does not increase entertainment allowances automatically — "
                            f"consider setting a realistic cap around {_format_minutes_plain(cap_min)} "
                            f"so the extra ~{int(round(pat.mean_overrun_minutes))}m does not squeeze "
                            "study blocks or bedtime."
                        ),
                        tone="amber",
                        insight_type="entertainment_overrun",
                        activity_key=pat.activity_key,
                        suggested_duration_minutes=None,
                        current_duration_minutes=planned_ref,
                        can_apply=False,
                    )
                )
            elif pat.mean_overrun_minutes is None:
                insights.append(
                    BehaviorInsight(
                        id=f"insight_ent_noplan_{pat.activity_key}",
                        headline=(
                            f"Your last {pat.observation_count} {pat.display_name.lower()} sessions "
                            f"had a median duration of {_format_avg_minutes(pat.median_actual_minutes)}."
                        ),
                        detail=(
                            f"Mean actual duration: {_format_avg_minutes(pat.mean_actual_minutes)} "
                            "(no planned durations recorded). Consider adding a target limit when "
                            "logging so UniBalance can track time trade-offs against deadlines."
                        ),
                        tone="neutral",
                        insight_type="entertainment_overrun",
                        activity_key=pat.activity_key,
                        can_apply=False,
                    )
                )
            continue

        # 2. Transportation / commute buffer recommendation
        if (
            pat.category == ActivityCategory.TRANSPORTATION
            and pat.observation_count >= min_observations
            and pat.suggested_duration_minutes is not None
        ):
            med_s = _format_avg_minutes(pat.median_actual_minutes)
            if pat.mean_overrun_minutes is not None and pat.mean_overrun_minutes >= 5.0:
                extra = int(round(pat.mean_overrun_minutes))
                headline = (
                    f"Your recent {pat.display_name.lower()} usually takes "
                    f"{pat.suggested_duration_minutes} minutes. Consider reserving an additional "
                    f"{extra} minutes."
                )
            else:
                headline = (
                    f"Your recent {pat.display_name.lower()} usually takes "
                    f"{pat.suggested_duration_minutes} minutes (median {med_s})."
                )
            detail = (
                f"Based on {pat.observation_count} recent observations "
                f"(mean {_format_avg_minutes(pat.mean_actual_minutes)}, median {med_s}"
                + (
                    f", planned {_format_avg_minutes(pat.mean_planned_minutes)}"
                    if pat.mean_planned_minutes is not None
                    else ", no planned duration recorded"
                )
                + f"). Suggested planning duration: {pat.suggested_duration_minutes} minutes "
                "(median rounded up to 5-minute intervals)."
            )
            insights.append(
                BehaviorInsight(
                    id=f"insight_commute_{pat.activity_key}",
                    headline=headline,
                    detail=detail,
                    tone="blue" if pat.can_apply_routine_update else "neutral",
                    insight_type="commute_buffer",
                    activity_key=pat.activity_key,
                    suggested_duration_minutes=pat.suggested_duration_minutes,
                    current_duration_minutes=pat.matched_current_minutes,
                    can_apply=pat.can_apply_routine_update,
                    apply_target_type=pat.matched_target_type,
                    apply_target_id=pat.matched_target_id,
                    apply_target_label=pat.matched_target_label,
                )
            )
            continue

        # 3. Recurring meals & rest/relaxation routine insights
        if (
            pat.category in (ActivityCategory.MEALS, ActivityCategory.REST_RELAXATION)
            and pat.observation_count >= min_observations
            and pat.suggested_duration_minutes is not None
        ):
            if pat.mean_planned_minutes is not None and pat.mean_overrun_minutes is not None:
                if pat.mean_overrun_minutes >= 5.0:
                    headline = (
                        f"Your last {pat.observation_count} {pat.display_name.lower()} breaks "
                        f"averaged {_format_avg_minutes(pat.mean_actual_minutes)} compared with "
                        f"your planned {_format_avg_minutes(pat.mean_planned_minutes)}."
                    )
                    tone: Literal["green", "amber", "red", "blue", "neutral"] = "blue"
                elif pat.mean_overrun_minutes <= -5.0:
                    headline = (
                        f"Your last {pat.observation_count} {pat.display_name.lower()} breaks "
                        f"averaged {_format_avg_minutes(pat.mean_actual_minutes)}, finishing "
                        f"{_format_avg_minutes(abs(pat.mean_overrun_minutes))} under your planned time."
                    )
                    tone = "green"
                else:
                    headline = (
                        f"Your {pat.display_name.lower()} timing is closely aligned with your plan "
                        f"(mean {_format_avg_minutes(pat.mean_actual_minutes)})."
                    )
                    tone = "green"
                detail = (
                    f"Median actual duration: {_format_avg_minutes(pat.median_actual_minutes)} "
                    f"(average difference: {pat.mean_overrun_minutes:+.1f}m). "
                    f"Suggested planning duration: {pat.suggested_duration_minutes} minutes "
                    "(robust median rounded up to 5-minute intervals)."
                )
            else:
                headline = (
                    f"Your last {pat.observation_count} {pat.display_name.lower()} entries "
                    f"averaged {_format_avg_minutes(pat.mean_actual_minutes)}."
                )
                detail = (
                    f"Median actual duration: {_format_avg_minutes(pat.median_actual_minutes)} "
                    "(no planned durations recorded). Suggested planning duration: "
                    f"{pat.suggested_duration_minutes} minutes."
                )
                tone = "neutral"

            insights.append(
                BehaviorInsight(
                    id=f"insight_routine_{pat.activity_key}",
                    headline=headline,
                    detail=detail,
                    tone=tone,
                    insight_type="routine_overrun",
                    activity_key=pat.activity_key,
                    suggested_duration_minutes=pat.suggested_duration_minutes,
                    current_duration_minutes=pat.matched_current_minutes,
                    can_apply=pat.can_apply_routine_update,
                    apply_target_type=pat.matched_target_type,
                    apply_target_id=pat.matched_target_id,
                    apply_target_label=pat.matched_target_label,
                )
            )

    # 4. Weekly recorded study summary (strictly from Last 7 Days confirmed records)
    if week_summary.study_minutes > 0:
        study_count = sum(
            1
            for r in week_summary.records
            if r.category == ActivityCategory.ACADEMIC_STUDY
        )
        insights.append(
            BehaviorInsight(
                id="insight_weekly_study",
                headline=(
                    f"Your recorded study time this week is "
                    f"{_format_minutes_plain(week_summary.study_minutes)}."
                ),
                detail=(
                    f"Logged across {study_count} confirmed study session(s) in the last 7 days. "
                    "Only explicitly logged study sessions are counted."
                ),
                tone="green",
                insight_type="study_summary",
                can_apply=False,
            )
        )

    return insights


# ---------------------------------------------------------------------------
# Preview & Apply Routine Duration Suggestions (Zero Gemini Calls)
# ---------------------------------------------------------------------------


def _build_candidate_profile_for_suggestion(
    personal: PersonalProfileData,
    insight: BehaviorInsight,
    *,
    reference_time: datetime,
) -> tuple[PersonalProfileData, int, list[str]]:
    """Return `(candidate_profile, old_duration_minutes, commitment_conflict_descriptions)`."""
    if not insight.can_apply or insight.suggested_duration_minutes is None:
        raise ProfileValidationError(
            "This insight cannot be applied automatically to your routine."
        )
    if insight.insight_type == "entertainment_overrun":
        raise ProfileValidationError(
            "UniBalance never automatically increases entertainment allowances."
        )
    new_dur = int(insight.suggested_duration_minutes)
    if new_dur <= 0 or new_dur > 720:
        raise ProfileValidationError("Suggested duration is outside valid routine bounds.")

    ref_date = reference_time.astimezone(PKT_TZ).date()
    conflicts: list[str] = []

    if insight.apply_target_type == "daily_window":
        old_dur: Optional[int] = None
        new_windows: list[DailyWindow] = []
        updated_win: Optional[DailyWindow] = None
        for win in personal.profile.protected_windows:
            if win.id == insight.apply_target_id:
                if win.category == "sleep":
                    raise ProfileValidationError(
                        "Protected sleep windows cannot be modified by routine suggestions."
                    )
                if win.category == "meal" and new_dur < win.duration_minutes:
                    raise ProfileValidationError(
                        "UniBalance will not shorten protected meal windows automatically."
                    )
                old_dur = win.duration_minutes
                updated_win = win.model_copy(update={"duration_minutes": new_dur})
                new_windows.append(updated_win)
            else:
                new_windows.append(win)
        if old_dur is None or updated_win is None:
            raise ProfileValidationError(
                f"Target routine window '{insight.apply_target_id}' was not found."
            )

        # Check overlap between the updated routine window and effective commitments/weekly rules/sleep
        day_start = datetime.combine(ref_date, dt_time(0, 0), tzinfo=PKT_TZ)
        day_end = day_start + timedelta(days=1)
        win_start = day_start + timedelta(minutes=updated_win.start_minute_of_day)
        win_end = win_start + timedelta(minutes=updated_win.duration_minutes)
        effective_comms = build_effective_commitments(
            personal, reference_time=day_start, horizon_end=day_end
        )
        for comm in effective_comms:
            cs = comm.start_time.astimezone(PKT_TZ)
            ce = comm.end_time.astimezone(PKT_TZ)
            if win_start < ce and cs < win_end:
                conflicts.append(
                    f"Overlaps fixed commitment '{comm.title}' "
                    f"({cs.strftime('%I:%M %p').lstrip('0')}–{ce.strftime('%I:%M %p').lstrip('0')} PKT)."
                )
        tt_conflicts = validate_weekly_timetable_rules(
            personal.weekly_timetable, protected_windows=new_windows
        )
        for ttc in tt_conflicts:
            if ttc not in conflicts:
                conflicts.append(ttc)
        for other in personal.profile.protected_windows:
            if other.id == updated_win.id or other.category != "sleep":
                continue
            s_start = day_start + timedelta(minutes=other.start_minute_of_day)
            s_end = s_start + timedelta(minutes=other.duration_minutes)
            if win_start < s_end and s_start < win_end:
                conflicts.append("Overlaps protected night sleep window.")

        updated_profile = personal.profile.model_copy(
            update={"protected_windows": new_windows}
        )
        candidate = personal.model_copy(
            update={"profile": updated_profile, "updated_at": reference_time}
        )
        return (candidate, old_dur, conflicts)

    if insight.apply_target_type == "fixed_commitment":
        old_dur = None
        new_comms: list[FixedCommitment] = []
        updated_comm: Optional[FixedCommitment] = None
        for comm in personal.fixed_commitments:
            if comm.id == insight.apply_target_id:
                if comm.category == CommitmentCategory.SLEEP:
                    raise ProfileValidationError(
                        "Protected sleep commitments cannot be modified by routine suggestions."
                    )
                old_dur = comm.duration_minutes
                new_end = comm.start_time + timedelta(minutes=new_dur)
                updated_comm = comm.model_copy(update={"end_time": new_end})
                new_comms.append(updated_comm)
            else:
                new_comms.append(comm)
        if old_dur is None or updated_comm is None:
            raise ProfileValidationError(
                f"Target commitment '{insight.apply_target_id}' was not found."
            )

        us = updated_comm.start_time.astimezone(PKT_TZ)
        ue = updated_comm.end_time.astimezone(PKT_TZ)
        for other_c in personal.fixed_commitments:
            if other_c.id == updated_comm.id:
                continue
            os = other_c.start_time.astimezone(PKT_TZ)
            oe = other_c.end_time.astimezone(PKT_TZ)
            if us < oe and os < ue:
                conflicts.append(
                    f"Overlaps fixed commitment '{other_c.title}'."
                )

        candidate = personal.model_copy(
            update={"fixed_commitments": new_comms, "updated_at": reference_time}
        )
        return (candidate, old_dur, conflicts)

    raise ProfileValidationError("Unsupported routine update target.")


def preview_routine_duration_suggestion(
    personal: PersonalProfileData,
    insight: BehaviorInsight,
    *,
    reference_time: Optional[datetime] = None,
) -> RoutineUpdatePreview:
    """Preview scheduling consequences before applying an approved routine duration update.

    Checks protected sleep, fixed commitments, and academic deadline feasibility via
    `build_daily_plan` (zero Gemini calls).
    """
    ref = _normalize_pkt(reference_time)
    candidate, old_dur, conflicts = _build_candidate_profile_for_suggestion(
        personal, insight, reference_time=ref
    )
    before_plan: DailyPlanResult = build_daily_plan(personal, reference_time=ref)
    after_plan: DailyPlanResult = build_daily_plan(candidate, reference_time=ref)

    sleep_ok = (
        not any("sleep" in c.lower() for c in conflicts)
        and candidate.profile.min_sleep_minutes >= personal.profile.min_sleep_minutes
    )
    commitments_ok = len(conflicts) == 0
    deadlines_ok = after_plan.total_unfinished_minutes == 0

    before_missed = {o.task_id for o in before_plan.task_outcomes if not o.meets_deadline}
    newly_at_risk = [
        o.title
        for o in after_plan.task_outcomes
        if (not o.meets_deadline and o.task_id not in before_missed)
    ]

    delta_dur = int(insight.suggested_duration_minutes or old_dur) - old_dur
    prod_delta = (
        after_plan.remaining_productive_minutes - before_plan.remaining_productive_minutes
    )
    safe = sleep_ok and commitments_ok and deadlines_ok

    if safe:
        summary_msg = (
            f"Updating {insight.apply_target_label or 'routine'} from {old_dur}m to "
            f"{insight.suggested_duration_minutes}m ({delta_dur:+d}m) preserves protected sleep, "
            "has no commitment conflicts, and keeps all academic deadlines feasible."
        )
    else:
        issues: list[str] = []
        if not sleep_ok:
            issues.append("overlaps protected sleep")
        if not commitments_ok:
            issues.append(f"conflicts with {len(conflicts)} fixed commitment(s)")
        if not deadlines_ok:
            issues.append(
                f"leaves {_format_minutes_plain(after_plan.total_unfinished_minutes)} of "
                "academic work unfinished before bedtime"
            )
        summary_msg = (
            f"Caution: updating {insight.apply_target_label or 'routine'} from {old_dur}m to "
            f"{insight.suggested_duration_minutes}m " + " and ".join(issues) + "."
        )

    assert insight.apply_target_type is not None
    assert insight.apply_target_id is not None
    assert insight.suggested_duration_minutes is not None
    return RoutineUpdatePreview(
        insight_id=insight.id,
        target_type=insight.apply_target_type,
        target_id=insight.apply_target_id,
        target_label=insight.apply_target_label or insight.apply_target_id,
        current_duration_minutes=old_dur,
        suggested_duration_minutes=int(insight.suggested_duration_minutes),
        duration_delta_minutes=delta_dur,
        sleep_preserved=sleep_ok,
        commitments_conflict_free=commitments_ok,
        commitment_conflicts=conflicts,
        deadlines_still_feasible=deadlines_ok,
        productive_minutes_before=before_plan.remaining_productive_minutes,
        productive_minutes_after=after_plan.remaining_productive_minutes,
        productive_delta_minutes=prod_delta,
        unfinished_minutes_before=before_plan.total_unfinished_minutes,
        unfinished_minutes_after=after_plan.total_unfinished_minutes,
        newly_at_risk_tasks=newly_at_risk,
        safe_to_apply=safe,
        summary_message=summary_msg,
    )


def apply_routine_duration_suggestion(
    personal: PersonalProfileData,
    insight: BehaviorInsight,
    *,
    reference_time: Optional[datetime] = None,
) -> tuple[PersonalProfileData, RoutineUpdatePreview]:
    """Apply an explicitly confirmed routine duration suggestion and return `(updated_personal, preview)`.

    Refuses entertainment allowance inflation and protected sleep/meal reductions.
    """
    ref = _normalize_pkt(reference_time)
    preview = preview_routine_duration_suggestion(
        personal, insight, reference_time=ref
    )
    if not preview.sleep_preserved:
        raise ProfileValidationError(
            "Cannot apply suggestion because it would overlap protected sleep."
        )
    candidate, _, _ = _build_candidate_profile_for_suggestion(
        personal, insight, reference_time=ref
    )
    return (candidate, preview)


# ---------------------------------------------------------------------------
# Isolated Synthetic Behavioral Learning Demonstration (Zero Contamination)
# ---------------------------------------------------------------------------


def build_behavior_learning_demo(
    *,
    anchor_date: Optional[date] = None,
) -> tuple[PersonalProfileData, datetime]:
    """Build an isolated synthetic student profile with realistic multi-day activity history.

    Guarantees:
    - Uses `BEHAVIOR_DEMO_PROFILE_ID` (NEVER `CUSTOM_PROFILE_ID`), so browser storage and
      personal profiles are completely isolated.
    - Five Lunch observations: 45, 50, 55, 50, 60 min vs 30 min planned ->
      exact mean = 52.0m, median = 50.0m, avg overrun = +22.0m, suggested = 50m.
    - Three Gaming observations: 60, 65, 70 min vs 30 min planned ->
      exact mean = 65.0m, median = 65.0m, avg overrun = +35.0m (no allowance inflation!).
    - Three Commute observations: 38, 40, 42 min vs 30 min planned ->
      exact mean = 40.0m, median = 40.0m, avg overrun = +10.0m, suggested = 40m.
    - Three study observations across the last 7 days totaling 270 min (4h 30m) across
      distinct coursework subjects (kept strictly separated).
    """
    ref_day = anchor_date or datetime.now(PKT_TZ).date()
    sim_ref = datetime.combine(ref_day, dt_time(12, 30), tzinfo=PKT_TZ)

    profile = StudentProfile(
        id=BEHAVIOR_DEMO_PROFILE_ID,
        name="Saad (Behavior Learning Demo)",
        city="Lahore",
        student_type="hostel_student",
        university_year="BS Computer Science — 5th Semester",
        bio="Synthetic demo showing transparent deterministic learning from logged routines.",
        monthly_allowance_pkr=18000,
        default_daily_essential_pkr=550,
        min_sleep_minutes=420,
        protected_windows=[
            DailyWindow(
                id="sleep_demo_bl",
                label="Night Sleep",
                category="sleep",
                start_minute_of_day=23 * 60 + 30,
                duration_minutes=420,
            ),
            DailyWindow(
                id="meal_lunch",
                label="Lunch",
                category="meal",
                start_minute_of_day=13 * 60,
                duration_minutes=30,
            ),
            DailyWindow(
                id="meal_dinner",
                label="Dinner",
                category="meal",
                start_minute_of_day=20 * 60 + 30,
                duration_minutes=40,
            ),
        ],
        min_study_block_minutes=30,
    )

    fin_state = FinancialState(
        current_balance_pkr=5200,
        days_until_allowance=7,
        essential_daily_expense_pkr=550,
        reserved_upcoming_payments_pkr=300,
    )

    tasks = [
        AcademicTask(
            id="task_demo_bl_prog",
            title="Programming Assignment",
            course="CS-214",
            total_duration_minutes=150,
            completed_minutes=0,
            deadline=datetime.combine(ref_day, dt_time(22, 30), tzinfo=PKT_TZ),
            mandatory=True,
            splittable=True,
            min_chunk_minutes=30,
            priority=1,
        ),
        AcademicTask(
            id="task_demo_bl_quiz",
            title="Database Systems Quiz Prep",
            course="CS-220",
            total_duration_minutes=90,
            completed_minutes=0,
            deadline=datetime.combine(ref_day + timedelta(days=1), dt_time(10, 0), tzinfo=PKT_TZ),
            mandatory=True,
            splittable=True,
            min_chunk_minutes=30,
            priority=2,
        ),
    ]

    commitments = [
        FixedCommitment(
            id="comm_demo_bl_class",
            title="Afternoon Lab Class",
            category=CommitmentCategory.CLASS,
            start_time=datetime.combine(ref_day, dt_time(14, 30), tzinfo=PKT_TZ),
            end_time=datetime.combine(ref_day, dt_time(16, 0), tzinfo=PKT_TZ),
            is_protected=True,
        ),
        FixedCommitment(
            id="comm_demo_bl_commute",
            title="University Commute",
            category=CommitmentCategory.COMMUTE,
            start_time=datetime.combine(ref_day, dt_time(16, 0), tzinfo=PKT_TZ),
            end_time=datetime.combine(ref_day, dt_time(16, 30), tzinfo=PKT_TZ),
            is_protected=True,
        ),
    ]

    history: list[ActivityRecord] = []

    # 1) Five Lunch observations: 45, 50, 55, 50, 60 min (planned 30m each)
    #    Mean = 52.0m, Median = 50.0m, Avg overrun = +22.0m, Suggested = 50m
    lunch_actuals = [45, 50, 55, 50, 60]
    for idx, actual in enumerate(lunch_actuals):
        day_offset = 4 - idx  # oldest (4 days ago) -> today (0 days ago)
        d = ref_day - timedelta(days=day_offset)
        history.append(
            ActivityRecord(
                id=f"demo_bl_lunch_{idx + 1}",
                activity_name="Lunch",
                category=ActivityCategory.MEALS,
                activity_date=d,
                planned_duration_minutes=30,
                actual_duration_minutes=actual,
                notes="Synthetic hostel mess lunch observation.",
                input_source=ActivityInputSource.DEMO,
                created_at=datetime.combine(d, dt_time(14, 5), tzinfo=PKT_TZ),
            )
        )

    # 2) Three Gaming observations: 60, 65, 70 min (planned 30m each)
    #    Mean = 65.0m, Median = 65.0m, Avg overrun = +35.0m (no allowance inflation!)
    gaming_actuals = [60, 65, 70]
    for idx, actual in enumerate(gaming_actuals):
        day_offset = 2 - idx
        d = ref_day - timedelta(days=day_offset)
        history.append(
            ActivityRecord(
                id=f"demo_bl_gaming_{idx + 1}",
                activity_name="Gaming",
                category=ActivityCategory.GAMING,
                activity_date=d,
                planned_duration_minutes=30,
                actual_duration_minutes=actual,
                notes="Synthetic evening gaming overrun observation.",
                input_source=ActivityInputSource.DEMO,
                created_at=datetime.combine(d, dt_time(20, 0), tzinfo=PKT_TZ),
            )
        )

    # 3) Three Commute observations: 38, 40, 42 min (planned 30m each)
    #    Mean = 40.0m, Median = 40.0m, Avg overrun = +10.0m, Suggested = 40m
    commute_actuals = [38, 40, 42]
    for idx, actual in enumerate(commute_actuals):
        day_offset = 3 - idx
        d = ref_day - timedelta(days=day_offset)
        history.append(
            ActivityRecord(
                id=f"demo_bl_commute_{idx + 1}",
                activity_name="University Commute",
                category=ActivityCategory.TRANSPORTATION,
                activity_date=d,
                planned_duration_minutes=30,
                actual_duration_minutes=actual,
                notes="Synthetic campus shuttle commute observation.",
                input_source=ActivityInputSource.DEMO,
                created_at=datetime.combine(d, dt_time(16, 45), tzinfo=PKT_TZ),
            )
        )

    # 4) Three study sessions totaling 270 min (4h 30m) across distinct coursework subjects
    study_specs = [
        ("demo_bl_study_1", "Programming Assignment", 105, 90, 3),
        ("demo_bl_study_2", "Database Systems Lab", 90, 90, 1),
        ("demo_bl_study_3", "Algorithms Practice", 75, None, 0),
    ]
    for sid, sname, sactual, splanned, day_offset in study_specs:
        d = ref_day - timedelta(days=day_offset)
        history.append(
            ActivityRecord(
                id=sid,
                activity_name=sname,
                category=ActivityCategory.ACADEMIC_STUDY,
                activity_date=d,
                planned_duration_minutes=splanned,
                actual_duration_minutes=sactual,
                notes="Synthetic study session.",
                input_source=ActivityInputSource.DEMO,
                created_at=datetime.combine(d, dt_time(11, 30), tzinfo=PKT_TZ),
            )
        )

    personal_demo = PersonalProfileData(
        profile=profile,
        financial_state=fin_state,
        tasks=tasks,
        fixed_commitments=commitments,
        activity_history=history,
        bedtime_minute_of_day=23 * 60 + 30,
        wake_minute_of_day=6 * 60 + 30,
        created_at=sim_ref,
        updated_at=sim_ref,
    )
    return (personal_demo, sim_ref)
