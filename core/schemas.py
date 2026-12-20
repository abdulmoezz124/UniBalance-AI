"""Pydantic v2 data models for the UniBalance AI deterministic decision engine.

All datetimes are normalized to timezone-aware Asia/Karachi (PKT) datetimes.
All durations are integer minutes and all monetary amounts are integer PKR.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from enum import Enum
from typing import Annotated, Any, Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

PKT_TZ = ZoneInfo("Asia/Karachi")


def _validate_pkt_datetime(value: datetime) -> datetime:
    """Require a timezone-aware datetime and normalize it to Asia/Karachi."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("Datetime must be timezone-aware (Asia/Karachi expected).")
    return value.astimezone(PKT_TZ)


def _validate_non_empty_id(value: str) -> str:
    """Ensure identifiers are non-empty and trimmed."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Identifier must be a non-empty string.")
    return cleaned


AwarePKTDatetime = Annotated[datetime, AfterValidator(_validate_pkt_datetime)]
StableId = Annotated[str, AfterValidator(_validate_non_empty_id)]


def _exact_positive_minutes(start: datetime, end: datetime, field_label: str) -> int:
    """Return integer minutes between start and end, enforcing positive whole minutes."""
    delta_seconds = (end - start).total_seconds()
    if delta_seconds <= 0:
        raise ValueError(f"{field_label}: end_time must be strictly after start_time.")
    if delta_seconds % 60 != 0:
        raise ValueError(
            f"{field_label}: duration must be an exact whole number of minutes."
        )
    return int(delta_seconds // 60)


class AssumptionSource(str, Enum):
    """Origin of an assumption used in calculations."""

    PROFILE = "profile"
    USER = "user"
    AI_ESTIMATE = "ai_estimate"
    CALCULATED = "calculated"


class BlockType(str, Enum):
    """Type of block placed on a student's timeline."""

    ACADEMIC_TASK = "academic_task"
    FIXED_COMMITMENT = "fixed_commitment"
    SLEEP = "sleep"
    MEAL = "meal"
    BREAK = "break"
    DECISION_OPTION = "decision_option"


class CommitmentCategory(str, Enum):
    """Category for fixed student commitments."""

    CLASS = "class"
    COMMUTE = "commute"
    FREELANCE = "freelance"
    FAMILY = "family"
    PERSONAL = "personal"
    SLEEP = "sleep"
    MEAL = "meal"
    BREAK = "break"
    OTHER = "other"


class VerificationStatus(str, Enum):
    """Outcome of independent deterministic verification."""

    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    NEEDS_INPUT = "NEEDS_INPUT"


class DeadlineRisk(str, Enum):
    """Deadline risk level derived from remaining slack before deadlines."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"
    IMPOSSIBLE = "impossible"


WEEKDAY_NAMES: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
WEEKDAY_FULL_NAMES: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


class WeeklyTimetableRule(BaseModel):
    """Compact recurring weekly class or commute rule (expanded on demand, never persisted as copies).

    Weekdays follow Python's `date.weekday()` convention: 0=Monday .. 6=Sunday.
    Start and end times are same-day integer minutes in Asia/Karachi (0..1439, start < end).
    """

    model_config = ConfigDict(extra="forbid")

    id: StableId
    label: str = Field(min_length=1, max_length=120)
    category: Literal["class", "commute"] = "class"
    weekdays: list[int] = Field(min_length=1)
    start_minute_of_day: int = Field(ge=0, lt=1440)
    end_minute_of_day: int = Field(gt=0, lt=1440)

    @field_validator("label")
    @classmethod
    def _clean_label(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Timetable label must not be empty.")
        return cleaned

    @field_validator("weekdays")
    @classmethod
    def _validate_weekdays(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("Select at least one weekday (Mon–Sun).")
        normalized: set[int] = set()
        for day in value:
            if isinstance(day, bool) or not isinstance(day, int) or day < 0 or day > 6:
                raise ValueError("Weekdays must be integers from 0 (Mon) to 6 (Sun).")
            normalized.add(day)
        return sorted(normalized)

    @model_validator(mode="after")
    def _validate_same_day_order(self) -> WeeklyTimetableRule:
        if self.end_minute_of_day <= self.start_minute_of_day:
            raise ValueError(
                "Timetable end time must be strictly after start time on the same day."
            )
        return self

    @property
    def duration_minutes(self) -> int:
        return self.end_minute_of_day - self.start_minute_of_day


class DailyWindow(BaseModel):
    """Recurring daily protected window (sleep, meal, or break).

    Uses start_minute_of_day (0..1439) plus duration_minutes so overnight
    windows (e.g., 23:30 for 420 minutes -> 06:30 next day) are unambiguous.
    """

    model_config = ConfigDict(extra="forbid")

    id: StableId
    label: str = Field(min_length=1)
    category: Literal["sleep", "meal", "break"]
    start_minute_of_day: int = Field(ge=0, lt=1440)
    duration_minutes: int = Field(gt=0, le=720)


class StudentProfile(BaseModel):
    """Anonymized profile capturing a student's baseline routine and constraints."""

    model_config = ConfigDict(extra="forbid")

    id: StableId
    name: str = Field(min_length=1)
    city: str = Field(min_length=1)
    student_type: str = Field(min_length=1)
    university_year: str = Field(default="")
    bio: str = Field(default="")
    monthly_allowance_pkr: int = Field(ge=0)
    default_daily_essential_pkr: int = Field(ge=0)
    min_sleep_minutes: int = Field(default=420, ge=240, le=720)
    protected_windows: list[DailyWindow] = Field(default_factory=list)
    min_study_block_minutes: int = Field(default=30, ge=1, le=240)

    @model_validator(mode="after")
    def _validate_unique_windows(self) -> StudentProfile:
        ids = [w.id for w in self.protected_windows]
        if len(ids) != len(set(ids)):
            raise ValueError("protected_windows must have unique IDs.")
        return self


class AcademicTask(BaseModel):
    """An academic assignment, exam prep, or coursework deadline.

    Overdue tasks (deadline <= reference_time) are intentionally permitted so
    conflict reporting can surface them honestly rather than dropping them.
    """

    model_config = ConfigDict(extra="forbid")

    id: StableId
    title: str = Field(min_length=1)
    course: str = Field(default="")
    total_duration_minutes: int = Field(gt=0)
    completed_minutes: int = Field(default=0, ge=0)
    deadline: AwarePKTDatetime
    mandatory: bool = Field(default=True)
    splittable: bool = Field(default=True)
    min_chunk_minutes: int = Field(default=30, ge=1)
    priority: int = Field(default=1, ge=1, le=5)

    @model_validator(mode="after")
    def _validate_completion_and_chunks(self) -> AcademicTask:
        if self.completed_minutes > self.total_duration_minutes:
            raise ValueError(
                "completed_minutes cannot exceed total_duration_minutes."
            )
        return self

    @property
    def remaining_minutes(self) -> int:
        """Unfinished workload in integer minutes."""
        return self.total_duration_minutes - self.completed_minutes


class FixedCommitment(BaseModel):
    """Non-negotiable scheduled block such as a class, commute, or freelance call."""

    model_config = ConfigDict(extra="forbid")

    id: StableId
    title: str = Field(min_length=1)
    category: CommitmentCategory = Field(default=CommitmentCategory.OTHER)
    start_time: AwarePKTDatetime
    end_time: AwarePKTDatetime
    is_protected: bool = Field(default=True)

    @model_validator(mode="after")
    def _validate_times(self) -> FixedCommitment:
        _exact_positive_minutes(self.start_time, self.end_time, f"FixedCommitment({self.id})")
        return self

    @property
    def duration_minutes(self) -> int:
        return int((self.end_time - self.start_time).total_seconds() // 60)


class FinancialState(BaseModel):
    """Student's current financial snapshot in integer PKR."""

    model_config = ConfigDict(extra="forbid")

    current_balance_pkr: int = Field(ge=0)
    days_until_allowance: int = Field(ge=0)
    essential_daily_expense_pkr: int = Field(ge=0)
    reserved_upcoming_payments_pkr: int = Field(default=0, ge=0)
    safety_buffer_pkr: int = Field(default=0, ge=0)


class Assumption(BaseModel):
    """Editable assumption with explicit provenance and concise justification."""

    model_config = ConfigDict(extra="forbid")

    id: StableId
    key: str = Field(min_length=1)
    label: str = Field(min_length=1)
    value: int | float | str | bool
    unit: str = Field(default="")
    source: AssumptionSource
    justification: str = Field(min_length=1)
    requires_confirmation: bool = Field(default=False)
    editable: bool = Field(default=True)


class DecisionOption(BaseModel):
    """Candidate action being compared in a decision scenario."""

    model_config = ConfigDict(extra="forbid")

    id: StableId
    title: str = Field(min_length=1)
    description: str = Field(default="")
    cost_pkr: int = Field(default=0, ge=0)
    duration_minutes: int = Field(default=0, ge=0)
    start_time: Optional[AwarePKTDatetime] = None
    end_time: Optional[AwarePKTDatetime] = None
    is_postponement: bool = Field(default=False)
    source: AssumptionSource = Field(default=AssumptionSource.USER)

    @model_validator(mode="after")
    def _validate_window(self) -> DecisionOption:
        if self.end_time is not None and self.start_time is None:
            raise ValueError("end_time cannot be set without start_time.")
        if self.start_time is not None and self.end_time is not None:
            computed = _exact_positive_minutes(
                self.start_time, self.end_time, f"DecisionOption({self.id})"
            )
            if self.duration_minutes == 0:
                self.duration_minutes = computed
            elif self.duration_minutes != computed:
                raise ValueError(
                    f"DecisionOption({self.id}): duration_minutes ({self.duration_minutes}) "
                    f"does not match end_time - start_time ({computed} minutes)."
                )
        elif self.start_time is not None and self.duration_minutes > 0:
            self.end_time = self.start_time + timedelta(minutes=self.duration_minutes)
        elif self.start_time is not None and self.duration_minutes == 0:
            raise ValueError(
                f"DecisionOption({self.id}): start_time set with zero duration_minutes."
            )
        return self


class DecisionScenario(BaseModel):
    """Complete self-contained input for deterministic evaluation."""

    model_config = ConfigDict(extra="forbid")

    id: StableId
    title: str = Field(min_length=1)
    description: str = Field(default="")
    reference_time: AwarePKTDatetime
    profile: StudentProfile
    financial_state: FinancialState
    tasks: list[AcademicTask] = Field(default_factory=list)
    fixed_commitments: list[FixedCommitment] = Field(default_factory=list)
    options: list[DecisionOption] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_collections(self) -> DecisionScenario:
        for field_name, items in (
            ("tasks", self.tasks),
            ("fixed_commitments", self.fixed_commitments),
            ("options", self.options),
            ("assumptions", self.assumptions),
        ):
            ids = [item.id for item in items]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{field_name} must contain unique IDs.")
        return self


class ScheduleBlock(BaseModel):
    """A concrete scheduled or blocked interval on the student's timeline."""

    model_config = ConfigDict(extra="forbid")

    id: StableId
    title: str = Field(min_length=1)
    block_type: BlockType
    start_time: AwarePKTDatetime
    end_time: AwarePKTDatetime
    duration_minutes: int = Field(gt=0)
    source_id: Optional[str] = None
    is_protected: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_duration(self) -> ScheduleBlock:
        computed = _exact_positive_minutes(
            self.start_time, self.end_time, f"ScheduleBlock({self.id})"
        )
        if self.duration_minutes != computed:
            raise ValueError(
                f"ScheduleBlock({self.id}): duration_minutes ({self.duration_minutes}) "
                f"does not match end_time - start_time ({computed} minutes)."
            )
        return self


class FinancialForecast(BaseModel):
    """Deterministic financial survival calculation in integer PKR."""

    model_config = ConfigDict(extra="forbid")

    current_balance_pkr: int = Field(ge=0)
    days_until_allowance: int = Field(ge=0)
    essential_daily_expense_pkr: int = Field(ge=0)
    total_essential_expenses_pkr: int = Field(ge=0)
    reserved_upcoming_payments_pkr: int = Field(ge=0)
    proposed_optional_spending_pkr: int = Field(ge=0)
    safety_buffer_pkr: int = Field(default=0, ge=0)
    projected_remaining_balance_pkr: int
    surplus_pkr: int = Field(ge=0)
    shortfall_pkr: int = Field(ge=0)
    daily_affordable_spending_pkr: int = Field(ge=0)
    estimated_runway_days: Optional[int] = Field(default=None, ge=0)
    runway_note: str = Field(default="")
    is_feasible: bool


class TaskScheduleOutcome(BaseModel):
    """Per-task scheduling metrics."""

    model_config = ConfigDict(extra="forbid")

    task_id: StableId
    title: str
    deadline: AwarePKTDatetime
    mandatory: bool
    required_minutes: int = Field(ge=0)
    scheduled_minutes: int = Field(ge=0)
    unfinished_minutes: int = Field(ge=0)
    is_overdue_at_reference: bool
    meets_deadline: bool
    slack_minutes: int
    completion_time: Optional[AwarePKTDatetime] = None


class VerificationCheck(BaseModel):
    """Result of one independent verification rule."""

    model_config = ConfigDict(extra="forbid")

    check_name: str = Field(min_length=1)
    passed: bool
    severity: Literal["info", "warning", "error"]
    message: str = Field(min_length=1)
    expected: Optional[Any] = None
    proposed: Optional[Any] = None


class AuditEntry(BaseModel):
    """Structured audit log entry suitable for a visible Verification Audit Log."""

    model_config = ConfigDict(extra="forbid")

    timestamp: AwarePKTDatetime
    stage: str = Field(min_length=1)
    option_id: Optional[str] = None
    status: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Structured result returned by the independent verification engine."""

    model_config = ConfigDict(extra="forbid")

    status: VerificationStatus
    option_id: Optional[str] = None
    checks: list[VerificationCheck] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    discrepancies: list[dict[str, Any]] = Field(default_factory=list)
    corrective_suggestions: list[str] = Field(default_factory=list)
    audit_entries: list[AuditEntry] = Field(default_factory=list)


class ProposedPlan(BaseModel):
    """An externally proposed (e.g., AI-proposed) plan submitted for verification.

    Allows intentionally untrusted claimed totals and feasibility labels so
    core/verifier.py can independently recompute and reject discrepancies.
    """

    model_config = ConfigDict(extra="forbid")

    option_id: StableId
    schedule_blocks: list[ScheduleBlock] = Field(default_factory=list)
    proposed_cost_pkr: Optional[int] = None
    proposed_duration_minutes: Optional[int] = None
    claimed_academic_feasible: Optional[bool] = None
    claimed_financial_feasible: Optional[bool] = None
    claimed_overall_feasible: Optional[bool] = None
    claimed_projected_balance_pkr: Optional[int] = None
    claimed_shortfall_pkr: Optional[int] = None
    claimed_surplus_pkr: Optional[int] = None
    claimed_total_scheduled_minutes: Optional[int] = None
    claimed_remaining_free_minutes: Optional[int] = None


class OptionEvaluation(BaseModel):
    """Complete deterministic evaluation and verification for one decision option."""

    model_config = ConfigDict(extra="forbid")

    option: DecisionOption
    academic_feasible: bool
    financial_feasible: bool
    overall_feasible: bool
    deadline_risk: DeadlineRisk
    remaining_free_minutes: int = Field(ge=0)
    total_unfinished_minutes: int = Field(ge=0)
    opportunity_cost_minutes: int = Field(ge=0)
    opportunity_cost_pkr: int = Field(ge=0)
    schedule_blocks: list[ScheduleBlock] = Field(default_factory=list)
    task_outcomes: list[TaskScheduleOutcome] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    minimum_changes_needed: list[str] = Field(default_factory=list)
    financial_forecast: FinancialForecast
    verification: VerificationResult


class ActivityCategory(str, Enum):
    """Supported categories for confirmed student activity history."""

    ACADEMIC_STUDY = "academic_study"
    UNIVERSITY_CLASSES = "university_classes"
    TRANSPORTATION = "transportation"
    MEALS = "meals"
    REST_RELAXATION = "rest_relaxation"
    GAMING = "gaming"
    SOCIAL_ACTIVITIES = "social_activities"
    OTHER = "other"


ACTIVITY_CATEGORY_LABELS: dict[ActivityCategory, str] = {
    ActivityCategory.ACADEMIC_STUDY: "Academic study",
    ActivityCategory.UNIVERSITY_CLASSES: "University classes",
    ActivityCategory.TRANSPORTATION: "Transportation",
    ActivityCategory.MEALS: "Meals",
    ActivityCategory.REST_RELAXATION: "Rest and relaxation",
    ActivityCategory.GAMING: "Gaming",
    ActivityCategory.SOCIAL_ACTIVITIES: "Social activities",
    ActivityCategory.OTHER: "Other",
}


class ActivityInputSource(str, Enum):
    """Origin of a recorded activity entry."""

    MANUAL = "manual"
    SCHEDULED_PREFILL = "scheduled_prefill"
    VOICE_CONFIRMED = "voice_confirmed"
    DEMO = "demo"


class ActivityRecord(BaseModel):
    """One student-confirmed historical activity record in Asia/Karachi time."""

    model_config = ConfigDict(extra="forbid")

    id: StableId
    activity_name: str = Field(min_length=1, max_length=120)
    category: ActivityCategory
    activity_date: date
    start_time: Optional[AwarePKTDatetime] = None
    end_time: Optional[AwarePKTDatetime] = None
    planned_duration_minutes: Optional[int] = Field(default=None, gt=0, le=1440)
    actual_duration_minutes: int = Field(gt=0, le=1440)
    linked_task_id: Optional[str] = None
    notes: str = Field(default="", max_length=400)
    input_source: ActivityInputSource = Field(default=ActivityInputSource.MANUAL)
    created_at: AwarePKTDatetime
    submission_token: Optional[str] = Field(default=None, max_length=80)

    @field_validator("activity_name")
    @classmethod
    def _validate_activity_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Activity name must not be empty.")
        return cleaned

    @field_validator("notes")
    @classmethod
    def _clean_notes(cls, value: str) -> str:
        return value.strip()

    @field_validator("linked_task_id", "submission_token")
    @classmethod
    def _clean_optional_str(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_timestamps(self) -> ActivityRecord:
        if self.start_time is not None and self.end_time is not None:
            _exact_positive_minutes(self.start_time, self.end_time, "ActivityRecord")
        elif (self.start_time is None) != (self.end_time is None):
            raise ValueError(
                "ActivityRecord: provide both start_time and end_time, or leave both empty."
            )
        return self


class TransactionType(str, Enum):
    """Supported types for validated student financial transaction history."""

    EXPENSE = "expense"
    INCOME = "income"
    BALANCE_ADJUSTMENT = "balance_adjustment"


class TransactionCategory(str, Enum):
    """Supported categories for student financial transaction records."""

    FOOD = "food"
    TRANSPORT = "transport"
    ACADEMICS = "academics"
    BILLS_DUES = "bills_dues"
    ENTERTAINMENT = "entertainment"
    ALLOWANCE = "allowance"
    BALANCE_CORRECTION = "balance_correction"
    OTHER = "other"


TRANSACTION_CATEGORY_LABELS: dict[TransactionCategory, str] = {
    TransactionCategory.FOOD: "Food",
    TransactionCategory.TRANSPORT: "Transport",
    TransactionCategory.ACADEMICS: "Academics",
    TransactionCategory.BILLS_DUES: "Bills & Dues",
    TransactionCategory.ENTERTAINMENT: "Entertainment",
    TransactionCategory.ALLOWANCE: "Allowance / Income",
    TransactionCategory.BALANCE_CORRECTION: "Balance Correction",
    TransactionCategory.OTHER: "Other",
}


class TransactionRecord(BaseModel):
    """One validated student financial transaction or explicit balance correction (PKR)."""

    model_config = ConfigDict(extra="forbid")

    id: StableId
    transaction_date: date
    transaction_type: TransactionType
    category: TransactionCategory
    amount_pkr: int = Field(gt=0, le=10_000_000)
    balance_delta_pkr: int
    resulting_balance_pkr: int = Field(ge=0, le=100_000_000)
    description: str = Field(min_length=1, max_length=160)
    created_at: AwarePKTDatetime
    command_id: Optional[str] = Field(default=None, max_length=80)

    @field_validator("description")
    @classmethod
    def _clean_description(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Transaction description must not be empty.")
        return cleaned

    @field_validator("command_id")
    @classmethod
    def _clean_command_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_delta_sign(self) -> TransactionRecord:
        if self.transaction_type == TransactionType.EXPENSE:
            if self.balance_delta_pkr != -self.amount_pkr:
                raise ValueError(
                    "Expense transaction balance_delta_pkr must equal -amount_pkr."
                )
        elif self.transaction_type == TransactionType.INCOME:
            if self.balance_delta_pkr != self.amount_pkr:
                raise ValueError(
                    "Income transaction balance_delta_pkr must equal +amount_pkr."
                )
        elif self.transaction_type == TransactionType.BALANCE_ADJUSTMENT:
            if self.balance_delta_pkr == 0 or abs(self.balance_delta_pkr) != self.amount_pkr:
                raise ValueError(
                    "Balance adjustment must have a non-zero balance_delta_pkr matching amount_pkr."
                )
        return self


class DecisionResult(BaseModel):
    """Top-level deterministic output comparing all alternatives in a scenario."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: StableId
    reference_time: AwarePKTDatetime
    recommended_option_id: Optional[str] = None
    has_feasible_option: bool
    option_evaluations: list[OptionEvaluation] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    fallback_evaluation: Optional[OptionEvaluation] = None
    audit_log: list[AuditEntry] = Field(default_factory=list)
    summary: str = Field(default="")

    @field_validator("option_evaluations")
    @classmethod
    def _ensure_unique_option_ids(
        cls, evaluations: list[OptionEvaluation]
    ) -> list[OptionEvaluation]:
        ids = [ev.option.id for ev in evaluations]
        if len(ids) != len(set(ids)):
            raise ValueError("option_evaluations must not contain duplicate option IDs.")
        return evaluations
