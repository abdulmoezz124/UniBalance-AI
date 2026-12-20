"""Deterministic daily planner, Eisenhower Priority Matrix, adaptive day replanning, and Hostel Evening demo.

All calculations run locally in pure Python reusing `core.engine` and `core.schemas`
with ZERO Gemini API calls and ZERO hardcoded scheduling/financial results.
"""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.engine import (
    expand_protected_windows,
    forecast_finances,
    schedule_tasks,
    subtract_intervals,
)
from core.profiles import PersonalProfileData, build_custom_profile
from core.schemas import (
    AcademicTask,
    BlockType,
    CommitmentCategory,
    DailyWindow,
    FinancialForecast,
    FinancialState,
    FixedCommitment,
    PKT_TZ,
    ScheduleBlock,
    StudentProfile,
    TaskScheduleOutcome,
)
from core.timetable import build_effective_commitments

HOSTEL_DEMO_ID = "demo_hostel_evening"
HOSTEL_DEMO_PROFILE_ID = "profile_demo_hostel_evening"


class EisenhowerQuadrant(str, Enum):
    """Four-quadrant Eisenhower Priority Matrix classification."""

    DO_NOW = "do_now"  # Important + Urgent
    SCHEDULE = "schedule"  # Important + Not Urgent
    DELEGATE_OR_MINIMIZE = "delegate_or_minimize"  # Not Important + Urgent
    DEFER = "defer"  # Not Important + Not Urgent


QUADRANT_METADATA: dict[EisenhowerQuadrant, dict[str, str]] = {
    EisenhowerQuadrant.DO_NOW: {
        "title": "Do Now",
        "subtitle": "Important & Urgent",
        "tone": "red",
        "guidance": "Start immediately — deadline or slack is tight.",
    },
    EisenhowerQuadrant.SCHEDULE: {
        "title": "Schedule",
        "subtitle": "Important & Not Urgent",
        "tone": "green",
        "guidance": "Protect focused blocks before urgency builds.",
    },
    EisenhowerQuadrant.DELEGATE_OR_MINIMIZE: {
        "title": "Delegate or Minimize",
        "subtitle": "Not Important & Urgent",
        "tone": "amber",
        "guidance": "Trim scope or keep brief; never drop mandatory coursework.",
    },
    EisenhowerQuadrant.DEFER: {
        "title": "Defer",
        "subtitle": "Not Important & Not Urgent",
        "tone": "neutral",
        "guidance": "Save for open buffer time after mandatory work finishes.",
    },
}


class MatrixTaskItem(BaseModel):
    """Single task classified into an Eisenhower quadrant with transparent reasoning."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    title: str
    quadrant: EisenhowerQuadrant
    remaining_minutes: int = Field(ge=0)
    deadline: datetime
    priority: int = Field(ge=1, le=5)
    mandatory: bool
    is_overdue: bool = False
    meets_deadline: bool = True
    unfinished_minutes: int = Field(default=0, ge=0)
    slack_minutes: int = 0
    reason: str


class PriorityMatrixResult(BaseModel):
    """Complete four-quadrant classification plus completed task tracking."""

    model_config = ConfigDict(extra="forbid")

    do_now: list[MatrixTaskItem] = Field(default_factory=list)
    schedule: list[MatrixTaskItem] = Field(default_factory=list)
    delegate_or_minimize: list[MatrixTaskItem] = Field(default_factory=list)
    defer: list[MatrixTaskItem] = Field(default_factory=list)
    completed_titles: list[str] = Field(default_factory=list)
    overdue_count: int = Field(default=0, ge=0)
    infeasible_or_overdue_count: int = Field(default=0, ge=0)
    tight_margin_count: int = Field(default=0, ge=0)
    at_risk_count: int = Field(default=0, ge=0)


class PlannedDistributionSlice(BaseModel):
    """One non-overlapping planned time category slice."""

    model_config = ConfigDict(extra="forbid")

    category: str
    minutes: int = Field(ge=0)
    percentage: float = Field(ge=0.0, le=100.0)


class NextActionRecommendation(BaseModel):
    """Clear 'What should I do next?' action derived strictly from the verified schedule."""

    model_config = ConfigDict(extra="forbid")

    headline: str
    detail: str
    tone: Literal["green", "amber", "red", "blue"] = "green"
    recovery_suggestions: list[str] = Field(default_factory=list)


class DailyPlanResult(BaseModel):
    """Complete deterministic daily plan for a custom profile or Hostel Evening simulation."""

    model_config = ConfigDict(extra="forbid")

    profile_name: str
    reference_time: datetime
    bedtime_target: datetime
    horizon_end: datetime
    is_simulation: bool = False
    simulation_label: str = ""
    disruption_applied: bool = False
    disruption_minutes: int = Field(default=0, ge=0)
    disruption_mode: Literal["none", "future_block", "past_delay"] = "none"
    disruption_reason: str = ""

    # Key daily metrics (all computed deterministically)
    total_minutes_before_bedtime: int = Field(ge=0)
    remaining_productive_minutes: int = Field(ge=0)
    pending_workload_minutes: int = Field(ge=0)
    scheduled_before_bedtime_minutes: int = Field(ge=0)
    remaining_buffer_minutes: int = Field(ge=0)
    total_unfinished_minutes: int = Field(ge=0)
    infeasible_or_overdue_count: int = Field(default=0, ge=0)
    tight_margin_count: int = Field(default=0, ge=0)
    deadlines_at_risk_count: int = Field(ge=0)
    academic_feasible: bool

    # Verified maximum feasible optional activity duration (ONLY for upcoming adjustable disruptions)
    max_feasible_activity_minutes: Optional[int] = Field(default=None, ge=0)
    recommended_shorter_activity_minutes: Optional[int] = Field(default=None, ge=0)
    recommended_shorter_buffer_minutes: Optional[int] = Field(default=None, ge=0)

    # Supporting financial forecast (secondary)
    financial_forecast: FinancialForecast

    # Authoritative schedule, outcomes, recommendation, priority matrix, distribution
    schedule_blocks: list[ScheduleBlock] = Field(default_factory=list)
    today_timeline_blocks: list[ScheduleBlock] = Field(default_factory=list)
    task_outcomes: list[TaskScheduleOutcome] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    next_action: NextActionRecommendation
    priority_matrix: PriorityMatrixResult
    planned_distribution: list[PlannedDistributionSlice] = Field(default_factory=list)
    distribution_window_minutes: int = Field(default=0, ge=0)


class DailyReplanComparison(BaseModel):
    """Honest before-vs-after impact summary after a disruption replan."""

    model_config = ConfigDict(extra="forbid")

    before_productive_minutes: int = Field(ge=0)
    after_productive_minutes: int = Field(ge=0)
    productive_delta_minutes: int
    before_unfinished_minutes: int = Field(ge=0)
    after_unfinished_minutes: int = Field(ge=0)
    newly_threatened_tasks: list[str] = Field(default_factory=list)
    unfinished_breakdown: list[dict[str, Any]] = Field(default_factory=list)
    sleep_protected: bool = True


# ---------------------------------------------------------------------------
# Routine Helpers & Hostel Evening Demonstration Builder
# ---------------------------------------------------------------------------


def get_hostel_routine_preset_spec(anchor_date: Optional[date] = None) -> dict[str, Any]:
    """Return the explicit optional hostel routine preset for the profile editor.

    Never applied silently to existing profiles — only used when explicitly selected.
    """
    day = anchor_date if anchor_date is not None else datetime.now(PKT_TZ).date()
    return {
        "bedtime_minute_of_day": 23 * 60 + 30,  # 11:30 PM
        "wake_minute_of_day": 6 * 60 + 30,  # 6:30 AM (7h protected sleep)
        "min_sleep_minutes": 420,
        "routine_windows": [
            DailyWindow(
                id="meal_lunch_relax",
                label="Lunch & Relaxation",
                category="meal",
                start_minute_of_day=16 * 60,  # 4:00 PM
                duration_minutes=60,  # 4:00 PM - 5:00 PM
            ),
            DailyWindow(
                id="meal_dinner",
                label="Dinner",
                category="meal",
                start_minute_of_day=20 * 60 + 30,  # 8:30 PM
                duration_minutes=40,  # 8:30 PM - 9:10 PM
            ),
        ],
        "fixed_commitments": [
            FixedCommitment(
                id="comm_hostel_classes",
                title="University Classes",
                category=CommitmentCategory.CLASS,
                start_time=datetime.combine(day, dt_time(8, 30), tzinfo=PKT_TZ),
                end_time=datetime.combine(day, dt_time(15, 30), tzinfo=PKT_TZ),
                is_protected=True,
            ),
            FixedCommitment(
                id="comm_hostel_transport",
                title="Campus Transport",
                category=CommitmentCategory.COMMUTE,
                start_time=datetime.combine(day, dt_time(15, 30), tzinfo=PKT_TZ),
                end_time=datetime.combine(day, dt_time(16, 0), tzinfo=PKT_TZ),
                is_protected=True,
            ),
        ],
    }


def build_hostel_evening_demo(
    anchor_date: Optional[date] = None,
) -> tuple[PersonalProfileData, datetime]:
    """Build the isolated reproducible 'Hostel Evening — Can I Still Finish?' demo.

    Uses a fixed visibly labelled 4:00 PM PKT simulation clock and never touches
    or contaminates any saved personal profile.
    """
    day = anchor_date if anchor_date is not None else datetime.now(PKT_TZ).date()
    sim_ref = datetime.combine(day, dt_time(16, 0), tzinfo=PKT_TZ)
    preset = get_hostel_routine_preset_spec(day)

    tasks = [
        AcademicTask(
            id="demo_task_quiz_prep",
            title="Quiz Preparation",
            course="Core Course",
            total_duration_minutes=90,
            completed_minutes=0,
            deadline=datetime.combine(day, dt_time(22, 0), tzinfo=PKT_TZ),  # 10:00 PM today
            mandatory=True,
            splittable=True,
            min_chunk_minutes=30,
            priority=1,
        ),
        AcademicTask(
            id="demo_task_prog_assign",
            title="Programming Assignment",
            course="CS Core",
            total_duration_minutes=180,
            completed_minutes=0,
            deadline=datetime.combine(day, dt_time(23, 30), tzinfo=PKT_TZ),  # 11:30 PM today
            mandatory=True,
            splittable=True,
            min_chunk_minutes=30,
            priority=1,
        ),
    ]

    bundle = build_custom_profile(
        name="Hostel Student (Demo)",
        student_type="hostel_student",
        city="Lahore",
        university_year="BSCS 3rd Year",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=preset["bedtime_minute_of_day"],
        wake_minute_of_day=preset["wake_minute_of_day"],
        min_sleep_minutes=preset["min_sleep_minutes"],
        routine_windows=preset["routine_windows"],
        tasks=tasks,
        fixed_commitments=preset["fixed_commitments"],
        reference_time=sim_ref,
    )
    # Give the demo profile a distinct non-custom ID so browser storage can never overwrite personal profile
    demo_profile = bundle.profile.model_copy(update={"id": HOSTEL_DEMO_PROFILE_ID})
    return bundle.model_copy(update={"profile": demo_profile}), sim_ref


# ---------------------------------------------------------------------------
# Internal Time & Window Helpers
# ---------------------------------------------------------------------------


def _next_bedtime_after(ref_pkt: datetime, bedtime_minute_of_day: int) -> datetime:
    """Return the upcoming bedtime datetime >= ref_pkt in Asia/Karachi."""
    h, m = divmod(bedtime_minute_of_day % 1440, 60)
    candidate = ref_pkt.replace(hour=h, minute=m, second=0, microsecond=0)
    if candidate <= ref_pkt:
        candidate += timedelta(days=1)
    return candidate


def _format_clock_pkt(dt: datetime) -> str:
    pkt = dt.astimezone(PKT_TZ)
    return f"{pkt.strftime('%I:%M %p').lstrip('0')} PKT"


def _format_mins(minutes: int) -> str:
    h, m = divmod(max(0, int(minutes)), 60)
    if h and m:
        return f"{h}h {m}m"
    if h:
        return f"{h}h"
    return f"{m}m"


def _build_disruption_commitment(
    *,
    ref_pkt: datetime,
    bedtime_target: datetime,
    profile: StudentProfile,
    existing_commitments: list[FixedCommitment],
    disruption_minutes: int,
    disruption_start: Optional[datetime],
    disruption_reason: str,
) -> list[FixedCommitment]:
    """Place a future/simulated disruption block strictly onto open non-protected slots.

    Never overlaps protected sleep, meals, breaks, or fixed commitments so protected
    rest is always preserved and lost productive time is never miscounted.
    """
    if disruption_minutes <= 0:
        return []

    label = disruption_reason.strip() or "Unexpected Disruption"
    if disruption_start is not None:
        start_pkt = max(ref_pkt, disruption_start.astimezone(PKT_TZ).replace(second=0, microsecond=0))
        end_pkt = start_pkt + timedelta(minutes=disruption_minutes)
        if end_pkt > start_pkt:
            return [
                FixedCommitment(
                    id="comm_disruption_1",
                    title=label,
                    category=CommitmentCategory.PERSONAL,
                    start_time=start_pkt,
                    end_time=end_pkt,
                    is_protected=True,
                )
            ]
        return []

    # Place across open productive slots starting from ref_pkt without violating meals/sleep/classes
    search_end = max(bedtime_target, ref_pkt + timedelta(minutes=disruption_minutes + 720))
    protected = expand_protected_windows(profile.protected_windows, ref_pkt, search_end)
    blockers = [(pb.start_time, pb.end_time) for pb in protected]
    for c in existing_commitments:
        if c.end_time > ref_pkt:
            blockers.append((max(ref_pkt, c.start_time), min(search_end, c.end_time)))
    open_slots = subtract_intervals([(ref_pkt, search_end)], blockers)

    remaining = disruption_minutes
    created: list[FixedCommitment] = []
    idx = 1
    for s, e in open_slots:
        if remaining <= 0:
            break
        slot_min = int((e - s).total_seconds() // 60)
        if slot_min <= 0:
            continue
        take = min(slot_min, remaining)
        created.append(
            FixedCommitment(
                id=f"comm_disruption_{idx}",
                title=label,
                category=CommitmentCategory.PERSONAL,
                start_time=s,
                end_time=s + timedelta(minutes=take),
                is_protected=True,
            )
        )
        remaining -= take
        idx += 1
    return created


# ---------------------------------------------------------------------------
# Priority 3 — Deterministic Eisenhower Priority Matrix
# ---------------------------------------------------------------------------


def classify_eisenhower_matrix(
    tasks: list[AcademicTask],
    task_outcomes: list[TaskScheduleOutcome],
    reference_time: datetime,
) -> PriorityMatrixResult:
    """Classify academic tasks into the four Eisenhower quadrants transparently.

    Safety rules:
    - Mandatory tasks are ALWAYS treated as Important (never delegated/dropped).
    - Importance: `mandatory` OR `priority <= 2`.
    - Urgency: overdue, cannot meet deadline, due within 24h, slack <= 120m,
      or slack < remaining_minutes.
    - Completed tasks (remaining_minutes == 0) are tracked separately.
    """
    ref_pkt = reference_time.astimezone(PKT_TZ)
    outcome_by_id = {o.task_id: o for o in task_outcomes}

    do_now: list[MatrixTaskItem] = []
    schedule: list[MatrixTaskItem] = []
    delegate_or_minimize: list[MatrixTaskItem] = []
    defer: list[MatrixTaskItem] = []
    completed_titles: list[str] = []
    overdue_count = 0
    infeasible_or_overdue_count = 0
    tight_margin_count = 0
    at_risk_count = 0

    for task in sorted(tasks, key=lambda t: (t.deadline, t.priority, t.id)):
        if task.remaining_minutes <= 0:
            completed_titles.append(task.title)
            continue

        out = outcome_by_id.get(task.id)
        is_overdue = out.is_overdue_at_reference if out else (task.deadline <= ref_pkt)
        meets_dl = out.meets_deadline if out else (not is_overdue)
        unfinished = out.unfinished_minutes if out else 0
        slack = out.slack_minutes if out else 0

        if is_overdue:
            overdue_count += 1
        if is_overdue or not meets_dl:
            infeasible_or_overdue_count += 1
            at_risk_count += 1
        elif slack < 60:
            tight_margin_count += 1
            at_risk_count += 1

        hours_until_dl = (task.deadline - ref_pkt).total_seconds() / 3600.0
        is_important = bool(task.mandatory) or (task.priority <= 2)
        is_urgent = (
            is_overdue
            or (not meets_dl)
            or (hours_until_dl <= 24.0)
            or (slack <= 120)
            or (slack < task.remaining_minutes)
        )

        # Build concise, honest explanation
        reasons: list[str] = []
        if is_overdue:
            reasons.append("Deadline already passed (overdue)")
        elif not meets_dl:
            reasons.append(f"Short by {_format_mins(unfinished)} before deadline (sleep protected)")
        else:
            if hours_until_dl <= 24.0:
                reasons.append(f"Due {_format_clock_pkt(task.deadline)} ({max(0, int(round(hours_until_dl)))}h left)")
            else:
                reasons.append(f"Due {task.deadline.astimezone(PKT_TZ).strftime('%b %d')}, {_format_clock_pkt(task.deadline)}")
            if slack <= 120:
                reasons.append(f"tight slack ({_format_mins(slack)})")
            else:
                reasons.append(f"{_format_mins(slack)} slack")

        if task.mandatory:
            reasons.append("mandatory")
        else:
            reasons.append(f"optional (priority {task.priority})")

        if is_important and is_urgent:
            quad = EisenhowerQuadrant.DO_NOW
        elif is_important:
            quad = EisenhowerQuadrant.SCHEDULE
        elif is_urgent:
            quad = EisenhowerQuadrant.DELEGATE_OR_MINIMIZE
        else:
            quad = EisenhowerQuadrant.DEFER

        item = MatrixTaskItem(
            task_id=task.id,
            title=task.title,
            quadrant=quad,
            remaining_minutes=task.remaining_minutes,
            deadline=task.deadline,
            priority=task.priority,
            mandatory=task.mandatory,
            is_overdue=is_overdue,
            meets_deadline=meets_dl,
            unfinished_minutes=unfinished,
            slack_minutes=slack,
            reason=" · ".join(reasons),
        )
        if quad == EisenhowerQuadrant.DO_NOW:
            do_now.append(item)
        elif quad == EisenhowerQuadrant.SCHEDULE:
            schedule.append(item)
        elif quad == EisenhowerQuadrant.DELEGATE_OR_MINIMIZE:
            delegate_or_minimize.append(item)
        else:
            defer.append(item)

    return PriorityMatrixResult(
        do_now=do_now,
        schedule=schedule,
        delegate_or_minimize=delegate_or_minimize,
        defer=defer,
        completed_titles=completed_titles,
        overdue_count=overdue_count,
        infeasible_or_overdue_count=infeasible_or_overdue_count,
        tight_margin_count=tight_margin_count,
        at_risk_count=at_risk_count,
    )


# ---------------------------------------------------------------------------
# Priority 5 — Planned Time Distribution (Zero Overlaps / Double Counting)
# ---------------------------------------------------------------------------


def _categorize_block_for_distribution(
    block: ScheduleBlock,
    commitment_cat_map: dict[str, CommitmentCategory],
) -> str:
    if block.block_type == BlockType.ACADEMIC_TASK:
        return "Academics"
    if block.block_type == BlockType.SLEEP:
        return "Sleep"
    if block.block_type == BlockType.MEAL:
        if "relax" in block.title.lower():
            return "Meals & Relaxation"
        return "Meals"
    if block.block_type == BlockType.BREAK:
        return "Relaxation"
    if block.block_type == BlockType.FIXED_COMMITMENT:
        if block.source_id and block.source_id.startswith("comm_disruption_"):
            return "Disruption / Lost Time"
        cat = commitment_cat_map.get(block.source_id or "")
        if cat == CommitmentCategory.CLASS:
            return "Classes"
        if cat == CommitmentCategory.COMMUTE:
            return "Transport"
        return "Fixed Commitments"
    return "Planned Activities"


def compute_planned_time_distribution(
    schedule_blocks: list[ScheduleBlock],
    *,
    window_start: datetime,
    window_end: datetime,
    commitments: list[FixedCommitment],
) -> tuple[list[PlannedDistributionSlice], int]:
    """Compute exact non-overlapping planned time slices over [window_start, window_end).

    Clips all intervals strictly to the window, subtracts overlaps deterministically
    so no minute is ever double-counted, and allocates any remaining gap to
    'Unallocated Time'.
    """
    total_minutes = max(0, int((window_end - window_start).total_seconds() // 60))
    if total_minutes == 0:
        return [], 0

    comm_cat_map = {c.id: c.category for c in commitments}

    # Priority order for resolving any rare overlapping fixed commitments without double counting
    priority_order = {
        BlockType.SLEEP: 1,
        BlockType.MEAL: 2,
        BlockType.BREAK: 3,
        BlockType.FIXED_COMMITMENT: 4,
        BlockType.ACADEMIC_TASK: 5,
        BlockType.DECISION_OPTION: 6,
    }
    ordered_blocks = sorted(
        schedule_blocks,
        key=lambda b: (priority_order.get(b.block_type, 9), b.start_time, b.end_time, b.id),
    )

    occupied: list[tuple[datetime, datetime]] = []
    totals: dict[str, int] = {}

    for blk in ordered_blocks:
        s = max(window_start, blk.start_time)
        e = min(window_end, blk.end_time)
        if e <= s:
            continue
        non_overlapping = subtract_intervals([(s, e)], occupied)
        added_mins = sum(int((ns_e - ns_s).total_seconds() // 60) for ns_s, ns_e in non_overlapping)
        if added_mins <= 0:
            continue
        cat = _categorize_block_for_distribution(blk, comm_cat_map)
        totals[cat] = totals.get(cat, 0) + added_mins
        occupied.extend(non_overlapping)

    used_minutes = sum(totals.values())
    unallocated = max(0, total_minutes - used_minutes)
    if unallocated > 0:
        totals["Unallocated Time"] = unallocated

    slices = [
        PlannedDistributionSlice(
            category=cat,
            minutes=mins,
            percentage=round((mins / total_minutes) * 100.0, 1),
        )
        for cat, mins in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
        if mins > 0
    ]
    return slices, total_minutes


# ---------------------------------------------------------------------------
# Engine-Verified Maximum Feasible Optional Activity Duration (Priority 21B-1)
# ---------------------------------------------------------------------------


def _is_disruption_duration_feasible(
    *,
    personal: PersonalProfileData,
    ref_pkt: datetime,
    bedtime_target: datetime,
    candidate_minutes: int,
    disruption_start: Optional[datetime],
    disruption_reason: str,
) -> tuple[bool, int]:
    """Verify via the actual EDF scheduler whether `candidate_minutes` keeps all tasks feasible.

    Returns `(is_feasible, min_mandatory_slack_minutes)`.
    Never assumes simple subtraction — respects deadlines, fragmented windows,
    minimum study chunks, protected sleep, meals, and fixed commitments.
    """
    comms = build_effective_commitments(
        personal,
        reference_time=ref_pkt,
        horizon_end=bedtime_target,
    )
    if candidate_minutes > 0:
        comms.extend(
            _build_disruption_commitment(
                ref_pkt=ref_pkt,
                bedtime_target=bedtime_target,
                profile=personal.profile,
                existing_commitments=comms,
                disruption_minutes=candidate_minutes,
                disruption_start=disruption_start,
                disruption_reason=disruption_reason,
            )
        )
    _blocks, outcomes, _conflicts, _free, acad_ok = schedule_tasks(
        reference_time=ref_pkt,
        profile=personal.profile,
        tasks=list(personal.tasks),
        fixed_commitments=comms,
        option=None,
    )
    if not acad_ok:
        return False, 0
    mandatory = [o for o in outcomes if o.mandatory]
    if any((not o.meets_deadline) or o.unfinished_minutes > 0 for o in mandatory):
        return False, 0
    min_slack = min((o.slack_minutes for o in mandatory), default=0)
    return True, min_slack


def compute_max_feasible_activity_duration(
    *,
    personal: PersonalProfileData,
    ref_pkt: datetime,
    bedtime_target: datetime,
    requested_minutes: int,
    disruption_start: Optional[datetime],
    disruption_reason: str,
) -> tuple[int, Optional[int], Optional[int]]:
    """Find the engine-verified exact maximum feasible optional activity duration (0..requested-1).

    Also identifies a clean, engine-verified shorter recommended duration that retains
    a safety buffer (target >= 20 min where feasible). Makes zero Gemini calls.
    Returns `(max_feasible_minutes, recommended_shorter_minutes, recommended_buffer_minutes)`.
    """
    if requested_minutes <= 0:
        return 0, None, None

    # Confirm baseline (0 min disruption) is feasible first
    base_ok, _ = _is_disruption_duration_feasible(
        personal=personal,
        ref_pkt=ref_pkt,
        bedtime_target=bedtime_target,
        candidate_minutes=0,
        disruption_start=disruption_start,
        disruption_reason=disruption_reason,
    )
    if not base_ok:
        return 0, None, None

    # Binary search over [0, requested_minutes - 1] using actual EDF scheduler
    lo, hi = 0, requested_minutes - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        ok, _ = _is_disruption_duration_feasible(
            personal=personal,
            ref_pkt=ref_pkt,
            bedtime_target=bedtime_target,
            candidate_minutes=mid,
            disruption_start=disruption_start,
            disruption_reason=disruption_reason,
        )
        if ok:
            lo = mid
        else:
            hi = mid - 1
    max_feasible = lo

    # Find a practical engine-verified shorter duration that retains a safety buffer
    rec_shorter: Optional[int] = None
    rec_buffer: Optional[int] = None
    if max_feasible >= 30:
        target_raw = max_feasible - 20
        # Snap to a clean 15-minute increment if >= 15 min
        snapped = (target_raw // 15) * 15
        candidate_targets = [c for c in (snapped, target_raw, 30, 15) if 15 <= c < max_feasible]
        seen: set[int] = set()
        for cand in candidate_targets:
            if cand in seen:
                continue
            seen.add(cand)
            cand_ok, _ = _is_disruption_duration_feasible(
                personal=personal,
                ref_pkt=ref_pkt,
                bedtime_target=bedtime_target,
                candidate_minutes=cand,
                disruption_start=disruption_start,
                disruption_reason=disruption_reason,
            )
            if cand_ok:
                rec_shorter = cand
                rec_buffer = max_feasible - cand
                break

    return max_feasible, rec_shorter, rec_buffer


# ---------------------------------------------------------------------------
# Priority 1 & 4 — Master Daily Plan & Adaptive Replan Builder
# ---------------------------------------------------------------------------


def _build_next_action(
    *,
    ref_pkt: datetime,
    bedtime_target: datetime,
    schedule_blocks: list[ScheduleBlock],
    task_outcomes: list[TaskScheduleOutcome],
    remaining_productive_minutes: int,
    pending_workload_minutes: int,
    scheduled_before_bedtime_minutes: int,
    remaining_buffer_minutes: int,
    total_unfinished_minutes: int,
    disruption_applied: bool,
    disruption_mode: Literal["none", "future_block", "past_delay"] = "none",
    disruption_minutes: int = 0,
    disruption_reason: str = "",
    max_feasible_activity_minutes: Optional[int] = None,
    recommended_shorter_activity_minutes: Optional[int] = None,
    recommended_shorter_buffer_minutes: Optional[int] = None,
) -> NextActionRecommendation:
    """Derive a clear, actionable 'What should I do next?' recommendation from verified blocks."""
    unfinished_outcomes = [o for o in task_outcomes if o.unfinished_minutes > 0 or not o.meets_deadline]
    upcoming_tasks = sorted(
        [b for b in schedule_blocks if b.block_type == BlockType.ACADEMIC_TASK and b.end_time > ref_pkt],
        key=lambda b: b.start_time,
    )
    active_non_task = next(
        (
            b
            for b in schedule_blocks
            if b.block_type != BlockType.ACADEMIC_TASK and b.start_time <= ref_pkt < b.end_time
        ),
        None,
    )

    if unfinished_outcomes:
        short_list = ", ".join(
            f"'{o.title}' ({_format_mins(o.unfinished_minutes)} short)"
            if o.unfinished_minutes > 0
            else f"'{o.title}' (overdue)"
            for o in unfinished_outcomes
        )
        suggestions: list[str] = []

        # Upcoming adjustable optional activity: lead with the engine-verified max feasible duration!
        if (
            disruption_mode == "future_block"
            and max_feasible_activity_minutes is not None
            and max_feasible_activity_minutes > 0
        ):
            act_name = disruption_reason.strip() or "this activity"
            max_str = _format_mins(max_feasible_activity_minutes)
            req_str = _format_mins(disruption_minutes)
            short_str = _format_mins(total_unfinished_minutes)
            detail_parts = [
                f"You can fit up to {max_str} of '{act_name}' and still complete all {len(task_outcomes)} "
                f"mandatory task(s) with protected sleep and meals intact.",
                f"Taking {req_str} creates a {short_str} academic shortfall ({short_list}).",
            ]
            if (
                recommended_shorter_activity_minutes is not None
                and recommended_shorter_buffer_minutes is not None
            ):
                rec_str = _format_mins(recommended_shorter_activity_minutes)
                buf_str = _format_mins(recommended_shorter_buffer_minutes)
                detail_parts.append(
                    f"Consider {rec_str} to retain a {buf_str} safety buffer."
                )
                suggestions.append(
                    f"Recommended: limit '{act_name}' to {rec_str} to finish all mandatory tasks "
                    f"with a {buf_str} safety buffer before {_format_clock_pkt(bedtime_target)}."
                )
            suggestions.append(
                f"Verified maximum: up to {max_str} of '{act_name}' keeps every mandatory deadline "
                f"and protected sleep ({_format_clock_pkt(bedtime_target)}) feasible."
            )
            if upcoming_tasks:
                first_t = upcoming_tasks[0]
                suggestions.append(
                    f"After shortening '{act_name}', start '{first_t.title}' promptly so all "
                    f"mandatory coursework finishes without sacrificing sleep."
                )
            return NextActionRecommendation(
                headline=(
                    f"Up to {max_str} is feasible — {req_str} creates a {short_str} shortfall"
                ),
                detail=" ".join(detail_parts),
                tone="red",
                recovery_suggestions=suggestions,
            )

        # Already-elapsed delay or genuinely infeasible baseline: never suggest shortening past time
        if upcoming_tasks:
            first_t = upcoming_tasks[0]
            suggestions.append(
                f"Protect your sleep (starting {_format_clock_pkt(bedtime_target)}) and start "
                f"'{first_t.title}' at {_format_clock_pkt(first_t.start_time)} ({_format_mins(first_t.duration_minutes)})."
            )
        suggestions.append(
            f"All remaining mandatory work cannot fit before bedtime without sacrificing protected sleep "
            f"({_format_mins(total_unfinished_minutes)} total shortfall across {short_list})."
        )
        suggestions.append(
            "Honest recovery options: request a short deadline extension on the threatened task, "
            f"or confirm which mandatory scope can be submitted first without cutting sleep."
        )
        return NextActionRecommendation(
            headline=f"Deadline Shortage ({_format_mins(total_unfinished_minutes)} short) — Protect Sleep & Reprioritize",
            detail=(
                f"With {_format_mins(remaining_productive_minutes)} of productive time left before "
                f"{_format_clock_pkt(bedtime_target)}, {short_list} cannot fully finish without cutting "
                f"protected sleep or meals."
            ),
            tone="red",
            recovery_suggestions=suggestions,
        )

    if not task_outcomes:
        return NextActionRecommendation(
            headline="No pending academic deadlines right now",
            detail=(
                f"You have {_format_mins(remaining_productive_minutes)} of open time before "
                f"{_format_clock_pkt(bedtime_target)}. Add upcoming tasks in Edit Profile or ask "
                f"UniBalance about a decision using voice or text."
            ),
            tone="blue",
        )

    all_finish_tonight = (
        pending_workload_minutes > 0
        and scheduled_before_bedtime_minutes >= pending_workload_minutes
        and total_unfinished_minutes == 0
    )

    if active_non_task is not None and upcoming_tasks:
        nxt = upcoming_tasks[0]
        if all_finish_tonight:
            tail = (
                f"All {len(task_outcomes)} pending task(s) fit before bedtime "
                f"({_format_clock_pkt(bedtime_target)}) with {_format_mins(remaining_buffer_minutes)} "
                f"buffer remaining and protected sleep intact."
            )
        else:
            tail = (
                f"{_format_mins(scheduled_before_bedtime_minutes)} scheduled tonight. "
                f"{_format_mins(pending_workload_minutes)} remaining across all dates. "
                "On track for upcoming deadlines with protected sleep intact."
            )
        return NextActionRecommendation(
            headline=f"Finish '{active_non_task.title}' until {_format_clock_pkt(active_non_task.end_time)}, then start '{nxt.title}'",
            detail=(
                f"Honor your protected '{active_non_task.title}' block now, then begin '{nxt.title}' "
                f"at {_format_clock_pkt(nxt.start_time)} ({_format_mins(nxt.duration_minutes)}). {tail}"
            ),
            tone="green",
        )

    if upcoming_tasks:
        nxt = upcoming_tasks[0]
        starts_now = nxt.start_time <= ref_pkt + timedelta(minutes=5)
        headline = (
            f"Start '{nxt.title}' now ({_format_mins(nxt.duration_minutes)})"
            if starts_now
            else f"Next up at {_format_clock_pkt(nxt.start_time)}: '{nxt.title}' ({_format_mins(nxt.duration_minutes)})"
        )
        prefix = "Revised plan on track: " if disruption_applied else ""
        if all_finish_tonight:
            detail_msg = (
                f"{prefix}All {len(task_outcomes)} pending task(s) fit before bedtime "
                f"({_format_clock_pkt(bedtime_target)}) with {_format_mins(remaining_buffer_minutes)} "
                f"buffer remaining and protected sleep intact."
            )
        else:
            detail_msg = (
                f"{prefix}{_format_mins(scheduled_before_bedtime_minutes)} scheduled tonight "
                f"(out of {_format_mins(remaining_productive_minutes)} free before {_format_clock_pkt(bedtime_target)}). "
                f"{_format_mins(pending_workload_minutes)} remaining across all dates. "
                "On track for upcoming deadlines with protected sleep intact."
            )
        return NextActionRecommendation(
            headline=headline,
            detail=detail_msg,
            tone="green",
        )

    return NextActionRecommendation(
        headline="All scheduled tasks are complete",
        detail=(
            f"You have {_format_mins(remaining_productive_minutes)} open before "
            f"{_format_clock_pkt(bedtime_target)}."
        ),
        tone="green",
    )


def build_daily_plan(
    personal: PersonalProfileData,
    *,
    reference_time: Optional[datetime] = None,
    disruption_minutes: int = 0,
    disruption_mode: Literal["none", "future_block", "past_delay"] = "none",
    disruption_start: Optional[datetime] = None,
    disruption_reason: str = "",
    is_simulation: bool = False,
    simulation_label: str = "",
) -> DailyPlanResult:
    """Compute a complete, zero-AI personalized daily plan from a student's profile.

    - Strictly excludes already elapsed time (`< ref_pkt`).
    - Distinguishes `past_delay` (already happened before `ref_pkt` -> never double-deducted)
      from `future_block` (blocks future open productive capacity without violating sleep/meals).
    - Reuses `core.engine.schedule_tasks` and `core.engine.forecast_finances`.
    """
    if disruption_minutes < 0:
        raise ValueError("disruption_minutes must be non-negative.")

    ref_pkt = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    bedtime_target = _next_bedtime_after(ref_pkt, personal.bedtime_minute_of_day)
    sleep_span_min = (personal.wake_minute_of_day - personal.bedtime_minute_of_day) % 1440
    if sleep_span_min < 240 or sleep_span_min > 720:
        sleep_span_min = personal.profile.min_sleep_minutes
    sleep_end_target = bedtime_target + timedelta(minutes=sleep_span_min)

    active_commitments = build_effective_commitments(
        personal,
        reference_time=ref_pkt,
        horizon_end=sleep_end_target,
    )
    effective_mode: Literal["none", "future_block", "past_delay"] = (
        disruption_mode if disruption_minutes > 0 else "none"
    )
    if effective_mode == "future_block" and disruption_minutes > 0:
        disruption_blocks = _build_disruption_commitment(
            ref_pkt=ref_pkt,
            bedtime_target=bedtime_target,
            profile=personal.profile,
            existing_commitments=active_commitments,
            disruption_minutes=disruption_minutes,
            disruption_start=disruption_start,
            disruption_reason=disruption_reason,
        )
        active_commitments.extend(disruption_blocks)

    # 1. Compute exact remaining productive minutes strictly inside [ref_pkt, bedtime_target)
    total_before_bed = max(0, int((bedtime_target - ref_pkt).total_seconds() // 60))
    protected_before_bed = expand_protected_windows(
        personal.profile.protected_windows, ref_pkt, bedtime_target
    )
    blockers_before_bed = [(pb.start_time, pb.end_time) for pb in protected_before_bed]
    for c in active_commitments:
        if c.end_time > ref_pkt and c.start_time < bedtime_target:
            blockers_before_bed.append(
                (max(ref_pkt, c.start_time), min(bedtime_target, c.end_time))
            )
    open_before_bed = subtract_intervals([(ref_pkt, bedtime_target)], blockers_before_bed)
    remaining_productive_minutes = sum(
        int((e - s).total_seconds() // 60) for s, e in open_before_bed
    )

    # 2. Run authoritative EDF scheduler from core.engine
    schedule_blocks, task_outcomes, conflicts, _total_free, academic_feasible = schedule_tasks(
        reference_time=ref_pkt,
        profile=personal.profile,
        tasks=list(personal.tasks),
        fixed_commitments=active_commitments,
        option=None,
    )

    pending_workload = sum(t.remaining_minutes for t in personal.tasks)
    total_unfinished = sum(o.unfinished_minutes for o in task_outcomes)

    # Academic work actually scheduled before tonight's bedtime
    scheduled_before_bed = 0
    for blk in schedule_blocks:
        if blk.block_type != BlockType.ACADEMIC_TASK:
            continue
        s = max(ref_pkt, blk.start_time)
        e = min(bedtime_target, blk.end_time)
        if e > s:
            scheduled_before_bed += int((e - s).total_seconds() // 60)

    # Actual free margin remaining AFTER the last task placed tonight (never count early unusable fragments as bedtime buffer)
    tonight_task_ends = [
        min(bedtime_target, blk.end_time)
        for blk in schedule_blocks
        if blk.block_type == BlockType.ACADEMIC_TASK
        and blk.end_time > ref_pkt
        and blk.start_time < bedtime_target
    ]
    if tonight_task_ends:
        last_task_end = max(tonight_task_ends)
        if last_task_end < bedtime_target:
            tail_open = subtract_intervals([(last_task_end, bedtime_target)], blockers_before_bed)
            remaining_buffer = sum(int((e - s).total_seconds() // 60) for s, e in tail_open)
        else:
            remaining_buffer = 0
    else:
        remaining_buffer = remaining_productive_minutes

    # 3. Supporting financial forecast (secondary)
    fin_forecast = forecast_finances(
        personal.financial_state, proposed_optional_spending_pkr=0
    )

    # 4. Priority Matrix (Priority 3)
    matrix = classify_eisenhower_matrix(
        list(personal.tasks), task_outcomes, ref_pkt
    )

    # 5. Today's chronological timeline (from ref_pkt through tonight's sleep wake-up)
    horizon_end = sleep_end_target
    # Ensure sleep window tonight is included even if all tasks finished before bedtime
    existing_sleep_covered = any(
        b.block_type == BlockType.SLEEP and b.start_time >= bedtime_target - timedelta(minutes=1)
        for b in schedule_blocks
    )
    timeline_source = list(schedule_blocks)
    if not existing_sleep_covered:
        extra_protected = expand_protected_windows(
            personal.profile.protected_windows, ref_pkt, sleep_end_target
        )
        seen_ids = {b.id for b in timeline_source}
        for ep in extra_protected:
            if ep.id not in seen_ids:
                timeline_source.append(ep)
                seen_ids.add(ep.id)

    today_blocks = sorted(
        [b for b in timeline_source if b.end_time > ref_pkt and b.start_time < sleep_end_target],
        key=lambda b: (b.start_time, b.end_time, b.id),
    )

    # 6. Planned Time Distribution over [ref_pkt, sleep_end_target) (zero overlaps / double counting)
    dist_slices, dist_window_mins = compute_planned_time_distribution(
        today_blocks,
        window_start=ref_pkt,
        window_end=sleep_end_target,
        commitments=active_commitments,
    )

    # 6b. For upcoming adjustable disruptions causing a shortfall, compute engine-verified max feasible duration
    max_feas_min: Optional[int] = None
    rec_short_min: Optional[int] = None
    rec_buf_min: Optional[int] = None
    if effective_mode == "future_block" and disruption_minutes > 0 and (not academic_feasible or total_unfinished > 0):
        max_feas_min, rec_short_min, rec_buf_min = compute_max_feasible_activity_duration(
            personal=personal,
            ref_pkt=ref_pkt,
            bedtime_target=bedtime_target,
            requested_minutes=disruption_minutes,
            disruption_start=disruption_start,
            disruption_reason=disruption_reason,
        )

    # 7. 'What should I do next?' Recommendation
    next_action = _build_next_action(
        ref_pkt=ref_pkt,
        bedtime_target=bedtime_target,
        schedule_blocks=today_blocks,
        task_outcomes=task_outcomes,
        remaining_productive_minutes=remaining_productive_minutes,
        pending_workload_minutes=pending_workload,
        scheduled_before_bedtime_minutes=scheduled_before_bed,
        remaining_buffer_minutes=remaining_buffer,
        total_unfinished_minutes=total_unfinished,
        disruption_applied=effective_mode != "none",
        disruption_mode=effective_mode,
        disruption_minutes=disruption_minutes if effective_mode != "none" else 0,
        disruption_reason=disruption_reason,
        max_feasible_activity_minutes=max_feas_min,
        recommended_shorter_activity_minutes=rec_short_min,
        recommended_shorter_buffer_minutes=rec_buf_min,
    )

    return DailyPlanResult(
        profile_name=personal.profile.name,
        reference_time=ref_pkt,
        bedtime_target=bedtime_target,
        horizon_end=horizon_end,
        is_simulation=is_simulation,
        simulation_label=simulation_label,
        disruption_applied=effective_mode != "none",
        disruption_minutes=disruption_minutes if effective_mode != "none" else 0,
        disruption_mode=effective_mode,
        disruption_reason=disruption_reason.strip() if effective_mode != "none" else "",
        total_minutes_before_bedtime=total_before_bed,
        remaining_productive_minutes=remaining_productive_minutes,
        pending_workload_minutes=pending_workload,
        scheduled_before_bedtime_minutes=scheduled_before_bed,
        remaining_buffer_minutes=remaining_buffer,
        total_unfinished_minutes=total_unfinished,
        infeasible_or_overdue_count=matrix.infeasible_or_overdue_count,
        tight_margin_count=matrix.tight_margin_count,
        deadlines_at_risk_count=matrix.at_risk_count,
        academic_feasible=academic_feasible,
        max_feasible_activity_minutes=max_feas_min,
        recommended_shorter_activity_minutes=rec_short_min,
        recommended_shorter_buffer_minutes=rec_buf_min,
        financial_forecast=fin_forecast,
        schedule_blocks=schedule_blocks,
        today_timeline_blocks=today_blocks,
        task_outcomes=task_outcomes,
        conflicts=conflicts,
        next_action=next_action,
        priority_matrix=matrix,
        planned_distribution=dist_slices,
        distribution_window_minutes=dist_window_mins,
    )


def compare_daily_replan(
    baseline: DailyPlanResult,
    revised: DailyPlanResult,
) -> DailyReplanComparison:
    """Compare baseline daily plan vs disrupted replan cleanly without double counting."""
    before_outcomes = {o.task_id: o for o in baseline.task_outcomes}
    newly_threatened: list[str] = []
    unfinished_breakdown: list[dict[str, Any]] = []

    for o in revised.task_outcomes:
        prev = before_outcomes.get(o.task_id)
        if prev is not None and prev.meets_deadline and not o.meets_deadline:
            newly_threatened.append(o.title)
        if o.unfinished_minutes > 0 or not o.meets_deadline:
            unfinished_breakdown.append(
                {
                    "task_id": o.task_id,
                    "title": o.title,
                    "required_minutes": o.required_minutes,
                    "scheduled_minutes": o.scheduled_minutes,
                    "unfinished_minutes": o.unfinished_minutes,
                }
            )

    sleep_blocks = [b for b in revised.today_timeline_blocks if b.block_type == BlockType.SLEEP]
    task_blocks = [b for b in revised.today_timeline_blocks if b.block_type == BlockType.ACADEMIC_TASK]
    sleep_protected = all(
        (tb.end_time <= sb.start_time or tb.start_time >= sb.end_time)
        for sb in sleep_blocks
        for tb in task_blocks
    )

    return DailyReplanComparison(
        before_productive_minutes=baseline.remaining_productive_minutes,
        after_productive_minutes=revised.remaining_productive_minutes,
        productive_delta_minutes=revised.remaining_productive_minutes - baseline.remaining_productive_minutes,
        before_unfinished_minutes=baseline.total_unfinished_minutes,
        after_unfinished_minutes=revised.total_unfinished_minutes,
        newly_threatened_tasks=newly_threatened,
        unfinished_breakdown=unfinished_breakdown,
        sleep_protected=sleep_protected,
    )
