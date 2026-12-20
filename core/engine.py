"""Pure-Python deterministic constraint, scheduling, and financial forecasting engine.

Scheduling approach and documented limitations:
- Uses deterministic Earliest Deadline First (EDF) prioritization over integer-minute
  intervals in Asia/Karachi (PKT), with mandatory tasks prioritized over optional
  tasks on equal deadlines, followed by explicit priority and task ID.
- Respects fixed commitments and recurring daily protected windows (sleep, meals,
  breaks) including overnight windows that cross midnight.
- Supports task splitting down to `min_chunk_minutes` (or full remaining minutes when
  smaller) and contiguous placement for non-splittable tasks.
- Limitation: EDF is optimal for preemptive single-resource feasibility when tasks
  are freely splittable, but with non-splittable tasks or `min_chunk_minutes`
  constraints it is a fast greedy heuristic rather than an NP-hard bin-packing
  solver. It will never fabricate a feasible schedule when it cannot place a task.
- Limitation: Flexible-time decision options (no fixed `start_time`) are placed as a
  single contiguous block in the earliest remaining free slot after mandatory tasks.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
from typing import Any, Optional

from core.schemas import (
    AcademicTask,
    Assumption,
    AuditEntry,
    BlockType,
    DailyWindow,
    DeadlineRisk,
    DecisionOption,
    DecisionResult,
    DecisionScenario,
    FinancialForecast,
    FinancialState,
    FixedCommitment,
    OptionEvaluation,
    PKT_TZ,
    ScheduleBlock,
    StudentProfile,
    TaskScheduleOutcome,
    VerificationStatus,
)

Interval = tuple[datetime, datetime]

_WINDOW_BLOCK_TYPE: dict[str, BlockType] = {
    "sleep": BlockType.SLEEP,
    "meal": BlockType.MEAL,
    "break": BlockType.BREAK,
}


def _minutes_between(start: datetime, end: datetime) -> int:
    return int((end - start).total_seconds() // 60)


def _overlap_minutes(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> int:
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    if end <= start:
        return 0
    return _minutes_between(start, end)


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    """Return sorted, merged, disjoint positive-length intervals."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[Interval] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def subtract_intervals(base: list[Interval], blockers: list[Interval]) -> list[Interval]:
    """Subtract merged blocker intervals from sorted base intervals."""
    merged_base = merge_intervals(base)
    merged_blockers = merge_intervals(blockers)
    if not merged_base or not merged_blockers:
        return merged_base

    result: list[Interval] = []
    for b_start, b_end in merged_base:
        cursor = b_start
        for k_start, k_end in merged_blockers:
            if k_end <= cursor:
                continue
            if k_start >= b_end:
                break
            if k_start > cursor:
                result.append((cursor, k_start))
            cursor = max(cursor, k_end)
            if cursor >= b_end:
                break
        if cursor < b_end:
            result.append((cursor, b_end))
    return result


def expand_protected_windows(
    protected_windows: list[DailyWindow],
    window_start: datetime,
    window_end: datetime,
) -> list[ScheduleBlock]:
    """Expand recurring daily protected windows into concrete ScheduleBlocks.

    Starts one calendar day before `window_start` so overnight windows (such as
    23:30-06:30 sleep) that began the previous night are faithfully included.
    Blocks are clipped to `[window_start, window_end]` so all returned blocks
    reflect the active portion inside the planning horizon.
    """
    if window_end <= window_start or not protected_windows:
        return []

    start_pkt = window_start.astimezone(PKT_TZ)
    end_pkt = window_end.astimezone(PKT_TZ)
    first_day = start_pkt.date() - timedelta(days=1)
    last_day = end_pkt.date() + timedelta(days=1)

    blocks: list[ScheduleBlock] = []
    current_day = first_day
    while current_day <= last_day:
        day_midnight = datetime(
            current_day.year, current_day.month, current_day.day, 0, 0, tzinfo=PKT_TZ
        )
        for win in protected_windows:
            raw_start = day_midnight + timedelta(minutes=win.start_minute_of_day)
            raw_end = raw_start + timedelta(minutes=win.duration_minutes)
            clipped_start = max(start_pkt, raw_start)
            clipped_end = min(end_pkt, raw_end)
            if clipped_end > clipped_start:
                duration = _minutes_between(clipped_start, clipped_end)
                blocks.append(
                    ScheduleBlock(
                        id=f"protected_{win.id}_{current_day.isoformat()}",
                        title=win.label,
                        block_type=_WINDOW_BLOCK_TYPE[win.category],
                        start_time=clipped_start,
                        end_time=clipped_end,
                        duration_minutes=duration,
                        source_id=win.id,
                        is_protected=True,
                    )
                )
        current_day += timedelta(days=1)

    blocks.sort(key=lambda b: (b.start_time, b.end_time, b.id))
    return blocks


def compute_horizon_end(
    reference_time: datetime,
    tasks: list[AcademicTask],
    fixed_commitments: list[FixedCommitment],
    option: Optional[DecisionOption] = None,
) -> datetime:
    """Compute the planning horizon end timestamp in Asia/Karachi."""
    candidates: list[datetime] = [reference_time]
    for task in tasks:
        if task.deadline > reference_time:
            candidates.append(task.deadline)
    for commitment in fixed_commitments:
        if commitment.end_time > reference_time:
            candidates.append(commitment.end_time)
    if option is not None:
        if option.end_time is not None and option.end_time > reference_time:
            candidates.append(option.end_time)
        elif option.start_time is not None and option.duration_minutes > 0:
            end_dt = option.start_time + timedelta(minutes=option.duration_minutes)
            if end_dt > reference_time:
                candidates.append(end_dt)

    horizon_end = max(candidates)
    if horizon_end == reference_time:
        # Purely financial or all-overdue scenario: provide a 24h window for inspection
        horizon_end = reference_time + timedelta(hours=24)
    return horizon_end


def forecast_finances(
    financial_state: FinancialState,
    proposed_optional_spending_pkr: int = 0,
) -> FinancialForecast:
    """Calculate financial survival forecast in integer PKR.

    Handles zero-day (`days_until_allowance == 0`) and zero-expense
    (`essential_daily_expense_pkr == 0`) edge cases without division by zero.
    """
    if proposed_optional_spending_pkr < 0:
        raise ValueError("proposed_optional_spending_pkr must be non-negative.")

    total_essential = (
        financial_state.days_until_allowance * financial_state.essential_daily_expense_pkr
    )
    projected_remaining = (
        financial_state.current_balance_pkr
        - total_essential
        - financial_state.reserved_upcoming_payments_pkr
        - proposed_optional_spending_pkr
    )
    surplus = max(0, projected_remaining)
    shortfall = max(0, -projected_remaining)

    funds_after_fixed_and_optional = (
        financial_state.current_balance_pkr
        - financial_state.reserved_upcoming_payments_pkr
        - proposed_optional_spending_pkr
    )

    if financial_state.days_until_allowance == 0:
        daily_affordable = max(0, funds_after_fixed_and_optional)
    else:
        daily_affordable = max(
            0, funds_after_fixed_and_optional // financial_state.days_until_allowance
        )

    if financial_state.essential_daily_expense_pkr == 0:
        if funds_after_fixed_and_optional >= 0:
            estimated_runway: Optional[int] = None
            runway_note = "Unlimited (0 PKR/day essential expenses)"
        else:
            estimated_runway = 0
            runway_note = (
                f"0 days (Rs. {-funds_after_fixed_and_optional} deficit from fixed/optional costs)"
            )
    else:
        if funds_after_fixed_and_optional <= 0:
            estimated_runway = 0
        else:
            estimated_runway = (
                funds_after_fixed_and_optional // financial_state.essential_daily_expense_pkr
            )
        runway_note = (
            f"{estimated_runway} day(s) at Rs. {financial_state.essential_daily_expense_pkr}/day"
        )

    is_feasible = (shortfall == 0) and (
        projected_remaining >= financial_state.safety_buffer_pkr
    )

    return FinancialForecast(
        current_balance_pkr=financial_state.current_balance_pkr,
        days_until_allowance=financial_state.days_until_allowance,
        essential_daily_expense_pkr=financial_state.essential_daily_expense_pkr,
        total_essential_expenses_pkr=total_essential,
        reserved_upcoming_payments_pkr=financial_state.reserved_upcoming_payments_pkr,
        proposed_optional_spending_pkr=proposed_optional_spending_pkr,
        safety_buffer_pkr=financial_state.safety_buffer_pkr,
        projected_remaining_balance_pkr=projected_remaining,
        surplus_pkr=surplus,
        shortfall_pkr=shortfall,
        daily_affordable_spending_pkr=daily_affordable,
        estimated_runway_days=estimated_runway,
        runway_note=runway_note,
        is_feasible=is_feasible,
    )


def _free_minutes_before(free_intervals: list[Interval], cutoff: datetime) -> int:
    total = 0
    for start, end in free_intervals:
        if start >= cutoff:
            break
        total += _minutes_between(start, min(end, cutoff))
    return total


def _free_minutes_between(
    free_intervals: list[Interval],
    window_start: datetime,
    window_end: datetime,
) -> int:
    """Count schedulable free minutes strictly inside [window_start, window_end].

    Used for deadline slack so skipped pre-completion slivers (e.g., a 29-minute
    gap below min_chunk_minutes before a task starts) never inflate the post-
    completion buffer between `completion_time` and `deadline`.
    """
    if window_end <= window_start:
        return 0
    total = 0
    for start, end in free_intervals:
        if start >= window_end:
            break
        if end <= window_start:
            continue
        total += _minutes_between(max(start, window_start), min(end, window_end))
    return total


def _classify_deadline_risk(
    task_outcomes: list[TaskScheduleOutcome],
    has_blocking_conflict: bool,
) -> DeadlineRisk:
    mandatory_outcomes = [o for o in task_outcomes if o.mandatory]
    if any(not o.meets_deadline for o in mandatory_outcomes):
        return DeadlineRisk.IMPOSSIBLE
    if not mandatory_outcomes:
        return DeadlineRisk.HIGH if has_blocking_conflict else DeadlineRisk.LOW

    min_slack = min(o.slack_minutes for o in mandatory_outcomes)
    if min_slack < 30:
        return DeadlineRisk.CRITICAL
    if min_slack < 90:
        return DeadlineRisk.HIGH
    if min_slack < 180:
        return DeadlineRisk.MODERATE
    return DeadlineRisk.LOW


def schedule_tasks(
    reference_time: datetime,
    profile: StudentProfile,
    tasks: list[AcademicTask],
    fixed_commitments: list[FixedCommitment],
    option: Optional[DecisionOption] = None,
) -> tuple[list[ScheduleBlock], list[TaskScheduleOutcome], list[str], int, bool]:
    """Build a deterministic EDF schedule respecting commitments and protected windows.

    Returns:
        (schedule_blocks, task_outcomes, conflicts, remaining_free_minutes, academic_feasible)
    """
    ref_pkt = reference_time.astimezone(PKT_TZ)
    horizon_end = compute_horizon_end(ref_pkt, tasks, fixed_commitments, option)

    conflicts: list[str] = []
    schedule_blocks: list[ScheduleBlock] = []
    blocker_intervals: list[Interval] = []

    # 1. Expand protected sleep, meal, and break windows
    protected_blocks = expand_protected_windows(
        profile.protected_windows, ref_pkt, horizon_end
    )
    schedule_blocks.extend(protected_blocks)
    for pb in protected_blocks:
        blocker_intervals.append((pb.start_time, pb.end_time))

    # 2. Active fixed commitments
    active_commitments: list[ScheduleBlock] = []
    for comm in sorted(fixed_commitments, key=lambda c: (c.start_time, c.end_time, c.id)):
        if comm.end_time <= ref_pkt:
            continue
        clipped_start = max(ref_pkt, comm.start_time)
        clipped_end = min(horizon_end, comm.end_time)
        if clipped_end <= clipped_start:
            continue
        block = ScheduleBlock(
            id=f"commitment_{comm.id}",
            title=comm.title,
            block_type=BlockType.FIXED_COMMITMENT,
            start_time=clipped_start,
            end_time=clipped_end,
            duration_minutes=_minutes_between(clipped_start, clipped_end),
            source_id=comm.id,
            is_protected=comm.is_protected,
        )
        active_commitments.append(block)
        schedule_blocks.append(block)
        blocker_intervals.append((clipped_start, clipped_end))

    # Detect pairwise commitment overlaps
    for idx, first in enumerate(active_commitments):
        for second in active_commitments[idx + 1 :]:
            ov = _overlap_minutes(
                first.start_time, first.end_time, second.start_time, second.end_time
            )
            if ov > 0:
                conflicts.append(
                    f"Fixed commitment '{first.title}' overlaps '{second.title}' by {ov} minutes."
                )

    # Detect commitment overlaps against protected sleep/meal/break windows
    for comm_blk in active_commitments:
        for prot_blk in protected_blocks:
            ov = _overlap_minutes(
                comm_blk.start_time,
                comm_blk.end_time,
                prot_blk.start_time,
                prot_blk.end_time,
            )
            if ov > 0:
                conflicts.append(
                    f"Fixed commitment '{comm_blk.title}' overlaps protected window "
                    f"'{prot_blk.title}' by {ov} minutes."
                )

    # 3. Fixed-time decision option
    option_needs_flexible_placement = False
    if option is not None and option.duration_minutes > 0:
        if option.start_time is not None:
            opt_start = option.start_time.astimezone(PKT_TZ)
            opt_end = (
                option.end_time.astimezone(PKT_TZ)
                if option.end_time is not None
                else opt_start + timedelta(minutes=option.duration_minutes)
            )
            if opt_start < ref_pkt:
                conflicts.append(
                    f"Option '{option.title}' starts at {opt_start.isoformat()} before "
                    f"reference time {ref_pkt.isoformat()}."
                )
            for comm_blk in active_commitments:
                ov = _overlap_minutes(
                    opt_start, opt_end, comm_blk.start_time, comm_blk.end_time
                )
                if ov > 0:
                    conflicts.append(
                        f"Option '{option.title}' overlaps fixed commitment "
                        f"'{comm_blk.title}' by {ov} minutes."
                    )
            for prot_blk in protected_blocks:
                ov = _overlap_minutes(
                    opt_start, opt_end, prot_blk.start_time, prot_blk.end_time
                )
                if ov > 0:
                    conflicts.append(
                        f"Option '{option.title}' overlaps protected window "
                        f"'{prot_blk.title}' by {ov} minutes."
                    )
            opt_block = ScheduleBlock(
                id=f"option_{option.id}",
                title=option.title,
                block_type=BlockType.DECISION_OPTION,
                start_time=opt_start,
                end_time=opt_end,
                duration_minutes=option.duration_minutes,
                source_id=option.id,
                is_protected=False,
            )
            schedule_blocks.append(opt_block)
            if opt_end > ref_pkt:
                blocker_intervals.append((max(ref_pkt, opt_start), min(horizon_end, opt_end)))
        else:
            option_needs_flexible_placement = True

    # 4. Compute free intervals inside [ref_pkt, horizon_end]
    free_intervals = subtract_intervals([(ref_pkt, horizon_end)], blocker_intervals)

    # 5. Schedule academic tasks using Earliest Deadline First (EDF)
    sorted_tasks = sorted(
        tasks,
        key=lambda t: (t.deadline, 0 if t.mandatory else 1, t.priority, t.id),
    )

    preliminary_results: dict[str, dict[str, Any]] = {}
    for task in sorted_tasks:
        required = task.remaining_minutes
        is_overdue = task.deadline <= ref_pkt and required > 0

        if required == 0:
            preliminary_results[task.id] = {
                "task": task,
                "required": 0,
                "scheduled": 0,
                "unfinished": 0,
                "is_overdue": False,
                "meets_deadline": True,
                "completion_time": None,
                "slack_at_placement": _free_minutes_before(free_intervals, task.deadline),
            }
            continue

        if is_overdue:
            conflicts.append(
                f"Task '{task.title}' is overdue (deadline {task.deadline.isoformat()} <= "
                f"reference time) with {required} minutes remaining."
            )
            preliminary_results[task.id] = {
                "task": task,
                "required": required,
                "scheduled": 0,
                "unfinished": required,
                "is_overdue": True,
                "meets_deadline": False,
                "completion_time": None,
                "slack_at_placement": -required,
            }
            continue

        scheduled_for_task = 0
        last_end: Optional[datetime] = None
        used_intervals: list[Interval] = []

        if not task.splittable:
            # Find earliest contiguous free interval before deadline that fits `required`
            placed = False
            for slot_start, slot_end in free_intervals:
                if slot_start >= task.deadline:
                    break
                usable_end = min(slot_end, task.deadline)
                if _minutes_between(slot_start, usable_end) >= required:
                    alloc_end = slot_start + timedelta(minutes=required)
                    schedule_blocks.append(
                        ScheduleBlock(
                            id=f"task_{task.id}_1",
                            title=task.title,
                            block_type=BlockType.ACADEMIC_TASK,
                            start_time=slot_start,
                            end_time=alloc_end,
                            duration_minutes=required,
                            source_id=task.id,
                            is_protected=False,
                        )
                    )
                    used_intervals.append((slot_start, alloc_end))
                    scheduled_for_task = required
                    last_end = alloc_end
                    placed = True
                    break
            if not placed:
                conflicts.append(
                    f"Non-splittable task '{task.title}' requires {required} contiguous "
                    f"minutes before {task.deadline.isoformat()}, but no single slot fits."
                )
        else:
            remaining_to_allocate = required
            chunk_index = 1
            for slot_start, slot_end in free_intervals:
                if remaining_to_allocate <= 0 or slot_start >= task.deadline:
                    break
                usable_end = min(slot_end, task.deadline)
                slot_len = _minutes_between(slot_start, usable_end)
                min_chunk = min(task.min_chunk_minutes, remaining_to_allocate)
                if slot_len < min_chunk:
                    continue
                take = min(slot_len, remaining_to_allocate)
                alloc_end = slot_start + timedelta(minutes=take)
                schedule_blocks.append(
                    ScheduleBlock(
                        id=f"task_{task.id}_{chunk_index}",
                        title=task.title,
                        block_type=BlockType.ACADEMIC_TASK,
                        start_time=slot_start,
                        end_time=alloc_end,
                        duration_minutes=take,
                        source_id=task.id,
                        is_protected=False,
                    )
                )
                used_intervals.append((slot_start, alloc_end))
                scheduled_for_task += take
                remaining_to_allocate -= take
                last_end = alloc_end
                chunk_index += 1

            if remaining_to_allocate > 0:
                conflicts.append(
                    f"Insufficient time before {task.deadline.isoformat()} for task "
                    f"'{task.title}': {remaining_to_allocate} of {required} minutes unfinished."
                )

        if used_intervals:
            free_intervals = subtract_intervals(free_intervals, used_intervals)

        unfinished = required - scheduled_for_task
        preliminary_results[task.id] = {
            "task": task,
            "required": required,
            "scheduled": scheduled_for_task,
            "unfinished": unfinished,
            "is_overdue": False,
            "meets_deadline": unfinished == 0,
            "completion_time": last_end if unfinished == 0 else None,
            "slack_at_placement": (
                -unfinished
                if unfinished > 0
                else (
                    _free_minutes_between(free_intervals, last_end, task.deadline)
                    if last_end is not None
                    else _free_minutes_before(free_intervals, task.deadline)
                )
            ),
        }

    # 6. Place flexible-time decision option after mandatory tasks if needed
    if option is not None and option_needs_flexible_placement:
        placed_option = False
        for slot_start, slot_end in free_intervals:
            if _minutes_between(slot_start, slot_end) >= option.duration_minutes:
                opt_end = slot_start + timedelta(minutes=option.duration_minutes)
                schedule_blocks.append(
                    ScheduleBlock(
                        id=f"option_{option.id}",
                        title=option.title,
                        block_type=BlockType.DECISION_OPTION,
                        start_time=slot_start,
                        end_time=opt_end,
                        duration_minutes=option.duration_minutes,
                        source_id=option.id,
                        is_protected=False,
                    )
                )
                free_intervals = subtract_intervals(free_intervals, [(slot_start, opt_end)])
                placed_option = True
                break
        if not placed_option:
            conflicts.append(
                f"Insufficient contiguous free time ({option.duration_minutes} minutes) "
                f"in planning horizon to schedule flexible option '{option.title}'."
            )

    # 7. Compute final per-task outcomes with EDF deadline slack
    task_outcomes: list[TaskScheduleOutcome] = []
    for task in sorted_tasks:
        res = preliminary_results[task.id]
        slack = res["slack_at_placement"]
        task_outcomes.append(
            TaskScheduleOutcome(
                task_id=task.id,
                title=task.title,
                deadline=task.deadline,
                mandatory=task.mandatory,
                required_minutes=res["required"],
                scheduled_minutes=res["scheduled"],
                unfinished_minutes=res["unfinished"],
                is_overdue_at_reference=res["is_overdue"],
                meets_deadline=res["meets_deadline"],
                slack_minutes=slack,
                completion_time=res["completion_time"],
            )
        )

    remaining_free_minutes = sum(_minutes_between(s, e) for s, e in free_intervals)
    mandatory_ok = all(o.meets_deadline for o in task_outcomes if o.mandatory)
    academic_feasible = mandatory_ok and len(conflicts) == 0

    schedule_blocks.sort(key=lambda b: (b.start_time, b.end_time, b.id))
    return schedule_blocks, task_outcomes, conflicts, remaining_free_minutes, academic_feasible


def _compute_minimum_changes(
    option: DecisionOption,
    financial_forecast: FinancialForecast,
    task_outcomes: list[TaskScheduleOutcome],
    conflicts: list[str],
) -> list[str]:
    """Derive concrete, deterministic minimum changes required to resolve conflicts."""
    changes: list[str] = []

    if financial_forecast.shortfall_pkr > 0:
        shortfall = financial_forecast.shortfall_pkr
        if option.cost_pkr >= shortfall:
            max_affordable = option.cost_pkr - shortfall
            changes.append(
                f"Reduce option spending by at least Rs. {shortfall} "
                f"(maximum affordable cost: Rs. {max_affordable})."
            )
        else:
            base_deficit = shortfall - option.cost_pkr
            changes.append(
                f"Baseline budget has a Rs. {base_deficit} deficit even at Rs. 0 optional "
                f"spending; add Rs. {shortfall} in funds or cut essential/reserved costs."
            )
    elif (
        financial_forecast.safety_buffer_pkr > 0
        and financial_forecast.projected_remaining_balance_pkr
        < financial_forecast.safety_buffer_pkr
    ):
        gap = (
            financial_forecast.safety_buffer_pkr
            - financial_forecast.projected_remaining_balance_pkr
        )
        changes.append(
            f"Reduce spending by at least Rs. {gap} to maintain the Rs. "
            f"{financial_forecast.safety_buffer_pkr} safety buffer."
        )

    for outcome in task_outcomes:
        if outcome.unfinished_minutes > 0:
            if outcome.is_overdue_at_reference:
                changes.append(
                    f"Task '{outcome.title}' is already overdue; request a deadline extension "
                    f"providing at least {outcome.unfinished_minutes} minutes of work time."
                )
            elif option.duration_minutes > 0:
                if option.duration_minutes >= outcome.unfinished_minutes:
                    max_opt_duration = option.duration_minutes - outcome.unfinished_minutes
                    changes.append(
                        f"Free at least {outcome.unfinished_minutes} minutes before "
                        f"{outcome.deadline.strftime('%Y-%m-%d %H:%M %Z')} for '{outcome.title}' "
                        f"(shorten '{option.title}' to <= {max_opt_duration} minutes or postpone)."
                    )
                else:
                    changes.append(
                        f"Even postponing '{option.title}' leaves at least "
                        f"{outcome.unfinished_minutes - option.duration_minutes} minutes short "
                        f"for '{outcome.title}'; request an extension or reduce scope."
                    )
            else:
                changes.append(
                    f"Task '{outcome.title}' lacks {outcome.unfinished_minutes} minutes before "
                    f"{outcome.deadline.strftime('%Y-%m-%d %H:%M %Z')}; request an extension "
                    f"or trim scope."
                )

    for conflict in conflicts:
        if "overlaps" in conflict and conflict not in changes:
            changes.append(f"Resolve schedule overlap: {conflict}")

    return changes


def evaluate_option(
    scenario: DecisionScenario,
    option: DecisionOption,
    verify: bool = True,
) -> OptionEvaluation:
    """Deterministically evaluate a single DecisionOption against a DecisionScenario."""
    (
        schedule_blocks,
        task_outcomes,
        conflicts,
        remaining_free_minutes,
        academic_feasible,
    ) = schedule_tasks(
        reference_time=scenario.reference_time,
        profile=scenario.profile,
        tasks=scenario.tasks,
        fixed_commitments=scenario.fixed_commitments,
        option=option,
    )

    financial_forecast = forecast_finances(
        scenario.financial_state, proposed_optional_spending_pkr=option.cost_pkr
    )
    financial_feasible = financial_forecast.is_feasible
    overall_feasible = academic_feasible and financial_feasible
    deadline_risk = _classify_deadline_risk(
        task_outcomes, has_blocking_conflict=len(conflicts) > 0
    )
    total_unfinished = sum(o.unfinished_minutes for o in task_outcomes)
    minimum_changes = _compute_minimum_changes(
        option, financial_forecast, task_outcomes, conflicts
    )

    # Placeholder verification before independent verification attaches
    from core.schemas import VerificationResult

    placeholder_verification = VerificationResult(
        status=VerificationStatus.VERIFIED if overall_feasible else VerificationStatus.REJECTED,
        option_id=option.id,
    )

    evaluation = OptionEvaluation(
        option=option,
        academic_feasible=academic_feasible,
        financial_feasible=financial_feasible,
        overall_feasible=overall_feasible,
        deadline_risk=deadline_risk,
        remaining_free_minutes=remaining_free_minutes,
        total_unfinished_minutes=total_unfinished,
        opportunity_cost_minutes=option.duration_minutes,
        opportunity_cost_pkr=option.cost_pkr,
        schedule_blocks=schedule_blocks,
        task_outcomes=task_outcomes,
        conflicts=conflicts,
        minimum_changes_needed=minimum_changes,
        financial_forecast=financial_forecast,
        verification=placeholder_verification,
    )

    if verify:
        from core.verifier import verify_option_evaluation

        verification = verify_option_evaluation(scenario, evaluation)
        evaluation = evaluation.model_copy(update={"verification": verification})
        # Verification is authoritative: never leave overall_feasible True if REJECTED
        if verification.status != VerificationStatus.VERIFIED:
            evaluation = evaluation.model_copy(update={"overall_feasible": False})

    return evaluation


def compare_options(scenario: DecisionScenario) -> DecisionResult:
    """Evaluate and independently verify every option in a DecisionScenario."""
    from core.verifier import generate_deterministic_fallback

    audit_log: list[AuditEntry] = []
    evaluations: list[OptionEvaluation] = []

    for option in scenario.options:
        ev = evaluate_option(scenario, option, verify=True)
        evaluations.append(ev)
        audit_log.extend(ev.verification.audit_entries)

    verified_options = [
        ev for ev in evaluations if ev.verification.status == VerificationStatus.VERIFIED
    ]

    recommended_id: Optional[str] = None
    fallback_evaluation: Optional[OptionEvaluation] = None
    has_feasible = len(verified_options) > 0

    if verified_options:
        # Rank verified options conservatively: highest projected balance,
        # then most remaining free time, then option ID for full determinism.
        best = max(
            verified_options,
            key=lambda ev: (
                ev.financial_forecast.projected_remaining_balance_pkr,
                ev.remaining_free_minutes,
                ev.option.id,
            ),
        )
        recommended_id = best.option.id
        summary = (
            f"{len(verified_options)} of {len(evaluations)} option(s) verified feasible. "
            f"Recommended: '{best.option.title}' (projected balance: Rs. "
            f"{best.financial_forecast.projected_remaining_balance_pkr}, "
            f"remaining free time: {best.remaining_free_minutes} min)."
        )
    else:
        fallback_evaluation, fb_audits, fb_msg = generate_deterministic_fallback(scenario)
        audit_log.extend(fb_audits)
        if fallback_evaluation is not None:
            has_feasible = True
            recommended_id = fallback_evaluation.option.id
            summary = (
                f"None of the {len(evaluations)} proposed option(s) passed verification. "
                f"Deterministic fallback verified: '{fallback_evaluation.option.title}' "
                f"(projected balance: Rs. "
                f"{fallback_evaluation.financial_forecast.projected_remaining_balance_pkr}, "
                f"remaining free time: {fallback_evaluation.remaining_free_minutes} min)."
            )
        else:
            summary = (
                f"No feasible option found among {len(evaluations)} proposed option(s). "
                f"{fb_msg}"
            )

    audit_log.append(
        AuditEntry(
            timestamp=scenario.reference_time,
            stage="decision_comparison",
            option_id=recommended_id,
            status="FEASIBLE" if has_feasible else "NO_FEASIBLE_SOLUTION",
            summary=summary,
            details={
                "total_options": len(evaluations),
                "verified_count": len(verified_options),
                "recommended_option_id": recommended_id,
                "used_fallback": fallback_evaluation is not None,
            },
        )
    )

    return DecisionResult(
        scenario_id=scenario.id,
        reference_time=scenario.reference_time,
        recommended_option_id=recommended_id,
        has_feasible_option=has_feasible,
        option_evaluations=evaluations,
        assumptions=list(scenario.assumptions),
        fallback_evaluation=fallback_evaluation,
        audit_log=audit_log,
        summary=summary,
    )


def replan_after_disruption(
    scenario: DecisionScenario,
    lost_minutes: int = 0,
    additional_expense_pkr: int = 0,
    completed_task_minutes: Optional[dict[str, int]] = None,
    new_reference_time: Optional[datetime] = None,
    disruption_reason: str = "Unexpected disruption",
) -> DecisionResult:
    """Recalculate schedules and finances after lost time or unexpected expenses.

    Preserves completed work and existing commitments, reschedules unfinished
    work from the updated reference time, and reports impossible deadlines honestly.
    """
    if lost_minutes < 0:
        raise ValueError("lost_minutes must be non-negative.")
    if additional_expense_pkr < 0:
        raise ValueError("additional_expense_pkr must be non-negative.")

    if new_reference_time is not None:
        if (
            new_reference_time.tzinfo is None
            or new_reference_time.tzinfo.utcoffset(new_reference_time) is None
        ):
            raise ValueError("new_reference_time must be timezone-aware.")
        updated_ref = new_reference_time.astimezone(PKT_TZ)
        if updated_ref < scenario.reference_time:
            raise ValueError(
                "new_reference_time cannot be earlier than scenario.reference_time."
            )
    else:
        updated_ref = scenario.reference_time + timedelta(minutes=lost_minutes)

    completed_map = completed_task_minutes or {}
    known_task_ids = {t.id for t in scenario.tasks}
    unknown_ids = sorted(set(completed_map.keys()) - known_task_ids)
    if unknown_ids:
        raise ValueError(f"Unknown task IDs in completed_task_minutes: {unknown_ids}")

    updated_tasks: list[AcademicTask] = []
    for task in scenario.tasks:
        added = completed_map.get(task.id, 0)
        if added < 0:
            raise ValueError(
                f"Additional completed minutes for task '{task.id}' must be non-negative."
            )
        new_completed = min(task.total_duration_minutes, task.completed_minutes + added)
        updated_tasks.append(task.model_copy(update={"completed_minutes": new_completed}))

    updated_financial = scenario.financial_state.model_copy(
        update={
            "reserved_upcoming_payments_pkr": (
                scenario.financial_state.reserved_upcoming_payments_pkr
                + additional_expense_pkr
            )
        }
    )

    updated_scenario = scenario.model_copy(
        update={
            "reference_time": updated_ref,
            "tasks": updated_tasks,
            "financial_state": updated_financial,
        }
    )

    result = compare_options(updated_scenario)
    recovery_entry = AuditEntry(
        timestamp=updated_ref,
        stage="recovery_replan",
        option_id=result.recommended_option_id,
        status="RECOVERED" if result.has_feasible_option else "IMPOSSIBLE_DEADLINE",
        summary=(
            f"Replanned after disruption ({disruption_reason}): "
            f"reference moved from {scenario.reference_time.isoformat()} to "
            f"{updated_ref.isoformat()}, additional expense Rs. {additional_expense_pkr}."
        ),
        details={
            "previous_reference_time": scenario.reference_time.isoformat(),
            "new_reference_time": updated_ref.isoformat(),
            "lost_minutes": lost_minutes,
            "additional_expense_pkr": additional_expense_pkr,
            "completed_task_minutes": completed_map,
        },
    )
    return result.model_copy(update={"audit_log": [recovery_entry, *result.audit_log]})


def _parse_deadline_value(val: Any) -> datetime:
    """Parse an editable deadline assumption value into Asia/Karachi datetime."""
    if isinstance(val, datetime):
        dt = val
    elif isinstance(val, str):
        text = val.strip()
        if not text:
            raise ValueError("Deadline value cannot be empty.")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"Malformed ISO deadline value: '{val}'") from exc
    else:
        raise ValueError(f"Unsupported deadline value type: {type(val).__name__}")

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        dt = dt.replace(tzinfo=PKT_TZ)
    else:
        dt = dt.astimezone(PKT_TZ)
    return dt.replace(second=0, microsecond=0)


def recalculate_with_assumptions(
    scenario: DecisionScenario,
    updated_assumptions: list[Assumption],
) -> DecisionResult:
    """Deterministically apply updated assumptions and recalculate everything.

    Makes zero external or Gemini API calls. Supported structured assumption keys:
    - financial.current_balance_pkr
    - financial.days_until_allowance
    - financial.essential_daily_expense_pkr
    - financial.reserved_upcoming_payments_pkr
    - financial.safety_buffer_pkr
    - option.<option_id>.cost_pkr
    - option.<option_id>.duration_minutes
    - task.<task_id>.total_duration_minutes
    - task.<task_id>.completed_minutes
    - task.<task_id>.remaining_minutes
    - task.<task_id>.deadline (or task.<task_id>.deadline_iso)
    - profile.min_sleep_minutes
    """
    data = scenario.model_dump()

    # Merge updated assumptions by id (or key), preserving order
    merged_assumptions = [a.model_dump() for a in scenario.assumptions]
    applied_changes: list[str] = []

    for upd in updated_assumptions:
        upd_dict = upd.model_dump()
        replaced = False
        for idx, existing in enumerate(merged_assumptions):
            if existing["id"] == upd.id or existing["key"] == upd.key:
                merged_assumptions[idx] = upd_dict
                replaced = True
                break
        if not replaced:
            merged_assumptions.append(upd_dict)

        key = upd.key.strip()
        val = upd.value

        if key.startswith("financial."):
            field_name = key.split(".", 1)[1]
            if field_name not in data["financial_state"]:
                raise ValueError(f"Unknown financial assumption key: '{key}'")
            data["financial_state"][field_name] = int(val)
            applied_changes.append(f"{key}={int(val)}")

        elif key.startswith("option."):
            parts = key.split(".")
            if len(parts) != 3:
                raise ValueError(f"Malformed option assumption key: '{key}'")
            _, opt_id, field_name = parts
            matched_opt = next((o for o in data["options"] if o["id"] == opt_id), None)
            if matched_opt is None:
                raise ValueError(f"Unknown option ID '{opt_id}' in assumption '{key}'")
            if field_name == "cost_pkr":
                matched_opt["cost_pkr"] = int(val)
            elif field_name == "duration_minutes":
                new_dur = int(val)
                matched_opt["duration_minutes"] = new_dur
                if matched_opt.get("start_time") is not None:
                    if new_dur == 0:
                        matched_opt["start_time"] = None
                        matched_opt["end_time"] = None
                    else:
                        start_dt = matched_opt["start_time"]
                        if isinstance(start_dt, str):
                            start_dt = datetime.fromisoformat(start_dt)
                        matched_opt["end_time"] = start_dt + timedelta(minutes=new_dur)
            else:
                raise ValueError(f"Unsupported option assumption field: '{field_name}'")
            applied_changes.append(f"{key}={int(val)}")

        elif key.startswith("task."):
            parts = key.split(".")
            if len(parts) != 3:
                raise ValueError(f"Malformed task assumption key: '{key}'")
            _, task_id, field_name = parts
            matched_task = next((t for t in data["tasks"] if t["id"] == task_id), None)
            if matched_task is None:
                raise ValueError(f"Unknown task ID '{task_id}' in assumption '{key}'")
            if field_name == "total_duration_minutes":
                matched_task["total_duration_minutes"] = int(val)
            elif field_name == "completed_minutes":
                matched_task["completed_minutes"] = int(val)
            elif field_name == "remaining_minutes":
                rem = int(val)
                if rem < 0:
                    raise ValueError("remaining_minutes must be non-negative.")
                matched_task["total_duration_minutes"] = (
                    matched_task["completed_minutes"] + rem
                )
                applied_changes.append(f"{key}={rem}")
            elif field_name in ("deadline", "deadline_iso"):
                new_deadline = _parse_deadline_value(val)
                matched_task["deadline"] = new_deadline
                for existing in merged_assumptions:
                    if existing["id"] == upd.id or existing["key"] == upd.key:
                        existing["value"] = new_deadline.isoformat()
                        break
                applied_changes.append(f"{key}={new_deadline.isoformat()}")
            else:
                raise ValueError(f"Unsupported task assumption field: '{field_name}'")
            if field_name in ("total_duration_minutes", "completed_minutes"):
                applied_changes.append(f"{key}={int(val)}")

        elif key == "profile.min_sleep_minutes":
            new_sleep = int(val)
            data["profile"]["min_sleep_minutes"] = new_sleep
            for win in data["profile"]["protected_windows"]:
                if win["category"] == "sleep":
                    win["duration_minutes"] = new_sleep
                    break
            applied_changes.append(f"{key}={new_sleep}")

    data["assumptions"] = merged_assumptions
    revalidated = DecisionScenario.model_validate(data)
    result = compare_options(revalidated)

    assumption_entry = AuditEntry(
        timestamp=revalidated.reference_time,
        stage="assumption_recalculation",
        option_id=result.recommended_option_id,
        status="RECALCULATED",
        summary=(
            f"Recalculated deterministically with {len(updated_assumptions)} updated "
            f"assumption(s): {', '.join(applied_changes) if applied_changes else 'metadata only'}."
        ),
        details={"applied_changes": applied_changes},
    )
    return result.model_copy(update={"audit_log": [assumption_entry, *result.audit_log]})


# ---------------------------------------------------------------------------
# Demo Data Loading & Runtime Relative-Date Resolution
# ---------------------------------------------------------------------------

_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _resolve_relative_datetime(
    spec: dict[str, Any],
    base_date: date,
    reference_time: Optional[datetime] = None,
) -> datetime:
    """Resolve a relative date spec into a timezone-aware Asia/Karachi datetime.

    Supports either:
    - {"day_offset": int, "hour": int, "minute": int} anchored to `base_date`
    - {"offset_minutes": int} anchored to `reference_time`
    """
    if "offset_minutes" in spec:
        if reference_time is None:
            raise ValueError("offset_minutes requires an anchor reference_time.")
        return reference_time + timedelta(minutes=int(spec["offset_minutes"]))
    target_day = base_date + timedelta(days=int(spec.get("day_offset", 0)))
    return datetime(
        target_day.year,
        target_day.month,
        target_day.day,
        int(spec["hour"]),
        int(spec["minute"]),
        tzinfo=PKT_TZ,
    )


def load_demo_profiles(
    profiles_path: Path | str = _DEFAULT_DATA_DIR / "profiles.json",
) -> list[StudentProfile]:
    """Load and validate synthetic student profiles from JSON."""
    raw = json.loads(Path(profiles_path).read_text(encoding="utf-8"))
    return [StudentProfile.model_validate(item) for item in raw]


def resolve_scenario_template(
    template: dict[str, Any],
    profiles_by_id: dict[str, StudentProfile],
    reference_time: Optional[datetime] = None,
) -> DecisionScenario:
    """Resolve one relative-date scenario template into a validated DecisionScenario."""
    anchor = (
        reference_time.astimezone(PKT_TZ)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    base_date = anchor.date()

    if "reference_time_spec" in template:
        resolved_ref = _resolve_relative_datetime(
            template["reference_time_spec"], base_date
        )
    else:
        resolved_ref = anchor

    profile_id = template["profile_id"]
    if profile_id not in profiles_by_id:
        raise ValueError(f"Scenario '{template['id']}' references unknown profile '{profile_id}'.")
    profile = profiles_by_id[profile_id]

    tasks: list[AcademicTask] = []
    for t in template.get("tasks", []):
        tasks.append(
            AcademicTask(
                id=t["id"],
                title=t["title"],
                course=t.get("course", ""),
                total_duration_minutes=t["total_duration_minutes"],
                completed_minutes=t.get("completed_minutes", 0),
                deadline=_resolve_relative_datetime(t["deadline_spec"], base_date, resolved_ref),
                mandatory=t.get("mandatory", True),
                splittable=t.get("splittable", True),
                min_chunk_minutes=t.get("min_chunk_minutes", 30),
                priority=t.get("priority", 1),
            )
        )

    commitments: list[FixedCommitment] = []
    for c in template.get("fixed_commitments", []):
        commitments.append(
            FixedCommitment(
                id=c["id"],
                title=c["title"],
                category=c.get("category", "other"),
                start_time=_resolve_relative_datetime(c["start_spec"], base_date, resolved_ref),
                end_time=_resolve_relative_datetime(c["end_spec"], base_date, resolved_ref),
                is_protected=c.get("is_protected", True),
            )
        )

    options: list[DecisionOption] = []
    for o in template.get("options", []):
        start_dt = (
            _resolve_relative_datetime(o["start_spec"], base_date, resolved_ref)
            if o.get("start_spec") is not None
            else None
        )
        end_dt = (
            _resolve_relative_datetime(o["end_spec"], base_date, resolved_ref)
            if o.get("end_spec") is not None
            else None
        )
        options.append(
            DecisionOption(
                id=o["id"],
                title=o["title"],
                description=o.get("description", ""),
                cost_pkr=o.get("cost_pkr", 0),
                duration_minutes=o.get("duration_minutes", 0),
                start_time=start_dt,
                end_time=end_dt,
                is_postponement=o.get("is_postponement", False),
                source=o.get("source", "user"),
            )
        )

    assumptions = [Assumption.model_validate(a) for a in template.get("assumptions", [])]

    return DecisionScenario(
        id=template["id"],
        title=template["title"],
        description=template.get("description", ""),
        reference_time=resolved_ref,
        profile=profile,
        financial_state=FinancialState.model_validate(template["financial_state"]),
        tasks=tasks,
        fixed_commitments=commitments,
        options=options,
        assumptions=assumptions,
    )


def load_demo_scenarios(
    reference_time: Optional[datetime] = None,
    scenarios_path: Path | str = _DEFAULT_DATA_DIR / "scenarios.json",
    profiles_path: Path | str = _DEFAULT_DATA_DIR / "profiles.json",
) -> list[DecisionScenario]:
    """Load all demo scenarios and resolve relative dates against `reference_time`."""
    profiles = load_demo_profiles(profiles_path)
    profiles_by_id = {p.id: p for p in profiles}
    raw_scenarios = json.loads(Path(scenarios_path).read_text(encoding="utf-8"))
    return [
        resolve_scenario_template(item, profiles_by_id, reference_time=reference_time)
        for item in raw_scenarios
    ]
