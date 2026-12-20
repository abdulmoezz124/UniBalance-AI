"""Independent deterministic verification and fallback engine for UniBalance AI.

Never trusts AI-provided arithmetic, feasibility labels, or schedule summaries.
Every financial total, deadline, commitment, protected sleep/rest window, and
task duration is recomputed independently from the authoritative DecisionScenario.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Optional

from core.schemas import (
    AssumptionSource,
    AuditEntry,
    BlockType,
    DailyWindow,
    DecisionOption,
    DecisionScenario,
    FinancialState,
    OptionEvaluation,
    PKT_TZ,
    ProposedPlan,
    ScheduleBlock,
    VerificationCheck,
    VerificationResult,
    VerificationStatus,
)

Interval = tuple[datetime, datetime]


def _minutes_between(start: datetime, end: datetime) -> int:
    return int((end - start).total_seconds() // 60)


def _overlap_minutes(
    a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime
) -> int:
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    if end <= start:
        return 0
    return _minutes_between(start, end)


def _merge_intervals(intervals: list[Interval]) -> list[Interval]:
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


def _subtract_intervals(base: list[Interval], blockers: list[Interval]) -> list[Interval]:
    merged_base = _merge_intervals(base)
    merged_blockers = _merge_intervals(blockers)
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


def _independent_protected_intervals(
    protected_windows: list[DailyWindow],
    window_start: datetime,
    window_end: datetime,
) -> list[tuple[str, str, datetime, datetime]]:
    """Independently expand daily sleep, meal, and break windows in Asia/Karachi."""
    if window_end <= window_start or not protected_windows:
        return []
    start_pkt = window_start.astimezone(PKT_TZ)
    end_pkt = window_end.astimezone(PKT_TZ)
    first_day = start_pkt.date() - timedelta(days=1)
    last_day = end_pkt.date() + timedelta(days=1)

    expanded: list[tuple[str, str, datetime, datetime]] = []
    current_day = first_day
    while current_day <= last_day:
        day_midnight = datetime(
            current_day.year, current_day.month, current_day.day, 0, 0, tzinfo=PKT_TZ
        )
        for win in protected_windows:
            raw_start = day_midnight + timedelta(minutes=win.start_minute_of_day)
            raw_end = raw_start + timedelta(minutes=win.duration_minutes)
            if raw_end > start_pkt and raw_start < end_pkt:
                expanded.append((win.category, win.label, raw_start, raw_end))
        current_day += timedelta(days=1)
    return expanded


def _independent_financial_totals(
    financial_state: FinancialState, cost_pkr: int
) -> dict[str, Any]:
    """Recompute financial totals from scratch without trusting engine or AI outputs."""
    total_essential = (
        financial_state.days_until_allowance * financial_state.essential_daily_expense_pkr
    )
    projected_balance = (
        financial_state.current_balance_pkr
        - total_essential
        - financial_state.reserved_upcoming_payments_pkr
        - cost_pkr
    )
    surplus = max(0, projected_balance)
    shortfall = max(0, -projected_balance)
    feasible = (shortfall == 0) and (projected_balance >= financial_state.safety_buffer_pkr)
    return {
        "total_essential_pkr": total_essential,
        "projected_balance_pkr": projected_balance,
        "surplus_pkr": surplus,
        "shortfall_pkr": shortfall,
        "financial_feasible": feasible,
    }


def _independent_horizon_end(
    scenario: DecisionScenario,
    option: Optional[DecisionOption],
    proposal: ProposedPlan,
) -> datetime:
    ref = scenario.reference_time.astimezone(PKT_TZ)
    candidates: list[datetime] = [ref]
    for task in scenario.tasks:
        if task.deadline > ref:
            candidates.append(task.deadline)
    for comm in scenario.fixed_commitments:
        if comm.end_time > ref:
            candidates.append(comm.end_time)
    if option is not None and option.end_time is not None and option.end_time > ref:
        candidates.append(option.end_time)
    for blk in proposal.schedule_blocks:
        if blk.end_time > ref:
            candidates.append(blk.end_time)
    horizon_end = max(candidates)
    if horizon_end == ref:
        horizon_end = ref + timedelta(hours=24)
    return horizon_end


def verify_proposal(
    scenario: DecisionScenario,
    proposal: ProposedPlan,
) -> VerificationResult:
    """Independently verify a proposed option and schedule against a DecisionScenario.

    Returns VerificationResult with status VERIFIED, REJECTED, or NEEDS_INPUT,
    per-rule checks, expected-vs-proposed discrepancies, corrective suggestions,
    and structured AuditEntries.
    """
    ref_pkt = scenario.reference_time.astimezone(PKT_TZ)
    checks: list[VerificationCheck] = []
    rejection_reasons: list[str] = []
    discrepancies: list[dict[str, Any]] = []
    suggestions: list[str] = []
    audit_entries: list[AuditEntry] = []

    def _record_check(
        name: str,
        passed: bool,
        message: str,
        severity: str = "info",
        expected: Any = None,
        proposed: Any = None,
        suggestion: Optional[str] = None,
    ) -> None:
        checks.append(
            VerificationCheck(
                check_name=name,
                passed=passed,
                severity=severity if not passed else "info",
                message=message,
                expected=expected,
                proposed=proposed,
            )
        )
        if not passed:
            rejection_reasons.append(message)
            if expected is not None or proposed is not None:
                discrepancies.append(
                    {
                        "check_name": name,
                        "expected": expected,
                        "proposed": proposed,
                        "message": message,
                    }
                )
            if suggestion and suggestion not in suggestions:
                suggestions.append(suggestion)

    # 1. Resolve authoritative option & check for missing inputs (NEEDS_INPUT)
    matched_option = next(
        (opt for opt in scenario.options if opt.id == proposal.option_id), None
    )
    if matched_option is None:
        if proposal.proposed_cost_pkr is None or proposal.proposed_duration_minutes is None:
            msg = (
                f"Option '{proposal.option_id}' is not defined in scenario and proposal "
                f"omits proposed_cost_pkr or proposed_duration_minutes."
            )
            checks.append(
                VerificationCheck(
                    check_name="input_completeness",
                    passed=False,
                    severity="warning",
                    message=msg,
                    expected="Known option_id or explicit cost_pkr and duration_minutes",
                    proposed={
                        "option_id": proposal.option_id,
                        "proposed_cost_pkr": proposal.proposed_cost_pkr,
                        "proposed_duration_minutes": proposal.proposed_duration_minutes,
                    },
                )
            )
            suggestions.append(
                "Provide option cost (PKR) and duration (minutes) before verification."
            )
            audit_entries.append(
                AuditEntry(
                    timestamp=ref_pkt,
                    stage="verification",
                    option_id=proposal.option_id,
                    status=VerificationStatus.NEEDS_INPUT.value,
                    summary=msg,
                    details={"missing_fields": ["option_definition"]},
                )
            )
            return VerificationResult(
                status=VerificationStatus.NEEDS_INPUT,
                option_id=proposal.option_id,
                checks=checks,
                rejection_reasons=[msg],
                discrepancies=[
                    {
                        "check_name": "input_completeness",
                        "expected": "Known option or explicit cost & duration",
                        "proposed": proposal.option_id,
                        "message": msg,
                    }
                ],
                corrective_suggestions=suggestions,
                audit_entries=audit_entries,
            )

    # 2. Validate numeric input validity (invalid negative values / mismatched option specs)
    input_valid = True
    if proposal.proposed_cost_pkr is not None and proposal.proposed_cost_pkr < 0:
        input_valid = False
        _record_check(
            "input_validity",
            False,
            f"Proposed cost cannot be negative ({proposal.proposed_cost_pkr} PKR).",
            severity="error",
            expected=">= 0",
            proposed=proposal.proposed_cost_pkr,
            suggestion="Provide a non-negative integer PKR cost.",
        )
    if proposal.proposed_duration_minutes is not None and proposal.proposed_duration_minutes < 0:
        input_valid = False
        _record_check(
            "input_validity",
            False,
            f"Proposed duration cannot be negative ({proposal.proposed_duration_minutes} min).",
            severity="error",
            expected=">= 0",
            proposed=proposal.proposed_duration_minutes,
            suggestion="Provide a non-negative integer duration in minutes.",
        )

    authoritative_cost = (
        matched_option.cost_pkr
        if matched_option is not None
        else max(0, proposal.proposed_cost_pkr or 0)
    )
    authoritative_duration = (
        matched_option.duration_minutes
        if matched_option is not None
        else max(0, proposal.proposed_duration_minutes or 0)
    )

    if matched_option is not None:
        if (
            proposal.proposed_cost_pkr is not None
            and proposal.proposed_cost_pkr != matched_option.cost_pkr
        ):
            input_valid = False
            _record_check(
                "option_cost_consistency",
                False,
                f"Proposed cost ({proposal.proposed_cost_pkr} PKR) does not match "
                f"authoritative option cost ({matched_option.cost_pkr} PKR).",
                severity="error",
                expected=matched_option.cost_pkr,
                proposed=proposal.proposed_cost_pkr,
                suggestion=f"Use authoritative option cost of Rs. {matched_option.cost_pkr}.",
            )
        if (
            proposal.proposed_duration_minutes is not None
            and proposal.proposed_duration_minutes != matched_option.duration_minutes
        ):
            input_valid = False
            _record_check(
                "option_duration_consistency",
                False,
                f"Proposed duration ({proposal.proposed_duration_minutes} min) does not match "
                f"authoritative option duration ({matched_option.duration_minutes} min).",
                severity="error",
                expected=matched_option.duration_minutes,
                proposed=proposal.proposed_duration_minutes,
                suggestion=(
                    f"Use authoritative option duration of {matched_option.duration_minutes} min."
                ),
            )
    if input_valid:
        _record_check(
            "input_validity",
            True,
            "Authoritative option inputs and value bounds are valid.",
        )

    # 3. Check for overlapping schedule blocks
    sorted_blocks = sorted(
        proposal.schedule_blocks, key=lambda b: (b.start_time, b.end_time, b.id)
    )
    overlaps_found: list[str] = []
    for idx, first in enumerate(sorted_blocks):
        for second in sorted_blocks[idx + 1 :]:
            if second.start_time >= first.end_time:
                break
            ov = _overlap_minutes(
                first.start_time, first.end_time, second.start_time, second.end_time
            )
            if ov > 0:
                overlaps_found.append(
                    f"'{first.title}' ({first.block_type.value}) overlaps "
                    f"'{second.title}' ({second.block_type.value}) by {ov} min"
                )
    if overlaps_found:
        _record_check(
            "no_overlaps",
            False,
            f"Schedule contains overlapping blocks: {'; '.join(overlaps_found)}.",
            severity="error",
            expected=0,
            proposed=len(overlaps_found),
            suggestion="Remove or reschedule overlapping blocks so timeline intervals are disjoint.",
        )
    else:
        _record_check("no_overlaps", True, "No overlapping schedule blocks detected.")

    # 4. Check block start times relative to reference_time
    past_blocks = [
        b
        for b in sorted_blocks
        if b.block_type in (BlockType.ACADEMIC_TASK, BlockType.DECISION_OPTION)
        and b.start_time < ref_pkt
    ]
    if past_blocks:
        _record_check(
            "reference_time_bounds",
            False,
            "Scheduled task or option block starts before reference_time: "
            + ", ".join(f"'{b.title}' at {b.start_time.isoformat()}" for b in past_blocks),
            severity="error",
            expected=f">= {ref_pkt.isoformat()}",
            proposed=[b.start_time.isoformat() for b in past_blocks],
            suggestion=f"Schedule all work and decision activities at or after {ref_pkt.isoformat()}.",
        )
    else:
        _record_check(
            "reference_time_bounds",
            True,
            "All scheduled task and option blocks start at or after reference_time.",
        )

    # 5. Check fixed commitments respected (no task/option overlapping active commitments)
    active_commitments = [
        c for c in scenario.fixed_commitments if c.end_time > ref_pkt
    ]
    commitment_violations: list[str] = []
    # Pairwise fixed commitment conflicts in scenario itself
    for idx, c1 in enumerate(active_commitments):
        for c2 in active_commitments[idx + 1 :]:
            ov = _overlap_minutes(c1.start_time, c1.end_time, c2.start_time, c2.end_time)
            if ov > 0:
                commitment_violations.append(
                    f"Fixed commitments '{c1.title}' and '{c2.title}' overlap by {ov} min"
                )
    for blk in sorted_blocks:
        if blk.block_type not in (BlockType.ACADEMIC_TASK, BlockType.DECISION_OPTION):
            continue
        for comm in active_commitments:
            ov = _overlap_minutes(
                blk.start_time, blk.end_time, comm.start_time, comm.end_time
            )
            if ov > 0:
                commitment_violations.append(
                    f"'{blk.title}' ({blk.block_type.value}) violates fixed commitment "
                    f"'{comm.title}' by {ov} min"
                )
    if commitment_violations:
        _record_check(
            "fixed_commitments_respected",
            False,
            f"Fixed commitment violations: {'; '.join(commitment_violations)}.",
            severity="error",
            expected=0,
            proposed=len(commitment_violations),
            suggestion="Move conflicting tasks or options outside fixed commitment windows.",
        )
    else:
        _record_check(
            "fixed_commitments_respected",
            True,
            "All fixed commitments are respected without overlap.",
        )

    # 6. Check protected sleep/meal/break windows respected
    horizon_end = _independent_horizon_end(scenario, matched_option, proposal)
    protected_intervals = _independent_protected_intervals(
        scenario.profile.protected_windows, ref_pkt, horizon_end
    )
    protected_violations: list[str] = []
    for blk in sorted_blocks:
        if blk.block_type not in (BlockType.ACADEMIC_TASK, BlockType.DECISION_OPTION):
            continue
        for category, label, p_start, p_end in protected_intervals:
            ov = _overlap_minutes(blk.start_time, blk.end_time, p_start, p_end)
            if ov > 0:
                protected_violations.append(
                    f"'{blk.title}' ({blk.block_type.value}) intrudes on protected "
                    f"{category} window '{label}' by {ov} min"
                )
    if protected_violations:
        _record_check(
            "protected_sleep_rest_respected",
            False,
            f"Protected sleep/rest violations: {'; '.join(protected_violations)}.",
            severity="error",
            expected=0,
            proposed=len(protected_violations),
            suggestion="Do not schedule study or optional activities during protected sleep, meal, or break hours.",
        )
    else:
        _record_check(
            "protected_sleep_rest_respected",
            True,
            "All protected sleep, meal, and break windows are respected.",
        )

    # 7. Check task presence, durations, duplicates, splittability, and deadlines
    tasks_by_id = {t.id: t for t in scenario.tasks}
    task_blocks_by_id: dict[str, list[ScheduleBlock]] = defaultdict(list)
    unknown_task_blocks: list[str] = []

    for blk in sorted_blocks:
        if blk.block_type == BlockType.ACADEMIC_TASK:
            if blk.source_id is None or blk.source_id not in tasks_by_id:
                unknown_task_blocks.append(f"{blk.id} (source_id={blk.source_id})")
            else:
                task_blocks_by_id[blk.source_id].append(blk)

    if unknown_task_blocks:
        _record_check(
            "known_tasks_only",
            False,
            f"Schedule references unknown task(s): {', '.join(unknown_task_blocks)}.",
            severity="error",
            expected=sorted(tasks_by_id.keys()),
            proposed=unknown_task_blocks,
            suggestion="Schedule only valid task IDs from the scenario.",
        )
    else:
        _record_check(
            "known_tasks_only",
            True,
            "All scheduled academic task blocks reference known tasks.",
        )

    # Check duplicates / over-allocation / missing mandatory / insufficient duration / deadlines
    duplicate_or_over_issues: list[str] = []
    missing_mandatory: list[str] = []
    insufficient_tasks: list[str] = []
    deadline_violations: list[str] = []
    splittability_violations: list[str] = []

    for task in scenario.tasks:
        blks = task_blocks_by_id.get(task.id, [])
        seen_spans: set[tuple[datetime, datetime]] = set()
        for blk in blks:
            span = (blk.start_time, blk.end_time)
            if span in seen_spans:
                duplicate_or_over_issues.append(
                    f"Duplicate block for task '{task.title}' ({blk.start_time.isoformat()}-{blk.end_time.isoformat()})"
                )
            seen_spans.add(span)
            if blk.end_time > task.deadline:
                over_min = _minutes_between(task.deadline, blk.end_time)
                deadline_violations.append(
                    f"Task '{task.title}' scheduled {over_min} min past deadline {task.deadline.isoformat()}"
                )

        scheduled_total = sum(b.duration_minutes for b in blks)
        required = task.remaining_minutes

        if required > 0 and task.deadline <= ref_pkt:
            deadline_violations.append(
                f"Task '{task.title}' is already overdue (deadline {task.deadline.isoformat()} <= reference_time) with {required} min remaining"
            )

        if scheduled_total > required:
            duplicate_or_over_issues.append(
                f"Task '{task.title}' over-allocated: {scheduled_total} min scheduled vs {required} min remaining"
            )

        if required > 0:
            if task.mandatory and scheduled_total == 0:
                missing_mandatory.append(f"'{task.title}' ({required} min required)")
            elif task.mandatory and scheduled_total < required:
                insufficient_tasks.append(
                    f"'{task.title}': {scheduled_total}/{required} min scheduled ({required - scheduled_total} min short)"
                )

        if not task.splittable and len(blks) > 1:
            splittability_violations.append(
                f"Non-splittable task '{task.title}' was split into {len(blks)} blocks"
            )

    if duplicate_or_over_issues:
        _record_check(
            "no_duplicate_or_overallocated_tasks",
            False,
            f"Duplicate or over-allocated task blocks: {'; '.join(duplicate_or_over_issues)}.",
            severity="error",
            expected="Exact remaining minutes without duplicate blocks",
            proposed=duplicate_or_over_issues,
            suggestion="Remove duplicate task blocks and cap scheduled time at remaining minutes.",
        )
    else:
        _record_check(
            "no_duplicate_or_overallocated_tasks",
            True,
            "No duplicate or over-allocated task blocks found.",
        )

    if missing_mandatory:
        _record_check(
            "mandatory_tasks_present",
            False,
            f"Missing mandatory task(s): {', '.join(missing_mandatory)}.",
            severity="error",
            expected="All mandatory pending tasks scheduled",
            proposed=missing_mandatory,
            suggestion="Include all mandatory pending tasks in the schedule before optional activities.",
        )
    else:
        _record_check(
            "mandatory_tasks_present",
            True,
            "All mandatory pending tasks are present in the schedule.",
        )

    if insufficient_tasks:
        _record_check(
            "task_duration_completeness",
            False,
            f"Insufficient scheduled duration: {'; '.join(insufficient_tasks)}.",
            severity="error",
            expected={t.id: t.remaining_minutes for t in scenario.tasks if t.mandatory},
            proposed={
                t.id: sum(b.duration_minutes for b in task_blocks_by_id.get(t.id, []))
                for t in scenario.tasks
                if t.mandatory
            },
            suggestion="Allocate the full remaining minutes for every mandatory task, or shorten/postpone optional activities.",
        )
    else:
        _record_check(
            "task_duration_completeness",
            True,
            "Scheduled task durations satisfy remaining workload requirements.",
        )

    if deadline_violations:
        _record_check(
            "deadline_compliance",
            False,
            f"Deadline violation(s): {'; '.join(deadline_violations)}.",
            severity="error",
            expected="All task blocks finish at or before deadline",
            proposed=deadline_violations,
            suggestion="Reschedule tasks before their deadlines, cut optional time, or request a deadline extension.",
        )
    else:
        _record_check(
            "deadline_compliance",
            True,
            "All academic tasks comply with their deadlines.",
        )

    if splittability_violations:
        _record_check(
            "task_splittability",
            False,
            f"Task splittability violation(s): {'; '.join(splittability_violations)}.",
            severity="error",
            expected="Contiguous block for non-splittable tasks",
            proposed=splittability_violations,
            suggestion="Place non-splittable tasks in a single contiguous free slot.",
        )
    else:
        _record_check(
            "task_splittability",
            True,
            "Task splittability constraints are satisfied.",
        )

    # 8. Check decision option duration & window compliance
    option_blocks = [
        b for b in sorted_blocks if b.block_type == BlockType.DECISION_OPTION
    ]
    option_scheduled_minutes = sum(b.duration_minutes for b in option_blocks)
    option_window_ok = True
    if authoritative_duration > 0:
        if option_scheduled_minutes != authoritative_duration:
            option_window_ok = False
            _record_check(
                "decision_option_time_accounted",
                False,
                f"Option '{proposal.option_id}' requires {authoritative_duration} min, "
                f"but schedule allocates {option_scheduled_minutes} min.",
                severity="error",
                expected=authoritative_duration,
                proposed=option_scheduled_minutes,
                suggestion="Include the full duration of the selected option in the timeline.",
            )
        elif (
            matched_option is not None
            and matched_option.start_time is not None
            and (
                len(option_blocks) != 1
                or option_blocks[0].start_time != matched_option.start_time
                or option_blocks[0].end_time != matched_option.end_time
            )
        ):
            option_window_ok = False
            _record_check(
                "decision_option_time_accounted",
                False,
                f"Fixed-time option '{matched_option.title}' does not match its required window "
                f"{matched_option.start_time.isoformat()} - {matched_option.end_time.isoformat()}.",
                severity="error",
                expected={
                    "start": matched_option.start_time.isoformat(),
                    "end": matched_option.end_time.isoformat(),
                },
                proposed=[
                    {"start": b.start_time.isoformat(), "end": b.end_time.isoformat()}
                    for b in option_blocks
                ],
                suggestion="Place fixed-time options in their exact scheduled window.",
            )
    if option_window_ok:
        _record_check(
            "decision_option_time_accounted",
            True,
            "Decision option duration and timing are faithfully accounted for.",
        )

    # 9. Independent financial feasibility check
    fin = _independent_financial_totals(scenario.financial_state, authoritative_cost)
    if not fin["financial_feasible"]:
        shortfall = fin["shortfall_pkr"]
        if shortfall > 0:
            if authoritative_cost >= shortfall:
                fin_suggestion = (
                    f"Reduce optional spending by at least Rs. {shortfall} "
                    f"(maximum affordable cost: Rs. {authoritative_cost - shortfall})."
                )
            else:
                fin_suggestion = (
                    f"Even Rs. 0 optional spending leaves a Rs. {shortfall - authoritative_cost} "
                    f"deficit; add funds or reduce essential/reserved expenses."
                )
            _record_check(
                "financial_feasibility",
                False,
                f"Financial shortfall of Rs. {shortfall} "
                f"(projected remaining balance: Rs. {fin['projected_balance_pkr']}).",
                severity="error",
                expected="projected_remaining_balance_pkr >= 0",
                proposed=fin["projected_balance_pkr"],
                suggestion=fin_suggestion,
            )
        else:
            gap = scenario.financial_state.safety_buffer_pkr - fin["projected_balance_pkr"]
            _record_check(
                "financial_feasibility",
                False,
                f"Projected remaining balance (Rs. {fin['projected_balance_pkr']}) falls below "
                f"safety buffer (Rs. {scenario.financial_state.safety_buffer_pkr}) by Rs. {gap}.",
                severity="error",
                expected=f">= {scenario.financial_state.safety_buffer_pkr}",
                proposed=fin["projected_balance_pkr"],
                suggestion=f"Reduce optional spending by at least Rs. {gap}.",
            )
    else:
        _record_check(
            "financial_feasibility",
            True,
            f"Financially feasible with Rs. {fin['surplus_pkr']} projected surplus.",
        )

    # 10. Check fabricated or inconsistent calculated totals and feasibility labels
    independent_academic_feasible = (
        len(overlaps_found) == 0
        and len(past_blocks) == 0
        and len(commitment_violations) == 0
        and len(protected_violations) == 0
        and len(unknown_task_blocks) == 0
        and len(duplicate_or_over_issues) == 0
        and len(missing_mandatory) == 0
        and len(insufficient_tasks) == 0
        and len(deadline_violations) == 0
        and len(splittability_violations) == 0
        and option_window_ok
    )
    independent_financial_feasible = fin["financial_feasible"]
    independent_overall_feasible = (
        independent_academic_feasible and independent_financial_feasible and input_valid
    )

    actual_task_scheduled_minutes = sum(
        b.duration_minutes
        for b in sorted_blocks
        if b.block_type == BlockType.ACADEMIC_TASK
    )

    # Independently calculate remaining free minutes inside [ref_pkt, horizon_end]
    occupied_intervals: list[Interval] = []
    for _, _, p_start, p_end in protected_intervals:
        cs, ce = max(ref_pkt, p_start), min(horizon_end, p_end)
        if ce > cs:
            occupied_intervals.append((cs, ce))
    for comm in active_commitments:
        cs, ce = max(ref_pkt, comm.start_time), min(horizon_end, comm.end_time)
        if ce > cs:
            occupied_intervals.append((cs, ce))
    for blk in sorted_blocks:
        if blk.block_type in (BlockType.ACADEMIC_TASK, BlockType.DECISION_OPTION):
            cs, ce = max(ref_pkt, blk.start_time), min(horizon_end, blk.end_time)
            if ce > cs:
                occupied_intervals.append((cs, ce))
    free_after = _subtract_intervals([(ref_pkt, horizon_end)], occupied_intervals)
    independent_free_minutes = sum(_minutes_between(s, e) for s, e in free_after)

    claimed_comparisons: list[tuple[str, Any, Any]] = [
        ("claimed_projected_balance_pkr", fin["projected_balance_pkr"], proposal.claimed_projected_balance_pkr),
        ("claimed_shortfall_pkr", fin["shortfall_pkr"], proposal.claimed_shortfall_pkr),
        ("claimed_surplus_pkr", fin["surplus_pkr"], proposal.claimed_surplus_pkr),
        ("claimed_financial_feasible", independent_financial_feasible, proposal.claimed_financial_feasible),
        ("claimed_academic_feasible", independent_academic_feasible, proposal.claimed_academic_feasible),
        ("claimed_overall_feasible", independent_overall_feasible, proposal.claimed_overall_feasible),
        ("claimed_total_scheduled_minutes", actual_task_scheduled_minutes, proposal.claimed_total_scheduled_minutes),
        ("claimed_remaining_free_minutes", independent_free_minutes, proposal.claimed_remaining_free_minutes),
    ]

    totals_mismatches = 0
    for field_name, expected_val, proposed_val in claimed_comparisons:
        if proposed_val is not None and proposed_val != expected_val:
            totals_mismatches += 1
            _record_check(
                f"totals_consistency.{field_name}",
                False,
                f"Inconsistent {field_name}: expected {expected_val}, proposed {proposed_val}.",
                severity="error",
                expected=expected_val,
                proposed=proposed_val,
                suggestion=f"Replace {field_name} with verified value {expected_val}.",
            )
    if totals_mismatches == 0:
        _record_check(
            "totals_consistency",
            True,
            "All claimed totals and feasibility labels match independent recomputation.",
        )

    final_status = (
        VerificationStatus.VERIFIED
        if len(rejection_reasons) == 0
        else VerificationStatus.REJECTED
    )

    audit_entries.append(
        AuditEntry(
            timestamp=ref_pkt,
            stage="verification",
            option_id=proposal.option_id,
            status=final_status.value,
            summary=(
                f"Option '{proposal.option_id}' {final_status.value}: "
                f"{sum(1 for c in checks if c.passed)}/{len(checks)} check(s) passed."
            ),
            details={
                "passed_checks": sum(1 for c in checks if c.passed),
                "total_checks": len(checks),
                "rejection_count": len(rejection_reasons),
                "projected_balance_pkr": fin["projected_balance_pkr"],
                "shortfall_pkr": fin["shortfall_pkr"],
                "independent_academic_feasible": independent_academic_feasible,
                "independent_financial_feasible": independent_financial_feasible,
            },
        )
    )

    return VerificationResult(
        status=final_status,
        option_id=proposal.option_id,
        checks=checks,
        rejection_reasons=rejection_reasons,
        discrepancies=discrepancies,
        corrective_suggestions=suggestions,
        audit_entries=audit_entries,
    )


def verify_option_evaluation(
    scenario: DecisionScenario,
    evaluation: OptionEvaluation,
) -> VerificationResult:
    """Independently verify an OptionEvaluation produced by core/engine.py."""
    task_scheduled_total = sum(
        b.duration_minutes
        for b in evaluation.schedule_blocks
        if b.block_type == BlockType.ACADEMIC_TASK
    )
    proposal = ProposedPlan(
        option_id=evaluation.option.id,
        schedule_blocks=evaluation.schedule_blocks,
        proposed_cost_pkr=evaluation.option.cost_pkr,
        proposed_duration_minutes=evaluation.option.duration_minutes,
        claimed_academic_feasible=evaluation.academic_feasible,
        claimed_financial_feasible=evaluation.financial_feasible,
        claimed_overall_feasible=evaluation.overall_feasible,
        claimed_projected_balance_pkr=evaluation.financial_forecast.projected_remaining_balance_pkr,
        claimed_shortfall_pkr=evaluation.financial_forecast.shortfall_pkr,
        claimed_surplus_pkr=evaluation.financial_forecast.surplus_pkr,
        claimed_total_scheduled_minutes=task_scheduled_total,
        claimed_remaining_free_minutes=evaluation.remaining_free_minutes,
    )
    return verify_proposal(scenario, proposal)


def generate_deterministic_fallback_options(
    scenario: DecisionScenario,
    rejected_option_id: Optional[str] = None,
) -> tuple[list[OptionEvaluation], dict[str, list[str]], list[AuditEntry], str]:
    """Generate and independently verify safe deterministic fallback alternatives.

    When applicable, synthesizes BOTH:
    1. A conditional, budget-capped participation alternative respecting the user's
       requested activity window (leaving a safety cushion where possible, with an
       explicit estimated-cost / availability caveat — never inventing guaranteed prices).
    2. A zero-cost, zero-duration postponement alternative prioritizing obligations.

    Returns (verified_fallbacks, fallback_caveats, audit_entries, summary_msg).
    """
    from core.engine import evaluate_option

    ref_pkt = scenario.reference_time.astimezone(PKT_TZ)
    audit_entries: list[AuditEntry] = []
    candidates: list[DecisionOption] = []
    candidate_caveats: dict[str, list[str]] = {}

    # 1. Existing other scenario options (excluding the rejected target)
    for opt in scenario.options:
        if rejected_option_id is not None and opt.id == rejected_option_id:
            continue
        candidates.append(opt)

    # 2. Identify rejected non-postponement reference option to synthesize an affordable compromise
    rejected_opt = next(
        (o for o in scenario.options if o.id == rejected_option_id), None
    )
    if rejected_opt is None:
        rejected_opt = next(
            (o for o in scenario.options if not o.is_postponement and (o.cost_pkr > 0 or o.duration_minutes > 0)),
            None,
        )

    baseline_fin = _independent_financial_totals(scenario.financial_state, 0)
    max_affordable_cost = max(
        0,
        baseline_fin["projected_balance_pkr"] - scenario.financial_state.safety_buffer_pkr,
    )
    if (
        scenario.financial_state.days_until_allowance > 0
        and scenario.financial_state.essential_daily_expense_pkr > 0
    ):
        safety_cushion = min(100, scenario.financial_state.essential_daily_expense_pkr // 5)
    else:
        safety_cushion = 0

    if rejected_opt is not None and (
        rejected_opt.cost_pkr > max_affordable_cost or rejected_opt.duration_minutes > 0
    ):
        if rejected_opt.cost_pkr > 0:
            if max_affordable_cost > safety_cushion and rejected_opt.cost_pkr > (max_affordable_cost - safety_cushion):
                target_cost = max_affordable_cost - safety_cushion
            else:
                target_cost = min(rejected_opt.cost_pkr, max_affordable_cost)
        else:
            target_cost = 0

        # Only propose a paid participation compromise if we can afford a positive cap
        # (or if the original activity itself was free and only needed duration trimming).
        can_build_compromise = (target_cost > 0) or (
            rejected_opt.cost_pkr == 0 and rejected_opt.duration_minutes > 0
        )
        if can_build_compromise:
            # Try keeping the full requested window first; if infeasible academically, trim within the same window
            duration_trials: list[int] = []
            if rejected_opt.duration_minutes > 0:
                duration_trials.append(rejected_opt.duration_minutes)
                for shorter in (90, 60, 45, 30):
                    if shorter < rejected_opt.duration_minutes and shorter not in duration_trials:
                        duration_trials.append(shorter)
            else:
                duration_trials.append(0)

            chosen_compromise: Optional[DecisionOption] = None
            for trial_dur in duration_trials:
                trial_start = rejected_opt.start_time if trial_dur > 0 else None
                trial_end = (
                    trial_start + timedelta(minutes=trial_dur)
                    if trial_start is not None
                    else None
                )
                if (
                    trial_end is not None
                    and rejected_opt.end_time is not None
                    and trial_end > rejected_opt.end_time
                ):
                    trial_end = rejected_opt.end_time
                    trial_dur = int((trial_end - trial_start).total_seconds() // 60)
                    if trial_dur <= 0:
                        continue
                cost_label = f"up to Rs. {target_cost:,}" if target_cost > 0 else "Rs. 0"
                trial_opt = DecisionOption(
                    id=f"fallback_affordable_{rejected_opt.id}",
                    title=f"Conditional budget-capped '{rejected_opt.title}' ({cost_label})",
                    description=(
                        f"Conditional Python fallback keeping your requested window with an "
                        f"estimated spending cap of Rs. {target_cost:,} ({trial_dur} min) "
                        f"so essential expenses and deadlines remain protected."
                    ),
                    cost_pkr=target_cost,
                    duration_minutes=trial_dur,
                    start_time=trial_start,
                    end_time=trial_end,
                    is_postponement=False,
                    source=AssumptionSource.CALCULATED,
                )
                probe_scenario = scenario.model_copy(
                    update={"options": [*scenario.options, trial_opt]}
                )
                probe_ev = evaluate_option(probe_scenario, trial_opt, verify=True)
                if probe_ev.verification.status == VerificationStatus.VERIFIED:
                    chosen_compromise = trial_opt
                    break

            if chosen_compromise is not None:
                candidates.append(chosen_compromise)
                caveat_notes: list[str] = []
                if target_cost > 0:
                    caveat_notes.append(
                        f"Conditional alternative with an estimated cap of Rs. {target_cost:,} "
                        f"(not a confirmed price — verify an affordable option or partial participation)."
                    )
                if (
                    rejected_opt.duration_minutes > 0
                    and chosen_compromise.duration_minutes < rejected_opt.duration_minutes
                ):
                    caveat_notes.append(
                        f"Shortened from {rejected_opt.duration_minutes}m to "
                        f"{chosen_compromise.duration_minutes}m within your requested window to protect deadlines."
                    )
                if caveat_notes:
                    candidate_caveats[chosen_compromise.id] = caveat_notes

    # 3. Always include a zero-cost, zero-duration postponement fallback
    has_zero_postpone = any(
        c.cost_pkr == 0 and c.duration_minutes == 0 for c in candidates
    )
    if not has_zero_postpone:
        candidates.append(
            DecisionOption(
                id="fallback_postpone",
                title="Postpone optional activity and prioritize obligations",
                description=(
                    "Deterministic fallback: spend Rs. 0 and 0 minutes on optional "
                    "activities to preserve budget and meet academic deadlines."
                ),
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                source=AssumptionSource.CALCULATED,
            )
        )

    verified_fallbacks: list[OptionEvaluation] = []
    seen_ids: set[str] = set()
    for cand in candidates:
        if cand.id in seen_ids:
            continue
        seen_ids.add(cand.id)
        eval_scenario = scenario
        if all(o.id != cand.id for o in scenario.options):
            eval_scenario = scenario.model_copy(
                update={"options": [*scenario.options, cand]}
            )
        ev = evaluate_option(eval_scenario, cand, verify=True)
        audit_entries.extend(ev.verification.audit_entries)
        if ev.verification.status == VerificationStatus.VERIFIED:
            verified_fallbacks.append(ev)

    if verified_fallbacks:
        best = max(
            verified_fallbacks,
            key=lambda ev: (
                ev.financial_forecast.projected_remaining_balance_pkr,
                ev.remaining_free_minutes,
                ev.option.id,
            ),
        )
        msg = (
            f"Verified {len(verified_fallbacks)} deterministic fallback option(s) "
            f"(highest balance: '{best.option.title}' at Rs. "
            f"{best.financial_forecast.projected_remaining_balance_pkr})."
        )
        audit_entries.append(
            AuditEntry(
                timestamp=ref_pkt,
                stage="fallback",
                option_id=best.option.id,
                status=VerificationStatus.VERIFIED.value,
                summary=msg,
                details={
                    "rejected_option_id": rejected_option_id,
                    "fallback_option_ids": [ev.option.id for ev in verified_fallbacks],
                },
            )
        )
        active_caveats = {
            ev.option.id: candidate_caveats[ev.option.id]
            for ev in verified_fallbacks
            if ev.option.id in candidate_caveats
        }
        return verified_fallbacks, active_caveats, audit_entries, msg

    impossible_msg = (
        "No feasible deterministic fallback exists under current deadlines, "
        "commitments, protected sleep/rest windows, and budget. A deadline extension, "
        "scope reduction, or financial adjustment is required."
    )
    audit_entries.append(
        AuditEntry(
            timestamp=ref_pkt,
            stage="fallback",
            option_id=None,
            status=VerificationStatus.REJECTED.value,
            summary=impossible_msg,
            details={"rejected_option_id": rejected_option_id},
        )
    )
    return [], {}, audit_entries, impossible_msg


def generate_deterministic_fallback(
    scenario: DecisionScenario,
    rejected_option_id: Optional[str] = None,
) -> tuple[Optional[OptionEvaluation], list[AuditEntry], str]:
    """Generate and independently verify the top deterministic fallback alternative.

    Preserves the single-evaluation API for existing callers while delegating to
    `generate_deterministic_fallback_options`.
    """
    verified_fallbacks, _caveats, audit_entries, msg = (
        generate_deterministic_fallback_options(
            scenario, rejected_option_id=rejected_option_id
        )
    )
    if not verified_fallbacks:
        return None, audit_entries, msg
    best = max(
        verified_fallbacks,
        key=lambda ev: (
            ev.financial_forecast.projected_remaining_balance_pkr,
            ev.remaining_free_minutes,
            ev.option.id,
        ),
    )
    return best, audit_entries, msg
