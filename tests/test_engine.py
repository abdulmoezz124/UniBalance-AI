"""Tests for deterministic scheduling, financial forecasting, recovery, and assumptions."""

from __future__ import annotations

from datetime import datetime

import pytest

from core.engine import (
    compare_options,
    evaluate_option,
    forecast_finances,
    recalculate_with_assumptions,
    replan_after_disruption,
)
from core.schemas import (
    AcademicTask,
    Assumption,
    AssumptionSource,
    BlockType,
    CommitmentCategory,
    DailyWindow,
    DeadlineRisk,
    DecisionOption,
    DecisionScenario,
    FinancialState,
    FixedCommitment,
    PKT_TZ,
    StudentProfile,
    VerificationStatus,
)


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _base_profile(with_sleep: bool = True) -> StudentProfile:
    windows = []
    if with_sleep:
        windows.append(
            DailyWindow(
                id="sleep",
                label="Night Sleep",
                category="sleep",
                start_minute_of_day=1380,  # 23:00 -> 06:00
                duration_minutes=420,
            )
        )
    return StudentProfile(
        id="p_test",
        name="Synthetic Student",
        city="Lahore",
        student_type="hostel_student",
        monthly_allowance_pkr=18000,
        default_daily_essential_pkr=500,
        protected_windows=windows,
    )


def test_scenario_a_financial_outcomes_exact() -> None:
    state = FinancialState(
        current_balance_pkr=3000,
        days_until_allowance=5,
        essential_daily_expense_pkr=500,
        reserved_upcoming_payments_pkr=0,
    )

    full_dinner = forecast_finances(state, proposed_optional_spending_pkr=800)
    assert full_dinner.total_essential_expenses_pkr == 2500
    assert full_dinner.projected_remaining_balance_pkr == -300
    assert full_dinner.shortfall_pkr == 300
    assert full_dinner.surplus_pkr == 0
    assert full_dinner.is_feasible is False

    cheaper_dinner = forecast_finances(state, proposed_optional_spending_pkr=400)
    assert cheaper_dinner.projected_remaining_balance_pkr == 100
    assert cheaper_dinner.surplus_pkr == 100
    assert cheaper_dinner.shortfall_pkr == 0
    assert cheaper_dinner.is_feasible is True

    postpone = forecast_finances(state, proposed_optional_spending_pkr=0)
    assert postpone.projected_remaining_balance_pkr == 500
    assert postpone.surplus_pkr == 500
    assert postpone.shortfall_pkr == 0
    assert postpone.is_feasible is True


def test_zero_day_and_zero_expense_financial_edge_cases() -> None:
    zero_days = FinancialState(
        current_balance_pkr=1200,
        days_until_allowance=0,
        essential_daily_expense_pkr=500,
        reserved_upcoming_payments_pkr=200,
    )
    f0 = forecast_finances(zero_days, proposed_optional_spending_pkr=300)
    assert f0.total_essential_expenses_pkr == 0
    assert f0.projected_remaining_balance_pkr == 700
    assert f0.daily_affordable_spending_pkr == 700
    assert f0.estimated_runway_days == 1
    assert f0.is_feasible is True

    zero_expense = FinancialState(
        current_balance_pkr=1000,
        days_until_allowance=5,
        essential_daily_expense_pkr=0,
        reserved_upcoming_payments_pkr=200,
    )
    f_zero_exp = forecast_finances(zero_expense, proposed_optional_spending_pkr=300)
    assert f_zero_exp.projected_remaining_balance_pkr == 500
    assert f_zero_exp.estimated_runway_days is None
    assert "Unlimited" in f_zero_exp.runway_note
    assert f_zero_exp.is_feasible is True

    zero_expense_deficit = forecast_finances(zero_expense, proposed_optional_spending_pkr=900)
    assert zero_expense_deficit.projected_remaining_balance_pkr == -100
    assert zero_expense_deficit.shortfall_pkr == 100
    assert zero_expense_deficit.estimated_runway_days == 0
    assert zero_expense_deficit.is_feasible is False


def test_exact_deadline_completion() -> None:
    ref = _pkt(2026, 6, 15, 10, 0)
    deadline = _pkt(2026, 6, 15, 12, 0)
    scenario = DecisionScenario(
        id="sc_exact",
        title="Exact Fit",
        reference_time=ref,
        profile=_base_profile(with_sleep=False),
        financial_state=FinancialState(
            current_balance_pkr=2000,
            days_until_allowance=2,
            essential_daily_expense_pkr=500,
        ),
        tasks=[
            AcademicTask(
                id="t_exact",
                title="Exact 2h Assignment",
                total_duration_minutes=120,
                deadline=deadline,
            )
        ],
        options=[DecisionOption(id="opt_focus", title="Focus", is_postponement=True)],
    )
    res = compare_options(scenario)
    ev = res.option_evaluations[0]
    assert ev.academic_feasible is True
    assert ev.verification.status == VerificationStatus.VERIFIED
    assert ev.task_outcomes[0].meets_deadline is True
    assert ev.task_outcomes[0].completion_time == deadline
    assert ev.task_outcomes[0].slack_minutes == 0
    assert ev.deadline_risk == DeadlineRisk.CRITICAL


def test_multiple_deadlines_and_overnight_scheduling() -> None:
    ref = _pkt(2026, 6, 15, 21, 0)
    scenario = DecisionScenario(
        id="sc_overnight",
        title="Overnight Split",
        reference_time=ref,
        profile=_base_profile(with_sleep=True),  # sleep 23:00 -> 06:00
        financial_state=FinancialState(
            current_balance_pkr=3000,
            days_until_allowance=3,
            essential_daily_expense_pkr=500,
        ),
        tasks=[
            AcademicTask(
                id="t_early",
                title="Urgent Lab",
                total_duration_minutes=60,
                deadline=_pkt(2026, 6, 15, 22, 30),
            ),
            AcademicTask(
                id="t_overnight",
                title="Morning Report",
                total_duration_minutes=120,
                deadline=_pkt(2026, 6, 16, 8, 0),
                splittable=True,
            ),
        ],
        options=[DecisionOption(id="opt_none", title="Study Only", is_postponement=True)],
    )
    res = compare_options(scenario)
    ev = res.option_evaluations[0]
    assert ev.academic_feasible is True
    assert ev.verification.status == VerificationStatus.VERIFIED

    # Urgent Lab runs 21:00-22:00; Morning Report splits 22:00-23:00 (60m) and 06:00-07:00 (60m)
    overnight_blocks = [
        b for b in ev.schedule_blocks if b.source_id == "t_overnight"
    ]
    assert len(overnight_blocks) == 2
    assert overnight_blocks[0].start_time == _pkt(2026, 6, 15, 22, 0)
    assert overnight_blocks[0].end_time == _pkt(2026, 6, 15, 23, 0)
    assert overnight_blocks[1].start_time == _pkt(2026, 6, 16, 6, 0)
    assert overnight_blocks[1].end_time == _pkt(2026, 6, 16, 7, 0)

    # Confirm no academic block enters protected sleep 23:00-06:00
    sleep_start, sleep_end = _pkt(2026, 6, 15, 23, 0), _pkt(2026, 6, 16, 6, 0)
    for blk in ev.schedule_blocks:
        if blk.block_type == BlockType.ACADEMIC_TASK:
            assert blk.end_time <= sleep_start or blk.start_time >= sleep_end


def test_protected_commitments_and_schedule_overlap_detection() -> None:
    ref = _pkt(2026, 6, 15, 16, 0)
    scenario = DecisionScenario(
        id="sc_overlap",
        title="Commitment Overlap",
        reference_time=ref,
        profile=_base_profile(with_sleep=True),
        financial_state=FinancialState(
            current_balance_pkr=3000,
            days_until_allowance=3,
            essential_daily_expense_pkr=500,
        ),
        fixed_commitments=[
            FixedCommitment(
                id="c_class",
                title="Evening Seminar",
                category=CommitmentCategory.CLASS,
                start_time=_pkt(2026, 6, 15, 18, 0),
                end_time=_pkt(2026, 6, 15, 19, 30),
            )
        ],
        tasks=[
            AcademicTask(
                id="t1",
                title="Short Homework",
                total_duration_minutes=60,
                deadline=_pkt(2026, 6, 15, 22, 0),
            )
        ],
        options=[
            DecisionOption(
                id="opt_clash",
                title="Hangout During Seminar",
                cost_pkr=200,
                duration_minutes=60,
                start_time=_pkt(2026, 6, 15, 18, 30),
            )
        ],
    )
    ev = evaluate_option(scenario, scenario.options[0])
    assert ev.academic_feasible is False
    assert ev.verification.status == VerificationStatus.REJECTED
    assert any("overlaps fixed commitment" in c for c in ev.conflicts)


def test_impossible_and_overdue_deadlines_reported_honestly() -> None:
    ref = _pkt(2026, 6, 15, 18, 0)
    scenario = DecisionScenario(
        id="sc_impossible",
        title="Impossible Deadlines",
        reference_time=ref,
        profile=_base_profile(with_sleep=False),
        financial_state=FinancialState(
            current_balance_pkr=3000,
            days_until_allowance=3,
            essential_daily_expense_pkr=500,
        ),
        tasks=[
            AcademicTask(
                id="t_overdue",
                title="Already Overdue Lab",
                total_duration_minutes=60,
                deadline=_pkt(2026, 6, 15, 17, 0),
            ),
            AcademicTask(
                id="t_too_big",
                title="Huge Project",
                total_duration_minutes=240,
                deadline=_pkt(2026, 6, 15, 20, 0),  # only 120 min available
            ),
        ],
        options=[DecisionOption(id="opt_focus", title="Focus", is_postponement=True)],
    )
    result = compare_options(scenario)
    assert result.has_feasible_option is False
    assert result.recommended_option_id is None
    assert result.fallback_evaluation is None

    ev = result.option_evaluations[0]
    assert ev.academic_feasible is False
    assert ev.verification.status == VerificationStatus.REJECTED
    assert ev.deadline_risk == DeadlineRisk.IMPOSSIBLE

    outcomes_by_id = {o.task_id: o for o in ev.task_outcomes}
    assert outcomes_by_id["t_overdue"].is_overdue_at_reference is True
    assert outcomes_by_id["t_overdue"].unfinished_minutes == 60
    assert outcomes_by_id["t_too_big"].scheduled_minutes == 120
    assert outcomes_by_id["t_too_big"].unfinished_minutes == 120


def test_recovery_replanning_after_lost_time_and_expense() -> None:
    ref = _pkt(2026, 6, 15, 14, 0)
    scenario = DecisionScenario(
        id="sc_recover",
        title="Recovery Test",
        reference_time=ref,
        profile=_base_profile(with_sleep=True),  # sleep at 23:00
        financial_state=FinancialState(
            current_balance_pkr=3000,
            days_until_allowance=4,
            essential_daily_expense_pkr=500,  # 2000 essential -> 1000 surplus
        ),
        fixed_commitments=[
            FixedCommitment(
                id="c_commute",
                title="Commute Home",
                category=CommitmentCategory.COMMUTE,
                start_time=_pkt(2026, 6, 15, 18, 0),
                end_time=_pkt(2026, 6, 15, 19, 0),
            )
        ],
        tasks=[
            AcademicTask(
                id="t_case",
                title="Case Study",
                total_duration_minutes=240,
                completed_minutes=0,
                deadline=_pkt(2026, 6, 15, 23, 0),
            )
        ],
        options=[
            DecisionOption(id="opt_focus", title="Focus", cost_pkr=0, is_postponement=True),
            DecisionOption(
                id="opt_cafe",
                title="Cafe Break",
                cost_pkr=600,
                duration_minutes=60,
                start_time=_pkt(2026, 6, 15, 19, 0),
            ),
        ],
    )

    # Lose 3 hours (ref -> 17:00), preserve 60 min completed work (180 min remaining),
    # add Rs. 500 emergency transport cost.
    # Remaining time before 23:00 with commute 18:00-19:00: 17:00-18:00 (60m) + 19:00-23:00 (240m) = 300m
    recovered = replan_after_disruption(
        scenario,
        lost_minutes=180,
        additional_expense_pkr=500,
        completed_task_minutes={"t_case": 60},
        disruption_reason="Bus breakdown and cab fare",
    )
    assert recovered.reference_time == _pkt(2026, 6, 15, 17, 0)
    assert recovered.has_feasible_option is True
    assert recovered.recommended_option_id == "opt_focus"

    evals = {ev.option.id: ev for ev in recovered.option_evaluations}
    # Focus option: 180m needed <= 300m available, balance 3000 - 2000 - 500 = +500 PKR
    assert evals["opt_focus"].verification.status == VerificationStatus.VERIFIED
    assert evals["opt_focus"].task_outcomes[0].required_minutes == 180
    assert evals["opt_focus"].financial_forecast.projected_remaining_balance_pkr == 500
    # Cafe option: 3000 - 2000 - 500 - 600 = -100 PKR shortfall -> rejected
    assert evals["opt_cafe"].financial_feasible is False
    assert evals["opt_cafe"].verification.status == VerificationStatus.REJECTED

    # Now lose 6 hours with 0 completed work -> only 180m left for 240m task -> impossible
    impossible_recovery = replan_after_disruption(
        scenario,
        lost_minutes=360,
        disruption_reason="Major outage",
    )
    assert impossible_recovery.has_feasible_option is False
    assert impossible_recovery.recommended_option_id is None


def test_assumption_edits_recalculate_deterministically() -> None:
    ref = _pkt(2026, 6, 15, 16, 0)
    scenario = DecisionScenario(
        id="sc_assumptions",
        title="Editable Assumptions",
        reference_time=ref,
        profile=_base_profile(with_sleep=True),
        financial_state=FinancialState(
            current_balance_pkr=3000,
            days_until_allowance=5,
            essential_daily_expense_pkr=500,
        ),
        tasks=[
            AcademicTask(
                id="t1",
                title="Lab",
                total_duration_minutes=120,
                deadline=_pkt(2026, 6, 15, 22, 0),
            )
        ],
        options=[
            DecisionOption(
                id="opt_dinner",
                title="Dinner",
                cost_pkr=800,
                duration_minutes=60,
                start_time=_pkt(2026, 6, 15, 19, 0),
            )
        ],
    )
    before = compare_options(scenario)
    assert before.option_evaluations[0].financial_forecast.shortfall_pkr == 300
    assert before.option_evaluations[0].verification.status == VerificationStatus.REJECTED

    # User edits dinner cost assumption from 800 -> 400 and balance 3000 -> 3200
    after = recalculate_with_assumptions(
        scenario,
        updated_assumptions=[
            Assumption(
                id="a_cost",
                key="option.opt_dinner.cost_pkr",
                label="Updated Dinner Cost",
                value=400,
                unit="PKR",
                source=AssumptionSource.USER,
                justification="Switched to shared platter.",
            ),
            Assumption(
                id="a_bal",
                key="financial.current_balance_pkr",
                label="Updated Balance",
                value=3200,
                unit="PKR",
                source=AssumptionSource.USER,
                justification="Found Rs. 200 in wallet.",
            ),
        ],
    )
    ev_after = after.option_evaluations[0]
    assert ev_after.financial_forecast.projected_remaining_balance_pkr == 300
    assert ev_after.financial_feasible is True
    assert ev_after.verification.status == VerificationStatus.VERIFIED
    assert after.recommended_option_id == "opt_dinner"


def test_identical_inputs_produce_identical_outputs() -> None:
    ref = _pkt(2026, 6, 15, 16, 0)
    scenario = DecisionScenario(
        id="sc_det",
        title="Determinism Check",
        reference_time=ref,
        profile=_base_profile(with_sleep=True),
        financial_state=FinancialState(
            current_balance_pkr=3000,
            days_until_allowance=5,
            essential_daily_expense_pkr=500,
        ),
        tasks=[
            AcademicTask(
                id="t1",
                title="Task 1",
                total_duration_minutes=90,
                deadline=_pkt(2026, 6, 15, 22, 0),
            )
        ],
        options=[
            DecisionOption(id="opt_a", title="A", cost_pkr=400, duration_minutes=60),
            DecisionOption(id="opt_b", title="B", cost_pkr=0, is_postponement=True),
        ],
    )
    out1 = compare_options(scenario).model_dump_json()
    out2 = compare_options(scenario).model_dump_json()
    assert out1 == out2


def test_non_splittable_task_and_after_midnight_sleep_protection() -> None:
    # Reference time at 01:00 AM inside overnight sleep (23:00-06:00)
    ref = _pkt(2026, 6, 16, 1, 0)
    scenario = DecisionScenario(
        id="sc_midnight_nonsplit",
        title="After-Midnight Sleep & Non-Splittable Task",
        reference_time=ref,
        profile=_base_profile(with_sleep=True),  # 23:00 -> 06:00
        financial_state=FinancialState(
            current_balance_pkr=2000,
            days_until_allowance=2,
            essential_daily_expense_pkr=500,
        ),
        fixed_commitments=[
            FixedCommitment(
                id="c_morning",
                title="Morning Quiz",
                category=CommitmentCategory.CLASS,
                start_time=_pkt(2026, 6, 16, 7, 0),
                end_time=_pkt(2026, 6, 16, 8, 0),
            )
        ],
        tasks=[
            AcademicTask(
                id="t_contig",
                title="90-Min Mock Exam",
                total_duration_minutes=90,
                deadline=_pkt(2026, 6, 16, 9, 0),
                splittable=False,
            )
        ],
        options=[DecisionOption(id="opt_focus", title="Focus", is_postponement=True)],
    )
    # Available before 09:00: 06:00-07:00 (60m) and 08:00-09:00 (60m) -> total 120m,
    # but neither contiguous slot is >= 90m, and 01:00-06:00 is protected sleep!
    res = compare_options(scenario)
    ev = res.option_evaluations[0]
    assert ev.academic_feasible is False
    assert ev.verification.status == VerificationStatus.REJECTED
    assert ev.task_outcomes[0].scheduled_minutes == 0
    assert ev.task_outcomes[0].unfinished_minutes == 90
    assert any("Non-splittable" in c for c in ev.conflicts)

    # Extend deadline to 09:30 -> 08:00-09:30 (90m contiguous) fits cleanly!
    scenario_fit = scenario.model_copy(
        update={
            "tasks": [
                scenario.tasks[0].model_copy(update={"deadline": _pkt(2026, 6, 16, 9, 30)})
            ]
        }
    )
    res_fit = compare_options(scenario_fit)
    ev_fit = res_fit.option_evaluations[0]
    assert ev_fit.academic_feasible is True
    assert ev_fit.verification.status == VerificationStatus.VERIFIED
    task_blocks = [b for b in ev_fit.schedule_blocks if b.source_id == "t_contig"]
    assert len(task_blocks) == 1
    assert task_blocks[0].start_time == _pkt(2026, 6, 16, 8, 0)
    assert task_blocks[0].end_time == _pkt(2026, 6, 16, 9, 30)

