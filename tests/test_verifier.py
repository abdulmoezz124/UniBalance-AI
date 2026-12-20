"""Tests for independent verification, adversarial AI proposals, and deterministic fallback."""

from __future__ import annotations

from datetime import datetime

from core.schemas import (
    AcademicTask,
    BlockType,
    CommitmentCategory,
    DailyWindow,
    DecisionOption,
    DecisionScenario,
    FinancialState,
    FixedCommitment,
    PKT_TZ,
    ProposedPlan,
    ScheduleBlock,
    StudentProfile,
    VerificationStatus,
)
from core.verifier import generate_deterministic_fallback, verify_proposal


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _make_scenario() -> DecisionScenario:
    return DecisionScenario(
        id="sc_verify",
        title="Verification Test Scenario",
        reference_time=_pkt(2026, 6, 15, 16, 0),
        profile=StudentProfile(
            id="p_v",
            name="Test Student",
            city="Lahore",
            student_type="hostel_student",
            monthly_allowance_pkr=18000,
            default_daily_essential_pkr=500,
            protected_windows=[
                DailyWindow(
                    id="sleep",
                    label="Night Sleep",
                    category="sleep",
                    start_minute_of_day=1380,  # 23:00-06:00
                    duration_minutes=420,
                )
            ],
        ),
        financial_state=FinancialState(
            current_balance_pkr=3000,
            days_until_allowance=5,
            essential_daily_expense_pkr=500,  # 2500 essential -> 500 surplus
        ),
        fixed_commitments=[
            FixedCommitment(
                id="c_lab",
                title="Evening Lab",
                category=CommitmentCategory.CLASS,
                start_time=_pkt(2026, 6, 15, 17, 0),
                end_time=_pkt(2026, 6, 15, 18, 0),
            )
        ],
        tasks=[
            AcademicTask(
                id="t_os",
                title="OS Assignment",
                total_duration_minutes=120,
                deadline=_pkt(2026, 6, 15, 22, 0),
                mandatory=True,
                splittable=True,
            ),
            AcademicTask(
                id="t_db",
                title="DB Quiz",
                total_duration_minutes=60,
                deadline=_pkt(2026, 6, 15, 23, 0),
                mandatory=True,
                splittable=False,
            ),
        ],
        options=[
            DecisionOption(
                id="opt_expensive",
                title="Expensive Dinner",
                cost_pkr=800,
                duration_minutes=120,
                start_time=_pkt(2026, 6, 15, 19, 0),
            ),
            DecisionOption(
                id="opt_cheap",
                title="Quick Snack",
                cost_pkr=300,
                duration_minutes=60,
                start_time=_pkt(2026, 6, 15, 18, 0),
            ),
        ],
    )


def test_rejects_fabricated_ai_arithmetic_and_false_feasibility() -> None:
    scenario = _make_scenario()
    # AI proposes expensive dinner (Rs. 800 -> actual -300 shortfall) but falsely claims +200 & feasible
    bad_ai_proposal = ProposedPlan(
        option_id="opt_expensive",
        schedule_blocks=[
            ScheduleBlock(
                id="b1",
                title="OS Assignment",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 16, 0),
                end_time=_pkt(2026, 6, 15, 17, 0),
                duration_minutes=60,
                source_id="t_os",
            ),
            ScheduleBlock(
                id="b2",
                title="OS Assignment",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 18, 0),
                end_time=_pkt(2026, 6, 15, 19, 0),
                duration_minutes=60,
                source_id="t_os",
            ),
            ScheduleBlock(
                id="b_opt",
                title="Expensive Dinner",
                block_type=BlockType.DECISION_OPTION,
                start_time=_pkt(2026, 6, 15, 19, 0),
                end_time=_pkt(2026, 6, 15, 21, 0),
                duration_minutes=120,
                source_id="opt_expensive",
            ),
            ScheduleBlock(
                id="b3",
                title="DB Quiz",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 21, 0),
                end_time=_pkt(2026, 6, 15, 22, 0),
                duration_minutes=60,
                source_id="t_db",
            ),
        ],
        proposed_cost_pkr=800,
        proposed_duration_minutes=120,
        claimed_academic_feasible=True,
        claimed_financial_feasible=True,
        claimed_overall_feasible=True,
        claimed_projected_balance_pkr=200,  # fabricated!
        claimed_shortfall_pkr=0,  # fabricated!
        claimed_total_scheduled_minutes=180,
    )

    result = verify_proposal(scenario, bad_ai_proposal)
    assert result.status == VerificationStatus.REJECTED
    failed_names = {c.check_name for c in result.checks if not c.passed}
    assert "financial_feasibility" in failed_names
    assert "totals_consistency.claimed_projected_balance_pkr" in failed_names
    assert "totals_consistency.claimed_shortfall_pkr" in failed_names
    assert "totals_consistency.claimed_financial_feasible" in failed_names
    assert "totals_consistency.claimed_overall_feasible" in failed_names
    assert any(d["expected"] == -300 and d["proposed"] == 200 for d in result.discrepancies)
    assert len(result.corrective_suggestions) > 0
    assert len(result.audit_entries) == 1


def test_rejects_missing_duplicated_overlapping_sleep_and_commitment_violations() -> None:
    scenario = _make_scenario()
    # Proposal commits multiple violations:
    # - t_os duplicated & overlaps fixed commitment 17:00-18:00
    # - t_db is missing
    # - pushes work into protected sleep 23:00-00:00 (also past deadline!)
    # - omits opt_cheap's 60-min block
    chaotic_proposal = ProposedPlan(
        option_id="opt_cheap",
        schedule_blocks=[
            ScheduleBlock(
                id="dup1",
                title="OS Assignment",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 16, 30),
                end_time=_pkt(2026, 6, 15, 17, 30),
                duration_minutes=60,
                source_id="t_os",
            ),
            ScheduleBlock(
                id="dup2",
                title="OS Assignment",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 16, 30),
                end_time=_pkt(2026, 6, 15, 17, 30),
                duration_minutes=60,
                source_id="t_os",
            ),
            ScheduleBlock(
                id="sleep_intrusion",
                title="OS Assignment",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 22, 30),
                end_time=_pkt(2026, 6, 15, 23, 30),
                duration_minutes=60,
                source_id="t_os",
            ),
        ],
    )
    result = verify_proposal(scenario, chaotic_proposal)
    assert result.status == VerificationStatus.REJECTED
    failed = {c.check_name for c in result.checks if not c.passed}
    assert "no_overlaps" in failed
    assert "fixed_commitments_respected" in failed
    assert "protected_sleep_rest_respected" in failed
    assert "no_duplicate_or_overallocated_tasks" in failed
    assert "mandatory_tasks_present" in failed
    assert "deadline_compliance" in failed
    assert "decision_option_time_accounted" in failed


def test_needs_input_when_unknown_option_lacks_specs() -> None:
    scenario = _make_scenario()
    incomplete = ProposedPlan(option_id="opt_unknown_ai_idea")
    result = verify_proposal(scenario, incomplete)
    assert result.status == VerificationStatus.NEEDS_INPUT
    assert len(result.corrective_suggestions) > 0


def test_deterministic_fallback_finds_verified_alternative_or_reports_impossible() -> None:
    scenario = _make_scenario()
    fallback, audits, msg = generate_deterministic_fallback(
        scenario, rejected_option_id="opt_expensive"
    )
    assert fallback is not None
    assert fallback.verification.status == VerificationStatus.VERIFIED
    assert fallback.financial_forecast.is_feasible is True
    assert fallback.academic_feasible is True
    assert len(audits) > 0
    assert "verified" in msg.lower()

    # Now make the scenario genuinely impossible (baseline budget deficit Rs. -1000)
    impossible_scenario = scenario.model_copy(
        update={
            "financial_state": FinancialState(
                current_balance_pkr=1500,
                days_until_allowance=5,
                essential_daily_expense_pkr=500,  # 2500 needed > 1500 available
            )
        }
    )
    fb_none, audits_none, msg_none = generate_deterministic_fallback(
        impossible_scenario, rejected_option_id="opt_expensive"
    )
    assert fb_none is None
    assert "No feasible deterministic fallback" in msg_none
    assert audits_none[-1].status == VerificationStatus.REJECTED.value


def test_rejects_unknown_task_nonsplit_violation_and_mismatched_totals() -> None:
    scenario = _make_scenario()
    proposal = ProposedPlan(
        option_id="opt_cheap",
        proposed_cost_pkr=100,  # authoritative opt_cheap cost is 300!
        proposed_duration_minutes=60,
        claimed_total_scheduled_minutes=999,
        claimed_remaining_free_minutes=999,
        schedule_blocks=[
            ScheduleBlock(
                id="b_os",
                title="OS Assignment",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 19, 0),
                end_time=_pkt(2026, 6, 15, 21, 0),
                duration_minutes=120,
                source_id="t_os",
            ),
            # Split non-splittable t_db into two 30-min chunks
            ScheduleBlock(
                id="b_db1",
                title="DB Quiz",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 21, 0),
                end_time=_pkt(2026, 6, 15, 21, 30),
                duration_minutes=30,
                source_id="t_db",
            ),
            ScheduleBlock(
                id="b_db2",
                title="DB Quiz",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 22, 0),
                end_time=_pkt(2026, 6, 15, 22, 30),
                duration_minutes=30,
                source_id="t_db",
            ),
            # Unknown task ID
            ScheduleBlock(
                id="b_ghost",
                title="Hallucinated Task",
                block_type=BlockType.ACADEMIC_TASK,
                start_time=_pkt(2026, 6, 15, 16, 0),
                end_time=_pkt(2026, 6, 15, 16, 30),
                duration_minutes=30,
                source_id="t_nonexistent",
            ),
            ScheduleBlock(
                id="b_opt",
                title="Quick Snack",
                block_type=BlockType.DECISION_OPTION,
                start_time=_pkt(2026, 6, 15, 18, 0),
                end_time=_pkt(2026, 6, 15, 19, 0),
                duration_minutes=60,
                source_id="opt_cheap",
            ),
        ],
    )
    result = verify_proposal(scenario, proposal)
    assert result.status == VerificationStatus.REJECTED
    failed = {c.check_name for c in result.checks if not c.passed}
    assert "option_cost_consistency" in failed
    assert "known_tasks_only" in failed
    assert "task_splittability" in failed
    assert "totals_consistency.claimed_total_scheduled_minutes" in failed
    assert "totals_consistency.claimed_remaining_free_minutes" in failed

