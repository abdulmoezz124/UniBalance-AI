"""Phase 21B regression tests: max feasible duration, deadline risk consistency, caveats, audit, and explanations."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from core.agent import AgentStatus, run_decision_agent
from core.daily_planner import (
    build_daily_plan,
    build_hostel_evening_demo,
    compare_daily_replan,
)
from core.profiles import build_custom_profile
from core.schemas import AcademicTask, BlockType, PKT_TZ, VerificationStatus
from services.gemini_service import (
    AIProposalOption,
    ExtractedSituation,
    GeminiService,
    ProposalBatch,
)
from ui.dashboard import _filter_actionable_caveats, build_kpi_summary


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _make_scripted_service(responses: list[Any]) -> GeminiService:
    queue = list(responses)

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            return SimpleNamespace(text=queue.pop(0))

    return GeminiService(
        api_key="synthetic-phase21b-key",
        client_factory=lambda key, timeout_ms: SimpleNamespace(models=_FakeModels()),
    )


def test_hostel_evening_max_feasible_gaming_is_80m_and_recommended_60m_verified_feasible() -> None:
    anchor = date(2026, 12, 20)
    bundle, sim_ref = build_hostel_evening_demo(anchor)

    # 2h (120m) gaming from 5 PM to 7 PM -> 40m academic shortfall
    disrupted = build_daily_plan(
        bundle,
        reference_time=sim_ref,
        disruption_minutes=120,
        disruption_mode="future_block",
        disruption_start=_pkt(2026, 12, 20, 17, 0),
        disruption_reason="Gaming Disruption (5 PM - 7 PM)",
        is_simulation=True,
        simulation_label="4:00 PM PKT",
    )
    assert disrupted.total_unfinished_minutes == 40
    assert disrupted.max_feasible_activity_minutes == 80  # Engine-verified exact max: 1h 20m
    assert disrupted.recommended_shorter_activity_minutes == 60  # 1h with 20m buffer
    assert disrupted.recommended_shorter_buffer_minutes == 20
    assert "1h 20m" in disrupted.next_action.detail
    assert "1h" in disrupted.next_action.detail
    assert "20m safety buffer" in disrupted.next_action.detail

    # Verify BOTH 80m (max) and 60m (recommended shorter) are genuinely feasible through the engine
    for dur, expected_buf in ((80, 0), (60, 20)):
        sim = build_daily_plan(
            bundle,
            reference_time=sim_ref,
            disruption_minutes=dur,
            disruption_mode="future_block",
            disruption_start=_pkt(2026, 12, 20, 17, 0),
            disruption_reason=f"Gaming ({dur}m)",
            is_simulation=True,
        )
        assert sim.academic_feasible is True
        assert sim.total_unfinished_minutes == 0
        assert sim.remaining_buffer_minutes == expected_buf
        assert all(o.meets_deadline for o in sim.task_outcomes)
        # Protected sleep & meals remain untouched
        sleep_blocks = [b for b in sim.today_timeline_blocks if b.block_type == BlockType.SLEEP]
        task_blocks = [b for b in sim.today_timeline_blocks if b.block_type == BlockType.ACADEMIC_TASK]
        assert len(sleep_blocks) == 1 and sleep_blocks[0].duration_minutes == 420
        for sb in sleep_blocks:
            for tb in task_blocks:
                assert tb.end_time <= sb.start_time or tb.start_time >= sb.end_time

    # Verify 81m (1 minute above max) is genuinely infeasible -> proves 80m is exact maximum!
    over_max = build_daily_plan(
        bundle,
        reference_time=sim_ref,
        disruption_minutes=81,
        disruption_mode="future_block",
        disruption_start=_pkt(2026, 12, 20, 17, 0),
        disruption_reason="Gaming (81m)",
        is_simulation=True,
    )
    assert over_max.academic_feasible is False
    assert over_max.total_unfinished_minutes == 1


def test_deadline_risk_counts_distinguish_infeasible_from_tight_margin() -> None:
    anchor = date(2026, 12, 20)
    bundle, sim_ref = build_hostel_evening_demo(anchor)
    disrupted = build_daily_plan(
        bundle,
        reference_time=sim_ref,
        disruption_minutes=120,
        disruption_mode="future_block",
        disruption_start=_pkt(2026, 12, 20, 17, 0),
        disruption_reason="Gaming Disruption",
        is_simulation=True,
    )
    # Quiz Preparation: feasible with 50m slack (<60m -> tight); Programming Assignment: 40m short (-> infeasible)
    outcomes = {o.title: o for o in disrupted.task_outcomes}
    assert outcomes["Quiz Preparation"].meets_deadline is True
    assert outcomes["Quiz Preparation"].slack_minutes == 50
    assert outcomes["Programming Assignment"].meets_deadline is False
    assert outcomes["Programming Assignment"].unfinished_minutes == 40

    assert disrupted.infeasible_or_overdue_count == 1
    assert disrupted.tight_margin_count == 1
    assert disrupted.deadlines_at_risk_count == 2


def test_past_elapsed_delay_never_suggests_shortening_past_activity() -> None:
    # Build a scenario where baseline itself is infeasible at 9:00 PM (150m left, 270m workload)
    ref = _pkt(2026, 12, 20, 21, 0)
    bundle = build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=23 * 60 + 30,
        wake_minute_of_day=6 * 60 + 30,
        min_sleep_minutes=420,
        tasks=[
            AcademicTask(
                id="t_late",
                title="Programming Assignment",
                total_duration_minutes=210,
                deadline=_pkt(2026, 12, 20, 23, 30),
                mandatory=True,
                priority=1,
            )
        ],
        reference_time=ref,
    )
    past_plan = build_daily_plan(
        bundle,
        reference_time=ref,
        disruption_minutes=120,
        disruption_mode="past_delay",
        disruption_reason="Played games earlier",
    )
    assert past_plan.academic_feasible is False
    assert past_plan.max_feasible_activity_minutes is None
    assert past_plan.recommended_shorter_activity_minutes is None
    assert "up to" not in past_plan.next_action.headline.lower()
    assert "extension" in " ".join(past_plan.next_action.recovery_suggestions).lower()


def test_negative_coordination_suppressed_all_verified_audit_accurate_and_comparative_explanation() -> None:
    """Reproduces the live 30m vs 2h solo gaming scenario cleanly."""
    ref = _pkt(2026, 12, 20, 16, 0)
    abdul = build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=23 * 60 + 30,
        wake_minute_of_day=6 * 60 + 30,
        min_sleep_minutes=420,
        tasks=[
            AcademicTask(
                id="task_prog",
                title="Programming Assignment",
                total_duration_minutes=180,
                deadline=_pkt(2026, 12, 21, 17, 0),  # Tomorrow 5 PM (multi-day horizon)
                mandatory=True,
                priority=1,
            )
        ],
        reference_time=ref,
    )

    ext = ExtractedSituation(
        decision_summary="Play video games for 2 hours tonight (Rs. 0)",
        tasks=[],
        proposed_activity_title="Play video games for 2 hours",
        proposed_activity_cost_pkr=0,
        proposed_activity_duration_minutes=120,
        proposed_activity_start_iso="2026-12-20T17:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T19:00:00+05:00",
        social_or_external_context="Solo gaming session at hostel",
    )
    # All three proposals are verified; model includes negative coordination notes!
    props = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_game_2h",
                title="Play Video Games for 2 Hours",
                category="original_request",
                actionable_summary="Play from 5 PM to 7 PM.",
                cost_pkr=0,
                duration_minutes=120,
                start_iso="2026-12-20T17:00:00+05:00",
                end_iso="2026-12-20T19:00:00+05:00",
                requires_coordination=False,
                coordination_note="Solo activity, no coordination required.",
                justification="Original request.",
            ),
            AIProposalOption(
                id="opt_game_30m",
                title="Play Video Games for 30 Minutes",
                category="balanced_compromise",
                actionable_summary="Take a 30-minute gaming break from 5:00 PM to 5:30 PM.",
                cost_pkr=0,
                duration_minutes=30,
                start_iso="2026-12-20T17:00:00+05:00",
                end_iso="2026-12-20T17:30:00+05:00",
                requires_coordination=False,
                coordination_note="No coordination required.",
                justification="Balanced short break.",
            ),
            AIProposalOption(
                id="opt_skip",
                title="Skip Gaming Tonight",
                category="conservative_alternative",
                actionable_summary="Focus directly on coursework.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                requires_coordination=False,
                coordination_note="No coordination required.",
                justification="Maximum free time.",
            ),
        ]
    )

    svc = _make_scripted_service([ext.model_dump_json(), props.model_dump_json()])
    res = run_decision_agent(
        user_text="Can I play video games for 2 hours from 5 PM to 7 PM?",
        selected_profile=abdul.profile,
        reference_time=ref,
        gemini_service=svc,
        personal_profile=abdul,
    )

    assert res.status == AgentStatus.COMPLETED
    # 1. Negative coordination notes MUST be suppressed (zero caveats -> no "Needs coordination" badge!)
    assert res.option_caveats.get("opt_game_30m", []) == []
    assert res.option_caveats.get("opt_game_2h", []) == []
    assert res.option_caveats.get("opt_skip", []) == []

    # Verify UI helper also distinguishes genuine coordination vs price-only vs negative statements
    assert _filter_actionable_caveats(["Solo activity, no coordination required."]) == ([], None, "")
    assert _filter_actionable_caveats(["Estimated price (Rs. 400) — confirm actual cost."])[1] == "Estimated price"
    assert _filter_actionable_caveats(["Confirm earlier start with friends."])[1] == "Needs coordination"

    # 2. All-verified audit explanation MUST NOT falsely claim original request was infeasible!
    rev_entry = next(e for e in res.audit_log if e.stage == "ai_revision")
    assert "all proposals passed independent verification" in rev_entry.summary.lower()
    assert "infeasible" not in rev_entry.summary.lower()
    assert "rejected reference" not in rev_entry.summary.lower()

    # 3. Better comparative recommendation explanation acknowledging 90m saved AND feasible original!
    assert res.recommendation is not None
    assert res.recommendation.recommended_option_id == "opt_game_30m"
    expl = res.recommendation.explanation
    assert "90 more minutes" in expl
    assert "also verified feasible" in expl

    # 4. Multi-day planning horizon distinguishes "Free Time Until Deadline" from today's free time
    kpis = build_kpi_summary(res)
    assert kpis["free_time_label"] == "Free Time Until Deadline"
    assert "planning horizon" in kpis["free_time_sub"].lower()


def test_genuine_rejected_original_audit_explanation_remains_accurate() -> None:
    ref = _pkt(2026, 12, 20, 16, 0)
    abdul = build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        tasks=[
            AcademicTask(
                id="task_prog_ref",
                title="Programming Assignment",
                total_duration_minutes=180,
                deadline=_pkt(2026, 12, 21, 17, 0),
                mandatory=True,
                priority=1,
            )
        ],
        reference_time=ref,
    )
    ext = ExtractedSituation(
        decision_summary="Rs. 1200 dinner",
        tasks=[],
        proposed_activity_title="Dinner",
        proposed_activity_cost_pkr=1200,
        proposed_activity_duration_minutes=120,
        proposed_activity_start_iso="2026-12-20T19:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T21:00:00+05:00",
    )
    props = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_orig",
                title="Rs. 1200 Dinner",
                category="original_request",
                actionable_summary="Full dinner.",
                cost_pkr=1200,
                duration_minutes=120,
                start_iso="2026-12-20T19:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                justification="Original.",
            ),
            AIProposalOption(
                id="opt_alt",
                title="Rs. 400 Dinner",
                category="balanced_compromise",
                actionable_summary="Budget option.",
                cost_pkr=400,
                duration_minutes=120,
                start_iso="2026-12-20T19:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                estimated_cost_assumption=True,
                justification="Fits surplus.",
            ),
            AIProposalOption(
                id="opt_skip",
                title="Postpone",
                category="conservative_alternative",
                actionable_summary="Skip.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                justification="Save.",
            ),
        ]
    )
    svc = _make_scripted_service([ext.model_dump_json(), props.model_dump_json()])
    res = run_decision_agent(
        user_text="Dinner tonight 7-9 PM costing Rs. 1200",
        selected_profile=abdul.profile,
        reference_time=ref,
        gemini_service=svc,
        personal_profile=abdul,
    )
    rev_entry = next(e for e in res.audit_log if e.stage == "ai_revision")
    assert "original infeasible request preserved as rejected reference" in rev_entry.summary.lower()


def test_apptest_hostel_evening_try_recommended_shorter_duration() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    next(b for b in at.button if b.label == "Explore Hostel Evening").click().run()
    assert not at.exception
    next(b for b in at.button if "Simulate 2-Hour Gaming Disruption" in b.label).click().run()
    assert not at.exception

    md_dis = "\n".join(m.value for m in at.markdown if m.value)
    assert "1h 20m" in md_dis
    assert "1 infeasible · 1 tight" in md_dis

    # Click one-click recommended shorter 1h button -> becomes feasible with 20m buffer!
    rec_btn = next(b for b in at.button if "Try Recommended 1h" in b.label)
    rec_btn.click().run()
    assert not at.exception

    md_rec = "\n".join(m.value for m in at.markdown if m.value)
    assert "4h 50m" in md_rec  # 350 - 60 = 290m = 4h 50m productive time
    assert "On Track" in md_rec
    assert "20m buffer" in md_rec
