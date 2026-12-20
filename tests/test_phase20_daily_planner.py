"""Phase 20 regression tests: personalized Today Dashboard, Eisenhower Matrix, Hostel Evening demo, and replanning."""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any

import pytest

from core.daily_planner import (
    EisenhowerQuadrant,
    HOSTEL_DEMO_PROFILE_ID,
    build_daily_plan,
    build_hostel_evening_demo,
    classify_eisenhower_matrix,
    compare_daily_replan,
    get_hostel_routine_preset_spec,
)
from core.profiles import (
    CUSTOM_PROFILE_ID,
    build_custom_profile,
    export_profile_json,
    import_profile_json,
)
from core.schemas import AcademicTask, BlockType, PKT_TZ
from services.gemini_service import GeminiService
from ui.daily_planner_ui import (
    KEY_HOSTEL_DEMO_ACTIVE,
    KEY_HOSTEL_DEMO_GAMING,
)
from ui.profile_manager import KEY_CUSTOM_PROFILE, KEY_PENDING_PROFILE_SELECT
from ui.voice_input import KEY_ACTIVE_PROFILE_ID


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def test_hostel_evening_demo_exact_baseline_and_gaming_disruption_math() -> None:
    """Reproduces the exact Hostel Evening — Can I Still Finish? calculations without hardcoding."""
    anchor = date(2026, 12, 20)
    bundle, sim_ref = build_hostel_evening_demo(anchor)
    assert sim_ref == _pkt(2026, 12, 20, 16, 0)
    assert bundle.profile.id == HOSTEL_DEMO_PROFILE_ID
    assert bundle.profile.id != CUSTOM_PROFILE_ID  # Never contaminates personal profile storage

    baseline = build_daily_plan(
        bundle,
        reference_time=sim_ref,
        is_simulation=True,
        simulation_label="4:00 PM PKT",
    )

    # Exact baseline numbers: 4 PM - 11:30 PM = 450m; Lunch/Relax 60m + Dinner 40m = 100m -> 350m productive
    assert baseline.total_minutes_before_bedtime == 450
    assert baseline.remaining_productive_minutes == 350
    assert baseline.pending_workload_minutes == 270  # 90m quiz + 180m programming
    assert baseline.scheduled_before_bedtime_minutes == 270
    assert baseline.remaining_buffer_minutes == 80
    assert baseline.total_unfinished_minutes == 0
    assert baseline.academic_feasible is True

    # Morning classes (8:30-15:30) and transport (15:30-16:00) already elapsed -> strictly excluded!
    for blk in baseline.today_timeline_blocks:
        assert blk.end_time > sim_ref

    # Simulate 2-hour gaming disruption from 5:00 PM to 7:00 PM
    revised = build_daily_plan(
        bundle,
        reference_time=sim_ref,
        disruption_minutes=120,
        disruption_mode="future_block",
        disruption_start=_pkt(2026, 12, 20, 17, 0),
        disruption_reason="Gaming Disruption (5 PM - 7 PM)",
        is_simulation=True,
        simulation_label="4:00 PM PKT",
    )

    assert revised.remaining_productive_minutes == 230  # 350 - 120
    assert revised.total_unfinished_minutes == 40  # 270 - 230
    assert revised.academic_feasible is False

    outcomes = {o.title: o for o in revised.task_outcomes}
    assert outcomes["Quiz Preparation"].meets_deadline is True
    assert outcomes["Quiz Preparation"].unfinished_minutes == 0
    assert outcomes["Programming Assignment"].meets_deadline is False
    assert outcomes["Programming Assignment"].unfinished_minutes == 40

    # Protected sleep (23:30-06:30) and Dinner (20:30-21:10) remain strictly protected
    comp = compare_daily_replan(baseline, revised)
    assert comp.before_productive_minutes == 350
    assert comp.after_productive_minutes == 230
    assert comp.productive_delta_minutes == -120
    assert comp.newly_threatened_tasks == ["Programming Assignment"]
    assert comp.after_unfinished_minutes == 40
    assert comp.sleep_protected is True
    assert revised.next_action.tone == "red"
    assert len(revised.next_action.recovery_suggestions) >= 2


def test_planned_time_distribution_conserves_exact_minutes_across_midnight_sleep() -> None:
    bundle, sim_ref = build_hostel_evening_demo(date(2026, 12, 20))
    plan = build_daily_plan(bundle, reference_time=sim_ref)

    # Window: 16:00 -> 06:30 next day = 14h 30m = 870 minutes
    assert plan.distribution_window_minutes == 870
    by_cat = {s.category: s.minutes for s in plan.planned_distribution}
    assert sum(by_cat.values()) == 870  # Zero double counting, zero missing minutes
    assert by_cat["Sleep"] == 420  # Exact 7h overnight sleep 23:30 -> 06:30
    assert by_cat["Academics"] == 270
    assert by_cat["Meals & Relaxation"] == 60
    assert by_cat["Meals"] == 40
    assert by_cat["Unallocated Time"] == 80


def test_past_delay_never_double_deducts_elapsed_time() -> None:
    bundle, sim_ref = build_hostel_evening_demo(date(2026, 12, 20))
    baseline = build_daily_plan(bundle, reference_time=sim_ref)
    past_replan = build_daily_plan(
        bundle,
        reference_time=sim_ref,
        disruption_minutes=120,
        disruption_mode="past_delay",
        disruption_reason="Wasted 2h earlier",
    )
    # Past delay already elapsed before 4 PM -> remaining productive time stays 350m (NOT 230m!)
    assert past_replan.remaining_productive_minutes == baseline.remaining_productive_minutes == 350
    assert past_replan.total_unfinished_minutes == 0


def test_eisenhower_matrix_all_quadrants_manual_priority_overdue_completed_and_empty() -> None:
    ref = _pkt(2026, 12, 20, 14, 0)
    # 1. Empty tasks
    empty_m = classify_eisenhower_matrix([], [], ref)
    assert empty_m.do_now == [] and empty_m.schedule == []
    assert empty_m.delegate_or_minimize == [] and empty_m.defer == []
    assert empty_m.overdue_count == 0

    # 2. All 4 quadrants + overdue + completed + mandatory safety
    tasks = [
        # Overdue mandatory -> Do Now
        AcademicTask(
            id="t_overdue",
            title="Overdue Lab",
            total_duration_minutes=60,
            deadline=_pkt(2026, 12, 20, 12, 0),
            mandatory=True,
            priority=3,
        ),
        # Mandatory even with low manual priority=5, due far away -> MUST stay Important (Schedule, never Defer!)
        AcademicTask(
            id="t_mand_far",
            title="Semester Paper",
            total_duration_minutes=120,
            deadline=_pkt(2026, 12, 28, 17, 0),
            mandatory=True,
            priority=5,
        ),
        # Optional high priority=1 due far -> Schedule (manual priority override!)
        AcademicTask(
            id="t_opt_high",
            title="Competition Practice",
            total_duration_minutes=90,
            deadline=_pkt(2026, 12, 27, 17, 0),
            mandatory=False,
            priority=1,
        ),
        # Optional low priority=4 due tonight -> Delegate or Minimize (Q3)
        AcademicTask(
            id="t_opt_urg",
            title="Club Poster Formatting",
            total_duration_minutes=45,
            deadline=_pkt(2026, 12, 20, 21, 0),
            mandatory=False,
            priority=4,
        ),
        # Optional low priority=5 due next week -> Defer (Q4)
        AcademicTask(
            id="t_opt_defer",
            title="Optional Reading Notes",
            total_duration_minutes=60,
            deadline=_pkt(2026, 12, 29, 17, 0),
            mandatory=False,
            priority=5,
        ),
        # Completed task -> tracked separately
        AcademicTask(
            id="t_done",
            title="Finished Quiz",
            total_duration_minutes=60,
            completed_minutes=60,
            deadline=_pkt(2026, 12, 21, 10, 0),
            mandatory=True,
            priority=1,
        ),
    ]

    bundle = build_custom_profile(
        name="Matrix Student",
        student_type="hostel_student",
        city="Lahore",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=500,
        days_until_allowance=7,
        tasks=tasks,
        reference_time=ref,
    )
    plan = build_daily_plan(bundle, reference_time=ref)
    m = plan.priority_matrix

    assert m.overdue_count == 1
    assert m.completed_titles == ["Finished Quiz"]
    assert [i.task_id for i in m.do_now] == ["t_overdue"]
    assert {i.task_id for i in m.schedule} == {"t_mand_far", "t_opt_high"}
    assert [i.task_id for i in m.delegate_or_minimize] == ["t_opt_urg"]
    assert [i.task_id for i in m.defer] == ["t_opt_defer"]
    # Mandatory academic work NEVER appears in Q3 or Q4
    assert all(not i.mandatory for i in m.delegate_or_minimize + m.defer)


def test_hostel_routine_preset_is_json_v1_and_browser_persistence_compatible() -> None:
    ref = _pkt(2026, 12, 20, 16, 0)
    spec = get_hostel_routine_preset_spec(ref.date())
    profile_bundle = build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=spec["bedtime_minute_of_day"],
        wake_minute_of_day=spec["wake_minute_of_day"],
        min_sleep_minutes=spec["min_sleep_minutes"],
        routine_windows=spec["routine_windows"],
        fixed_commitments=spec["fixed_commitments"],
        reference_time=ref,
    )
    exported = export_profile_json(profile_bundle, exported_at=ref)
    reimported = import_profile_json(exported)
    assert reimported.profile.id == CUSTOM_PROFILE_ID
    assert len(reimported.fixed_commitments) == 2
    assert {w.label for w in reimported.profile.protected_windows} == {
        "Night Sleep",
        "Lunch & Relaxation",
        "Dinner",
    }


def test_apptest_personalized_today_dashboard_and_hostel_demo_make_zero_gemini_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.testing.v1 import AppTest

    def _forbid_gemini(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Today Dashboard & Hostel Demo must make ZERO Gemini calls!")

    monkeypatch.setattr(GeminiService, "extract_situation", _forbid_gemini)
    monkeypatch.setattr(GeminiService, "generate_proposals", _forbid_gemini)
    monkeypatch.setattr(GeminiService, "revise_proposals", _forbid_gemini)

    ref = datetime.now(PKT_TZ).replace(second=0, microsecond=0)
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
                id="task_abdul_prog",
                title="Programming Assignment",
                total_duration_minutes=180,
                deadline=ref + timedelta(days=1),
                mandatory=True,
                priority=1,
            )
        ],
        reference_time=ref,
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # 1. Personalized Today Dashboard renders automatically for Abdul with 0 AI calls
    at.session_state[KEY_CUSTOM_PROFILE] = abdul
    at.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.session_state[KEY_PENDING_PROFILE_SELECT] = CUSTOM_PROFILE_ID
    at.run()
    assert not at.exception

    md_today = "\n".join(m.value for m in at.markdown if m.value)
    assert "Abdul" in md_today
    assert "What Should I Do Next?" in md_today
    assert "Remaining Productive Time" in md_today
    assert "Pending Academic Workload" in md_today
    assert "Deadlines at Risk" in md_today
    assert "Do Now" in md_today

    # 2. Launch Hostel Evening demo & simulate 2-hour gaming disruption (0 AI calls, Abdul preserved!)
    hostel_btn = next(b for b in at.button if b.label == "Explore Hostel Evening")
    hostel_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_HOSTEL_DEMO_ACTIVE] is True

    md_base = "\n".join(m.value for m in at.markdown if m.value)
    assert "5h 50m" in md_base  # 350 min productive
    assert "4h 30m" in md_base  # 270 min workload
    assert "Simulation Clock: 4:00 PM PKT" in md_base

    sim_btn = next(b for b in at.button if "Simulate 2-Hour Gaming Disruption" in b.label)
    sim_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_HOSTEL_DEMO_GAMING] is True

    md_rev = "\n".join(m.value for m in at.markdown if m.value)
    assert "3h 50m" in md_rev  # 230 min productive
    assert "40m" in md_rev  # 40 min academic shortfall

    # Return home -> Abdul's custom profile is untouched!
    back_btn = next(b for b in at.button if "Back to Home" in b.label)
    back_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_HOSTEL_DEMO_ACTIVE] is False
    assert at.session_state[KEY_CUSTOM_PROFILE].profile.name == "Abdul"
