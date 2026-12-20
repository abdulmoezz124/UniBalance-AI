"""Phase 28 automated tests — One-click Student Demo, 8-step contextual tour & logo header.

All tests run locally in .venv with ZERO live Gemini or speech calls.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest

from core.behavior_learning import analyze_behavior_history
from core.daily_planner import build_daily_plan
from core.guided_demo import (
    GUIDED_DEMO_PROFILE_ID,
    build_guided_demo_profile,
    format_demo_clock_label,
)
from core.profiles import CUSTOM_PROFILE_ID, build_custom_profile
from core.schemas import PKT_TZ
from core.spending_analytics import SpendingPeriod, compute_spending_analytics
from services.browser_storage import (
    KEY_REMEMBER_DEVICE,
    KEY_STORAGE_PENDING_OP,
    init_storage_state,
    queue_profile_save,
)
from ui.guided_demo_ui import (
    KEY_GUIDED_DEMO_ACTIVE,
    KEY_GUIDED_DEMO_PROFILE,
    KEY_GUIDED_DEMO_REF,
    KEY_GUIDED_DEMO_SECTION,
)
from ui.onboarding_tour import KEY_TOUR_ACTIVE, KEY_TOUR_STEP
from ui.profile_manager import KEY_CUSTOM_PROFILE
from ui.styles import _get_logo_data_uri
from ui.voice_input import KEY_ACTIVE_PROFILE_ID, KEY_DECISION_TEXT, KEY_SELECTED_PROFILE_ID

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _make_real_profile():
    return build_custom_profile(
        name="Real Student",
        student_type="hostel_student",
        city="Karachi",
        university_year="BSCS",
        current_balance_pkr=3200,
        essential_daily_expense_pkr=400,
        days_until_allowance=5,
        reserved_upcoming_payments_pkr=200,
        bedtime_minute_of_day=23 * 60,
        wake_minute_of_day=7 * 60,
        min_sleep_minutes=420,
        reference_time=datetime(2026, 12, 20, 18, 0, tzinfo=PKT_TZ),
    )


def test_guided_demo_exact_counts_stats_and_month_boundary() -> None:
    # Standard Sunday Dec 20, 2026
    demo, sim_now = build_guided_demo_profile(date(2026, 12, 20))
    assert demo.profile.id == GUIDED_DEMO_PROFILE_ID
    assert demo.profile.id != CUSTOM_PROFILE_ID
    assert len(demo.activity_history) == 110
    assert len(demo.transaction_history) == 50
    assert len(demo.tasks) == 6
    assert sum(t.remaining_minutes for t in demo.tasks) == 495
    assert len(demo.weekly_timetable) == 2
    assert len(demo.fixed_commitments) == 4
    assert "Sunday, Dec 20, 2026 • 8:08 PM PKT • Simulated" in format_demo_clock_label(sim_now)

    # Behavior learning insights
    beh = analyze_behavior_history(demo, reference_time=sim_now)
    assert beh.last_7_days_summary.study_minutes == 420  # 7h
    lunch = next(p for p in beh.patterns if p.activity_key == "meals::lunch")
    assert lunch.observation_count == 10
    assert lunch.mean_actual_minutes == 53.0
    assert lunch.median_actual_minutes == 48.0
    assert lunch.suggested_duration_minutes == 50
    assert lunch.can_apply_routine_update is True
    gaming = next(p for p in beh.patterns if p.category.value == "gaming")
    assert gaming.mean_actual_minutes == 63.0
    assert gaming.can_apply_routine_update is False  # Never auto-inflates!

    # Spending totals
    s_today = compute_spending_analytics(demo, period=SpendingPeriod.TODAY, reference_time=sim_now)
    assert s_today.recorded_spending_pkr == 450
    assert s_today.current_balance_pkr == 5000
    assert s_today.current_surplus_pkr == 500
    s_7d = compute_spending_analytics(demo, period=SpendingPeriod.LAST_7_DAYS, reference_time=sim_now)
    assert s_7d.recorded_spending_pkr == 4050
    assert s_7d.recorded_income_pkr == 1000

    # Daily plan tonight vs multi-day accuracy
    plan = build_daily_plan(demo, reference_time=sim_now, is_simulation=True)
    assert plan.remaining_productive_minutes == 162
    assert plan.scheduled_before_bedtime_minutes == 140
    assert "2h 20m scheduled tonight" in plan.next_action.detail
    assert "8h 15m remaining across all dates" in plan.next_action.detail

    # Month boundary check (Sunday Jan 3, 2027 -> history spans Dec 2026 & Jan 2027)
    demo_jan, now_jan = build_guided_demo_profile(date(2027, 1, 3))
    s_mo_jan = compute_spending_analytics(demo_jan, period=SpendingPeriod.THIS_MONTH, reference_time=now_jan)
    assert s_mo_jan.start_date == date(2027, 1, 1)
    assert s_mo_jan.end_date == date(2027, 1, 3)
    # Only Jan 1..3 expenses (3 days * 450 + Jan 2 laundry 200 + Jan 1? d=-2 is Jan 1, d=-1 is Jan 2, d=0 is Jan 3)
    assert all(r.transaction_date >= date(2027, 1, 1) for r in s_mo_jan.transactions)


def test_guided_demo_strict_isolation_from_storage_and_personal_profile() -> None:
    demo, _ = build_guided_demo_profile(date(2026, 12, 20))
    state: dict[str, Any] = {}
    init_storage_state(state)
    state[KEY_REMEMBER_DEVICE] = True
    # Browser storage adapter strictly refuses to write guided demo profile
    assert queue_profile_save(state, demo) is False
    assert state[KEY_STORAGE_PENDING_OP]["op"] != "write"

    # Logo asset loads cleanly as base64 PNG data URI
    uri = _get_logo_data_uri()
    assert uri is not None and uri.startswith("data:image/png;base64,")


def test_apptest_one_click_demo_lunch_apply_reset_exit_and_zero_ai_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from services import gemini_service as gs
    from streamlit.testing.v1 import AppTest

    def _forbid(*args, **kwargs):
        raise AssertionError("GeminiService must NOT be called during demo or tour!")

    monkeypatch.setattr(gs.GeminiService, "extract_situation", _forbid)
    monkeypatch.setattr(gs.GeminiService, "generate_proposals", _forbid)
    monkeypatch.setattr(gs.GeminiService, "parse_profile_update_command", _forbid)

    real_prof = _make_real_profile()
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.session_state[KEY_CUSTOM_PROFILE] = real_prof
    at.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.session_state[KEY_SELECTED_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.session_state[KEY_DECISION_TEXT] = "My real typed question"
    at.run()
    assert not at.exception

    # Returning user opens Student Demo from compact Home bar
    next(b for b in at.button if b.label == "Student Demo").click().run()
    assert not at.exception
    assert at.session_state[KEY_GUIDED_DEMO_ACTIVE] is True
    assert len(at.session_state[KEY_GUIDED_DEMO_PROFILE].activity_history) == 110

    # Rerun does NOT duplicate records
    at.run()
    assert len(at.session_state[KEY_GUIDED_DEMO_PROFILE].activity_history) == 110

    # Click "See my lunch pattern" -> preview & confirm Lunch 30m -> 50m in DEMO ONLY
    next(b for b in at.button if b.label == "See my lunch pattern").click().run()
    assert not at.exception
    assert at.session_state[KEY_GUIDED_DEMO_SECTION] == "insights"
    next(b for b in at.button if b.label == "Apply Suggested Duration (30m → 50m)").click().run()
    assert not at.exception
    next(b for b in at.button if b.label == "Confirm Apply (50m)").click().run()
    assert not at.exception

    demo_lunch = next(w for w in at.session_state[KEY_GUIDED_DEMO_PROFILE].profile.protected_windows if w.label == "Lunch")
    assert demo_lunch.duration_minutes == 50
    # Real custom profile & typed text completely untouched!
    assert at.session_state[KEY_CUSTOM_PROFILE].profile.name == "Real Student"
    assert at.session_state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 3200
    assert at.session_state[KEY_DECISION_TEXT] == "My real typed question"

    # Reset demo rebuilds clean 30m Lunch
    next(b for b in at.button if b.label == "Reset demo").click().run()
    assert not at.exception
    demo_lunch_reset = next(w for w in at.session_state[KEY_GUIDED_DEMO_PROFILE].profile.protected_windows if w.label == "Lunch")
    assert demo_lunch_reset.duration_minutes == 30

    # Exit demo restores real profile view without losing data
    next(b for b in at.button if b.label == "Exit demo").click().run()
    assert not at.exception
    assert at.session_state[KEY_GUIDED_DEMO_ACTIVE] is False
    assert at.session_state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 3200
    assert at.session_state[KEY_DECISION_TEXT] == "My real typed question"
