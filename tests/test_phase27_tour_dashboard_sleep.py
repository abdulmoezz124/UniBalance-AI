"""Phase 27 focused tests — First-use tour, accurate dashboard copy, and permanent sleep updates.

All tests run locally in .venv with ZERO live Gemini or speech calls.
"""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any

import pytest

from core.behavior_learning import add_activity_record
from core.daily_planner import build_daily_plan, build_hostel_evening_demo
from core.profiles import (
    CUSTOM_PROFILE_ID,
    PersonalProfileData,
    build_custom_profile,
    export_profile_json,
    import_profile_json,
)
from core.schemas import (
    AcademicTask,
    ActivityCategory,
    BlockType,
    DailyWindow,
    PKT_TZ,
    TransactionCategory,
    WeeklyTimetableRule,
)
from core.timetable import get_weekday_timetable_preset_rules
from core.voice_commands import (
    build_manual_expense_preview,
    generate_update_preview,
    is_preview_stale,
    parse_explicit_sleep_command,
)
from services.gemini_service import VoiceCommandAction
from ui.onboarding_tour import (
    KEY_TOUR_ACTIVE,
    KEY_TOUR_STEP,
    KEY_WELCOME_DISMISSED,
    advance_tour_step,
    finish_tour,
    init_onboarding_state,
    skip_welcome_or_tour,
    start_tour,
)
from ui.profile_manager import KEY_CUSTOM_PROFILE, init_profile_manager_state
from ui.voice_commands_ui import (
    KEY_UPDATE_PREVIEW,
    cancel_active_update_preview,
    confirm_active_update_preview,
    init_voice_command_state,
    request_update_preview,
)
from ui.voice_input import KEY_ACTIVE_PROFILE_ID, KEY_DECISION_TEXT, KEY_SELECTED_PROFILE_ID

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
SUN_2008 = datetime(2026, 12, 20, 20, 8, tzinfo=PKT_TZ)
REAL_SLEEP_TRANSCRIPT = (
    "change my sleeping hours from 10 p.m. to 6 am in the morning "
    "and change the next day should you accordingly due to new sleep time change this permanently"
)


def _make_regression_profile(*, with_timetable: bool = False) -> PersonalProfileData:
    tasks = [
        AcademicTask(
            id="t_db_quiz",
            title="Database quiz prep",
            total_duration_minutes=90,
            deadline=datetime(2026, 12, 21, 10, 0, tzinfo=PKT_TZ),
            mandatory=True,
            min_chunk_minutes=30,
            priority=1,
        ),
        AcademicTask(
            id="t_oop",
            title="OOP debugging",
            total_duration_minutes=90,
            deadline=datetime(2026, 12, 21, 20, 0, tzinfo=PKT_TZ),
            mandatory=True,
            min_chunk_minutes=30,
            priority=1,
        ),
        AcademicTask(
            id="t_cn",
            title="CN reading",
            total_duration_minutes=75,
            deadline=datetime(2026, 12, 22, 12, 0, tzinfo=PKT_TZ),
            mandatory=True,
            min_chunk_minutes=30,
            priority=2,
        ),
        AcademicTask(
            id="t_se",
            title="SE diagram",
            total_duration_minutes=60,
            deadline=datetime(2026, 12, 22, 18, 0, tzinfo=PKT_TZ),
            mandatory=True,
            min_chunk_minutes=30,
            priority=2,
        ),
        AcademicTask(
            id="t_prob",
            title="Probability sheet",
            total_duration_minutes=90,
            deadline=datetime(2026, 12, 23, 12, 0, tzinfo=PKT_TZ),
            mandatory=True,
            min_chunk_minutes=30,
            priority=2,
        ),
        AcademicTask(
            id="t_opt",
            title="Optional review",
            total_duration_minutes=90,
            deadline=datetime(2026, 12, 23, 18, 0, tzinfo=PKT_TZ),
            mandatory=False,
            min_chunk_minutes=30,
            priority=4,
        ),
    ]
    return build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        university_year="BSCS",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=23 * 60 + 30,  # 23:30
        wake_minute_of_day=6 * 60 + 30,      # 06:30
        min_sleep_minutes=420,
        routine_windows=[
            DailyWindow(
                id="meal_dinner",
                label="Dinner",
                category="meal",
                start_minute_of_day=20 * 60 + 30,
                duration_minutes=40,  # 20:30-21:10
            )
        ],
        tasks=tasks,
        fixed_commitments=[],
        weekly_timetable=get_weekday_timetable_preset_rules() if with_timetable else [],
        reference_time=SUN_2008,
    )


# ---------------------------------------------------------------------------
# 1. Dashboard Tonight vs Multi-Day Regression (495m vs 162m at 20:08 PKT)
# ---------------------------------------------------------------------------


def test_dashboard_regression_495_vs_162_minutes_never_claims_all_fit_tonight() -> None:
    personal = _make_regression_profile()
    plan = build_daily_plan(personal, reference_time=SUN_2008)

    assert plan.pending_workload_minutes == 495          # 8h 15m across 6 tasks
    assert plan.remaining_productive_minutes == 162      # 2h 42m (22m + 140m)
    assert plan.scheduled_before_bedtime_minutes == 140  # 90m + 50m = 2h 20m tonight
    assert plan.total_unfinished_minutes == 0            # All deadlines on track across dates
    assert plan.remaining_buffer_minutes == 0            # Early 22m gap is NOT bedtime buffer!

    detail = plan.next_action.detail
    assert "2h 20m scheduled tonight" in detail
    assert "8h 15m remaining across all dates" in detail
    assert "On track for upcoming deadlines" in detail
    assert "fit before bedtime" not in detail.lower()
    assert "22m buffer" not in detail.lower()


def test_hostel_evening_demo_still_reports_40m_shortfall_and_20m_buffer() -> None:
    bundle, sim_ref = build_hostel_evening_demo(anchor_date=date(2026, 12, 20))
    disrupted = build_daily_plan(
        bundle,
        reference_time=sim_ref,
        disruption_minutes=120,
        disruption_mode="future_block",
        disruption_start=sim_ref.replace(hour=17, minute=0),
        disruption_reason="Gaming Disruption (5 PM – 7 PM)",
        is_simulation=True,
    )
    assert disrupted.total_unfinished_minutes == 40
    assert disrupted.max_feasible_activity_minutes == 80
    assert disrupted.recommended_shorter_activity_minutes == 60
    assert disrupted.recommended_shorter_buffer_minutes == 20


# ---------------------------------------------------------------------------
# 2. First-Use Welcome, Skip, Replay & 4-Step Tour
# ---------------------------------------------------------------------------


def test_onboarding_tour_state_and_apptest_navigation() -> None:
    """Updated for Phase 28 streamlined welcome + 8-step contextual tour on sample dashboard."""
    from streamlit.testing.v1 import AppTest

    state: dict[str, Any] = {}
    init_onboarding_state(state)
    assert state[KEY_WELCOME_DISMISSED] is False
    assert state[KEY_TOUR_ACTIVE] is False
    start_tour(state, step=1)
    assert state[KEY_TOUR_ACTIVE] is True and state[KEY_TOUR_STEP] == 1
    advance_tour_step(state, 1)
    assert state[KEY_TOUR_STEP] == 2
    advance_tour_step(state, -5)
    assert state[KEY_TOUR_STEP] == 1
    advance_tour_step(state, 10)
    assert state[KEY_TOUR_STEP] == 8
    finish_tour(state)
    assert state[KEY_TOUR_ACTIVE] is False and state[KEY_WELCOME_DISMISSED] is True

    # New visitor sees streamlined welcome, launches 8-step contextual tour, steps through 1..8, resumes from Hostel Evening
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    md = "\n".join(m.value for m in at.markdown)
    assert "Find out how much time you can spare before your next deadline." in md
    assert any(b.label == "Explore Student Demo" for b in at.button)

    next(b for b in at.button if b.label == "Take a Guided Tour").click().run()
    assert not at.exception
    assert at.session_state[KEY_TOUR_ACTIVE] is True
    assert at.session_state[KEY_TOUR_STEP] == 1

    # Step through 2 -> 8
    for expected in range(2, 9):
        next(b for b in at.button if b.label == "Next").click().run()
        assert not at.exception
        assert at.session_state[KEY_TOUR_STEP] == expected

    # Launch isolated Hostel Evening demo from Step 8 and return -> tour resumes at Step 8
    next(b for b in at.button if b.label == "Explore Hostel Evening").click().run()
    assert not at.exception
    next(b for b in at.button if b.label == "← Back to Home").click().run()
    assert not at.exception
    assert at.session_state[KEY_TOUR_ACTIVE] is True
    assert at.session_state[KEY_TOUR_STEP] == 8

    next(b for b in at.button if b.label == "Finish").click().run()
    assert not at.exception
    assert at.session_state[KEY_TOUR_ACTIVE] is False
    assert any(b.label == "Replay tour" for b in at.button)

    # Returning custom profile keeps compact Home with Student Demo & Replay tour (no welcome box)
    at_ret = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at_ret.session_state[KEY_CUSTOM_PROFILE] = _make_regression_profile()
    at_ret.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at_ret.session_state[KEY_SELECTED_PROFILE_ID] = CUSTOM_PROFILE_ID
    at_ret.run()
    assert not at_ret.exception
    assert not any(b.label == "Explore Student Demo" for b in at_ret.button)
    assert any(b.label == "Student Demo" for b in at_ret.button)
    assert any(b.label == "Replay tour" for b in at_ret.button)


# ---------------------------------------------------------------------------
# 3. Deterministic Permanent Sleep Schedule Updates & Safety Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transcript",
    [
        REAL_SLEEP_TRANSCRIPT,
        "Set my daily sleep schedule to 10 PM to 6 AM and replan tomorrow",
        "Set my bedtime to 22:00 and wake time to 06:00 every day",
    ],
)
def test_sleep_command_parses_10pm_to_6am_and_confirms_cleanly(transcript: str) -> None:
    intent = parse_explicit_sleep_command(transcript)
    assert intent is not None
    assert intent.action == VoiceCommandAction.UPDATE_SLEEP_SCHEDULE
    assert intent.bedtime_hhmm == "22:00"
    assert intent.wake_hhmm == "06:00"
    assert intent.is_permanent_sleep_change is True

    personal = _make_regression_profile(with_timetable=True)
    personal, _, _ = add_activity_record(
        personal,
        activity_name="Lunch",
        category=ActivityCategory.MEALS,
        actual_duration_minutes=45,
        reference_time=SUN_2008,
    )
    exp_prev = build_manual_expense_preview(
        personal,
        amount_pkr=100,
        category=TransactionCategory.FOOD,
        expense_date=SUN_2008.date(),
        reference_time=SUN_2008,
    )
    assert exp_prev.candidate_profile is not None
    personal = exp_prev.candidate_profile

    state: dict[str, Any] = {}
    init_profile_manager_state(state)
    init_voice_command_state(state)
    state[KEY_CUSTOM_PROFILE] = personal
    state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    state[KEY_DECISION_TEXT] = transcript

    # Preview uses 0 Gemini calls
    prev = request_update_preview(
        state,
        personal=personal,
        user_text=transcript,
        reference_time=SUN_2008,
    )
    assert prev.status == "ready"
    assert prev.request_count == 0
    assert prev.candidate_profile is not None

    # At 20:08 with 40m dinner (20:30-21:10) and new bedtime 22:00 -> 72 raw free minutes (22m + 50m)
    after_today = build_daily_plan(prev.candidate_profile, reference_time=SUN_2008)
    assert after_today.remaining_productive_minutes == 72
    assert after_today.scheduled_before_bedtime_minutes == 50  # 22m gap < 30m chunk
    # No academic block inside 22:00-06:00 protected sleep
    for blk in after_today.schedule_blocks:
        if blk.block_type == BlockType.ACADEMIC_TASK:
            s_m = blk.start_time.astimezone(PKT_TZ).hour * 60 + blk.start_time.astimezone(PKT_TZ).minute
            assert not (s_m >= 1320 or s_m < 360)

    # Cancel changes nothing
    cancel_active_update_preview(state)
    assert state[KEY_CUSTOM_PROFILE].bedtime_minute_of_day == 1410

    # Re-preview and confirm once
    prev2 = request_update_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        user_text=transcript,
        reference_time=SUN_2008,
    )
    ok, _ = confirm_active_update_preview(
        state, personal=state[KEY_CUSTOM_PROFILE], current_text=transcript
    )
    assert ok is True
    updated = state[KEY_CUSTOM_PROFILE]
    assert updated.bedtime_minute_of_day == 1320
    assert updated.wake_minute_of_day == 360
    sleep_wins = [w for w in updated.profile.protected_windows if w.category == "sleep"]
    assert len(sleep_wins) == 1
    assert sleep_wins[0].start_minute_of_day == 1320
    assert sleep_wins[0].duration_minutes == 480
    assert updated.profile.min_sleep_minutes == 420  # Preserved!
    assert len(updated.tasks) == 6
    assert len(updated.weekly_timetable) == 2
    assert len(updated.activity_history) == 1
    assert len(updated.transaction_history) == 1

    # Replay guard prevents duplicate confirm
    state[KEY_UPDATE_PREVIEW] = prev2
    ok_dup, _ = confirm_active_update_preview(
        state, personal=updated, current_text=transcript
    )
    assert ok_dup is False

    # JSON 1.0 round-trip intact
    reimported = import_profile_json(export_profile_json(updated, exported_at=SUN_2008))
    assert reimported.bedtime_minute_of_day == 1320
    assert reimported.wake_minute_of_day == 360
    assert len(reimported.weekly_timetable) == 2


def test_sleep_command_blocks_questions_temp_ambiguous_multi_conflicts_and_stale() -> None:
    personal = _make_regression_profile(with_timetable=True)

    # Question never mutates
    q = generate_update_preview(
        personal,
        user_text="Can I sleep from 10 pm to 6 am?",
        reference_time=SUN_2008,
    )
    assert q.status == "rejected"

    # Temporary "tonight only" never changes permanent rule
    tmp = generate_update_preview(
        personal,
        user_text="Change my sleep schedule to 10 pm to 6 am tonight only",
        reference_time=SUN_2008,
    )
    assert tmp.status == "needs_clarification"

    # Ambiguous bare range "10 to 6"
    amb = generate_update_preview(
        personal,
        user_text="Change my sleep schedule from 10 to 6 permanently",
        reference_time=SUN_2008,
    )
    assert amb.status == "needs_clarification"

    # Multi-action bundled with sleep
    multi = generate_update_preview(
        personal,
        user_text="Change my daily sleep schedule to 10 pm to 6 am and I spent Rs. 350 on lunch",
        reference_time=SUN_2008,
    )
    assert multi.status == "needs_clarification"

    # Invalid range (< 4 hours)
    short = generate_update_preview(
        personal,
        user_text="Set my daily sleep schedule to 2 am to 5 am",
        reference_time=SUN_2008,
    )
    assert short.status == "rejected"

    # Conflict with weekly class (08:30-15:30)
    class_conf = generate_update_preview(
        personal,
        user_text="Set my daily sleep schedule to 12 am to 9 am",
        reference_time=SUN_2008,
    )
    assert class_conf.status == "rejected"
    assert "conflict" in class_conf.title.lower()

    # Stale preview invalidated when text changes
    ok_prev = generate_update_preview(
        personal,
        user_text="Set my bedtime to 22:00 and wake time to 06:00 every day",
        reference_time=SUN_2008,
    )
    stale, _ = is_preview_stale(
        ok_prev,
        personal=personal,
        current_text="Set my bedtime to 23:00 and wake time to 06:00 every day",
    )
    assert stale is True
