"""Phase 25 offline regression tests — Recurring weekly class timetables.

Uses controlled Asia/Karachi (PKT) clocks with ZERO live Gemini API calls. Covers:
- Monday 21 Dec 2026 at 08:00 (540m window to 17:00 -> 450m blocked, 90m usable)
  and at 14:00 (180m window to 17:00 -> 120m remaining blocked, 60m usable).
- Sunday 20 Dec 2026 has 0 weekday classes; Sunday-to-Monday plan reserves Monday's classes.
- Friday-to-Monday rollover, repeat weekdays, and Saturday-only rules.
- Adjacent slots, idempotent preset application, conflict rejection (overlapping rules,
  protected sleep including overnight, protected meals), editing/removing rules,
  exact-duplicate one-off coexistence without double blocking.
- Consistent effective commitments across Daily Planner, AI decision scenario (when Gemini
  omits timetable), verification, assumption recalculation, recovery replan, manual fallback,
  routine-change previews, and stale-preview invalidation.
- Synthetic Sunday Hostel Evening demo untouched; future classes never auto-completed.
- Old JSON 1.0 backup compatibility + new backup preserving rules + both histories without
  accumulating generated dated copies.
"""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta
import json
from pathlib import Path
from typing import Any

import pytest

from core.agent import (
    _build_scenario_from_extraction,
    apply_recovery_replan,
    recalculate_decision_with_assumptions,
    run_manual_fallback_plan,
    run_structured_scenario_agent,
)
from core.behavior_learning import (
    add_activity_record,
    analyze_behavior_history,
    preview_routine_duration_suggestion,
)
from core.daily_planner import build_daily_plan, build_hostel_evening_demo
from core.engine import evaluate_option, schedule_tasks, subtract_intervals
from core.profiles import (
    CUSTOM_PROFILE_ID,
    PersonalProfileData,
    ProfileValidationError,
    build_custom_profile,
    evaluate_custom_profile_baseline,
    export_profile_json,
    import_profile_json,
)
from core.schemas import (
    AcademicTask,
    ActivityCategory,
    Assumption,
    AssumptionSource,
    CommitmentCategory,
    DailyWindow,
    DecisionOption,
    FixedCommitment,
    PKT_TZ,
    TransactionCategory,
    WeeklyTimetableRule,
)
from core.timetable import (
    apply_weekday_timetable_preset,
    build_effective_commitments,
    expand_weekly_timetable,
    find_oneoff_timetable_overlaps,
    get_weekday_timetable_preset_rules,
    summarize_weekly_timetable_by_day,
    validate_weekly_timetable_rules,
)
from core.voice_commands import (
    build_manual_expense_preview,
    is_preview_stale,
)
from services.gemini_service import ExtractedSituation

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

SUN_DEC20_1600 = datetime(2026, 12, 20, 16, 0, tzinfo=PKT_TZ)  # Sunday
MON_DEC21_0800 = datetime(2026, 12, 21, 8, 0, tzinfo=PKT_TZ)   # Monday
MON_DEC21_1400 = datetime(2026, 12, 21, 14, 0, tzinfo=PKT_TZ)  # Monday
MON_DEC21_1700 = datetime(2026, 12, 21, 17, 0, tzinfo=PKT_TZ)  # Monday
FRI_DEC18_0800 = datetime(2026, 12, 18, 8, 0, tzinfo=PKT_TZ)   # Friday


def _make_timetable_profile(
    *,
    weekly_timetable: list[WeeklyTimetableRule] | None = None,
    fixed_commitments: list[FixedCommitment] | None = None,
    tasks: list[AcademicTask] | None = None,
    routine_windows: list[DailyWindow] | None = None,
    reference_time: datetime = MON_DEC21_0800,
) -> PersonalProfileData:
    return build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        university_year="BSCS 5th Semester",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=23 * 60 + 30,
        wake_minute_of_day=6 * 60 + 30,
        min_sleep_minutes=420,
        routine_windows=routine_windows or [],
        tasks=tasks or [],
        fixed_commitments=fixed_commitments or [],
        weekly_timetable=(
            get_weekday_timetable_preset_rules()
            if weekly_timetable is None
            else weekly_timetable
        ),
        reference_time=reference_time,
    )


# ---------------------------------------------------------------------------
# 1. Exact Monday 21 Dec 2026 Controlled-Clock Acceptance Math (08:00 & 14:00)
# ---------------------------------------------------------------------------


def test_monday_dec21_0800_and_1400_exact_blocked_and_usable_minutes() -> None:
    preset = get_weekday_timetable_preset_rules()
    personal = _make_timetable_profile(
        weekly_timetable=preset,
        tasks=[
            AcademicTask(
                id="task_mon_90",
                title="Lab Report",
                total_duration_minutes=90,
                completed_minutes=0,
                deadline=MON_DEC21_1700,
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
                priority=1,
            )
        ],
        reference_time=MON_DEC21_0800,
    )

    # A) At 08:00 PKT -> interval [08:00, 17:00) is 540 min; 450m blocked once; 90m usable
    eff_0800 = build_effective_commitments(
        personal, reference_time=MON_DEC21_0800, horizon_end=MON_DEC21_1700
    )
    mon_0800 = [c for c in eff_0800 if c.start_time < MON_DEC21_1700 and c.end_time > MON_DEC21_0800]
    assert len(mon_0800) == 2
    blockers_0800 = [
        (max(MON_DEC21_0800, c.start_time), min(MON_DEC21_1700, c.end_time))
        for c in mon_0800
    ]
    blocked_min_0800 = sum(int((e - s).total_seconds() // 60) for s, e in blockers_0800)
    usable_0800 = sum(
        int((e - s).total_seconds() // 60)
        for s, e in subtract_intervals([(MON_DEC21_0800, MON_DEC21_1700)], blockers_0800)
    )
    assert int((MON_DEC21_1700 - MON_DEC21_0800).total_seconds() // 60) == 540
    assert blocked_min_0800 == 450
    assert usable_0800 == 90

    # Scheduler confirms 90m task due 17:00 fits with 0m slack (exact 90m usable: 08:00-08:30 + 16:00-17:00)
    _, outcomes_90, _, _, feasible_90 = schedule_tasks(
        MON_DEC21_0800, personal.profile, personal.tasks, eff_0800
    )
    assert feasible_90 is True
    assert outcomes_90[0].unfinished_minutes == 0
    assert outcomes_90[0].slack_minutes == 0

    # B) At 14:00 PKT -> ongoing class clipped to [14:00, 15:30) (90m) + [15:30, 16:00) (30m) = 120m blocked; 60m usable
    eff_1400 = build_effective_commitments(
        personal, reference_time=MON_DEC21_1400, horizon_end=MON_DEC21_1700
    )
    mon_1400 = [c for c in eff_1400 if c.start_time < MON_DEC21_1700 and c.end_time > MON_DEC21_1400]
    assert len(mon_1400) == 2  # Includes ongoing class!
    blockers_1400 = [
        (max(MON_DEC21_1400, c.start_time), min(MON_DEC21_1700, c.end_time))
        for c in mon_1400
    ]
    blocked_min_1400 = sum(int((e - s).total_seconds() // 60) for s, e in blockers_1400)
    usable_1400 = sum(
        int((e - s).total_seconds() // 60)
        for s, e in subtract_intervals([(MON_DEC21_1400, MON_DEC21_1700)], blockers_1400)
    )
    assert int((MON_DEC21_1700 - MON_DEC21_1400).total_seconds() // 60) == 180
    assert blocked_min_1400 == 120
    assert usable_1400 == 60

    # At 14:00 PKT, a 90m task due 17:00 is short by exactly 30m (only 60m usable remain!)
    _, outcomes_1400, _, _, feasible_1400 = schedule_tasks(
        MON_DEC21_1400, personal.profile, personal.tasks, eff_1400
    )
    assert feasible_1400 is False
    assert outcomes_1400[0].scheduled_minutes == 60
    assert outcomes_1400[0].unfinished_minutes == 30

    # Daily planner at 14:00 PKT (bedtime 23:30 = 570m total -> 570 - 120 = 450m productive)
    plan_1400 = build_daily_plan(personal, reference_time=MON_DEC21_1400)
    assert plan_1400.remaining_productive_minutes == 450
    assert personal.fixed_commitments == []  # Generated copies NEVER persisted!


# ---------------------------------------------------------------------------
# 2. Sunday, Multi-Day Rollover, Friday->Monday, Repeat Weekdays & Saturday-Only
# ---------------------------------------------------------------------------


def test_sunday_zero_classes_multiday_rollover_and_weekday_patterns() -> None:
    preset = get_weekday_timetable_preset_rules()

    # Sunday 20 Dec has NO weekday classes
    sun_end = datetime(2026, 12, 20, 23, 30, tzinfo=PKT_TZ)
    sun_only = expand_weekly_timetable(preset, SUN_DEC20_1600, sun_end)
    assert sun_only == []

    # Sunday plan extending to Monday 17:00 MUST reserve Monday's 2 occurrences (450m)
    personal_sun = _make_timetable_profile(
        weekly_timetable=preset,
        tasks=[
            AcademicTask(
                id="task_due_mon",
                title="Monday Submission",
                total_duration_minutes=120,
                deadline=MON_DEC21_1700,
                mandatory=True,
                priority=1,
            )
        ],
        reference_time=SUN_DEC20_1600,
    )
    eff_sun_mon = build_effective_commitments(
        personal_sun, reference_time=SUN_DEC20_1600
    )
    assert [c.start_time.date() for c in eff_sun_mon] == [date(2026, 12, 21), date(2026, 12, 21)]
    assert sum(c.duration_minutes for c in eff_sun_mon) == 450
    assert eff_sun_mon[0].id == "ttocc_tt_weekday_classes_20261221"

    # Friday 18 Dec -> Monday 21 Dec rollover: Fri (2) + Sat (0) + Sun (0) + Mon (2) = 4
    fri_to_mon = expand_weekly_timetable(preset, FRI_DEC18_0800, MON_DEC21_1700)
    assert [c.start_time.date() for c in fri_to_mon] == [
        date(2026, 12, 18),
        date(2026, 12, 18),
        date(2026, 12, 21),
        date(2026, 12, 21),
    ]

    # Repeat weekdays (Mon/Wed/Fri) + Saturday-only rule across Fri Dec 18 .. Wed Dec 23
    mwf_rule = WeeklyTimetableRule(
        id="tt_mwf",
        label="Algorithms Lecture",
        category="class",
        weekdays=[0, 2, 4],
        start_minute_of_day=10 * 60,
        end_minute_of_day=11 * 60 + 30,
    )
    sat_rule = WeeklyTimetableRule(
        id="tt_sat",
        label="Saturday Lab",
        category="class",
        weekdays=[5],
        start_minute_of_day=9 * 60,
        end_minute_of_day=12 * 60,
    )
    occ_mixed = expand_weekly_timetable(
        [mwf_rule, sat_rule],
        FRI_DEC18_0800,
        datetime(2026, 12, 23, 18, 0, tzinfo=PKT_TZ),
    )
    by_day = [(c.title, c.start_time.date()) for c in occ_mixed]
    assert by_day == [
        ("Algorithms Lecture", date(2026, 12, 18)),  # Fri
        ("Saturday Lab", date(2026, 12, 19)),        # Sat only
        ("Algorithms Lecture", date(2026, 12, 21)),  # Mon
        ("Algorithms Lecture", date(2026, 12, 23)),  # Wed
    ]


# ---------------------------------------------------------------------------
# 3. Adjacent Slots, Idempotent Preset, Conflicts, Edit/Remove & One-Off Coexistence
# ---------------------------------------------------------------------------


def test_preset_idempotency_conflicts_and_oneoff_coexistence() -> None:
    sleep_win = DailyWindow(
        id="sleep_custom",
        label="Night Sleep",
        category="sleep",
        start_minute_of_day=23 * 60 + 30,
        duration_minutes=420,  # 23:30 -> 06:30 next day
    )
    lunch_1300 = DailyWindow(
        id="meal_lunch",
        label="Lunch",
        category="meal",
        start_minute_of_day=13 * 60,
        duration_minutes=45,
    )
    lunch_1600 = DailyWindow(
        id="meal_lunch_relax",
        label="Lunch & Relaxation",
        category="meal",
        start_minute_of_day=16 * 60,
        duration_minutes=60,
    )

    # A) Adjacent slots (08:30-15:30 + 15:30-16:00) + adjacent meal (16:00-17:00) pass cleanly
    rules1, msg1, _ = apply_weekday_timetable_preset(
        [], protected_windows=[sleep_win, lunch_1600]
    )
    assert len(rules1) == 2
    assert "Added 2" in msg1

    # Repeated preset click is strictly idempotent
    rules2, msg2, _ = apply_weekday_timetable_preset(
        rules1, protected_windows=[sleep_win, lunch_1600]
    )
    assert len(rules2) == 2
    assert "already active" in msg2.lower()

    # B) Conflict with protected meal (13:00-13:45) rejected with clear resolution message
    rules_meal_conf, msg_conf, notes_conf = apply_weekday_timetable_preset(
        [], protected_windows=[sleep_win, lunch_1300]
    )
    assert rules_meal_conf == []
    assert "conflict" in msg_conf.lower()
    assert any("Lunch" in n for n in notes_conf)

    # C) Conflict with overnight protected sleep (06:00-07:00 overlaps 23:30-06:30) rejected
    early_rule = WeeklyTimetableRule(
        id="tt_early",
        label="Early Class",
        category="class",
        weekdays=[0],
        start_minute_of_day=6 * 60,
        end_minute_of_day=7 * 60,
    )
    sleep_errs = validate_weekly_timetable_rules([early_rule], protected_windows=[sleep_win])
    assert sleep_errs and "protected sleep" in sleep_errs[0].lower()

    # D) Overlapping weekly rules on shared weekday rejected
    overlap_rule = WeeklyTimetableRule(
        id="tt_overlap",
        label="Conflicting Seminar",
        category="class",
        weekdays=[2],  # Wednesday overlaps Mon-Fri preset
        start_minute_of_day=14 * 60,
        end_minute_of_day=16 * 60,
    )
    ov_errs = validate_weekly_timetable_rules([*rules1, overlap_rule])
    assert ov_errs and "Wed" in ov_errs[0]

    # E) Exact duplicate one-off coexists cleanly without double blocking or silent conversion
    exact_oneoff = FixedCommitment(
        id="comm_mon_class",
        title="University Classes",
        category=CommitmentCategory.CLASS,
        start_time=datetime(2026, 12, 21, 8, 30, tzinfo=PKT_TZ),
        end_time=datetime(2026, 12, 21, 15, 30, tzinfo=PKT_TZ),
        is_protected=True,
    )
    unrelated_oneoff = FixedCommitment(
        id="comm_mon_club",
        title="Robotics Club",
        category=CommitmentCategory.PERSONAL,
        start_time=datetime(2026, 12, 21, 18, 0, tzinfo=PKT_TZ),
        end_time=datetime(2026, 12, 21, 19, 0, tzinfo=PKT_TZ),
        is_protected=True,
    )
    exact_notes, partial_notes = find_oneoff_timetable_overlaps(
        rules1, [exact_oneoff, unrelated_oneoff]
    )
    assert len(exact_notes) == 1
    assert partial_notes == []

    personal_coex = _make_timetable_profile(
        weekly_timetable=rules1,
        fixed_commitments=[exact_oneoff, unrelated_oneoff],
        reference_time=MON_DEC21_0800,
    )
    eff = build_effective_commitments(
        personal_coex, reference_time=MON_DEC21_0800, horizon_end=datetime(2026, 12, 21, 20, 0, tzinfo=PKT_TZ)
    )
    # Must contain: exact_oneoff (deduped against weekly class!), weekly transport, unrelated_oneoff = 3 total!
    assert len(eff) == 3
    class_blocks = [c for c in eff if c.category == CommitmentCategory.CLASS]
    assert len(class_blocks) == 1  # Never double-blocked!

    # F) Summary ordered Mon->Sun and by start time
    summary = summarize_weekly_timetable_by_day(rules1)
    assert [d for d, _ in summary] == ["Mon", "Tue", "Wed", "Thu", "Fri"]
    assert [r.label for r in summary[0][1]] == ["University Classes", "Campus Transport"]


# ---------------------------------------------------------------------------
# 4. Consistency Across AI Scenario, Verification, Recovery, Routine Preview & Stale Preview
# ---------------------------------------------------------------------------


def test_effective_commitments_across_agent_verification_recovery_and_previews() -> None:
    personal = _make_timetable_profile(
        weekly_timetable=get_weekday_timetable_preset_rules(),
        tasks=[
            AcademicTask(
                id="task_mon_due",
                title="Programming Assignment",
                total_duration_minutes=90,
                deadline=MON_DEC21_1700,
                mandatory=True,
                priority=1,
            )
        ],
        reference_time=MON_DEC21_0800,
    )

    # A) AI extraction omits fixed_commitments -> Stage B STILL preserves Monday weekly timetable!
    extracted = ExtractedSituation(
        decision_summary="Meet friend at 10 AM Monday",
        tasks=[],
        fixed_commitments=[],  # Gemini omitted classes!
        proposed_activity_title="Coffee with Friend",
        proposed_activity_cost_pkr=200,
        proposed_activity_duration_minutes=60,
        proposed_activity_start_iso="2026-12-21T10:00:00+05:00",
        proposed_activity_end_iso="2026-12-21T11:00:00+05:00",
    )
    scenario, _, _, _, _, _ = _build_scenario_from_extraction(
        extracted=extracted,
        profile=personal.profile,
        reference_time=MON_DEC21_0800,
        personal_profile=personal,
    )
    assert scenario is not None
    assert any(c.id == "ttocc_tt_weekday_classes_20261221" for c in scenario.fixed_commitments)
    assert any(c.id == "ttocc_tt_weekday_transport_20261221" for c in scenario.fixed_commitments)

    # Independent verifier rejects the 10 AM Monday coffee option because it overlaps weekly class!
    coffee_opt = scenario.options[0]
    ev_coffee = evaluate_option(scenario, coffee_opt)
    assert ev_coffee.verification.status.value == "REJECTED"
    assert any("University Classes" in c for c in ev_coffee.conflicts)

    # B) Recovery replanning preserves weekly timetable without double counting
    base_agent = run_structured_scenario_agent(scenario, python_only=True)
    recovered = apply_recovery_replan(
        base_agent,
        lost_minutes=60,
        disruption_reason="Overslept 1 hour",
        personal_profile=personal,
    )
    assert recovered.scenario is not None
    class_ids = [
        c.id for c in recovered.scenario.fixed_commitments if "weekday_classes" in c.id
    ]
    assert len(class_ids) == 1  # Never duplicated!

    # C) Assumption deadline edit from Sunday night to Monday 17:00 expands Monday's classes!
    sun_personal = _make_timetable_profile(
        weekly_timetable=get_weekday_timetable_preset_rules(),
        tasks=[
            AcademicTask(
                id="task_sun",
                title="Essay",
                total_duration_minutes=90,
                deadline=datetime(2026, 12, 20, 22, 0, tzinfo=PKT_TZ),
                mandatory=True,
                priority=1,
            )
        ],
        reference_time=SUN_DEC20_1600,
    )
    sun_sc, _, _, _, _, _ = _build_scenario_from_extraction(
        extracted=ExtractedSituation(decision_summary="Check Sunday essay"),
        profile=sun_personal.profile,
        reference_time=SUN_DEC20_1600,
        personal_profile=sun_personal,
    )
    assert sun_sc is not None
    sun_agent = run_structured_scenario_agent(sun_sc, python_only=True)
    ext_agent = recalculate_decision_with_assumptions(
        sun_agent,
        [
            Assumption(
                id="asm_dl_ext",
                key="task.task_sun.deadline",
                label="Essay deadline",
                value=MON_DEC21_1700.isoformat(),
                source=AssumptionSource.USER,
                justification="Extended to Monday 5 PM",
                editable=True,
                requires_confirmation=False,
            )
        ],
        personal_profile=sun_personal,
    )
    assert ext_agent.scenario is not None
    assert any(c.id == "ttocc_tt_weekday_classes_20261221" for c in ext_agent.scenario.fixed_commitments)

    # D) Manual fallback respects effective commitments
    manual_res = run_manual_fallback_plan(
        profile=personal.profile,
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        tasks=personal.tasks,
        fixed_commitments=build_effective_commitments(
            personal, reference_time=MON_DEC21_0800, tasks=personal.tasks
        ),
        reference_time=MON_DEC21_0800,
    )
    assert manual_res.scenario is not None
    assert len(manual_res.scenario.fixed_commitments) == 2

    # E) Routine-change preview catches conflict with weekly timetable!
    meal_personal = _make_timetable_profile(
        weekly_timetable=[
            WeeklyTimetableRule(
                id="tt_afternoon",
                label="Afternoon Lab",
                category="class",
                weekdays=[0, 1, 2, 3, 4],
                start_minute_of_day=13 * 60 + 40,  # 13:40
                end_minute_of_day=15 * 60,
            )
        ],
        routine_windows=[
            DailyWindow(
                id="meal_lunch",
                label="Lunch",
                category="meal",
                start_minute_of_day=13 * 60,
                duration_minutes=30,  # 13:00-13:30 currently safe
            )
        ],
        reference_time=SUN_DEC20_1600,
    )
    for idx, dur in enumerate([50, 50, 55]):
        meal_personal, _, _ = add_activity_record(
            meal_personal,
            activity_name="Lunch",
            category=ActivityCategory.MEALS,
            planned_duration_minutes=30,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 18) + timedelta(days=idx),
            reference_time=SUN_DEC20_1600,
        )
    beh_summary = analyze_behavior_history(meal_personal, reference_time=SUN_DEC20_1600)
    lunch_ins = next(i for i in beh_summary.insights if i.can_apply)
    # Even on Sunday, expanding daily Lunch to 50m (13:00-13:50) conflicts with Mon-Fri 13:40 Afternoon Lab!
    r_prev = preview_routine_duration_suggestion(
        meal_personal, lunch_ins, reference_time=SUN_DEC20_1600
    )
    assert r_prev.commitments_conflict_free is False
    assert any("Afternoon Lab" in c for c in r_prev.commitment_conflicts)

    # F) Stale preview invalidation when weekly timetable changes
    exp_prev = build_manual_expense_preview(
        personal,
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        expense_date=MON_DEC21_0800.date(),
        reference_time=MON_DEC21_0800,
    )
    changed_tt = personal.model_copy(update={"weekly_timetable": personal.weekly_timetable[:1]})
    stale, _ = is_preview_stale(
        exp_prev,
        personal=changed_tt,
        current_text="manual_expense|100|transport||2026-12-21",
    )
    assert stale is True

    # G) Baseline evaluation uses effective commitments & future classes never auto-completed
    base_eval = evaluate_custom_profile_baseline(personal, reference_time=MON_DEC21_0800)
    assert base_eval["academic_feasible"] is True
    assert personal.activity_history == []

    # H) Synthetic Sunday Hostel Evening demo remains completely unchanged
    hostel_bundle, hostel_ref = build_hostel_evening_demo(anchor_date=date(2026, 12, 20))
    assert hostel_bundle.weekly_timetable == []
    hostel_plan = build_daily_plan(hostel_bundle, reference_time=hostel_ref, is_simulation=True)
    assert hostel_plan.remaining_productive_minutes == 350


# ---------------------------------------------------------------------------
# 5. Persistence, JSON 1.0 Compatibility & No Accumulated Dated Copies
# ---------------------------------------------------------------------------


def test_backup_compatibility_and_zero_accumulated_dated_copies() -> None:
    personal = _make_timetable_profile(reference_time=MON_DEC21_0800)
    personal, _, _ = add_activity_record(
        personal,
        activity_name="Lunch",
        category=ActivityCategory.MEALS,
        actual_duration_minutes=45,
        reference_time=MON_DEC21_0800,
    )
    exp_prev = build_manual_expense_preview(
        personal,
        amount_pkr=150,
        category=TransactionCategory.FOOD,
        note="Lunch",
        expense_date=MON_DEC21_0800.date(),
        reference_time=MON_DEC21_0800,
    )
    assert exp_prev.candidate_profile is not None
    with_both = exp_prev.candidate_profile

    # Run daily plan multiple times -> must NEVER accumulate dated copies into fixed_commitments
    build_daily_plan(with_both, reference_time=MON_DEC21_0800)
    build_daily_plan(with_both, reference_time=MON_DEC21_1400)
    assert with_both.fixed_commitments == []

    exported = export_profile_json(with_both, exported_at=MON_DEC21_0800)
    assert "ttocc_" not in exported
    reimported = import_profile_json(exported)
    assert len(reimported.weekly_timetable) == 2
    assert len(reimported.activity_history) == 1
    assert len(reimported.transaction_history) == 1
    assert reimported.fixed_commitments == []

    # Legacy JSON 1.0 backup missing weekly_timetable loads cleanly with []
    legacy = json.loads(exported)
    del legacy["data"]["weekly_timetable"]
    legacy_obj = import_profile_json(json.dumps(legacy))
    assert legacy_obj.weekly_timetable == []


def test_apptest_profile_editor_weekly_timetable_preset_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from services import gemini_service as gs
    from streamlit.testing.v1 import AppTest
    from ui.profile_manager import KEY_CUSTOM_PROFILE

    def _forbid(*args, **kwargs):
        raise AssertionError("No Gemini calls expected during Phase 25 flows!")

    monkeypatch.setattr(gs.GeminiService, "extract_situation", _forbid)
    monkeypatch.setattr(gs.GeminiService, "generate_proposals", _forbid)
    monkeypatch.setattr(gs.GeminiService, "parse_profile_update_command", _forbid)

    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    create_btn = next(b for b in at.button if b.label == "Create My Profile")
    create_btn.click().run()
    assert not at.exception

    # Fill name and click weekday timetable preset TWICE (idempotent)
    name_inp = next(ti for ti in at.text_input if ti.label == "Name or Nickname *")
    name_inp.input("Abdul").run()
    preset_btn = next(
        b for b in at.button if "Apply Weekday Preset" in b.label
    )
    preset_btn.click().run()
    preset_btn2 = next(
        b for b in at.button if "Apply Weekday Preset" in b.label
    )
    preset_btn2.click().run()
    assert not at.exception

    save_btn = next(b for b in at.button if b.label == "Save My Profile")
    save_btn.click().run()
    assert not at.exception

    saved = at.session_state[KEY_CUSTOM_PROFILE]
    assert saved is not None
    assert len(saved.weekly_timetable) == 2
    assert saved.fixed_commitments == []  # No dated copies persisted
