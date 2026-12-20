"""Phase 22 regression tests — Historical Behavior Learning and Adaptive Personalization.

Verifies:
- Historical ActivityRecord validation (categories, PKT timezone, timestamps, invalid/negative durations)
- Exact averages, medians, overruns, and upward 5-minute rounding
- Minimum observation threshold (< 3 vs >= 3)
- Missing planned duration handling (never fabricates planned values)
- Outlier-resistant suggestions via median
- Strict comparable activity & category separation (breakfast/lunch/dinner; distinct assignments)
- Today and Last 7 Days calculations & Recorded Time Distribution separation
- Duplicate submission prevention across Streamlit reruns
- Explicit task progress guardrail (never auto-completes or silently deducts workload)
- Confirmed edit & removal of activity records
- Protected sleep, fixed commitment overlap, and deadline feasibility preview/preservation
- Zero automatic entertainment allowance inflation
- Portable JSON 1.0 backward compatibility, round-trip backup, and 256 KB capacity handling
- Profile vs demo isolation (demo records never enter personal profile or browser localStorage)
- Synthetic Behavioral Learning Demo exact calculations (52m mean, 50m median, +22m overrun, +35m gaming)
- Zero Gemini API calls across all backend & Streamlit AppTest flows
"""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta
import json
from pathlib import Path

import pytest

from core.behavior_learning import (
    BEHAVIOR_DEMO_PROFILE_ID,
    BehaviorInsight,
    add_activity_record,
    analyze_behavior_history,
    apply_routine_duration_suggestion,
    build_behavior_learning_demo,
    build_scheduled_prefill_options,
    comparable_activity_key,
    edit_activity_record,
    preview_routine_duration_suggestion,
    remove_activity_record,
    round_up_to_5_minutes,
)
from core.profiles import (
    CUSTOM_PROFILE_ID,
    PersonalProfileData,
    ProfileValidationError,
    build_custom_profile,
    export_profile_json,
    import_profile_json,
)
from core.schemas import (
    AcademicTask,
    ActivityCategory,
    ActivityInputSource,
    ActivityRecord,
    CommitmentCategory,
    DailyWindow,
    FixedCommitment,
    PKT_TZ,
)
from services.browser_storage import (
    KEY_REMEMBER_DEVICE,
    KEY_STORAGE_PENDING_OP,
    KEY_STORAGE_STATUS,
    KEY_STORAGE_WARNING,
    StorageStatus,
    init_storage_state,
    queue_profile_save,
)

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
REF_TIME = datetime(2026, 12, 20, 12, 30, tzinfo=PKT_TZ)


def _make_student(
    *,
    lunch_minutes: int = 30,
    with_tasks: bool = True,
    with_commitments: bool = False,
) -> PersonalProfileData:
    tasks = (
        [
            AcademicTask(
                id="task_prog",
                title="Programming Assignment",
                course="CS-201",
                total_duration_minutes=180,
                completed_minutes=0,
                deadline=datetime(2026, 12, 20, 22, 30, tzinfo=PKT_TZ),
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
                priority=1,
            ),
            AcademicTask(
                id="task_db",
                title="Database Systems Lab",
                course="CS-220",
                total_duration_minutes=90,
                completed_minutes=0,
                deadline=datetime(2026, 12, 21, 12, 0, tzinfo=PKT_TZ),
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
                priority=2,
            ),
        ]
        if with_tasks
        else []
    )
    commitments = (
        [
            FixedCommitment(
                id="comm_lab",
                title="Afternoon Lab",
                category=CommitmentCategory.CLASS,
                start_time=datetime(2026, 12, 20, 13, 40, tzinfo=PKT_TZ),
                end_time=datetime(2026, 12, 20, 15, 0, tzinfo=PKT_TZ),
                is_protected=True,
            )
        ]
        if with_commitments
        else []
    )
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
        routine_windows=[
            DailyWindow(
                id="meal_lunch",
                label="Lunch",
                category="meal",
                start_minute_of_day=13 * 60,
                duration_minutes=lunch_minutes,
            ),
            DailyWindow(
                id="meal_dinner",
                label="Dinner",
                category="meal",
                start_minute_of_day=20 * 60 + 30,
                duration_minutes=40,
            ),
        ],
        tasks=tasks,
        fixed_commitments=commitments,
        reference_time=REF_TIME,
    )


# ---------------------------------------------------------------------------
# 1. Record Validation & Invalid / Negative Durations
# ---------------------------------------------------------------------------


def test_activity_record_validation_and_invalid_durations() -> None:
    personal = _make_student()

    # Valid record across PKT timestamps
    updated, rec, dup = add_activity_record(
        personal,
        activity_name="Lunch",
        category=ActivityCategory.MEALS,
        planned_duration_minutes=30,
        actual_duration_minutes=55,
        activity_date=date(2026, 12, 20),
        start_time=datetime(2026, 12, 20, 13, 0, tzinfo=PKT_TZ),
        end_time=datetime(2026, 12, 20, 13, 55, tzinfo=PKT_TZ),
        notes="Mess queue was long",
        reference_time=REF_TIME,
    )
    assert dup is False
    assert len(updated.activity_history) == 1
    assert rec.actual_duration_minutes == 55
    assert rec.planned_duration_minutes == 30
    assert rec.created_at.tzinfo == PKT_TZ

    # Negative or zero actual duration rejected
    for bad_actual in (0, -15, 1500):
        with pytest.raises(ProfileValidationError):
            add_activity_record(
                personal,
                activity_name="Lunch",
                category=ActivityCategory.MEALS,
                actual_duration_minutes=bad_actual,
                reference_time=REF_TIME,
            )

    # Negative or zero planned duration rejected
    for bad_planned in (0, -10):
        with pytest.raises(ProfileValidationError):
            add_activity_record(
                personal,
                activity_name="Lunch",
                category=ActivityCategory.MEALS,
                planned_duration_minutes=bad_planned,
                actual_duration_minutes=30,
                reference_time=REF_TIME,
            )

    # Blank name rejected
    with pytest.raises(ProfileValidationError):
        add_activity_record(
            personal,
            activity_name="   ",
            category=ActivityCategory.OTHER,
            actual_duration_minutes=20,
            reference_time=REF_TIME,
        )

    # Reversed timestamps rejected
    with pytest.raises(ProfileValidationError):
        add_activity_record(
            personal,
            activity_name="Lunch",
            category=ActivityCategory.MEALS,
            actual_duration_minutes=30,
            start_time=datetime(2026, 12, 20, 14, 0, tzinfo=PKT_TZ),
            end_time=datetime(2026, 12, 20, 13, 30, tzinfo=PKT_TZ),
            reference_time=REF_TIME,
        )


# ---------------------------------------------------------------------------
# 2. Exact Averages, Medians, Overruns & Minimum Threshold (< 3 vs >= 3)
# ---------------------------------------------------------------------------


def test_exact_statistics_and_minimum_observation_threshold() -> None:
    personal = _make_student(lunch_minutes=30)

    # Only 2 observations -> no suggested duration yet
    for idx, dur in enumerate([45, 55]):
        personal, _, _ = add_activity_record(
            personal,
            activity_name="Lunch",
            category=ActivityCategory.MEALS,
            planned_duration_minutes=30,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 16) + timedelta(days=idx),
            reference_time=REF_TIME,
        )
    early_summary = analyze_behavior_history(personal, reference_time=REF_TIME)
    assert len(early_summary.patterns) == 1
    assert early_summary.patterns[0].observation_count == 2
    assert early_summary.patterns[0].suggested_duration_minutes is None
    assert early_summary.patterns[0].can_apply_routine_update is False

    # Add 3 more observations to match [45, 55, 50, 50, 60] (same multiset as 45, 50, 55, 50, 60)
    for idx, dur in enumerate([50, 50, 60]):
        personal, _, _ = add_activity_record(
            personal,
            activity_name="Lunch break",
            category=ActivityCategory.MEALS,
            planned_duration_minutes=30,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 18) + timedelta(days=idx),
            reference_time=REF_TIME,
        )

    summary = analyze_behavior_history(personal, reference_time=REF_TIME)
    lunch_pat = summary.patterns[0]
    assert lunch_pat.observation_count == 5
    assert lunch_pat.mean_actual_minutes == 52.0
    assert lunch_pat.median_actual_minutes == 50.0
    assert lunch_pat.mean_planned_minutes == 30.0
    assert lunch_pat.mean_overrun_minutes == 22.0
    assert lunch_pat.suggested_duration_minutes == 50
    assert lunch_pat.can_apply_routine_update is True
    assert any("52 minutes" in ins.headline and "30 minutes" in ins.headline for ins in summary.insights)


def test_round_up_to_5_minutes() -> None:
    assert round_up_to_5_minutes(50.0) == 50
    assert round_up_to_5_minutes(51.0) == 55
    assert round_up_to_5_minutes(37.5) == 40
    assert round_up_to_5_minutes(40.0) == 40
    assert round_up_to_5_minutes(3.0) == 5


# ---------------------------------------------------------------------------
# 3. Missing Planned Duration & Outlier Resistance
# ---------------------------------------------------------------------------


def test_missing_planned_duration_never_invented() -> None:
    personal = _make_student()
    for idx, dur in enumerate([40, 45, 42]):
        personal, _, _ = add_activity_record(
            personal,
            activity_name="Commute",
            category=ActivityCategory.TRANSPORTATION,
            planned_duration_minutes=None,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 18) + timedelta(days=idx),
            reference_time=REF_TIME,
        )

    summary = analyze_behavior_history(personal, reference_time=REF_TIME)
    pat = summary.patterns[0]
    assert pat.planned_observation_count == 0
    assert pat.mean_planned_minutes is None
    assert pat.mean_overrun_minutes is None
    assert pat.median_actual_minutes == 42.0
    assert pat.suggested_duration_minutes == 45  # 42 rounded up to 5-min interval
    assert summary.last_7_days_summary.planned_vs_actual_rows == []
    assert summary.last_7_days_summary.records_without_plan_count == 3


def test_outlier_resistant_median_suggestion() -> None:
    personal = _make_student(lunch_minutes=30)
    # Four normal lunches + one extreme 180-minute outlier
    for idx, dur in enumerate([45, 50, 50, 55, 180]):
        personal, _, _ = add_activity_record(
            personal,
            activity_name="Lunch",
            category=ActivityCategory.MEALS,
            planned_duration_minutes=30,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 16) + timedelta(days=idx),
            reference_time=REF_TIME,
        )
    summary = analyze_behavior_history(personal, reference_time=REF_TIME)
    pat = summary.patterns[0]
    assert pat.mean_actual_minutes == 76.0  # pulled upward by 180m outlier
    assert pat.median_actual_minutes == 50.0  # unaffected by single outlier
    assert pat.suggested_duration_minutes == 50  # robust median, NOT 76 -> 80!


# ---------------------------------------------------------------------------
# 4. Strict Category & Activity Separation
# ---------------------------------------------------------------------------


def test_meals_and_unrelated_assignments_stay_separated() -> None:
    k_b, _ = comparable_activity_key("Breakfast", ActivityCategory.MEALS)
    k_l1, _ = comparable_activity_key("Lunch", ActivityCategory.MEALS)
    k_l2, _ = comparable_activity_key("Lunch break", ActivityCategory.MEALS)
    k_d, _ = comparable_activity_key("Dinner", ActivityCategory.MEALS)
    assert k_b != k_l1
    assert k_l1 == k_l2
    assert k_l1 != k_d
    assert k_b != k_d

    k_a1, _ = comparable_activity_key("Programming Assignment", ActivityCategory.ACADEMIC_STUDY)
    k_a2, _ = comparable_activity_key("Database Systems Lab", ActivityCategory.ACADEMIC_STUDY)
    assert k_a1 != k_a2

    personal = _make_student()
    personal, _, _ = add_activity_record(
        personal, activity_name="Breakfast", category=ActivityCategory.MEALS, actual_duration_minutes=20, reference_time=REF_TIME
    )
    personal, _, _ = add_activity_record(
        personal, activity_name="Lunch", category=ActivityCategory.MEALS, actual_duration_minutes=50, reference_time=REF_TIME
    )
    personal, _, _ = add_activity_record(
        personal, activity_name="Dinner", category=ActivityCategory.MEALS, actual_duration_minutes=40, reference_time=REF_TIME
    )
    summary = analyze_behavior_history(personal, reference_time=REF_TIME)
    # 3 distinct meal activities, each with 1 observation (< 3 threshold -> no suggestion)
    assert len(summary.patterns) == 3
    assert all(p.observation_count == 1 for p in summary.patterns)
    assert all(p.suggested_duration_minutes is None for p in summary.patterns)


# ---------------------------------------------------------------------------
# 5. Today & Last 7 Days Windows + Recorded Time Distribution
# ---------------------------------------------------------------------------


def test_today_and_last_7_days_windows_and_recorded_distribution() -> None:
    personal = _make_student()
    # 10 days ago (outside 7-day window)
    personal, _, _ = add_activity_record(
        personal,
        activity_name="Old Study",
        category=ActivityCategory.ACADEMIC_STUDY,
        actual_duration_minutes=120,
        activity_date=date(2026, 12, 10),
        reference_time=REF_TIME,
    )
    # 2 days ago (inside Last 7 Days, outside Today)
    personal, _, _ = add_activity_record(
        personal,
        activity_name="Programming Study",
        category=ActivityCategory.ACADEMIC_STUDY,
        actual_duration_minutes=90,
        activity_date=date(2026, 12, 18),
        reference_time=REF_TIME,
    )
    # Today (inside both Today and Last 7 Days)
    personal, _, _ = add_activity_record(
        personal,
        activity_name="Gaming",
        category=ActivityCategory.GAMING,
        planned_duration_minutes=30,
        actual_duration_minutes=60,
        activity_date=date(2026, 12, 20),
        reference_time=REF_TIME,
    )

    summary = analyze_behavior_history(personal, reference_time=REF_TIME)
    assert summary.total_records == 3
    assert summary.today_summary.total_recorded_minutes == 60
    assert summary.today_summary.study_minutes == 0
    assert summary.today_summary.entertainment_minutes == 60
    assert summary.last_7_days_summary.total_recorded_minutes == 150
    assert summary.last_7_days_summary.study_minutes == 90
    assert summary.last_7_days_summary.entertainment_minutes == 60
    # Recorded distribution sums strictly to logged minutes (never fills unlogged day as wasted)
    assert sum(s.minutes for s in summary.last_7_days_summary.recorded_distribution) == 150


# ---------------------------------------------------------------------------
# 6. Duplicate Submission Prevention & Explicit Task Progress Guardrail
# ---------------------------------------------------------------------------


def test_duplicate_submission_prevention_and_explicit_task_progress() -> None:
    personal = _make_student(with_tasks=True)
    orig_remaining = personal.tasks[0].remaining_minutes

    # Logging WITHOUT apply_task_progress=True must NOT reduce academic workload
    personal_1, rec_1, dup_1 = add_activity_record(
        personal,
        activity_name="Programming Assignment",
        category=ActivityCategory.ACADEMIC_STUDY,
        actual_duration_minutes=60,
        linked_task_id="task_prog",
        apply_task_progress=False,
        submission_token="tok_submit_1",
        reference_time=REF_TIME,
    )
    assert dup_1 is False
    assert personal_1.tasks[0].remaining_minutes == orig_remaining

    # Re-submitting identical submission_token prevents duplicate record
    personal_dup, rec_dup, is_dup = add_activity_record(
        personal_1,
        activity_name="Programming Assignment",
        category=ActivityCategory.ACADEMIC_STUDY,
        actual_duration_minutes=60,
        linked_task_id="task_prog",
        apply_task_progress=True,
        submission_token="tok_submit_1",
        reference_time=REF_TIME,
    )
    assert is_dup is True
    assert rec_dup.id == rec_1.id
    assert len(personal_dup.activity_history) == 1
    assert personal_dup.tasks[0].remaining_minutes == orig_remaining

    # Explicit confirmation (apply_task_progress=True) with new token DOES update progress
    personal_prog, _, dup_2 = add_activity_record(
        personal_1,
        activity_name="Programming Assignment",
        category=ActivityCategory.ACADEMIC_STUDY,
        actual_duration_minutes=60,
        linked_task_id="task_prog",
        apply_task_progress=True,
        submission_token="tok_submit_2",
        reference_time=REF_TIME,
    )
    assert dup_2 is False
    assert len(personal_prog.activity_history) == 2
    assert personal_prog.tasks[0].completed_minutes == 60
    assert personal_prog.tasks[0].remaining_minutes == orig_remaining - 60


# ---------------------------------------------------------------------------
# 7. Confirmed Edit & Removal
# ---------------------------------------------------------------------------


def test_confirmed_edit_and_removal_of_activity_records() -> None:
    personal = _make_student()
    personal, r1, _ = add_activity_record(
        personal,
        activity_name="Lunch",
        category=ActivityCategory.MEALS,
        planned_duration_minutes=30,
        actual_duration_minutes=45,
        reference_time=REF_TIME,
    )
    personal, r2, _ = add_activity_record(
        personal,
        activity_name="Gaming",
        category=ActivityCategory.GAMING,
        actual_duration_minutes=60,
        reference_time=REF_TIME,
    )

    edited_personal, edited_rec = edit_activity_record(
        personal,
        r1.id,
        actual_duration_minutes=55,
        planned_duration_minutes=None,
        notes="Updated after checking clock",
        reference_time=REF_TIME,
    )
    assert edited_rec.actual_duration_minutes == 55
    assert edited_rec.planned_duration_minutes is None
    assert edited_rec.notes == "Updated after checking clock"
    assert len(edited_personal.activity_history) == 2

    removed_personal, removed_rec = remove_activity_record(
        edited_personal, r1.id, reference_time=REF_TIME
    )
    assert removed_rec.id == r1.id
    assert [r.id for r in removed_personal.activity_history] == [r2.id]


# ---------------------------------------------------------------------------
# 8. JSON 1.0 Backward Compatibility, Backup Round-Trip & Storage Limit
# ---------------------------------------------------------------------------


def test_json_1_0_backward_compatibility_and_backup_round_trip() -> None:
    personal = _make_student()
    personal, rec, _ = add_activity_record(
        personal,
        activity_name="Lunch",
        category=ActivityCategory.MEALS,
        planned_duration_minutes=30,
        actual_duration_minutes=55,
        notes="Hostel mess",
        reference_time=REF_TIME,
    )

    # Full round-trip preserves activity_history
    exported = export_profile_json(personal, exported_at=REF_TIME)
    reimported = import_profile_json(exported)
    assert len(reimported.activity_history) == 1
    assert reimported.activity_history[0].id == rec.id
    assert reimported.activity_history[0].actual_duration_minutes == 55

    # Legacy JSON 1.0 payload WITHOUT `activity_history` key still imports cleanly!
    legacy_dict = json.loads(exported)
    assert legacy_dict["schema_version"] == "1.0"
    del legacy_dict["data"]["activity_history"]
    legacy_reimported = import_profile_json(json.dumps(legacy_dict))
    assert legacy_reimported.activity_history == []
    assert legacy_reimported.profile.name == "Abdul"


def test_browser_storage_queues_activity_updates_and_handles_capacity_gracefully() -> None:
    personal = _make_student()
    personal, _, _ = add_activity_record(
        personal,
        activity_name="Lunch",
        category=ActivityCategory.MEALS,
        actual_duration_minutes=50,
        reference_time=REF_TIME,
    )
    state: dict = {}
    init_storage_state(state)
    state[KEY_REMEMBER_DEVICE] = True
    assert queue_profile_save(state, personal) is True
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "write"
    assert "Lunch" in state[KEY_STORAGE_PENDING_OP]["payload"]

    # Oversized profile (> 256 KB) handled gracefully without discarding history
    big_records = [
        ActivityRecord(
            id=f"act_big_{i}",
            activity_name=f"Activity {i}",
            category=ActivityCategory.OTHER,
            activity_date=date(2026, 12, 20),
            actual_duration_minutes=30,
            notes="x" * 380,
            created_at=REF_TIME,
        )
        for i in range(600)
    ]
    oversized = personal.model_copy(update={"activity_history": big_records})
    assert queue_profile_save(state, oversized) is False
    assert state[KEY_STORAGE_STATUS] == StorageStatus.UNAVAILABLE.value
    assert "256 KB" in str(state[KEY_STORAGE_WARNING])
    assert len(oversized.activity_history) == 600


# ---------------------------------------------------------------------------
# 9. Protected Sleep, Commitments, Deadlines & No Entertainment Inflation
# ---------------------------------------------------------------------------


def test_preview_and_apply_preserves_sleep_and_detects_commitment_conflicts() -> None:
    # Case A: Safe apply (Lunch 30m -> 50m with no conflict)
    personal = _make_student(lunch_minutes=30, with_commitments=False)
    for idx, dur in enumerate([45, 50, 55, 50, 60]):
        personal, _, _ = add_activity_record(
            personal,
            activity_name="Lunch",
            category=ActivityCategory.MEALS,
            planned_duration_minutes=30,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 16) + timedelta(days=idx),
            reference_time=REF_TIME,
        )
    summary = analyze_behavior_history(personal, reference_time=REF_TIME)
    lunch_ins = next(i for i in summary.insights if i.can_apply)

    preview = preview_routine_duration_suggestion(
        personal, lunch_ins, reference_time=REF_TIME
    )
    assert preview.current_duration_minutes == 30
    assert preview.suggested_duration_minutes == 50
    assert preview.sleep_preserved is True
    assert preview.commitments_conflict_free is True
    assert preview.deadlines_still_feasible is True
    assert preview.safe_to_apply is True

    updated_p, applied = apply_routine_duration_suggestion(
        personal, lunch_ins, reference_time=REF_TIME
    )
    lunch_win = next(w for w in updated_p.profile.protected_windows if w.id == "meal_lunch")
    sleep_win = next(w for w in updated_p.profile.protected_windows if w.category == "sleep")
    assert lunch_win.duration_minutes == 50
    assert sleep_win.duration_minutes == 420  # Protected sleep unchanged!
    assert applied.sleep_preserved is True

    # Case B: Fixed commitment at 1:40 PM conflicts with expanding Lunch (1:00 PM) to 50m (1:50 PM)
    personal_conflict = _make_student(lunch_minutes=30, with_commitments=True)
    for idx, dur in enumerate([45, 50, 55]):
        personal_conflict, _, _ = add_activity_record(
            personal_conflict,
            activity_name="Lunch",
            category=ActivityCategory.MEALS,
            planned_duration_minutes=30,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 18) + timedelta(days=idx),
            reference_time=REF_TIME,
        )
    s_conf = analyze_behavior_history(personal_conflict, reference_time=REF_TIME)
    ins_conf = next(i for i in s_conf.insights if i.can_apply)
    prev_conf = preview_routine_duration_suggestion(
        personal_conflict, ins_conf, reference_time=REF_TIME
    )
    assert prev_conf.commitments_conflict_free is False
    assert prev_conf.safe_to_apply is False
    assert any("Afternoon Lab" in msg for msg in prev_conf.commitment_conflicts)


def test_never_auto_inflates_entertainment_allowance_or_shortens_meals() -> None:
    personal = _make_student(lunch_minutes=60)
    # 3 gaming overruns: planned 30m, actual 60, 65, 70 -> avg overrun +35m
    for idx, dur in enumerate([60, 65, 70]):
        personal, _, _ = add_activity_record(
            personal,
            activity_name="Gaming",
            category=ActivityCategory.GAMING,
            planned_duration_minutes=30,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 18) + timedelta(days=idx),
            reference_time=REF_TIME,
        )
    # 3 shorter lunches (40m vs 60m planned) -> must NOT auto-shorten protected meal window
    for idx, dur in enumerate([40, 40, 40]):
        personal, _, _ = add_activity_record(
            personal,
            activity_name="Lunch",
            category=ActivityCategory.MEALS,
            planned_duration_minutes=60,
            actual_duration_minutes=dur,
            activity_date=date(2026, 12, 18) + timedelta(days=idx),
            reference_time=REF_TIME,
        )

    summary = analyze_behavior_history(personal, reference_time=REF_TIME)
    gaming_pat = next(p for p in summary.patterns if p.category == ActivityCategory.GAMING)
    assert gaming_pat.mean_overrun_minutes == 35.0
    assert gaming_pat.can_apply_routine_update is False

    gaming_ins = next(i for i in summary.insights if i.insight_type == "entertainment_overrun")
    assert gaming_ins.can_apply is False
    assert "35 minutes" in gaming_ins.headline
    with pytest.raises(ProfileValidationError):
        apply_routine_duration_suggestion(personal, gaming_ins, reference_time=REF_TIME)

    lunch_pat = next(p for p in summary.patterns if p.activity_key == "meals::lunch")
    assert lunch_pat.can_apply_routine_update is False  # Never shortens protected meals!


# ---------------------------------------------------------------------------
# 10. Synthetic Demo Exact Math, Profile Isolation & Zero Gemini Calls
# ---------------------------------------------------------------------------


def test_synthetic_behavior_learning_demo_exact_math_and_isolation() -> None:
    demo_profile, sim_ref = build_behavior_learning_demo(anchor_date=date(2026, 12, 20))
    assert demo_profile.profile.id == BEHAVIOR_DEMO_PROFILE_ID
    assert demo_profile.profile.id != CUSTOM_PROFILE_ID

    # Browser storage adapter strictly refuses to persist demo profiles
    state: dict = {}
    init_storage_state(state)
    state[KEY_REMEMBER_DEVICE] = True
    assert queue_profile_save(state, demo_profile) is False

    # Demo records cannot be added into a personal profile
    personal = _make_student()
    with pytest.raises(ProfileValidationError):
        add_activity_record(
            personal,
            activity_name="Demo Lunch",
            category=ActivityCategory.MEALS,
            actual_duration_minutes=50,
            input_source=ActivityInputSource.DEMO,
            reference_time=REF_TIME,
        )

    summary = analyze_behavior_history(demo_profile, reference_time=sim_ref)
    assert summary.is_demo is True

    # Exact Lunch math: [45, 50, 55, 50, 60] vs 30m planned -> mean 52, median 50, overrun +22, suggested 50
    lunch_pat = next(p for p in summary.patterns if p.activity_key == "meals::lunch")
    assert lunch_pat.observation_count == 5
    assert lunch_pat.mean_actual_minutes == 52.0
    assert lunch_pat.median_actual_minutes == 50.0
    assert lunch_pat.mean_planned_minutes == 30.0
    assert lunch_pat.mean_overrun_minutes == 22.0
    assert lunch_pat.suggested_duration_minutes == 50
    assert lunch_pat.can_apply_routine_update is True

    # Exact Gaming math: [60, 65, 70] vs 30m planned -> mean 65, median 65, overrun +35, no apply
    gaming_pat = next(p for p in summary.patterns if p.category == ActivityCategory.GAMING)
    assert gaming_pat.observation_count == 3
    assert gaming_pat.mean_actual_minutes == 65.0
    assert gaming_pat.median_actual_minutes == 65.0
    assert gaming_pat.mean_overrun_minutes == 35.0
    assert gaming_pat.can_apply_routine_update is False

    # Exact Commute math: [38, 40, 42] vs 30m planned -> mean 40, median 40, overrun +10, suggested 40
    comm_pat = next(p for p in summary.patterns if p.category == ActivityCategory.TRANSPORTATION)
    assert comm_pat.mean_actual_minutes == 40.0
    assert comm_pat.median_actual_minutes == 40.0
    assert comm_pat.mean_overrun_minutes == 10.0
    assert comm_pat.suggested_duration_minutes == 40

    # Weekly study total = 270 min (4h 30m) across distinct separated courses
    assert summary.last_7_days_summary.study_minutes == 270
    assert any("4h 30m" in ins.headline for ins in summary.insights)

    # Scheduled prefills work cleanly
    prefills = build_scheduled_prefill_options(demo_profile, reference_time=sim_ref)
    assert any("Lunch" in p.label for p in prefills)
    assert any("Programming Assignment" in p.label for p in prefills)


def test_app_end_to_end_behavior_demo_and_activity_logging_zero_gemini_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from services import gemini_service as gs
    from streamlit.testing.v1 import AppTest
    from ui.behavior_ui import (
        KEY_BEHAVIOR_DEMO_ACTIVE,
        activate_behavior_learning_demo,
    )
    from ui.profile_manager import KEY_CUSTOM_PROFILE
    from ui.voice_input import KEY_ACTIVE_PROFILE_ID, KEY_SELECTED_PROFILE_ID

    def _forbid_gemini(*args, **kwargs):
        raise AssertionError("GeminiService must NOT be called during Phase 22 flows!")

    monkeypatch.setattr(gs.GeminiService, "extract_situation", _forbid_gemini)
    monkeypatch.setattr(gs.GeminiService, "generate_proposals", _forbid_gemini)
    monkeypatch.setattr(gs.GeminiService, "revise_proposals", _forbid_gemini)
    monkeypatch.setattr(gs.GeminiService, "_call_structured", _forbid_gemini)

    # 1) Click "Explore Behavior Learning" button -> verify exact demo metrics & clean back nav
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    bl_btn = next(b for b in at.button if b.label == "Explore Behavior Learning")
    bl_btn.click().run()
    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Historical Behavior Learning Demo" in md_text
    assert "52 minutes" in md_text
    assert "35 minutes" in md_text
    assert "4h 30m" in md_text
    back_btn = next(b for b in at.button if b.label == "← Back to Home")
    back_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_BEHAVIOR_DEMO_ACTIVE] is False

    # 2) Personalized Today Dashboard with custom profile -> onboarding empty state & activity tab
    at2 = AppTest.from_file(str(APP_PATH), default_timeout=20)
    personal = _make_student()
    at2.session_state[KEY_CUSTOM_PROFILE] = personal
    at2.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at2.session_state[KEY_SELECTED_PROFILE_ID] = CUSTOM_PROFILE_ID
    at2.session_state[KEY_BEHAVIOR_DEMO_ACTIVE] = False
    at2.run()
    assert not at2.exception
    md2 = "\n".join(m.value for m in at2.markdown)
    assert "Log a few activities so UniBalance can learn your routine." in md2
    assert "Good " in md2 and "Abdul" in md2

    # 3) Personalized Today Dashboard WITH logged activities -> shows insights & recorded totals
    personal_with_logs = personal
    for idx, dur in enumerate([45, 50, 55]):
        personal_with_logs, _, _ = add_activity_record(
            personal_with_logs,
            activity_name="Lunch",
            category=ActivityCategory.MEALS,
            planned_duration_minutes=30,
            actual_duration_minutes=dur,
            activity_date=datetime.now(PKT_TZ).date() - timedelta(days=idx),
            reference_time=datetime.now(PKT_TZ).replace(second=0, microsecond=0),
        )
    at3 = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at3.session_state[KEY_CUSTOM_PROFILE] = personal_with_logs
    at3.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at3.session_state[KEY_SELECTED_PROFILE_ID] = CUSTOM_PROFILE_ID
    at3.session_state[KEY_BEHAVIOR_DEMO_ACTIVE] = False
    at3.run()
    assert not at3.exception
    md3 = "\n".join(m.value for m in at3.markdown)
    assert "50 minutes" in md3
    assert any("Apply Suggested Duration" in b.label for b in at3.button)
