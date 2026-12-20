"""Phase 23 mocked tests — Confirmed Natural-Language Profile Updates (Preview Update).

All tests use mocked GeminiService responses (ZERO live Gemini API calls) and verify:
- Acceptance example (Rs. 5,000 balance, Rs. 600/day × 7 days, Rs. 300 reserved):
  - "Can I spend Rs. 350 on lunch?" never mutates profile.
  - "I spent Rs. 350 on lunch" previews Rs. 4,650 balance & +Rs. 150 surplus.
  - Cancel changes nothing; confirm once adds 1 expense; replay/rerun/reload never double-charges.
  - Truthful persistence status (SAVING -> SAVED on browser ack; SESSION_ONLY when disabled).
- All 7 allowlisted actions: log_activity, add_task, update_task_priority, log_task_progress,
  log_expense, log_income, set_balance.
- Safety checks: ambiguous tasks, duplicate task detection, missing required facts,
  hypothetical/negated/multi-action wording, stale previews, invalid/negative balances,
  excess progress, demo read-only protection, AI unavailability, replay prevention,
  history retention across edits/backups, old JSON 1.0 compatibility, 256 KB capacity guard.
- Streamlit AppTest integration verifying Preview Update shows for custom profile only,
  confirm updates dashboard KPIs locally with zero extra Gemini calls.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
from typing import Any

import pytest

from core.behavior_learning import add_activity_record
from core.engine import forecast_finances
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
    DailyWindow,
    PKT_TZ,
    TransactionCategory,
    TransactionRecord,
    TransactionType,
)
from core.voice_commands import (
    CommandPreview,
    build_minimal_command_context,
    build_update_preview,
    generate_update_preview,
    is_preview_stale,
    validate_and_commit_preview,
)
from services.browser_storage import (
    KEY_REMEMBER_DEVICE,
    KEY_STORAGE_AVAILABLE,
    KEY_STORAGE_PENDING_OP,
    KEY_STORAGE_STATUS,
    StorageStatus,
    handle_storage_event,
    init_storage_state,
)
from services.gemini_service import (
    GeminiCallResult,
    VoiceCommandAction,
    VoiceCommandIntent,
)
from ui.profile_manager import (
    KEY_CUSTOM_PROFILE,
    KEY_PENDING_PROFILE_SELECT,
    KEY_PROFILE_FEEDBACK,
    init_profile_manager_state,
)
from ui.voice_commands_ui import (
    KEY_APPLIED_COMMAND_IDS,
    KEY_UPDATE_FEEDBACK,
    KEY_UPDATE_PREVIEW,
    cancel_active_update_preview,
    confirm_active_update_preview,
    init_voice_command_state,
    request_update_preview,
)
from ui.voice_input import KEY_ACTIVE_PROFILE_ID, KEY_DECISION_TEXT, KEY_SELECTED_PROFILE_ID

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
REF_TIME = datetime(2026, 12, 20, 15, 0, tzinfo=PKT_TZ)


class _MockGeminiCommandService:
    """Deterministic stub mimicking GeminiService.parse_profile_update_command."""

    def __init__(self, result: GeminiCallResult[VoiceCommandIntent]) -> None:
        self._result = result
        self.calls: list[dict[str, Any]] = []

    def parse_profile_update_command(self, **kwargs: Any) -> GeminiCallResult[VoiceCommandIntent]:
        self.calls.append(kwargs)
        return self._result


def _ok_result(intent: VoiceCommandIntent, *, model: str = "gemini-3.5-flash-lite") -> GeminiCallResult[VoiceCommandIntent]:
    return GeminiCallResult[VoiceCommandIntent](
        ok=True,
        data=intent,
        model_used=model,
        models_attempted=[model],
        request_count=1,
        elapsed_ms=120,
    )


def _make_profile(
    *,
    balance: int = 5000,
    daily_essential: int = 600,
    days: int = 7,
    reserved: int = 300,
    tasks: list[AcademicTask] | None = None,
) -> PersonalProfileData:
    default_tasks = (
        [
            AcademicTask(
                id="task_db_quiz",
                title="Database Quiz",
                course="CS-220",
                total_duration_minutes=120,
                completed_minutes=0,
                deadline=datetime(2026, 12, 21, 10, 0, tzinfo=PKT_TZ),
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
                priority=2,
            ),
            AcademicTask(
                id="task_os_assign",
                title="OS Assignment",
                course="CS-301",
                total_duration_minutes=180,
                completed_minutes=0,
                deadline=datetime(2026, 12, 21, 18, 0, tzinfo=PKT_TZ),
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
                priority=3,
            ),
        ]
        if tasks is None
        else tasks
    )
    return build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        university_year="BSCS 5th Semester",
        current_balance_pkr=balance,
        essential_daily_expense_pkr=daily_essential,
        days_until_allowance=days,
        reserved_upcoming_payments_pkr=reserved,
        bedtime_minute_of_day=23 * 60 + 30,
        wake_minute_of_day=6 * 60 + 30,
        min_sleep_minutes=420,
        routine_windows=[
            DailyWindow(
                id="meal_lunch",
                label="Lunch",
                category="meal",
                start_minute_of_day=13 * 60,
                duration_minutes=30,
            ),
        ],
        tasks=default_tasks,
        fixed_commitments=[],
        reference_time=REF_TIME,
    )


def _init_session_dict(personal: PersonalProfileData, *, remember: bool = True) -> dict[str, Any]:
    state: dict[str, Any] = {}
    init_profile_manager_state(state)
    init_storage_state(state)
    init_voice_command_state(state)
    state[KEY_CUSTOM_PROFILE] = personal
    state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    state[KEY_SELECTED_PROFILE_ID] = CUSTOM_PROFILE_ID
    state[KEY_REMEMBER_DEVICE] = remember
    state[KEY_STORAGE_AVAILABLE] = True
    state[KEY_DECISION_TEXT] = ""
    return state


# ---------------------------------------------------------------------------
# 1. Acceptance Example (End-to-End w/ Simulated Browser Ack & Reload)
# ---------------------------------------------------------------------------


def test_acceptance_example_question_cancel_confirm_replay_and_reload() -> None:
    personal = _make_profile(balance=5000, daily_essential=600, days=7, reserved=300)
    base_fc = forecast_finances(personal.financial_state, proposed_optional_spending_pkr=0)
    assert base_fc.surplus_pkr == 500  # 5000 - (600*7) - 300

    # A) Question must NEVER mutate (even without invoking Gemini)
    mock_q = _MockGeminiCommandService(
        _ok_result(
            VoiceCommandIntent(
                action=VoiceCommandAction.LOG_EXPENSE,
                amount_pkr=350,
                transaction_description="lunch",
            )
        )
    )
    q_preview = generate_update_preview(
        personal,
        user_text="Can I spend Rs. 350 on lunch?",
        gemini_service=mock_q,  # type: ignore[arg-type]
        reference_time=REF_TIME,
    )
    assert q_preview.status == "rejected"
    assert q_preview.candidate_profile is None
    assert len(mock_q.calls) == 0  # Caught defensively before calling AI
    assert personal.financial_state.current_balance_pkr == 5000
    assert personal.transaction_history == []

    # B) Real expense statement -> preview Rs. 4,650 balance & +Rs. 150 surplus
    state = _init_session_dict(personal, remember=True)
    text = "I spent Rs. 350 on lunch."
    state[KEY_DECISION_TEXT] = text
    mock_exp = _MockGeminiCommandService(
        _ok_result(
            VoiceCommandIntent(
                action=VoiceCommandAction.LOG_EXPENSE,
                amount_pkr=350,
                transaction_category="food",
                transaction_description="Lunch",
            )
        )
    )
    prev = request_update_preview(
        state,
        personal=personal,
        user_text=text,
        gemini_service=mock_exp,  # type: ignore[arg-type]
        reference_time=REF_TIME,
    )
    assert len(mock_exp.calls) == 1
    assert prev.status == "ready"
    assert prev.candidate_profile is not None
    assert prev.candidate_profile.financial_state.current_balance_pkr == 4650
    row_map = {r.field: r for r in prev.before_after_rows}
    assert row_map["Current Balance"].before == "Rs. 5,000"
    assert row_map["Current Balance"].after == "Rs. 4,650"
    assert row_map["Forecast Surplus / Shortfall"].after == "+Rs. 150 surplus"
    # Minimal context only (no raw transcript / no histories)
    assert "activity_history" not in mock_exp.calls[0]["minimal_context"]
    assert "transaction_history" not in mock_exp.calls[0]["minimal_context"]

    # C) Cancel changes nothing and keeps input text
    cancel_active_update_preview(state)
    assert state[KEY_UPDATE_PREVIEW] is None
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 5000
    assert state[KEY_CUSTOM_PROFILE].transaction_history == []
    assert state[KEY_DECISION_TEXT] == text

    # D) Preview again & confirm once -> exactly 1 expense; truthful SAVING status until ack
    prev2 = request_update_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        user_text=text,
        gemini_service=mock_exp,  # type: ignore[arg-type]
        reference_time=REF_TIME,
    )
    ok, msg = confirm_active_update_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        current_text=text,
    )
    assert ok is True
    assert "Saving to this browser" in msg
    assert "Saved on this device" not in msg  # Not claimed before browser ack!
    assert state[KEY_STORAGE_STATUS] == StorageStatus.SAVING.value

    updated = state[KEY_CUSTOM_PROFILE]
    assert updated.financial_state.current_balance_pkr == 4650
    assert updated.financial_state.essential_daily_expense_pkr == 600
    assert updated.financial_state.days_until_allowance == 7
    assert updated.financial_state.reserved_upcoming_payments_pkr == 300
    assert len(updated.transaction_history) == 1
    tx = updated.transaction_history[0]
    assert tx.transaction_type == TransactionType.EXPENSE
    assert tx.category == TransactionCategory.FOOD
    assert tx.amount_pkr == 350
    assert tx.balance_delta_pkr == -350
    assert tx.resulting_balance_pkr == 4650
    assert tx.command_id == prev2.command_id

    # Forecast never double-subtracts historical expense
    after_fc = forecast_finances(updated.financial_state, proposed_optional_spending_pkr=0)
    assert after_fc.surplus_pkr == 150

    # E) Replay / repeat confirm guard (even if someone re-injects the old preview)
    state[KEY_UPDATE_PREVIEW] = prev2
    ok_replay, msg_replay = confirm_active_update_preview(
        state,
        personal=updated,
        current_text=text,
    )
    assert ok_replay is False
    assert "already applied" in msg_replay.lower()
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 4650
    assert len(state[KEY_CUSTOM_PROFILE].transaction_history) == 1

    # F) Simulated browser write acknowledgment -> SAVED, then simulated reload read -> exact balance
    pending_write = state[KEY_STORAGE_PENDING_OP]
    assert pending_write["op"] == "write"
    written_payload = pending_write["payload"]
    action = handle_storage_event(
        state,
        {
            "op": "write",
            "op_id": pending_write["op_id"],
            "ok": True,
            "available": True,
            "found": True,
            "payload": None,
            "error": None,
        },
        custom_profile_key=KEY_CUSTOM_PROFILE,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
        pending_select_key=KEY_PENDING_PROFILE_SELECT,
        feedback_key=KEY_PROFILE_FEEDBACK,
    )
    assert action == "saved"
    assert state[KEY_STORAGE_STATUS] == StorageStatus.SAVED.value

    fresh_state: dict[str, Any] = {}
    init_profile_manager_state(fresh_state)
    init_storage_state(fresh_state)
    restore_action = handle_storage_event(
        fresh_state,
        {
            "op": "read",
            "op_id": 1,
            "ok": True,
            "available": True,
            "found": True,
            "payload": written_payload,
            "error": None,
        },
        custom_profile_key=KEY_CUSTOM_PROFILE,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
        pending_select_key=KEY_PENDING_PROFILE_SELECT,
        feedback_key=KEY_PROFILE_FEEDBACK,
    )
    assert restore_action == "restored"
    restored = fresh_state[KEY_CUSTOM_PROFILE]
    assert restored.financial_state.current_balance_pkr == 4650
    assert len(restored.transaction_history) == 1
    assert forecast_finances(restored.financial_state).surplus_pkr == 150


def test_session_only_confirm_does_not_queue_browser_save() -> None:
    personal = _make_profile(balance=5000)
    state = _init_session_dict(personal, remember=False)
    text = "I spent Rs. 200 on coffee."
    state[KEY_DECISION_TEXT] = text
    mock_svc = _MockGeminiCommandService(
        _ok_result(
            VoiceCommandIntent(
                action=VoiceCommandAction.LOG_EXPENSE,
                amount_pkr=200,
                transaction_category="food",
                transaction_description="Coffee",
            )
        )
    )
    request_update_preview(
        state,
        personal=personal,
        user_text=text,
        gemini_service=mock_svc,  # type: ignore[arg-type]
        reference_time=REF_TIME,
    )
    ok, msg = confirm_active_update_preview(
        state, personal=personal, current_text=text
    )
    assert ok is True
    assert "session only" in msg.lower()
    assert state[KEY_STORAGE_STATUS] == StorageStatus.SESSION_ONLY.value
    assert state[KEY_STORAGE_PENDING_OP]["op"] != "write"


# ---------------------------------------------------------------------------
# 2. All Supported Commands (Activity, Tasks, Priority, Progress, Finance)
# ---------------------------------------------------------------------------


def test_log_activity_with_and_without_planned_duration() -> None:
    personal = _make_profile()

    # With planned duration (30m) and actual (55m)
    prev = build_update_preview(
        personal,
        user_text="Log lunch. I planned 30 minutes and spent 55.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_ACTIVITY,
            activity_name="Lunch",
            activity_category="meals",
            planned_duration_minutes=30,
            actual_duration_minutes=55,
        ),
        reference_time=REF_TIME,
    )
    assert prev.status == "ready"
    assert prev.candidate_profile is not None
    rec = prev.candidate_profile.activity_history[-1]
    assert rec.activity_name == "Lunch"
    assert rec.category == ActivityCategory.MEALS
    assert rec.planned_duration_minutes == 30
    assert rec.actual_duration_minutes == 55

    # Without planned duration -> never invented!
    prev_no_plan = build_update_preview(
        personal,
        user_text="Log evening walk for 25 minutes.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_ACTIVITY,
            activity_name="Evening Walk",
            activity_category="rest_relaxation",
            planned_duration_minutes=None,
            actual_duration_minutes=25,
        ),
        reference_time=REF_TIME,
    )
    assert prev_no_plan.status == "ready"
    assert prev_no_plan.candidate_profile is not None
    assert prev_no_plan.candidate_profile.activity_history[-1].planned_duration_minutes is None


def test_add_task_exact_deadline_missing_facts_and_duplicate_detection() -> None:
    personal = _make_profile(tasks=[])

    # Valid add task -> exact PKT 10:00 AM tomorrow & 120m
    prev = build_update_preview(
        personal,
        user_text="Add a database quiz tomorrow at 10 AM. I need two hours to prepare.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.ADD_TASK,
            task_title="Database Quiz",
            task_duration_minutes=120,
            task_deadline_iso="2026-12-21T10:00:00+05:00",
        ),
        reference_time=REF_TIME,
    )
    assert prev.status == "ready"
    assert prev.candidate_profile is not None
    new_t = prev.candidate_profile.tasks[0]
    assert new_t.title == "Database Quiz"
    assert new_t.total_duration_minutes == 120
    assert new_t.deadline == datetime(2026, 12, 21, 10, 0, tzinfo=PKT_TZ)

    # Missing required facts -> clarification
    missing_prev = build_update_preview(
        personal,
        user_text="Add a database quiz.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.ADD_TASK,
            task_title="Database Quiz",
            task_duration_minutes=None,
            task_deadline_iso=None,
        ),
        reference_time=REF_TIME,
    )
    assert missing_prev.status == "needs_clarification"
    assert missing_prev.candidate_profile is None
    assert missing_prev.clarification_question

    # Likely duplicate detected
    dup_prev = build_update_preview(
        prev.candidate_profile,
        user_text="Add a database quiz tomorrow at 10 AM. I need two hours to prepare.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.ADD_TASK,
            task_title="Database Quiz",
            task_duration_minutes=120,
            task_deadline_iso="2026-12-21T10:00:00+05:00",
        ),
        reference_time=REF_TIME,
    )
    assert dup_prev.status == "needs_clarification"
    assert "duplicate" in dup_prev.title.lower()


def test_update_task_priority_unique_and_ambiguous() -> None:
    personal = _make_profile()
    orig_db = personal.tasks[0]
    orig_os = personal.tasks[1]

    prev = build_update_preview(
        personal,
        user_text="Set my database quiz to priority one.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.UPDATE_TASK_PRIORITY,
            task_query="database quiz",
            task_priority=1,
        ),
        reference_time=REF_TIME,
    )
    assert prev.status == "ready"
    assert prev.candidate_profile is not None
    upd_db = next(t for t in prev.candidate_profile.tasks if t.id == orig_db.id)
    upd_os = next(t for t in prev.candidate_profile.tasks if t.id == orig_os.id)
    assert upd_db.priority == 1
    assert upd_db.deadline == orig_db.deadline
    assert upd_db.total_duration_minutes == orig_db.total_duration_minutes
    assert upd_os == orig_os  # Unrelated task untouched

    # Ambiguous task match asks clarification
    amb_profile = _make_profile(
        tasks=[
            AcademicTask(
                id="t_db_1",
                title="Database Quiz 1",
                total_duration_minutes=60,
                deadline=datetime(2026, 12, 21, 10, 0, tzinfo=PKT_TZ),
                priority=2,
            ),
            AcademicTask(
                id="t_db_2",
                title="Database Quiz 2",
                total_duration_minutes=60,
                deadline=datetime(2026, 12, 22, 10, 0, tzinfo=PKT_TZ),
                priority=3,
            ),
        ]
    )
    amb_prev = build_update_preview(
        amb_profile,
        user_text="Set my database quiz to priority one.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.UPDATE_TASK_PRIORITY,
            task_query="database quiz",
            task_priority=1,
        ),
        reference_time=REF_TIME,
    )
    assert amb_prev.status == "needs_clarification"
    assert amb_prev.candidate_profile is None


def test_log_task_progress_atomic_and_rejects_excess_or_ambiguity() -> None:
    personal = _make_profile()
    prev = build_update_preview(
        personal,
        user_text="I completed 30 minutes of my database quiz preparation.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_TASK_PROGRESS,
            task_query="database quiz preparation",
            task_duration_minutes=30,
        ),
        reference_time=REF_TIME,
    )
    assert prev.status == "ready"
    assert prev.candidate_profile is not None
    upd_task = next(t for t in prev.candidate_profile.tasks if t.id == "task_db_quiz")
    assert upd_task.completed_minutes == 30
    assert upd_task.remaining_minutes == 90
    assert len(prev.candidate_profile.activity_history) == 1
    study_rec = prev.candidate_profile.activity_history[0]
    assert study_rec.linked_task_id == "task_db_quiz"
    assert study_rec.actual_duration_minutes == 30
    assert study_rec.category == ActivityCategory.ACADEMIC_STUDY

    # Excess progress rejected
    excess_prev = build_update_preview(
        prev.candidate_profile,
        user_text="I completed 150 minutes of my database quiz preparation.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_TASK_PROGRESS,
            task_query="database quiz",
            task_duration_minutes=150,
        ),
        reference_time=REF_TIME,
    )
    assert excess_prev.status == "rejected"
    assert excess_prev.candidate_profile is None
    assert "exceeds" in excess_prev.title.lower()
    assert "remain" in excess_prev.summary.lower()


def test_income_and_balance_correction_and_negative_balance_guard() -> None:
    personal = _make_profile(balance=5000, daily_essential=600, days=7, reserved=300)

    # Income
    inc_prev = build_update_preview(
        personal,
        user_text="I received Rs. 1,000 allowance.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_INCOME,
            amount_pkr=1000,
            transaction_category="allowance",
            transaction_description="Allowance",
        ),
        reference_time=REF_TIME,
    )
    assert inc_prev.status == "ready"
    assert inc_prev.candidate_profile is not None
    assert inc_prev.candidate_profile.financial_state.current_balance_pkr == 6000
    assert inc_prev.candidate_profile.transaction_history[0].transaction_type == TransactionType.INCOME
    assert inc_prev.candidate_profile.transaction_history[0].balance_delta_pkr == 1000

    # Balance correction (separate from income/spending)
    bal_prev = build_update_preview(
        personal,
        user_text="My actual balance is Rs. 4,000.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.SET_BALANCE,
            amount_pkr=4000,
            transaction_description="Balance correction",
        ),
        reference_time=REF_TIME,
    )
    assert bal_prev.status == "ready"
    assert bal_prev.candidate_profile is not None
    assert bal_prev.candidate_profile.financial_state.current_balance_pkr == 4000
    tx_adj = bal_prev.candidate_profile.transaction_history[0]
    assert tx_adj.transaction_type == TransactionType.BALANCE_ADJUSTMENT
    assert tx_adj.category == TransactionCategory.BALANCE_CORRECTION
    assert tx_adj.balance_delta_pkr == -1000
    assert tx_adj.amount_pkr == 1000
    assert tx_adj.resulting_balance_pkr == 4000

    # Expense exceeding balance rejected
    neg_prev = build_update_preview(
        personal,
        user_text="I spent Rs. 8,000 on a phone.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_EXPENSE,
            amount_pkr=8000,
            transaction_description="Phone",
        ),
        reference_time=REF_TIME,
    )
    assert neg_prev.status == "rejected"
    assert neg_prev.candidate_profile is None

    # Negative target balance rejected
    neg_bal = build_update_preview(
        personal,
        user_text="My actual balance is Rs. -500.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.SET_BALANCE,
            amount_pkr=-500,
        ),
        reference_time=REF_TIME,
    )
    assert neg_bal.status == "rejected"
    assert neg_bal.candidate_profile is None


# ---------------------------------------------------------------------------
# 3. Safety Guards, Staleness, API Failure, Demo Protection & Persistence
# ---------------------------------------------------------------------------


def test_negated_hypothetical_multi_action_and_ai_failure_do_not_mutate() -> None:
    personal = _make_profile()

    # Negated
    neg = build_update_preview(
        personal,
        user_text="I didn't spend Rs. 350 on lunch.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_EXPENSE,
            amount_pkr=350,
        ),
        reference_time=REF_TIME,
    )
    assert neg.status == "rejected"

    # Model-flagged hypothetical even without '?'
    hyp = build_update_preview(
        personal,
        user_text="Suppose I buy lunch for Rs. 350.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_EXPENSE,
            is_question_or_hypothetical=True,
            amount_pkr=350,
        ),
        reference_time=REF_TIME,
    )
    assert hyp.status == "rejected"

    # Multi-action
    multi = build_update_preview(
        personal,
        user_text="Log lunch 50m and also record Rs. 350 expense.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.NO_OP,
            contains_multiple_actions=True,
            clarification_needed=True,
            clarification_question="Which single update should I apply first?",
        ),
        reference_time=REF_TIME,
    )
    assert multi.status == "needs_clarification"
    assert multi.candidate_profile is None

    # AI unavailable
    mock_fail = _MockGeminiCommandService(
        GeminiCallResult[VoiceCommandIntent](
            ok=False,
            error_code="service_unavailable",
            error_message="Gemini API temporary service failure (HTTP 503).",
            request_count=1,
            elapsed_ms=250,
        )
    )
    fail_prev = generate_update_preview(
        personal,
        user_text="I spent Rs. 350 on lunch.",
        gemini_service=mock_fail,  # type: ignore[arg-type]
        reference_time=REF_TIME,
    )
    assert fail_prev.status == "ai_unavailable"
    assert fail_prev.candidate_profile is None
    assert personal.financial_state.current_balance_pkr == 5000


def test_stale_preview_invalidation_and_demo_readonly() -> None:
    personal = _make_profile()
    text = "I spent Rs. 350 on lunch."
    prev = build_update_preview(
        personal,
        user_text=text,
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_EXPENSE,
            amount_pkr=350,
            transaction_description="Lunch",
        ),
        reference_time=REF_TIME,
    )
    assert is_preview_stale(prev, personal=personal, current_text=text) == (False, None)

    # Text edited -> stale
    stale_t, _ = is_preview_stale(prev, personal=personal, current_text="I spent Rs. 400 on lunch.")
    assert stale_t is True

    # Underlying profile changed -> stale
    changed_p = personal.model_copy(
        update={
            "financial_state": personal.financial_state.model_copy(
                update={"current_balance_pkr": 4800}
            )
        }
    )
    stale_p, _ = is_preview_stale(prev, personal=changed_p, current_text=text)
    assert stale_p is True
    with pytest.raises(ProfileValidationError):
        validate_and_commit_preview(
            changed_p, prev, current_text=text, applied_command_ids=set()
        )

    # Demo profile is strictly read-only
    demo_like = personal.model_copy(
        update={"profile": personal.profile.model_copy(update={"id": "profile_demo_bilal"})}
    )
    demo_prev = build_update_preview(
        demo_like,
        user_text=text,
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_EXPENSE,
            amount_pkr=350,
        ),
        reference_time=REF_TIME,
    )
    assert demo_prev.status == "rejected"
    assert demo_prev.candidate_profile is None


def test_histories_preserved_across_backup_and_old_json_1_0_compat() -> None:
    personal = _make_profile(balance=5000)
    personal, act_rec, _ = add_activity_record(
        personal,
        activity_name="Lunch",
        category=ActivityCategory.MEALS,
        planned_duration_minutes=30,
        actual_duration_minutes=55,
        reference_time=REF_TIME,
    )
    prev = build_update_preview(
        personal,
        user_text="I spent Rs. 350 on lunch.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_EXPENSE,
            amount_pkr=350,
            transaction_category="food",
            transaction_description="Lunch",
        ),
        reference_time=REF_TIME,
    )
    assert prev.candidate_profile is not None
    combined = prev.candidate_profile

    # Round-trip preserves BOTH activity_history and transaction_history
    exported = export_profile_json(combined, exported_at=REF_TIME)
    reimported = import_profile_json(exported)
    assert len(reimported.activity_history) == 1
    assert reimported.activity_history[0].id == act_rec.id
    assert len(reimported.transaction_history) == 1
    assert reimported.transaction_history[0].amount_pkr == 350
    assert reimported.financial_state.current_balance_pkr == 4650

    # Legacy JSON 1.0 lacking BOTH histories imports cleanly with []
    legacy = json.loads(exported)
    del legacy["data"]["activity_history"]
    del legacy["data"]["transaction_history"]
    legacy_obj = import_profile_json(json.dumps(legacy))
    assert legacy_obj.activity_history == []
    assert legacy_obj.transaction_history == []


def test_capacity_guard_blocks_oversized_transaction_commit() -> None:
    personal = _make_profile(balance=50000)
    big_activities = [
        {
            "id": f"act_big_{i}",
            "activity_name": f"Activity {i}",
            "category": "other",
            "activity_date": "2026-12-20",
            "actual_duration_minutes": 30,
            "notes": "x" * 380,
            "input_source": "manual",
            "created_at": REF_TIME.isoformat(),
        }
        for i in range(560)
    ]
    from core.schemas import ActivityRecord

    heavy = personal.model_copy(
        update={
            "activity_history": [ActivityRecord.model_validate(a) for a in big_activities]
        }
    )
    prev = build_update_preview(
        heavy,
        user_text="I spent Rs. 350 on lunch.",
        intent=VoiceCommandIntent(
            action=VoiceCommandAction.LOG_EXPENSE,
            amount_pkr=350,
            transaction_description="Lunch",
        ),
        reference_time=REF_TIME,
    )
    assert prev.status == "rejected"
    assert prev.candidate_profile is None
    assert "limit" in prev.summary.lower()


# ---------------------------------------------------------------------------
# 4. Streamlit AppTest Integration (Mocked Gemini, 0 Live Calls)
# ---------------------------------------------------------------------------


def test_apptest_preview_update_custom_only_cancel_and_confirm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from services import gemini_service as gs
    from streamlit.testing.v1 import AppTest

    call_counter = {"count": 0}

    def _mock_parse(self, **kwargs):
        call_counter["count"] += 1
        return _ok_result(
            VoiceCommandIntent(
                action=VoiceCommandAction.LOG_EXPENSE,
                amount_pkr=350,
                transaction_category="food",
                transaction_description="Lunch",
            )
        )

    def _forbid(*args, **kwargs):
        raise AssertionError("No decision analysis Gemini call expected!")

    monkeypatch.setattr(gs.GeminiService, "parse_profile_update_command", _mock_parse)
    monkeypatch.setattr(gs.GeminiService, "extract_situation", _forbid)
    monkeypatch.setattr(gs.GeminiService, "generate_proposals", _forbid)

    # 1) Demo home must NOT show Preview Update (read-only)
    at_demo = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at_demo.run()
    assert not at_demo.exception
    assert not any(b.label == "Preview Update" for b in at_demo.button)

    # 2) Custom profile home shows Preview Update -> preview -> confirm updates KPI locally
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    personal = _make_profile(balance=5000, daily_essential=600, days=7, reserved=300)
    at.session_state[KEY_CUSTOM_PROFILE] = personal
    at.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.session_state[KEY_SELECTED_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.run()
    assert not at.exception
    assert any(b.label == "Preview Update" for b in at.button)

    # Enter text and click Preview Update
    ta = at.text_area[0]
    ta.input("I spent Rs. 350 on lunch.").run()
    prev_btn = next(b for b in at.button if b.label == "Preview Update")
    prev_btn.click().run()
    assert not at.exception
    assert call_counter["count"] == 1
    assert any(b.label == "Confirm Update" for b in at.button)
    assert at.session_state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 5000

    # Confirm Update -> updates balance & surplus with 0 extra Gemini calls
    confirm_btn = next(b for b in at.button if b.label == "Confirm Update")
    confirm_btn.click().run()
    assert not at.exception
    assert call_counter["count"] == 1
    updated = at.session_state[KEY_CUSTOM_PROFILE]
    assert updated.financial_state.current_balance_pkr == 4650
    assert len(updated.transaction_history) == 1
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Rs. 150" in md_text
