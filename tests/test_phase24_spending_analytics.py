"""Phase 24 offline tests — Daily expense recording and spending-category analytics.

Zero live Gemini API calls. Covers:
- Acceptance example end-to-end (Rs. 5,000, Rs. 600/day × 7, Rs. 300 reserved):
  - Mocked voice food expense Rs. 350 + manual transport expense Rs. 100 ->
    Rs. 450 spent, Rs. 4,550 balance, +Rs. 50 surplus, Food largest.
  - Add Rs. 1,000 income + correct balance to Rs. 5,500 ->
    Rs. 450 spent, Rs. 1,000 earned, +Rs. 550 net cash flow, Rs. 5,500 current balance.
  - Switching period filters & simulated browser reload never alter current balance.
- PKT midnight boundaries, Today / Last 7 Days / This Month date bounds.
- Categories, ties, zero spend, empty states, balance correction exclusion & labeling.
- Manual expense validation (future dates, invalid/negative/bool amounts, non-expense categories,
  negative balance, demo read-only, 256 KB capacity).
- Cancel, stale preview invalidation, duplicate/replay prevention, and strict voice-vs-manual
  preview channel isolation.
- Data integrity (filtering never mutates profile/tasks/activities/assumptions), JSON 1.0 backup
  round-trip and legacy import compatibility.
- Streamlit AppTest flow for My Spending tab (0 Gemini calls).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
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
    ActivityCategory,
    ActivityRecord,
    PKT_TZ,
    TransactionCategory,
    TransactionRecord,
    TransactionType,
)
from core.spending_analytics import (
    SpendingPeriod,
    compute_spending_analytics,
    resolve_period_bounds,
)
from core.voice_commands import (
    build_manual_expense_preview,
    build_update_preview,
    manual_expense_input_key,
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
from ui.spending_ui import (
    KEY_MANUAL_EXPENSE_PREVIEW,
    cancel_manual_expense_preview,
    confirm_manual_expense_preview,
    init_spending_ui_state,
    request_manual_expense_preview,
)
from ui.voice_commands_ui import (
    KEY_UPDATE_PREVIEW,
    confirm_active_update_preview,
    init_voice_command_state,
    request_update_preview,
)
from ui.voice_input import KEY_ACTIVE_PROFILE_ID, KEY_DECISION_TEXT, KEY_SELECTED_PROFILE_ID

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
REF_TIME = datetime(2026, 12, 20, 17, 45, tzinfo=PKT_TZ)


class _MockGeminiCommandService:
    def __init__(self, intent: VoiceCommandIntent) -> None:
        self._intent = intent

    def parse_profile_update_command(self, **kwargs: Any) -> GeminiCallResult[VoiceCommandIntent]:
        return GeminiCallResult[VoiceCommandIntent](
            ok=True,
            data=self._intent,
            model_used="gemini-3.5-flash-lite",
            models_attempted=["gemini-3.5-flash-lite"],
            request_count=1,
            elapsed_ms=90,
        )


def _make_student(
    *,
    balance: int = 5000,
    daily_essential: int = 600,
    days: int = 7,
    reserved: int = 300,
) -> PersonalProfileData:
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
        tasks=[],
        fixed_commitments=[],
        reference_time=REF_TIME,
    )


def _init_state(personal: PersonalProfileData, *, remember: bool = True) -> dict[str, Any]:
    state: dict[str, Any] = {}
    init_profile_manager_state(state)
    init_storage_state(state)
    init_voice_command_state(state)
    init_spending_ui_state(state)
    state[KEY_CUSTOM_PROFILE] = personal
    state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    state[KEY_SELECTED_PROFILE_ID] = CUSTOM_PROFILE_ID
    state[KEY_REMEMBER_DEVICE] = remember
    state[KEY_STORAGE_AVAILABLE] = True
    state[KEY_DECISION_TEXT] = ""
    return state


# ---------------------------------------------------------------------------
# 1. Acceptance Example End-to-End (Mixed Voice + Manual, Reload & Filters)
# ---------------------------------------------------------------------------


def test_acceptance_example_mixed_voice_manual_income_correction_and_reload() -> None:
    personal = _make_student(balance=5000, daily_essential=600, days=7, reserved=300)
    state = _init_state(personal, remember=True)

    # 1) Mocked voice food expense: Rs. 350
    voice_text = "I spent Rs. 350 on lunch."
    state[KEY_DECISION_TEXT] = voice_text
    request_update_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        user_text=voice_text,
        gemini_service=_MockGeminiCommandService(  # type: ignore[arg-type]
            VoiceCommandIntent(
                action=VoiceCommandAction.LOG_EXPENSE,
                amount_pkr=350,
                transaction_category="food",
                transaction_description="Lunch",
            )
        ),
        reference_time=REF_TIME,
    )
    ok_v, _ = confirm_active_update_preview(
        state, personal=state[KEY_CUSTOM_PROFILE], current_text=voice_text
    )
    assert ok_v is True
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 4650

    # 2) Manual transport expense: Rs. 100 (preview -> confirm)
    man_prev = request_manual_expense_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        note="Campus shuttle",
        expense_date=REF_TIME.date(),
        reference_time=REF_TIME,
    )
    assert man_prev.status == "ready"
    assert man_prev.preview_source == "manual_expense"
    row_map = {r.field: r for r in man_prev.before_after_rows}
    assert row_map["Current Balance"].before == "Rs. 4,650"
    assert row_map["Current Balance"].after == "Rs. 4,550"
    assert row_map["Forecast Surplus / Shortfall"].after == "+Rs. 50 surplus"

    ok_m, msg_m = confirm_manual_expense_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        note="Campus shuttle",
        expense_date=REF_TIME.date(),
    )
    assert ok_m is True
    assert "Saving to this browser" in msg_m
    assert state[KEY_STORAGE_STATUS] == StorageStatus.SAVING.value

    # Check intermediate state: Rs. 450 spent, Rs. 4,550 balance, +Rs. 50 surplus, Food largest
    mid_summary = compute_spending_analytics(
        state[KEY_CUSTOM_PROFILE], period=SpendingPeriod.TODAY, reference_time=REF_TIME
    )
    assert mid_summary.recorded_spending_pkr == 450
    assert mid_summary.current_balance_pkr == 4550
    assert mid_summary.current_surplus_pkr == 50
    assert mid_summary.largest_category_label == "Food"
    assert mid_summary.largest_category_amount_pkr == 350

    # 3) Add Rs. 1,000 income (mocked voice)
    inc_text = "I received Rs. 1,000 allowance."
    state[KEY_DECISION_TEXT] = inc_text
    request_update_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        user_text=inc_text,
        gemini_service=_MockGeminiCommandService(  # type: ignore[arg-type]
            VoiceCommandIntent(
                action=VoiceCommandAction.LOG_INCOME,
                amount_pkr=1000,
                transaction_category="allowance",
                transaction_description="Allowance",
            )
        ),
        reference_time=REF_TIME,
    )
    ok_inc, _ = confirm_active_update_preview(
        state, personal=state[KEY_CUSTOM_PROFILE], current_text=inc_text
    )
    assert ok_inc is True
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 5550

    # 4) Explicit balance correction to Rs. 5,500 (mocked voice)
    corr_text = "My actual balance is Rs. 5,500."
    state[KEY_DECISION_TEXT] = corr_text
    request_update_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        user_text=corr_text,
        gemini_service=_MockGeminiCommandService(  # type: ignore[arg-type]
            VoiceCommandIntent(
                action=VoiceCommandAction.SET_BALANCE,
                amount_pkr=5500,
                transaction_description="Balance correction to Rs. 5,500",
            )
        ),
        reference_time=REF_TIME,
    )
    ok_corr, _ = confirm_active_update_preview(
        state, personal=state[KEY_CUSTOM_PROFILE], current_text=corr_text
    )
    assert ok_corr is True

    final_profile = state[KEY_CUSTOM_PROFILE]
    assert final_profile.financial_state.current_balance_pkr == 5500
    assert final_profile.financial_state.essential_daily_expense_pkr == 600
    assert final_profile.financial_state.days_until_allowance == 7
    assert final_profile.financial_state.reserved_upcoming_payments_pkr == 300

    # Verify exact analytics across all 3 period filters (balance never changes)
    for period in (SpendingPeriod.TODAY, SpendingPeriod.LAST_7_DAYS, SpendingPeriod.THIS_MONTH):
        s = compute_spending_analytics(final_profile, period=period, reference_time=REF_TIME)
        assert s.recorded_spending_pkr == 450
        assert s.recorded_income_pkr == 1000
        assert s.net_cash_flow_pkr == 550
        assert s.current_balance_pkr == 5500
        assert s.correction_count == 1
        assert s.largest_category_label == "Food"
        assert [c.category_label for c in s.category_breakdown] == ["Food", "Transport"]
        assert [c.amount_pkr for c in s.category_breakdown] == [350, 100]
        # Balance correction is distinctly labeled in the list
        corr_rows = [r for r in s.transactions if r.transaction_type == TransactionType.BALANCE_ADJUSTMENT]
        assert len(corr_rows) == 1
        assert corr_rows[0].type_label == "Balance Correction"
        assert corr_rows[0].amount_display == "-Rs. 50"

    # Simulated browser write ack -> SAVED, then simulated reload read -> exact Rs. 5,500 balance
    pending = state[KEY_STORAGE_PENDING_OP]
    assert pending["op"] == "write"
    written_payload = pending["payload"]
    ack = handle_storage_event(
        state,
        {
            "op": "write",
            "op_id": pending["op_id"],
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
    assert ack == "saved"
    assert state[KEY_STORAGE_STATUS] == StorageStatus.SAVED.value

    reloaded_state: dict[str, Any] = {}
    init_profile_manager_state(reloaded_state)
    init_storage_state(reloaded_state)
    handle_storage_event(
        reloaded_state,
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
    restored = reloaded_state[KEY_CUSTOM_PROFILE]
    assert restored.financial_state.current_balance_pkr == 5500
    assert len(restored.transaction_history) == 4
    assert forecast_finances(restored.financial_state).surplus_pkr == 1000


# ---------------------------------------------------------------------------
# 2. PKT Midnight Boundaries & Period Filters
# ---------------------------------------------------------------------------


def test_pkt_midnight_and_period_boundaries() -> None:
    # UTC 19:05 on Jan 2 == PKT 00:05 on Jan 3 (+05:00)
    utc_ref = datetime(2027, 1, 2, 19, 5, tzinfo=timezone.utc)
    pkt_ref = utc_ref.astimezone(PKT_TZ)
    assert pkt_ref.date() == date(2027, 1, 3)

    assert resolve_period_bounds(SpendingPeriod.TODAY, date(2027, 1, 3)) == (
        date(2027, 1, 3),
        date(2027, 1, 3),
    )
    # Today + previous 6 dates = Dec 28 .. Jan 3 (7 dates inclusive)
    assert resolve_period_bounds(SpendingPeriod.LAST_7_DAYS, date(2027, 1, 3)) == (
        date(2026, 12, 28),
        date(2027, 1, 3),
    )
    # Month to date = Jan 1 .. Jan 3 (excludes Dec 30 even though within last 7 days!)
    assert resolve_period_bounds(SpendingPeriod.THIS_MONTH, date(2027, 1, 3)) == (
        date(2027, 1, 1),
        date(2027, 1, 3),
    )

    personal = _make_student(balance=4000)
    txs = [
        TransactionRecord(
            id="tx_old",
            transaction_date=date(2026, 12, 27),  # 7 days prior -> outside Last 7 Days
            transaction_type=TransactionType.EXPENSE,
            category=TransactionCategory.OTHER,
            amount_pkr=500,
            balance_delta_pkr=-500,
            resulting_balance_pkr=4500,
            description="Too old",
            created_at=datetime(2026, 12, 27, 12, 0, tzinfo=PKT_TZ),
        ),
        TransactionRecord(
            id="tx_dec30",
            transaction_date=date(2026, 12, 30),  # In Last 7 Days, outside This Month
            transaction_type=TransactionType.EXPENSE,
            category=TransactionCategory.TRANSPORT,
            amount_pkr=200,
            balance_delta_pkr=-200,
            resulting_balance_pkr=4300,
            description="Dec bus",
            created_at=datetime(2026, 12, 30, 12, 0, tzinfo=PKT_TZ),
        ),
        TransactionRecord(
            id="tx_jan2",
            transaction_date=date(2027, 1, 2),  # Yesterday PKT (23:55 PKT)
            transaction_type=TransactionType.EXPENSE,
            category=TransactionCategory.FOOD,
            amount_pkr=150,
            balance_delta_pkr=-150,
            resulting_balance_pkr=4150,
            description="Late snack",
            created_at=datetime(2027, 1, 2, 23, 55, tzinfo=PKT_TZ),
        ),
        TransactionRecord(
            id="tx_jan3",
            transaction_date=date(2027, 1, 3),  # Today PKT (00:05 PKT)
            transaction_type=TransactionType.EXPENSE,
            category=TransactionCategory.ACADEMICS,
            amount_pkr=100,
            balance_delta_pkr=-100,
            resulting_balance_pkr=4050,
            description="Printouts",
            created_at=datetime(2027, 1, 3, 0, 5, tzinfo=PKT_TZ),
        ),
    ]
    p_with_tx = personal.model_copy(update={"transaction_history": txs})

    s_today = compute_spending_analytics(p_with_tx, period=SpendingPeriod.TODAY, reference_time=utc_ref)
    assert s_today.recorded_spending_pkr == 100
    assert [r.id for r in s_today.transactions] == ["tx_jan3"]

    s_7d = compute_spending_analytics(p_with_tx, period=SpendingPeriod.LAST_7_DAYS, reference_time=utc_ref)
    assert s_7d.recorded_spending_pkr == 450  # 100 + 150 + 200 (excludes Dec 27)
    assert [r.id for r in s_7d.transactions] == ["tx_jan3", "tx_jan2", "tx_dec30"]

    s_month = compute_spending_analytics(p_with_tx, period=SpendingPeriod.THIS_MONTH, reference_time=utc_ref)
    assert s_month.recorded_spending_pkr == 250  # 100 + 150 (excludes Dec 30)
    assert [r.id for r in s_month.transactions] == ["tx_jan3", "tx_jan2"]


# ---------------------------------------------------------------------------
# 3. Empty States, Zero Spend & Category Ties
# ---------------------------------------------------------------------------


def test_empty_period_zero_spend_and_category_ties() -> None:
    personal = _make_student(balance=5000)

    # Empty period
    empty = compute_spending_analytics(personal, period=SpendingPeriod.TODAY, reference_time=REF_TIME)
    assert empty.recorded_spending_pkr == 0
    assert empty.recorded_income_pkr == 0
    assert empty.net_cash_flow_pkr == 0
    assert empty.largest_category_label == "No recorded spending"
    assert empty.category_breakdown == []
    assert empty.transactions == []

    # Tie between Food (250) and Transport (250)
    tied_txs = [
        TransactionRecord(
            id="tx_t1",
            transaction_date=REF_TIME.date(),
            transaction_type=TransactionType.EXPENSE,
            category=TransactionCategory.FOOD,
            amount_pkr=250,
            balance_delta_pkr=-250,
            resulting_balance_pkr=4750,
            description="Lunch",
            created_at=REF_TIME,
        ),
        TransactionRecord(
            id="tx_t2",
            transaction_date=REF_TIME.date(),
            transaction_type=TransactionType.EXPENSE,
            category=TransactionCategory.TRANSPORT,
            amount_pkr=250,
            balance_delta_pkr=-250,
            resulting_balance_pkr=4500,
            description="Ride",
            created_at=REF_TIME + timedelta(minutes=5),
        ),
    ]
    p_tied = personal.model_copy(update={"transaction_history": tied_txs})
    s_tied = compute_spending_analytics(p_tied, period=SpendingPeriod.TODAY, reference_time=REF_TIME)
    assert s_tied.is_largest_tie is True
    assert s_tied.largest_categories == ["Food", "Transport"]
    assert s_tied.largest_category_label == "Tie: Food, Transport"
    assert s_tied.largest_category_amount_pkr == 250


# ---------------------------------------------------------------------------
# 4. Manual Expense Validation, Cancel, Staleness, Replay & Channel Isolation
# ---------------------------------------------------------------------------


def test_manual_expense_validation_and_guards() -> None:
    personal = _make_student(balance=500)

    # Invalid amounts (0, negative, bool, float)
    for bad_amt in (0, -50, True, 12.5):
        p = build_manual_expense_preview(
            personal,
            amount_pkr=bad_amt,
            category=TransactionCategory.FOOD,
            reference_time=REF_TIME,
        )
        assert p.status == "rejected"
        assert p.candidate_profile is None

    # Future date rejected
    p_future = build_manual_expense_preview(
        personal,
        amount_pkr=100,
        category=TransactionCategory.FOOD,
        expense_date=REF_TIME.date() + timedelta(days=1),
        reference_time=REF_TIME,
    )
    assert p_future.status == "rejected"
    assert "future" in p_future.title.lower()

    # Non-expense category rejected
    for bad_cat in (TransactionCategory.ALLOWANCE, TransactionCategory.BALANCE_CORRECTION):
        p_cat = build_manual_expense_preview(
            personal,
            amount_pkr=100,
            category=bad_cat,
            reference_time=REF_TIME,
        )
        assert p_cat.status == "rejected"

    # Exceeds current balance -> rejected (non-negative balance guard)
    p_over = build_manual_expense_preview(
        personal,
        amount_pkr=800,
        category=TransactionCategory.FOOD,
        reference_time=REF_TIME,
    )
    assert p_over.status == "rejected"

    # Demo profile is read-only
    demo_like = personal.model_copy(
        update={"profile": personal.profile.model_copy(update={"id": "profile_demo_bilal"})}
    )
    p_demo = build_manual_expense_preview(
        demo_like,
        amount_pkr=100,
        category=TransactionCategory.FOOD,
        reference_time=REF_TIME,
    )
    assert p_demo.status == "rejected"


def test_cancel_staleness_replay_and_voice_manual_channel_isolation() -> None:
    personal = _make_student(balance=5000)
    state = _init_state(personal, remember=False)

    # Preview manual Rs. 100 transport, then Cancel -> zero mutation
    prev = request_manual_expense_preview(
        state,
        personal=personal,
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        note="Bus",
        expense_date=REF_TIME.date(),
        reference_time=REF_TIME,
    )
    assert prev.status == "ready"
    cancel_manual_expense_preview(state)
    assert state[KEY_MANUAL_EXPENSE_PREVIEW] is None
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 5000

    # Stale preview if user edits form amount before confirming
    prev2 = request_manual_expense_preview(
        state,
        personal=personal,
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        note="Bus",
        expense_date=REF_TIME.date(),
        reference_time=REF_TIME,
    )
    ok_stale, msg_stale = confirm_manual_expense_preview(
        state,
        personal=personal,
        amount_pkr=150,  # Changed!
        category=TransactionCategory.TRANSPORT,
        note="Bus",
        expense_date=REF_TIME.date(),
    )
    assert ok_stale is False
    assert "out of date" in msg_stale.lower()
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 5000

    # Cross-channel isolation: a voice preview CANNOT be committed via manual confirm and vice versa
    voice_prev = build_update_preview(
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
    with pytest.raises(ProfileValidationError, match="mismatch"):
        validate_and_commit_preview(
            personal,
            voice_prev,
            current_text="I spent Rs. 350 on lunch.",
            applied_command_ids=set(),
            expected_source="manual_expense",
        )
    with pytest.raises(ProfileValidationError, match="mismatch"):
        validate_and_commit_preview(
            personal,
            prev2,
            current_text=manual_expense_input_key(
                amount_pkr=100,
                category=TransactionCategory.TRANSPORT,
                note="Bus",
                expense_date=REF_TIME.date(),
            ),
            applied_command_ids=set(),
            expected_source="voice",
        )

    # Confirm once, then replay guard prevents double charge
    prev3 = request_manual_expense_preview(
        state,
        personal=personal,
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        note="Bus",
        expense_date=REF_TIME.date(),
        reference_time=REF_TIME,
    )
    ok_once, msg_once = confirm_manual_expense_preview(
        state,
        personal=personal,
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        note="Bus",
        expense_date=REF_TIME.date(),
    )
    assert ok_once is True
    assert "session only" in msg_once.lower()
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 4900

    # Re-injecting old preview must fail replay protection
    state[KEY_MANUAL_EXPENSE_PREVIEW] = prev3
    ok_dup, msg_dup = confirm_manual_expense_preview(
        state,
        personal=state[KEY_CUSTOM_PROFILE],
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        note="Bus",
        expense_date=REF_TIME.date(),
    )
    assert ok_dup is False
    assert "already applied" in msg_dup.lower()
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 4900


# ---------------------------------------------------------------------------
# 5. Data Integrity, Capacity, Backups & AppTest (0 Gemini Calls)
# ---------------------------------------------------------------------------


def test_backup_roundtrip_legacy_compat_and_capacity_guard() -> None:
    personal = _make_student(balance=5000)
    personal, _, _ = add_activity_record(
        personal,
        activity_name="Lunch",
        category=ActivityCategory.MEALS,
        actual_duration_minutes=45,
        reference_time=REF_TIME,
    )
    prev = build_manual_expense_preview(
        personal,
        amount_pkr=100,
        category=TransactionCategory.TRANSPORT,
        note="Shuttle",
        expense_date=REF_TIME.date(),
        reference_time=REF_TIME,
    )
    assert prev.candidate_profile is not None
    updated = prev.candidate_profile

    exported = export_profile_json(updated, exported_at=REF_TIME)
    reimported = import_profile_json(exported)
    assert reimported.financial_state.current_balance_pkr == 4900
    assert len(reimported.activity_history) == 1
    assert len(reimported.transaction_history) == 1

    # Old JSON 1.0 backup without transaction_history imports cleanly
    legacy = json.loads(exported)
    del legacy["data"]["transaction_history"]
    legacy_obj = import_profile_json(json.dumps(legacy))
    assert legacy_obj.transaction_history == []
    s = compute_spending_analytics(legacy_obj, period=SpendingPeriod.TODAY, reference_time=REF_TIME)
    assert s.recorded_spending_pkr == 0

    # 256 KB capacity guard blocks oversized manual expense
    big_acts = [
        ActivityRecord(
            id=f"act_cap_{i}",
            activity_name=f"Act {i}",
            category=ActivityCategory.OTHER,
            activity_date=REF_TIME.date(),
            actual_duration_minutes=30,
            notes="x" * 380,
            created_at=REF_TIME,
        )
        for i in range(560)
    ]
    heavy = personal.model_copy(update={"activity_history": big_acts})
    cap_prev = build_manual_expense_preview(
        heavy,
        amount_pkr=100,
        category=TransactionCategory.FOOD,
        reference_time=REF_TIME,
    )
    assert cap_prev.status == "rejected"
    assert "limit" in cap_prev.summary.lower()


def test_apptest_my_spending_tab_manual_expense_zero_gemini_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from services import gemini_service as gs
    from streamlit.testing.v1 import AppTest

    def _forbid(*args, **kwargs):
        raise AssertionError("GeminiService must NOT be called in Phase 24 flows!")

    monkeypatch.setattr(gs.GeminiService, "extract_situation", _forbid)
    monkeypatch.setattr(gs.GeminiService, "generate_proposals", _forbid)
    monkeypatch.setattr(gs.GeminiService, "parse_profile_update_command", _forbid)

    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    personal = _make_student(balance=5000, daily_essential=600, days=7, reserved=300)
    at.session_state[KEY_CUSTOM_PROFILE] = personal
    at.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.session_state[KEY_SELECTED_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.run()
    assert not at.exception

    # Preview Expense button exists inside My Spending tab
    prev_btn = next(b for b in at.button if b.label == "Preview Expense")
    prev_btn.click().run()
    assert not at.exception
    assert any(b.label == "Confirm Expense" for b in at.button)
    assert at.session_state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 5000

    # Confirm Expense -> balance drops Rs. 100 (default form value) locally with 0 Gemini calls
    conf_btn = next(b for b in at.button if b.label == "Confirm Expense")
    conf_btn.click().run()
    assert not at.exception
    updated = at.session_state[KEY_CUSTOM_PROFILE]
    assert updated.financial_state.current_balance_pkr == 4900
    assert len(updated.transaction_history) == 1
    assert updated.transaction_history[0].amount_pkr == 100
