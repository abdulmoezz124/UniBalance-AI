"""Phase 19 regression tests: automatic browser localStorage persistence, safety, and backup."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Any

import pytest

from core.engine import load_demo_profiles, load_demo_scenarios
from core.profiles import (
    CUSTOM_PROFILE_ID,
    MAX_PROFILE_UPLOAD_BYTES,
    PersonalProfileData,
    build_custom_profile,
    export_profile_json,
    import_profile_json,
)
from core.schemas import AcademicTask, CommitmentCategory, FixedCommitment, PKT_TZ
from services.browser_storage import (
    BROWSER_STORAGE_KEY,
    KEY_FORGET_CONFIRM_OPEN,
    KEY_REMEMBER_DEVICE,
    KEY_SESSION_PROFILE_MODIFIED,
    KEY_STORAGE_AVAILABLE,
    KEY_STORAGE_PENDING_OP,
    KEY_STORAGE_STATUS,
    KEY_STORAGE_WARNING,
    StorageStatus,
    _STORAGE_COMPONENT_JS,
    get_storage_status_badge,
    handle_storage_event,
    init_storage_state,
    queue_profile_save,
)
from services.gemini_service import GeminiService
from ui.profile_manager import (
    KEY_CUSTOM_PROFILE,
    KEY_PENDING_PROFILE_SELECT,
    KEY_PROFILE_FEEDBACK,
    forget_custom_profile_from_state,
    import_custom_profile_to_state,
    init_profile_manager_state,
    save_custom_profile_to_state,
)
from ui.voice_input import (
    KEY_ACTIVE_PROFILE_ID,
    KEY_AGENT_RESULT,
    KEY_SELECTED_PROFILE_ID,
    activate_demo_scenario,
    clear_result_state,
    init_input_state,
)


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _build_synthetic_profile(name: str = "Abdul", balance: int = 5000) -> PersonalProfileData:
    ref = _pkt(2026, 12, 20, 15, 0)
    return build_custom_profile(
        name=name,
        student_type="hostel_student",
        city="Lahore",
        university_year="BSCS 3rd Year",
        current_balance_pkr=balance,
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
                deadline=ref + timedelta(days=1, hours=2),
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
                priority=1,
            )
        ],
        fixed_commitments=[
            FixedCommitment(
                id="comm_lab",
                title="OS Lab",
                category=CommitmentCategory.CLASS,
                start_time=_pkt(2026, 12, 21, 9, 0),
                end_time=_pkt(2026, 12, 21, 11, 0),
                is_protected=True,
            )
        ],
        reference_time=ref,
    )


def _dispatch(state: dict[str, Any], event: dict[str, Any]) -> Any:
    return handle_storage_event(
        state,
        event,
        custom_profile_key=KEY_CUSTOM_PROFILE,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
        pending_select_key=KEY_PENDING_PROFILE_SELECT,
        feedback_key=KEY_PROFILE_FEEDBACK,
    )


def test_storage_js_is_strictly_namespaced_and_never_clears_or_enumerates() -> None:
    """Security contract: JS touches ONLY unibalance.profile.v1 and never clears/enumerates storage."""
    assert f'STORAGE_KEY = "{BROWSER_STORAGE_KEY}"' in _STORAGE_COMPONENT_JS
    assert "localStorage.clear" not in _STORAGE_COMPONENT_JS
    assert "localStorage.key(" not in _STORAGE_COMPONENT_JS
    assert "Object.keys(window.localStorage" not in _STORAGE_COMPONENT_JS
    assert "Object.entries(window.localStorage" not in _STORAGE_COMPONENT_JS
    assert "eval(" not in _STORAGE_COMPONENT_JS
    assert "innerHTML" not in _STORAGE_COMPONENT_JS


def test_valid_profile_restoration_on_startup_zero_gemini_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_gemini(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Startup restoration must make ZERO Gemini calls!")

    monkeypatch.setattr(GeminiService, "extract_situation", _forbid_gemini)

    abdul = _build_synthetic_profile("Abdul", 5000)
    raw_json = export_profile_json(abdul, exported_at=_pkt(2026, 12, 20, 15, 0))

    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id="profile_lahore_hostel")

    # Startup queues ONLY a read — never writes empty defaults!
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "read"
    assert state[KEY_STORAGE_PENDING_OP]["op_id"] == 1
    assert state[KEY_STORAGE_PENDING_OP]["payload"] is None

    action = _dispatch(
        state,
        {
            "op": "read",
            "op_id": 1,
            "ok": True,
            "available": True,
            "found": True,
            "payload": raw_json,
            "error": None,
        },
    )
    assert action == "restored"
    restored = state[KEY_CUSTOM_PROFILE]
    assert isinstance(restored, PersonalProfileData)
    assert restored.profile.name == "Abdul"
    assert restored.financial_state == abdul.financial_state
    assert len(restored.tasks) == 1 and restored.tasks[0].title == "Programming Assignment"
    assert len(restored.fixed_commitments) == 1 and restored.fixed_commitments[0].title == "OS Lab"
    assert restored.bedtime_minute_of_day == 23 * 60 + 30
    assert restored.wake_minute_of_day == 6 * 60 + 30
    assert state[KEY_ACTIVE_PROFILE_ID] == CUSTOM_PROFILE_ID
    assert state[KEY_PENDING_PROFILE_SELECT] == CUSTOM_PROFILE_ID
    assert state[KEY_STORAGE_STATUS] == StorageStatus.RESTORED.value
    assert get_storage_status_badge(state) == ("Restored from this device", "green")
    # Pending op cleared to noop (prevents rerun loops)
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "noop"


@pytest.mark.parametrize(
    "corrupt_payload",
    [
        "{not valid json",
        json.dumps({"schema_version": "9.9", "app": "UniBalance AI", "data": {}}),
        "x" * (MAX_PROFILE_UPLOAD_BYTES + 20),
    ],
)
def test_corrupted_browser_storage_payload_rejected_safely(corrupt_payload: str) -> None:
    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id="profile_lahore_hostel")

    action = _dispatch(
        state,
        {
            "op": "read",
            "op_id": 1,
            "ok": True,
            "available": True,
            "found": True,
            "payload": corrupt_payload,
            "error": None,
        },
    )
    assert action == "corrupted"
    assert state[KEY_CUSTOM_PROFILE] is None
    assert state[KEY_STORAGE_STATUS] == StorageStatus.SESSION_ONLY.value
    assert state[KEY_STORAGE_WARNING] is not None
    # Does NOT silently overwrite storage on startup
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "noop"


def test_storage_unavailable_and_quota_exceeded_fallback_to_session_only() -> None:
    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id="profile_lahore_hostel")

    # 1. Blocked on startup read
    action = _dispatch(
        state,
        {
            "op": "read",
            "op_id": 1,
            "ok": False,
            "available": False,
            "found": False,
            "payload": None,
            "error": "storage_blocked",
        },
    )
    assert action == "unavailable"
    assert state[KEY_STORAGE_AVAILABLE] is False
    assert get_storage_status_badge(state) == ("Storage unavailable", "amber")

    # User can still create a custom profile in session-only mode cleanly
    abdul = _build_synthetic_profile()
    save_custom_profile_to_state(
        state,
        abdul,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
    )
    assert state[KEY_CUSTOM_PROFILE] == abdul
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "noop"

    # 2. Quota exceeded during write on an otherwise available browser
    state2: dict[str, Any] = {}
    init_input_state(state2, default_profile_id="profile_lahore_hostel")
    _dispatch(state2, {"op": "read", "op_id": 1, "ok": True, "available": True, "found": False, "payload": None})
    save_custom_profile_to_state(
        state2,
        abdul,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
    )
    write_op_id = state2[KEY_STORAGE_PENDING_OP]["op_id"]
    assert state2[KEY_STORAGE_STATUS] == StorageStatus.SAVING.value
    action2 = _dispatch(
        state2,
        {
            "op": "write",
            "op_id": write_op_id,
            "ok": False,
            "available": True,
            "found": False,
            "payload": None,
            "error": "quota_exceeded",
        },
    )
    assert action2 == "unavailable"
    assert get_storage_status_badge(state2) == ("Storage unavailable", "amber")
    assert "full" in (state2[KEY_STORAGE_WARNING] or "").lower()
    assert state2[KEY_CUSTOM_PROFILE] == abdul


def test_save_after_create_edit_import_confirms_truthfully_and_excludes_sensitive_fields() -> None:
    abdul = _build_synthetic_profile("Abdul", 5000)
    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id="profile_lahore_hostel")
    _dispatch(state, {"op": "read", "op_id": 1, "ok": True, "available": True, "found": False, "payload": None})

    # 1. Create -> queues write; status is SAVING (NOT 'Saved on this device' before confirmation!)
    save_custom_profile_to_state(
        state,
        abdul,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
        remember_on_device=True,
    )
    assert state[KEY_STORAGE_STATUS] == StorageStatus.SAVING.value
    assert get_storage_status_badge(state)[0] != "Saved on this device"

    pending = state[KEY_STORAGE_PENDING_OP]
    assert pending["op"] == "write"
    payload = pending["payload"]
    # Verify backup compatibility & zero sensitive fields
    payload_low = payload.lower()
    for secret_tok in ("gemini_api_key", "api_key", "ub_agent_result", "ub_last_audio", "transcript"):
        assert secret_tok not in payload_low
    roundtrip = import_profile_json(payload)
    assert roundtrip.profile.name == "Abdul"
    assert roundtrip.financial_state.current_balance_pkr == 5000

    # Browser confirms write -> NOW status becomes "Saved on this device"
    act = _dispatch(state, {"op": "write", "op_id": pending["op_id"], "ok": True, "available": True})
    assert act == "saved"
    assert get_storage_status_badge(state) == ("Saved on this device", "green")

    # 2. Valid JSON backup import also queues automatic browser save when remembered
    edited_json = export_profile_json(_build_synthetic_profile("Abdul Edited", 6200))
    import_custom_profile_to_state(
        state,
        edited_json,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
        remember_on_device=True,
    )
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "write"
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 6200


def test_async_startup_read_never_overwrites_newer_session_edits() -> None:
    stale_browser = _build_synthetic_profile("Old Abdul", 3000)
    newer_user = _build_synthetic_profile("New Abdul", 7000)

    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id="profile_lahore_hostel")
    # Startup read (op_id=1) has NOT returned yet; user creates New Abdul first!
    save_custom_profile_to_state(
        state,
        newer_user,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
        remember_on_device=True,
    )
    assert state[KEY_SESSION_PROFILE_MODIFIED] is True
    write_op = state[KEY_STORAGE_PENDING_OP]
    assert write_op["op"] == "write"

    # Now the stale startup read (op_id=1) arrives late!
    res = _dispatch(
        state,
        {
            "op": "read",
            "op_id": 1,
            "ok": True,
            "available": True,
            "found": True,
            "payload": export_profile_json(stale_browser),
            "error": None,
        },
    )
    assert res == "ignored"
    # Newer user data and pending write op MUST remain untouched!
    assert state[KEY_CUSTOM_PROFILE].profile.name == "New Abdul"
    assert state[KEY_CUSTOM_PROFILE].financial_state.current_balance_pkr == 7000
    assert state[KEY_STORAGE_PENDING_OP] == write_op


def test_demo_isolation_and_forget_device_prevents_immediate_resave() -> None:
    demo_profiles = load_demo_profiles()
    demo_scenarios = load_demo_scenarios(reference_time=_pkt(2026, 12, 20, 15, 0))
    abdul = _build_synthetic_profile()

    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id=demo_profiles[0].id)
    _dispatch(state, {"op": "read", "op_id": 1, "ok": True, "available": True, "found": False, "payload": None})

    # Demo profile must NEVER be saved via queue_profile_save
    fake_demo_bundle = abdul.model_copy(
        update={"profile": demo_profiles[0]}
    )
    assert queue_profile_save(state, fake_demo_bundle) is False
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "noop"

    # Save Abdul, confirm write, then open a demo scenario -> no browser write triggered!
    save_custom_profile_to_state(
        state,
        abdul,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
    )
    _dispatch(state, {"op": "write", "op_id": state[KEY_STORAGE_PENDING_OP]["op_id"], "ok": True, "available": True})
    activate_demo_scenario(state, demo_scenarios[0])
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "noop"
    assert state[KEY_CUSTOM_PROFILE] == abdul

    # Forget This Device -> removes profile, turns off remember, prevents immediate re-save
    rem_op_id = forget_custom_profile_from_state(
        state,
        clear_results_fn=clear_result_state,
        default_demo_profile_id=demo_profiles[0].id,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
    )
    assert state[KEY_CUSTOM_PROFILE] is None
    assert state[KEY_REMEMBER_DEVICE] is False
    assert state[KEY_AGENT_RESULT] is None
    assert state[KEY_STORAGE_PENDING_OP] == {"op": "remove", "op_id": rem_op_id, "payload": None}

    act = _dispatch(state, {"op": "remove", "op_id": rem_op_id, "ok": True, "available": True})
    assert act == "removed"
    assert state[KEY_STORAGE_STATUS] == StorageStatus.SESSION_ONLY.value

    # Duplicate callback replay is safely ignored
    dup = _dispatch(state, {"op": "remove", "op_id": rem_op_id, "ok": True, "available": True})
    assert dup == "ignored"

    # Subsequent profile save while remember is False stays session-only (does NOT auto-resave!)
    save_custom_profile_to_state(
        state,
        abdul,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
    )
    assert state[KEY_STORAGE_PENDING_OP]["op"] == "noop"
    assert get_storage_status_badge(state) == ("Session only", "neutral")


def test_apptest_forget_device_requires_confirmation_and_shows_truthful_badges() -> None:
    from streamlit.testing.v1 import AppTest

    abdul = _build_synthetic_profile("Abdul", 5000)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Simulate restored profile state
    at.session_state[KEY_CUSTOM_PROFILE] = abdul
    at.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.session_state[KEY_PENDING_PROFILE_SELECT] = CUSTOM_PROFILE_ID
    at.session_state[KEY_STORAGE_STATUS] = StorageStatus.RESTORED.value
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown if m.value)
    assert "Restored from this device" in all_md
    btn_labels = {b.label for b in at.button}
    assert "Edit Profile" in btn_labels
    assert "Restore Backup" in btn_labels
    assert "Forget This Device" in btn_labels

    # Clicking Forget This Device opens confirmation without immediately deleting!
    forget_btn = next(b for b in at.button if b.label == "Forget This Device")
    forget_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_FORGET_CONFIRM_OPEN] is True
    assert at.session_state[KEY_CUSTOM_PROFILE] is not None

    # Confirm Remove clears profile and queues localStorage remove op
    confirm_btn = next(b for b in at.button if b.label == "Confirm Remove")
    confirm_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_CUSTOM_PROFILE] is None
    assert at.session_state[KEY_REMEMBER_DEVICE] is False
    assert at.session_state[KEY_STORAGE_PENDING_OP]["op"] == "remove"
