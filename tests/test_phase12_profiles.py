"""Phase 12 regression tests: personalized student profiles, portable JSON save/load, and isolation."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.agent import AgentStatus, run_decision_agent
from core.engine import load_demo_profiles, load_demo_scenarios
from core.profiles import (
    CUSTOM_PROFILE_ID,
    MAX_PROFILE_UPLOAD_BYTES,
    PROFILE_EXPORT_SCHEMA_VERSION,
    PersonalProfileData,
    ProfileValidationError,
    build_custom_profile,
    evaluate_custom_profile_baseline,
    export_profile_json,
    import_profile_json,
)
from core.schemas import (
    AcademicTask,
    AssumptionSource,
    CommitmentCategory,
    DailyWindow,
    FixedCommitment,
    PKT_TZ,
    VerificationStatus,
)
from services.gemini_service import (
    AIProposalOption,
    ExtractedSituation,
    GeminiService,
    ProposalBatch,
)
from ui.profile_manager import (
    KEY_CUSTOM_PROFILE,
    KEY_PROFILE_EDITOR_MODE,
    get_available_profiles,
    get_custom_profile,
    import_custom_profile_to_state,
    init_profile_manager_state,
    open_profile_editor,
    save_custom_profile_to_state,
)
from ui.voice_input import (
    KEY_ACTIVE_DEMO_ID,
    KEY_ACTIVE_PROFILE_ID,
    KEY_AGENT_RESULT,
    KEY_DECISION_TEXT,
    KEY_SELECTED_PROFILE_ID,
    activate_demo_scenario,
    clear_result_state,
    handle_profile_change,
    init_input_state,
    return_to_home,
    submit_decision_analysis,
)


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _build_abdul_profile(ref: datetime) -> PersonalProfileData:
    """Build the Phase 12 synthetic custom student profile (Abdul)."""
    tomorrow_5pm = (ref + timedelta(days=1)).replace(
        hour=17, minute=0, second=0, microsecond=0
    )
    return build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        university_year="BSCS 3rd Year",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=23 * 60 + 30,  # 11:30 PM
        wake_minute_of_day=6 * 60 + 30,  # 6:30 AM -> 7h sleep
        min_sleep_minutes=420,
        tasks=[
            AcademicTask(
                id="task_prog_assign",
                title="Programming Assignment",
                total_duration_minutes=180,
                deadline=tomorrow_5pm,
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
                priority=1,
            )
        ],
        fixed_commitments=[],
        reference_time=ref,
    )


def test_create_and_edit_custom_profile_financial_and_academic_baseline() -> None:
    ref = _pkt(2026, 12, 20, 14, 0)
    abdul = _build_abdul_profile(ref)

    assert abdul.profile.id == CUSTOM_PROFILE_ID
    assert abdul.profile.name == "Abdul"
    assert abdul.profile.city == "Lahore"
    assert abdul.profile.student_type == "hostel_student"
    assert abdul.profile.min_sleep_minutes == 420
    # Zero inherited demo meal/break windows: only Night Sleep
    assert [w.id for w in abdul.profile.protected_windows] == ["sleep_custom"]

    # Baseline financial surplus: 5000 - (600 * 7) - 300 = Rs. 500
    baseline = evaluate_custom_profile_baseline(abdul, reference_time=ref)
    fc = baseline["financial_forecast"]
    assert fc.current_balance_pkr == 5000
    assert fc.essential_daily_expense_pkr == 600
    assert fc.days_until_allowance == 7
    assert fc.reserved_upcoming_payments_pkr == 300
    assert fc.projected_remaining_balance_pkr == 500
    assert fc.surplus_pkr == 500
    assert fc.shortfall_pkr == 0
    assert baseline["academic_feasible"] is True
    assert baseline["task_count"] == 1
    assert baseline["total_remaining_task_minutes"] == 180

    # Edit Abdul: add a fixed commitment and increase balance by Rs. 500
    edited = build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        current_balance_pkr=5500,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=23 * 60 + 30,
        wake_minute_of_day=6 * 60 + 30,
        min_sleep_minutes=420,
        tasks=abdul.tasks,
        fixed_commitments=[
            FixedCommitment(
                id="comm_ds_lab",
                title="Data Structures Lab",
                category=CommitmentCategory.CLASS,
                start_time=_pkt(2026, 12, 21, 9, 0),
                end_time=_pkt(2026, 12, 21, 11, 0),
                is_protected=True,
            )
        ],
        reference_time=ref + timedelta(minutes=5),
        created_at=abdul.created_at,
    )
    edited_base = evaluate_custom_profile_baseline(edited, reference_time=ref)
    assert edited_base["financial_forecast"].surplus_pkr == 1000
    assert edited_base["commitment_count"] == 1
    assert edited_base["academic_feasible"] is True


def test_empty_tasks_and_commitments_allowed_with_zero_demo_inheritance() -> None:
    ref = _pkt(2026, 12, 20, 14, 0)
    minimal = build_custom_profile(
        name="Sana",
        student_type="other_student",
        city="Multan",
        current_balance_pkr=4000,
        essential_daily_expense_pkr=400,
        days_until_allowance=5,
        reserved_upcoming_payments_pkr=0,
        tasks=[],
        fixed_commitments=[],
        reference_time=ref,
    )
    assert minimal.tasks == []
    assert minimal.fixed_commitments == []
    # Confirm none of Bilal/Ayesha/Hamza windows leaked in
    window_labels = {w.label for w in minimal.profile.protected_windows}
    assert "Hostel Breakfast" not in window_labels
    assert "Family Dinner" not in window_labels
    assert "Evening Decompression Break" not in window_labels

    baseline = evaluate_custom_profile_baseline(minimal, reference_time=ref)
    assert baseline["financial_forecast"].surplus_pkr == 2000
    assert baseline["academic_feasible"] is True


def test_export_and_reimport_portable_json_roundtrip_and_no_secrets() -> None:
    ref = _pkt(2026, 12, 20, 14, 0)
    abdul = _build_abdul_profile(ref)
    exported = export_profile_json(abdul, exported_at=ref)

    raw_obj = json.loads(exported)
    assert raw_obj["schema_version"] == PROFILE_EXPORT_SCHEMA_VERSION
    assert raw_obj["app"] == "UniBalance AI"
    # Never export secrets, audio, AI responses, or session keys
    dumped_lower = exported.lower()
    for forbidden in ("gemini_api_key", "api_key", "ub_agent_result", "ub_last_audio"):
        assert forbidden not in dumped_lower

    reimported = import_profile_json(exported.encode("utf-8"))
    assert reimported.profile.id == CUSTOM_PROFILE_ID
    assert reimported.profile.name == abdul.profile.name
    assert reimported.financial_state == abdul.financial_state
    assert len(reimported.tasks) == 1
    assert reimported.tasks[0].title == "Programming Assignment"
    assert reimported.tasks[0].remaining_minutes == 180
    assert reimported.tasks[0].deadline == abdul.tasks[0].deadline
    assert reimported.bedtime_minute_of_day == abdul.bedtime_minute_of_day
    assert reimported.wake_minute_of_day == abdul.wake_minute_of_day


def test_invalid_json_and_invalid_fields_rejected_without_corrupting_existing_profile() -> None:
    ref = _pkt(2026, 12, 20, 14, 0)
    abdul = _build_abdul_profile(ref)
    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id="profile_lahore_hostel")
    save_custom_profile_to_state(
        state,
        abdul,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
    )

    bad_payloads: list[bytes] = [
        b"",
        b"not valid json {",
        b"\xff\xfe\xfd",  # invalid UTF-8
        b'["array_not_object"]',
        json.dumps({"schema_version": "9.9", "app": "UniBalance AI", "data": {}}).encode("utf-8"),
        b" " * (MAX_PROFILE_UPLOAD_BYTES + 10),
    ]
    # Also test invalid negative balance inside otherwise valid envelope
    valid_dict = json.loads(export_profile_json(abdul, exported_at=ref))
    valid_dict["data"]["financial_state"]["current_balance_pkr"] = -500
    bad_payloads.append(json.dumps(valid_dict).encode("utf-8"))

    # Unknown extra top-level field (strict extra="forbid")
    extra_dict = json.loads(export_profile_json(abdul, exported_at=ref))
    extra_dict["injected_script"] = "alert(1)"
    bad_payloads.append(json.dumps(extra_dict).encode("utf-8"))

    for payload in bad_payloads:
        with pytest.raises(ProfileValidationError):
            import_custom_profile_to_state(
                state,
                payload,
                clear_results_fn=clear_result_state,
                selected_profile_key=KEY_SELECTED_PROFILE_ID,
                active_profile_key=KEY_ACTIVE_PROFILE_ID,
            )
        # Existing valid custom profile MUST remain untouched
        assert get_custom_profile(state) == abdul
        assert state[KEY_ACTIVE_PROFILE_ID] == CUSTOM_PROFILE_ID


def test_custom_profile_integrates_with_agent_and_respects_user_overrides() -> None:
    ref = _pkt(2026, 12, 20, 14, 0)
    abdul = _build_abdul_profile(ref)

    # User only mentions the proposed outing (doesn't repeat balance/days/tasks -> loaded from Abdul!)
    extraction = ExtractedSituation(
        decision_summary="Dinner outing with hostel friends (Rs. 400, 2 hours)",
        tasks=[],
        available_balance_pkr=None,
        days_until_allowance=None,
        essential_daily_expense_pkr=None,
        proposed_activity_title="Hostel Friends Dinner",
        proposed_activity_cost_pkr=400,
        proposed_activity_duration_minutes=120,
        proposed_activity_start_iso="2026-12-20T19:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T21:00:00+05:00",
    )
    proposals = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_dinner_400",
                title="Hostel Friends Dinner (Rs. 400)",
                category="original_request",
                actionable_summary="Join dinner from 7-9 PM for Rs. 400.",
                cost_pkr=400,
                duration_minutes=120,
                start_iso="2026-12-20T19:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                justification="Fits Rs. 500 surplus with Rs. 100 cushion.",
            ),
            AIProposalOption(
                id="opt_tea_150",
                title="Quick Chai Catch-up (Rs. 150)",
                category="balanced_compromise",
                actionable_summary="Join for 1 hour tea at 7-8 PM.",
                cost_pkr=150,
                duration_minutes=60,
                start_iso="2026-12-20T19:00:00+05:00",
                end_iso="2026-12-20T20:00:00+05:00",
                justification="Saves Rs. 250.",
            ),
            AIProposalOption(
                id="opt_postpone",
                title="Postpone Dinner",
                category="conservative_alternative",
                actionable_summary="Stay in hostel and save Rs. 500.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                justification="Full Rs. 500 surplus preserved.",
            ),
        ]
    )

    scripted = [extraction.model_dump_json(), proposals.model_dump_json()]

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            return SimpleNamespace(text=scripted.pop(0))

    svc = GeminiService(
        api_key="synthetic-key",
        client_factory=lambda key, timeout_ms: SimpleNamespace(models=_FakeModels()),
    )

    res = run_decision_agent(
        user_text="Can I join my friends for Rs. 400 dinner from 7 to 9 PM?",
        selected_profile=abdul.profile,
        reference_time=ref,
        gemini_service=svc,
        personal_profile=abdul,
    )
    assert res.status == AgentStatus.COMPLETED
    assert res.scenario is not None
    # Saved Abdul financial baseline and Programming Assignment loaded cleanly!
    assert res.scenario.financial_state.current_balance_pkr == 5000
    assert res.scenario.financial_state.days_until_allowance == 7
    assert res.scenario.financial_state.essential_daily_expense_pkr == 600
    assert res.scenario.financial_state.reserved_upcoming_payments_pkr == 300
    assert [t.title for t in res.scenario.tasks] == ["Programming Assignment"]
    asm_by_key = {a.key: a for a in res.assumptions}
    assert asm_by_key["financial.current_balance_pkr"].source == AssumptionSource.PROFILE

    assert res.decision_result is not None
    evals = {ev.option.id: ev for ev in res.decision_result.option_evaluations}
    # 5000 - 4200 - 300 - 400 = +100 surplus -> verified!
    assert evals["opt_dinner_400"].financial_forecast.surplus_pkr == 100
    assert evals["opt_dinner_400"].verification.status == VerificationStatus.VERIFIED

    # Now verify explicit user input OVERRIDES Abdul's saved balance (Rs. 4500 instead of 5000)
    extraction_override = extraction.model_copy(update={"available_balance_pkr": 4500})
    scripted2 = [extraction_override.model_dump_json(), proposals.model_dump_json()]

    class _FakeModels2:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            return SimpleNamespace(text=scripted2.pop(0))

    svc2 = GeminiService(
        api_key="synthetic-key",
        client_factory=lambda key, timeout_ms: SimpleNamespace(models=_FakeModels2()),
    )
    res2 = run_decision_agent(
        user_text="Actually I only have Rs. 4500 left. Can I join Rs. 400 dinner?",
        selected_profile=abdul.profile,
        reference_time=ref,
        gemini_service=svc2,
        personal_profile=abdul,
    )
    assert res2.scenario is not None
    assert res2.scenario.financial_state.current_balance_pkr == 4500
    asm2 = {a.key: a for a in res2.assumptions}
    assert asm2["financial.current_balance_pkr"].source == AssumptionSource.USER


def test_demo_navigation_preserves_custom_profile_and_zero_gemini_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_gemini(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Gemini must NEVER be called during profile or demo operations!")

    monkeypatch.setattr(GeminiService, "extract_situation", _forbid_gemini)
    monkeypatch.setattr(GeminiService, "generate_proposals", _forbid_gemini)
    monkeypatch.setattr(GeminiService, "revise_proposals", _forbid_gemini)

    ref = _pkt(2026, 12, 20, 14, 0)
    abdul = _build_abdul_profile(ref)
    demo_profiles = load_demo_profiles()
    demo_scenarios = load_demo_scenarios(reference_time=ref)

    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id=demo_profiles[0].id)
    state[KEY_DECISION_TEXT] = "Can I buy a Rs. 400 study lamp?"

    # Save custom profile -> auto-selected
    save_custom_profile_to_state(
        state,
        abdul,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
    )
    assert state[KEY_ACTIVE_PROFILE_ID] == CUSTOM_PROFILE_ID
    assert state[KEY_SELECTED_PROFILE_ID] == CUSTOM_PROFILE_ID
    assert get_available_profiles(state, demo_profiles)[0].id == CUSTOM_PROFILE_ID

    # Enter demo scenario -> custom profile preserved and NOT overwritten
    activate_demo_scenario(state, demo_scenarios[0])
    assert state[KEY_ACTIVE_DEMO_ID] == demo_scenarios[0].id
    assert get_custom_profile(state) == abdul
    assert state[KEY_ACTIVE_PROFILE_ID] == CUSTOM_PROFILE_ID

    # Back to Home -> restores custom profile & user text
    return_to_home(state)
    assert state[KEY_AGENT_RESULT] is None
    assert state[KEY_ACTIVE_DEMO_ID] is None
    assert state[KEY_SELECTED_PROFILE_ID] == CUSTOM_PROFILE_ID
    assert state[KEY_ACTIVE_PROFILE_ID] == CUSTOM_PROFILE_ID
    assert state[KEY_DECISION_TEXT] == "Can I buy a Rs. 400 study lamp?"
    assert get_custom_profile(state) == abdul

    # Switching from custom profile to demo profile clears stale results
    state[KEY_AGENT_RESULT] = "stale_result"
    changed = handle_profile_change(state, demo_profiles[1].id)
    assert changed is True
    assert state[KEY_AGENT_RESULT] is None


def test_session_isolation_between_two_users() -> None:
    ref = _pkt(2026, 12, 20, 14, 0)
    demo_profiles = load_demo_profiles()
    abdul = _build_abdul_profile(ref)

    session_a: dict[str, Any] = {}
    session_b: dict[str, Any] = {}
    init_input_state(session_a, default_profile_id=demo_profiles[0].id)
    init_input_state(session_b, default_profile_id=demo_profiles[0].id)

    save_custom_profile_to_state(
        session_a,
        abdul,
        clear_results_fn=clear_result_state,
        selected_profile_key=KEY_SELECTED_PROFILE_ID,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
    )

    assert get_custom_profile(session_a) is not None
    assert get_custom_profile(session_b) is None
    assert [p.id for p in get_available_profiles(session_b, demo_profiles)] == [
        p.id for p in demo_profiles
    ]


def test_apptest_create_abdul_profile_and_preserve_across_demo_navigation() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Open Create My Profile
    create_btn = next(b for b in at.button if b.label == "Create My Profile")
    create_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_PROFILE_EDITOR_MODE] == "create"

    # Fill Abdul's details
    fv = at.session_state["ub_profile_form_version"]
    tv = at.session_state["ub_profile_task_adder_version"]
    at.text_input(key=f"ub_pf_name_{fv}").set_value("Abdul")
    at.text_input(key=f"ub_pf_city_{fv}").set_value("Lahore")
    at.number_input(key=f"ub_pf_bal_{fv}").set_value(5000)
    at.number_input(key=f"ub_pf_daily_{fv}").set_value(600)
    at.number_input(key=f"ub_pf_days_{fv}").set_value(7)
    at.number_input(key=f"ub_pf_res_{fv}").set_value(300)
    at.number_input(key=f"ub_pf_sleep_{fv}").set_value(7.0)

    # Add Programming Assignment (3h, tomorrow 5 PM default)
    at.text_input(key=f"ub_pf_nt_title_{tv}").set_value("Programming Assignment")
    at.number_input(key=f"ub_pf_nt_hrs_{tv}").set_value(3)
    at.number_input(key=f"ub_pf_nt_mins_{tv}").set_value(0)

    save_btn = next(b for b in at.button if b.label == "Save My Profile")
    save_btn.click().run()
    assert not at.exception

    saved = at.session_state[KEY_CUSTOM_PROFILE]
    assert isinstance(saved, PersonalProfileData)
    assert saved.profile.name == "Abdul"
    assert saved.financial_state.current_balance_pkr == 5000
    assert saved.financial_state.essential_daily_expense_pkr == 600
    assert saved.financial_state.days_until_allowance == 7
    assert saved.financial_state.reserved_upcoming_payments_pkr == 300
    assert len(saved.tasks) == 1
    assert saved.tasks[0].title == "Programming Assignment"
    assert saved.tasks[0].remaining_minutes == 180
    assert at.session_state[KEY_ACTIVE_PROFILE_ID] == CUSTOM_PROFILE_ID

    # Verify "+Rs. 500 surplus" and "My Profile" badge rendered
    all_md = "\n".join(m.value for m in at.markdown if m.value)
    assert "+Rs. 500 surplus" in all_md
    assert "My Profile" in all_md

    # Navigate into Dinner vs Deadlines demo and back
    dinner_btn = next(b for b in at.button if "Dinner vs Deadlines" in b.label)
    dinner_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_ACTIVE_DEMO_ID] == "scenario_a_dinner_vs_deadlines"

    back_btn = next(b for b in at.button if "Back to Home" in b.label)
    back_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_ACTIVE_PROFILE_ID] == CUSTOM_PROFILE_ID
    assert at.session_state[KEY_CUSTOM_PROFILE].profile.name == "Abdul"
