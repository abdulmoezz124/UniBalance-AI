"""Phase 18 regression tests: AI reliability, personal profile reconciliation, attribution, and fallback."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors

from core.agent import (
    AgentStatus,
    OptionSource,
    ResultOutcomeCategory,
    classify_agent_outcome,
    run_decision_agent,
)
from core.profiles import CUSTOM_PROFILE_ID, PersonalProfileData, build_custom_profile
from core.schemas import (
    AcademicTask,
    AssumptionSource,
    BlockType,
    PKT_TZ,
    VerificationStatus,
)
from services.gemini_service import (
    AIProposalOption,
    ExtractedSituation,
    ExtractedTask,
    GeminiService,
    ProposalBatch,
)
from ui.profile_manager import KEY_CUSTOM_PROFILE
from ui.styles import friendly_assumption_source, friendly_option_source
from ui.voice_input import KEY_ACTIVE_PROFILE_ID, KEY_AGENT_RESULT, KEY_DECISION_TEXT

_DINNER_INPUT = (
    "My friends invited me to dinner tonight from 7 PM to 9 PM costing Rs. 1200. "
    "I want to join them without compromising my academic deadlines or essential expenses. "
    "What should I do?"
)

_TIME_RECOVERY_INPUT = (
    "I wasted two hours playing games. I have a programming assignment due tomorrow. "
    "Help me recover without sacrificing sleep."
)


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _ref_1503() -> datetime:
    return _pkt(2026, 12, 20, 15, 3)


def _abdul_profile() -> PersonalProfileData:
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
        wake_minute_of_day=6 * 60 + 30,  # 06:30
        min_sleep_minutes=420,
        tasks=[
            AcademicTask(
                id="task_prog_assistant",
                title="Programming Assistant",
                total_duration_minutes=180,
                deadline=_pkt(2026, 12, 21, 17, 0),
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
                priority=1,
            )
        ],
        fixed_commitments=[],
        reference_time=_ref_1503(),
    )


def _make_scripted_service(responses: list[Any]) -> tuple[GeminiService, list[str]]:
    queue = list(responses)
    captured_prompts: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            captured_prompts.append(contents)
            nxt = queue.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return SimpleNamespace(text=nxt)

    svc = GeminiService(
        api_key="synthetic-phase18-key",
        client_factory=lambda key, timeout_ms: SimpleNamespace(models=_FakeModels()),
    )
    return svc, captured_prompts


def test_failure1_stage_c_fallback_labels_user_request_not_demo_preset_and_adds_affordable_alternative() -> None:
    """Reproduces Observed Failure 1: Stage A succeeds, Stage C fails -> safe 3-option fallback."""
    abdul = _abdul_profile()
    ext = ExtractedSituation(
        decision_summary="Dinner tonight 7 PM - 9 PM costing Rs. 1200",
        tasks=[],
        available_balance_pkr=None,
        days_until_allowance=None,
        essential_daily_expense_pkr=None,
        reserved_upcoming_payments_pkr=None,
        proposed_activity_title="Dinner with friends",
        proposed_activity_cost_pkr=1200,
        proposed_activity_duration_minutes=120,
        proposed_activity_start_iso="2026-12-20T19:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T21:00:00+05:00",
        preferences=["Join friends without compromising deadlines or essential expenses"],
        social_or_external_context="Group dinner with friends from 7 PM to 9 PM",
    )
    svc, _ = _make_scripted_service(
        [
            ext.model_dump_json(),
            genai_errors.APIError(504, {"error": {"message": "Timeout"}}),
            genai_errors.APIError(504, {"error": {"message": "Timeout"}}),
        ]
    )

    res = run_decision_agent(
        user_text=_DINNER_INPUT,
        selected_profile=abdul.profile,
        reference_time=_ref_1503(),
        gemini_service=svc,
        personal_profile=abdul,
    )

    assert res.status == AgentStatus.PYTHON_ONLY_FALLBACK
    assert classify_agent_outcome(res) == ResultOutcomeCategory.DETERMINISTIC_FALLBACK
    assert res.fallback_used is True
    assert res.decision_result is not None

    # Original custom dinner MUST be User Provided, NEVER Demo Preset!
    assert OptionSource.SCENARIO_PRESET not in res.option_sources.values()
    assert res.option_sources["opt_original_request"] == OptionSource.USER_REQUEST
    assert friendly_option_source(res.option_sources["opt_original_request"]) == "User Provided"

    evals = {ev.option.id: ev for ev in res.decision_result.option_evaluations}
    assert len(evals) == 3

    # 1. Original Rs. 1200 dinner -> Rs. 700 shortfall, REJECTED
    orig = evals["opt_original_request"]
    assert orig.verification.status == VerificationStatus.REJECTED
    assert orig.financial_forecast.shortfall_pkr == 700

    # 2. Affordable conditional participation alternative inside 7-9 PM window -> Rs. 400 cap, Rs. 100 surplus
    affordable = next(
        ev for oid, ev in evals.items() if oid.startswith("fallback_affordable_")
    )
    assert affordable.verification.status == VerificationStatus.VERIFIED
    assert affordable.option.cost_pkr == 400
    assert affordable.option.start_time == _pkt(2026, 12, 20, 19, 0)
    assert affordable.option.end_time == _pkt(2026, 12, 20, 21, 0)
    assert affordable.financial_forecast.surplus_pkr == 100
    assert res.option_sources[affordable.option.id] == OptionSource.PYTHON_FALLBACK
    assert any("conditional" in c.lower() and "estimated" in c.lower() for c in res.option_caveats.get(affordable.option.id, []))

    # 3. Postponement -> Rs. 500 surplus, VERIFIED
    postpone = evals["fallback_postpone"]
    assert postpone.verification.status == VerificationStatus.VERIFIED
    assert postpone.financial_forecast.surplus_pkr == 500
    assert res.option_sources["fallback_postpone"] == OptionSource.PYTHON_FALLBACK

    # Recommendation selects the verified affordable participation option (Rs. 100 healthy cushion)
    assert res.recommendation is not None
    assert res.recommendation.recommended_option_id == affordable.option.id

    # Saved profile financial assumptions attributed strictly to PROFILE ("Saved profile")
    asm_by_key = {a.key: a for a in res.assumptions}
    for key in (
        "financial.current_balance_pkr",
        "financial.days_until_allowance",
        "financial.essential_daily_expense_pkr",
        "financial.reserved_upcoming_payments_pkr",
    ):
        assert asm_by_key[key].source == AssumptionSource.PROFILE
        assert friendly_assumption_source(asm_by_key[key].source) == "Saved profile"


def test_failure2_reconciles_redundant_assignment_question_and_echoed_profile_finances() -> None:
    """Reproduces Observed Failure 2: echoed profile finances + redundant assignment question."""
    abdul = _abdul_profile()
    # Gemini mistakenly echoes Abdul's saved finances AND asks if Abdul has pending assignments
    ext = ExtractedSituation(
        decision_summary="Dinner tonight 7 PM - 9 PM costing Rs. 1200",
        tasks=[],
        available_balance_pkr=5000,  # echoed from saved_profile, NOT stated in user_text!
        days_until_allowance=7,
        essential_daily_expense_pkr=600,
        reserved_upcoming_payments_pkr=300,
        proposed_activity_title="Dinner with friends",
        proposed_activity_cost_pkr=1200,
        proposed_activity_duration_minutes=120,
        proposed_activity_start_iso="2026-12-20T19:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T21:00:00+05:00",
        preferences=["Attend without compromising deadlines or essential expenses"],
        missing_critical_info=["pending academic assignments"],
        clarifying_questions=["Do you have any pending assignments or deadlines?"],
    )
    proposals = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_orig_dinner",
                title="Full Dinner with Friends (7-9 PM)",
                category="original_request",
                actionable_summary="Attend the Rs. 1200 dinner from 7-9 PM.",
                cost_pkr=1200,
                duration_minutes=120,
                start_iso="2026-12-20T19:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                justification="Original invitation.",
            ),
            AIProposalOption(
                id="opt_budget_dinner",
                title="Budget-Friendly Dinner Option (7-9 PM, est. Rs. 400)",
                category="balanced_compromise",
                actionable_summary="Join friends 7-9 PM with an estimated Rs. 400 meal cap.",
                cost_pkr=400,
                duration_minutes=120,
                start_iso="2026-12-20T19:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                estimated_cost_assumption=True,
                justification="Keeps social window and Rs. 100 surplus.",
            ),
            AIProposalOption(
                id="opt_postpone",
                title="Postpone Dinner",
                category="conservative_alternative",
                actionable_summary="Skip tonight's dinner to keep full Rs. 500 surplus.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                justification="Maximum cash margin.",
            ),
        ]
    )

    svc, prompts = _make_scripted_service([ext.model_dump_json(), proposals.model_dump_json()])
    res = run_decision_agent(
        user_text=_DINNER_INPUT,
        selected_profile=abdul.profile,
        reference_time=_ref_1503(),
        gemini_service=svc,
        personal_profile=abdul,
    )

    # Full saved profile (finances, task effort & deadline, sleep) passed into Stage A context
    assert "Programming Assistant" in prompts[0]
    assert "180" in prompts[0]
    assert "2026-12-21T17:00:00+05:00" in prompts[0]
    assert "23:30" in prompts[0]

    # Must NOT block with NEEDS_INPUT! Must produce a verified recommendation
    assert res.status == AgentStatus.COMPLETED
    assert classify_agent_outcome(res) == ResultOutcomeCategory.SUCCESSFUL_ANALYSIS
    assert res.recommendation is not None
    assert res.recommendation.recommended_option_id == "opt_budget_dinner"

    # Echoed saved profile financial values MUST be attributed to PROFILE ("Saved profile")
    asm_by_key = {a.key: a for a in res.assumptions}
    for key in (
        "financial.current_balance_pkr",
        "financial.days_until_allowance",
        "financial.essential_daily_expense_pkr",
        "financial.reserved_upcoming_payments_pkr",
    ):
        assert asm_by_key[key].source == AssumptionSource.PROFILE

    # Verify exact math: original Rs. 700 shortfall, Rs. 400 option Rs. 100 surplus, postpone Rs. 500 surplus
    assert res.decision_result is not None
    evals = {ev.option.id: ev for ev in res.decision_result.option_evaluations}
    assert evals["opt_orig_dinner"].financial_forecast.shortfall_pkr == 700
    assert evals["opt_budget_dinner"].financial_forecast.surplus_pkr == 100
    assert evals["opt_postpone"].financial_forecast.surplus_pkr == 500


def test_explicit_user_override_beats_saved_profile_and_genuine_missing_info_preserved() -> None:
    abdul = _abdul_profile()

    # 1. Explicit user balance (Rs. 4000) + explicit effort (4 hours) + explicit deadline (6 PM) override saved profile
    ext_override = ExtractedSituation(
        decision_summary="Dinner Rs. 1200 with updated Rs. 4000 balance",
        tasks=[
            ExtractedTask(
                title="Programming Assistant",
                remaining_minutes=240,
                deadline_iso="2026-12-21T18:00:00+05:00",
                deadline_text="tomorrow at 6 PM",
            )
        ],
        available_balance_pkr=4000,
        days_until_allowance=None,
        essential_daily_expense_pkr=None,
        proposed_activity_title="Dinner",
        proposed_activity_cost_pkr=1200,
        proposed_activity_duration_minutes=120,
        proposed_activity_start_iso="2026-12-20T19:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T21:00:00+05:00",
    )
    svc_ov, _ = _make_scripted_service(
        [
            ext_override.model_dump_json(),
            genai_errors.APIError(503, {"error": {"message": "Unavailable"}}),
            genai_errors.APIError(503, {"error": {"message": "Unavailable"}}),
        ]
    )
    res_ov = run_decision_agent(
        user_text="Actually I only have Rs. 4000 left and need 4 hours for Programming Assistant due tomorrow at 6 PM. Dinner is Rs. 1200.",
        selected_profile=abdul.profile,
        reference_time=_ref_1503(),
        gemini_service=svc_ov,
        personal_profile=abdul,
    )
    assert res_ov.scenario is not None
    assert res_ov.scenario.financial_state.current_balance_pkr == 4000
    assert len(res_ov.scenario.tasks) == 1  # deduplicated
    assert res_ov.scenario.tasks[0].remaining_minutes == 240
    assert res_ov.scenario.tasks[0].deadline == _pkt(2026, 12, 21, 18, 0)
    asm_ov = {a.key: a for a in res_ov.assumptions}
    assert asm_ov["financial.current_balance_pkr"].source == AssumptionSource.USER
    assert asm_ov["financial.days_until_allowance"].source == AssumptionSource.PROFILE
    assert asm_ov["task.task_prog_assistant.remaining_minutes"].source == AssumptionSource.USER
    assert asm_ov["task.task_prog_assistant.deadline"].source == AssumptionSource.USER

    # 2. Genuine missing info for a brand-new unprofiled task is NOT blindly suppressed
    ext_missing = ExtractedSituation(
        decision_summary="New unprofiled Database Lab Report with unknown workload",
        tasks=[
            ExtractedTask(
                title="Database Lab Report",
                remaining_minutes=None,
                deadline_iso=None,
                deadline_text="",
            )
        ],
        missing_critical_info=["remaining duration and deadline for Database Lab Report"],
        clarifying_questions=["How long will Database Lab Report take and when is it due?"],
    )
    svc_m, _ = _make_scripted_service([ext_missing.model_dump_json()])
    res_m = run_decision_agent(
        user_text="I also have a Database Lab Report coming up.",
        selected_profile=abdul.profile,
        reference_time=_ref_1503(),
        gemini_service=svc_m,
        personal_profile=abdul,
    )
    assert res_m.status == AgentStatus.NEEDS_INPUT
    assert classify_agent_outcome(res_m) == ResultOutcomeCategory.MISSING_REQUIRED_INFO
    assert any("Database Lab Report" in m for m in res_m.missing_information)


def test_time_focused_recovery_scenario_preserves_saved_task_without_duplication_and_protects_sleep() -> None:
    """Task 8 regression: wasted 2 hours playing games + programming assignment due tomorrow."""
    abdul = _abdul_profile()
    # Gemini extracts slightly different title ("Programming Assignment") with null duration & fuzzy "tomorrow"
    ext = ExtractedSituation(
        decision_summary="Recover after wasting 2 hours playing games with programming assignment due tomorrow",
        tasks=[
            ExtractedTask(
                title="Programming Assignment",
                remaining_minutes=None,
                deadline_iso="2026-12-21T09:00:00+05:00",
                deadline_text="tomorrow",
            )
        ],
        unexpected_delay_minutes=120,
        preferences=["Recover without sacrificing sleep"],
    )
    proposals = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_evening_sprint",
                title="Complete Assignment Tonight Before Sleep",
                category="balanced_compromise",
                actionable_summary="Start immediately and finish the 3h assignment well before 11:30 PM sleep.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                justification="Zero spend, protects full 23:30-06:30 sleep.",
            ),
            AIProposalOption(
                id="opt_short_reset",
                title="30-Min Reset Break Then Focused Study",
                category="original_request",
                actionable_summary="Take a 30m screen-off break 15:30-16:00, then complete the assignment.",
                cost_pkr=0,
                duration_minutes=30,
                start_iso="2026-12-20T15:30:00+05:00",
                end_iso="2026-12-20T16:00:00+05:00",
                justification="Breaks gaming loop while keeping full sleep and large deadline slack.",
            ),
            AIProposalOption(
                id="opt_split_recovery",
                title="1-Hour Decompression + Split Study Plan",
                category="conservative_alternative",
                actionable_summary="Take 1h break 18:00-19:00 and complete remaining work before sleep.",
                cost_pkr=0,
                duration_minutes=60,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T19:00:00+05:00",
                justification="Sustainable pace without touching 23:30-06:30 sleep.",
            ),
        ]
    )

    svc, _ = _make_scripted_service([ext.model_dump_json(), proposals.model_dump_json()])
    res = run_decision_agent(
        user_text=_TIME_RECOVERY_INPUT,
        selected_profile=abdul.profile,
        reference_time=_ref_1503(),
        gemini_service=svc,
        personal_profile=abdul,
    )

    assert res.status == AgentStatus.COMPLETED
    assert res.scenario is not None
    # Saved task matched and preserved WITHOUT duplication!
    assert len(res.scenario.tasks) == 1
    task = res.scenario.tasks[0]
    assert task.id == "task_prog_assistant"
    assert task.remaining_minutes == 180
    assert task.deadline == _pkt(2026, 12, 21, 17, 0)

    asm = {a.key: a for a in res.assumptions}
    assert asm["task.task_prog_assistant.remaining_minutes"].source == AssumptionSource.PROFILE
    assert asm["task.task_prog_assistant.deadline"].source == AssumptionSource.PROFILE
    assert asm["context.unexpected_delay_minutes"].value == 120
    assert asm["context.unexpected_delay_minutes"].source == AssumptionSource.USER

    # Verify protected sleep (23:30-06:30) is untouched in the recommended schedule
    assert res.decision_result is not None
    assert res.recommendation is not None and res.recommendation.recommended_option_id is not None
    rec_ev = next(
        ev
        for ev in res.decision_result.option_evaluations
        if ev.option.id == res.recommendation.recommended_option_id
    )
    assert rec_ev.verification.status == VerificationStatus.VERIFIED
    assert rec_ev.academic_feasible is True
    sleep_blocks = [b for b in rec_ev.schedule_blocks if b.block_type == BlockType.SLEEP]
    task_blocks = [b for b in rec_ev.schedule_blocks if b.block_type == BlockType.ACADEMIC_TASK]
    assert len(sleep_blocks) >= 1
    assert sum(b.duration_minutes for b in task_blocks) == 180
    for sb in sleep_blocks:
        for tb in task_blocks:
            assert tb.end_time <= sb.start_time or tb.start_time >= sb.end_time

    # Without a saved profile task, missing effort must NOT be invented -> NEEDS_INPUT
    svc_no_prof, _ = _make_scripted_service([ext.model_dump_json()])
    res_no_prof = run_decision_agent(
        user_text=_TIME_RECOVERY_INPUT,
        selected_profile=abdul.profile,
        reference_time=_ref_1503(),
        gemini_service=svc_no_prof,
        personal_profile=None,
    )
    assert res_no_prof.status == AgentStatus.NEEDS_INPUT
    assert any("remaining duration" in m for m in res_no_prof.missing_information)


def test_apptest_header_badge_truthful_on_needs_input_and_local_fallback() -> None:
    """UI regression: never show 'AI + Verified' on Needs Input or Local Fallback; never show 'Demo Preset'."""
    from streamlit.testing.v1 import AppTest

    abdul = _abdul_profile()

    # 1. NEEDS_INPUT result must show "Needs Input" header badge, NEVER "AI + Verified"
    ext_need = ExtractedSituation(
        decision_summary="Unquantified new project",
        tasks=[ExtractedTask(title="Compiler Project", remaining_minutes=None, deadline_iso=None)],
    )
    svc_need, _ = _make_scripted_service([ext_need.model_dump_json()])
    need_res = run_decision_agent(
        user_text="I have a new Compiler Project.",
        selected_profile=abdul.profile,
        reference_time=_ref_1503(),
        gemini_service=svc_need,
        personal_profile=abdul,
    )
    assert need_res.status == AgentStatus.NEEDS_INPUT

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    at.session_state[KEY_CUSTOM_PROFILE] = abdul
    at.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.session_state["ub_pending_profile_select"] = CUSTOM_PROFILE_ID
    at.session_state[KEY_DECISION_TEXT] = "I have a new Compiler Project."
    at.session_state[KEY_AGENT_RESULT] = need_res
    at.run()
    assert not at.exception

    md_need = "\n".join(m.value for m in at.markdown if m.value)
    assert "Needs Input" in md_need
    assert "AI + Verified" not in md_need

    # 2. Local Fallback result on Abdul's Rs. 1200 dinner must show "Local Fallback", "User Provided",
    # "Python Fallback", "Saved profile" — NEVER "Demo Preset" and NEVER "AI + Verified"
    ext_din = ExtractedSituation(
        decision_summary="Dinner tonight 7 PM - 9 PM costing Rs. 1200",
        tasks=[],
        proposed_activity_title="Dinner with friends",
        proposed_activity_cost_pkr=1200,
        proposed_activity_duration_minutes=120,
        proposed_activity_start_iso="2026-12-20T19:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T21:00:00+05:00",
    )
    svc_fb, _ = _make_scripted_service(
        [
            ext_din.model_dump_json(),
            genai_errors.APIError(504, {"error": {"message": "Timeout"}}),
            genai_errors.APIError(504, {"error": {"message": "Timeout"}}),
        ]
    )
    fb_res = run_decision_agent(
        user_text=_DINNER_INPUT,
        selected_profile=abdul.profile,
        reference_time=_ref_1503(),
        gemini_service=svc_fb,
        personal_profile=abdul,
    )
    at.session_state[KEY_DECISION_TEXT] = _DINNER_INPUT
    at.session_state[KEY_AGENT_RESULT] = fb_res
    at.run()
    assert not at.exception

    md_fb = "\n".join(m.value for m in at.markdown if m.value)
    assert "Local Fallback" in md_fb
    assert "User Provided" in md_fb
    assert "Python Fallback" in md_fb
    assert "Saved profile" in md_fb
    assert "AI + Verified" not in md_fb
    assert "Demo Preset" not in md_fb
