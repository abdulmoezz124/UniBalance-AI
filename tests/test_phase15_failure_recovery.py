"""Phase 15 regression tests: Gemini failure classification, retry, telemetry, and manual fallback."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
import pytest

from core.agent import (
    AgentStatus,
    ResultOutcomeCategory,
    classify_agent_outcome,
    recalculate_decision_with_assumptions,
    run_decision_agent,
    run_manual_fallback_plan,
)
from core.profiles import CUSTOM_PROFILE_ID, PersonalProfileData, build_custom_profile
from core.schemas import AcademicTask, PKT_TZ, VerificationStatus
from services.gemini_service import (
    AIProposalOption,
    DEFAULT_MODEL_PRIORITY,
    ExtractedSituation,
    ExtractedTask,
    GeminiService,
    ProposalBatch,
)
from ui.profile_manager import KEY_CUSTOM_PROFILE, save_custom_profile_to_state
from ui.voice_input import (
    KEY_ACTIVE_PROFILE_ID,
    KEY_AGENT_RESULT,
    KEY_DECISION_TEXT,
    KEY_SELECTED_PROFILE_ID,
    clear_result_state,
    init_input_state,
    submit_decision_analysis,
)

_PROD_FAILURE_TEXT = (
    "I have an assignment due today 4pm and a presentation tomorrow which will "
    "need preparation for 2 hours and I have 3000 unexpected money lost."
)


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _build_abdul_profile(ref: datetime) -> PersonalProfileData:
    tomorrow_5pm = (ref + timedelta(days=1)).replace(hour=17, minute=0, second=0, microsecond=0)
    return build_custom_profile(
        name="Abdul",
        student_type="hostel_student",
        city="Lahore",
        university_year="BSCS 3rd Year",
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        bedtime_minute_of_day=23 * 60 + 30,
        wake_minute_of_day=6 * 60 + 30,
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


def _make_scripted_service(responses: list[Any]) -> tuple[GeminiService, list[str]]:
    queue = list(responses)
    called_models: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            called_models.append(model)
            nxt = queue.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return SimpleNamespace(text=nxt)

    svc = GeminiService(
        api_key="synthetic-phase15-key",
        client_factory=lambda key, timeout_ms: SimpleNamespace(models=_FakeModels()),
    )
    return svc, called_models


def test_http_504_extraction_failure_classified_as_service_unavailable_with_telemetry() -> None:
    ref = _pkt(2026, 12, 20, 12, 0)
    abdul = _build_abdul_profile(ref)
    svc, called = _make_scripted_service(
        [
            genai_errors.APIError(504, {"error": {"message": "Gateway timeout"}}),
            genai_errors.APIError(504, {"error": {"message": "Gateway timeout"}}),
        ]
    )

    res = run_decision_agent(
        user_text=_PROD_FAILURE_TEXT,
        selected_profile=abdul.profile,
        reference_time=ref,
        gemini_service=svc,
        personal_profile=abdul,
    )

    assert res.status == AgentStatus.PYTHON_ONLY_FALLBACK
    assert classify_agent_outcome(res) == ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE
    assert classify_agent_outcome(res) != ResultOutcomeCategory.GENUINE_INFEASIBILITY
    assert res.scenario is None
    assert res.decision_result is None

    # Bounded fallback across default model priority with zero extra retries
    assert called == list(DEFAULT_MODEL_PRIORITY)
    assert res.metrics.logical_gemini_calls == 1
    assert res.metrics.actual_api_requests == 2
    assert res.metrics.models_attempted == list(DEFAULT_MODEL_PRIORITY)
    assert res.metrics.models_used == []
    assert res.metrics.gemini_error_code == "service_unavailable"
    assert len(res.metrics.request_log) == 2
    assert res.metrics.request_log[0]["model"] == DEFAULT_MODEL_PRIORITY[0]
    assert res.metrics.request_log[0]["http_status"] == 504
    assert res.metrics.request_log[0]["outcome"] == "failed"
    assert "fallback to" in (res.metrics.request_log[0]["fallback_reason"] or "")
    assert res.metrics.request_log[1]["model"] == DEFAULT_MODEL_PRIORITY[1]
    assert res.metrics.request_log[1]["http_status"] == 504
    assert "no fallback models remaining" in (res.metrics.request_log[1]["fallback_reason"] or "")


@pytest.mark.parametrize(
    "first_exc",
    [
        genai_errors.APIError(429, {"error": {"message": "Rate limited"}}),
        genai_errors.APIError(500, {"error": {"message": "Internal"}}),
        genai_errors.APIError(502, {"error": {"message": "Bad gateway"}}),
        genai_errors.APIError(503, {"error": {"message": "Unavailable"}}),
        genai_errors.APIError(504, {"error": {"message": "Deadline exceeded"}}),
        TimeoutError("Read timed out"),
    ],
)
def test_transient_errors_activate_bounded_fallback_to_secondary_model(
    first_exc: Exception,
) -> None:
    extraction = ExtractedSituation(
        decision_summary="Budget check",
        tasks=[],
        available_balance_pkr=5000,
        days_until_allowance=7,
        essential_daily_expense_pkr=600,
    )
    svc, called = _make_scripted_service([first_exc, extraction.model_dump_json()])
    res = svc.extract_situation(
        user_text="I have 5000 for 7 days",
        profile_context={"city": "Lahore"},
        reference_time_iso="2026-12-20T12:00:00+05:00",
        reference_weekday="Sunday",
    )
    assert res.ok is True
    assert res.model_used == DEFAULT_MODEL_PRIORITY[1]
    assert called == list(DEFAULT_MODEL_PRIORITY)
    assert res.request_count == 2
    assert len(res.attempts) == 2
    assert res.attempts[0].ok is False
    assert res.attempts[0].fallback_reason is not None
    assert res.attempts[1].ok is True


def test_malformed_ai_output_classified_distinctly_as_invalid_ai_response() -> None:
    ref = _pkt(2026, 12, 20, 12, 0)
    abdul = _build_abdul_profile(ref)
    svc, called = _make_scripted_service(["{broken-json"])

    res = run_decision_agent(
        user_text=_PROD_FAILURE_TEXT,
        selected_profile=abdul.profile,
        reference_time=ref,
        gemini_service=svc,
        personal_profile=abdul,
    )
    assert res.status == AgentStatus.PYTHON_ONLY_FALLBACK
    assert classify_agent_outcome(res) == ResultOutcomeCategory.INVALID_AI_RESPONSE
    assert called == [DEFAULT_MODEL_PRIORITY[0]]


def test_manual_fallback_exact_rs_2500_shortfall_no_double_counting_and_schedule_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces Abdul's Rs. 3,000 loss scenario locally with 0 Gemini calls."""
    def _forbid_gemini(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Manual fallback & local recalculation must make ZERO Gemini calls!")

    ref = _pkt(2026, 12, 20, 12, 0)
    abdul = _build_abdul_profile(ref)

    # First produce a simulated 504 failure result so audit preservation is verified
    svc_504, _ = _make_scripted_service(
        [
            genai_errors.APIError(504, {"error": {"message": "Timeout"}}),
            genai_errors.APIError(504, {"error": {"message": "Timeout"}}),
        ]
    )
    failed_res = run_decision_agent(
        user_text=_PROD_FAILURE_TEXT,
        selected_profile=abdul.profile,
        reference_time=ref,
        gemini_service=svc_504,
        personal_profile=abdul,
    )

    # Now forbid any Gemini calls for manual fallback & subsequent local assumption edit
    monkeypatch.setattr(GeminiService, "extract_situation", _forbid_gemini)
    monkeypatch.setattr(GeminiService, "generate_proposals", _forbid_gemini)
    monkeypatch.setattr(GeminiService, "revise_proposals", _forbid_gemini)

    tasks = [
        AcademicTask(
            id="task_assign_4pm",
            title="Today Assignment",
            total_duration_minutes=120,
            deadline=_pkt(2026, 12, 20, 16, 0),
            mandatory=True,
            splittable=True,
            min_chunk_minutes=30,
            priority=1,
        ),
        AcademicTask(
            id="task_pres_tomorrow",
            title="Presentation Preparation",
            total_duration_minutes=120,
            deadline=_pkt(2026, 12, 21, 11, 0),
            mandatory=True,
            splittable=True,
            min_chunk_minutes=30,
            priority=1,
        ),
    ]

    manual_res = run_manual_fallback_plan(
        profile=abdul.profile,
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        unexpected_loss_pkr=3000,
        unexpected_time_lost_minutes=0,
        tasks=tasks,
        fixed_commitments=abdul.fixed_commitments,
        reference_time=ref,
        prior_result=failed_res,
    )

    assert manual_res.manual_fallback_used is True
    assert manual_res.fallback_used is True
    assert manual_res.metrics.python_only_mode is True
    # Genuine financial infeasibility (Rs. 2,500 shortfall) is honestly classified
    assert manual_res.status == AgentStatus.NO_FEASIBLE_SOLUTION
    assert classify_agent_outcome(manual_res) == ResultOutcomeCategory.GENUINE_INFEASIBILITY
    assert manual_res.decision_result is not None
    assert len(manual_res.decision_result.option_evaluations) == 1

    ev = manual_res.decision_result.option_evaluations[0]
    fc = ev.financial_forecast
    assert fc.current_balance_pkr == 2000  # 5000 - 3000 remaining cash
    assert fc.total_essential_expenses_pkr == 4200  # 600 * 7
    assert fc.reserved_upcoming_payments_pkr == 300  # NOT double-counted as 3300!
    assert fc.projected_remaining_balance_pkr == -2500
    assert fc.shortfall_pkr == 2500
    assert ev.financial_feasible is False

    # Academic schedule MUST still be preserved and feasible!
    assert ev.academic_feasible is True
    assert len(ev.task_outcomes) == 2
    assert all(o.meets_deadline for o in ev.task_outcomes)
    assert len(ev.schedule_blocks) > 0

    # Prior 504 audit entry preserved + manual_fallback audit entry added
    stages = [e.stage for e in manual_res.audit_log]
    assert "extraction" in stages
    assert "manual_fallback" in stages

    # Local recalculation (e.g., cutting daily essentials from 600 -> 200) -> 0 AI calls, no double count
    daily_asm = next(
        a for a in manual_res.assumptions if a.key == "financial.essential_daily_expense_pkr"
    )
    recalc = recalculate_decision_with_assumptions(
        manual_res,
        [daily_asm.model_copy(update={"value": 200})],
    )
    assert recalc.decision_result is not None
    recalc_fc = recalc.decision_result.option_evaluations[0].financial_forecast
    # 2000 - (200 * 7 = 1400) - 300 = +300 surplus!
    assert recalc_fc.current_balance_pkr == 2000
    assert recalc_fc.reserved_upcoming_payments_pkr == 300
    assert recalc_fc.surplus_pkr == 300
    assert recalc_fc.shortfall_pkr == 0
    assert recalc.decision_result.option_evaluations[0].verification.status == VerificationStatus.VERIFIED


def test_manual_fallback_feasible_plan_classifies_as_deterministic_fallback() -> None:
    ref = _pkt(2026, 12, 20, 12, 0)
    abdul = _build_abdul_profile(ref)
    res = run_manual_fallback_plan(
        profile=abdul.profile,
        current_balance_pkr=5000,
        essential_daily_expense_pkr=600,
        days_until_allowance=7,
        reserved_upcoming_payments_pkr=300,
        unexpected_loss_pkr=200,  # Remaining 4800 - 4200 - 300 = +300 surplus
        tasks=abdul.tasks,
        reference_time=ref,
    )
    assert classify_agent_outcome(res) == ResultOutcomeCategory.DETERMINISTIC_FALLBACK
    assert res.recommendation is not None
    assert res.recommendation.recommended_option_id == "opt_manual_focus"
    assert res.decision_result is not None
    assert res.decision_result.option_evaluations[0].financial_forecast.surplus_pkr == 300


def test_retry_after_504_preserves_input_and_profile_then_succeeds() -> None:
    ref = _pkt(2026, 12, 20, 12, 0)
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
    state[KEY_DECISION_TEXT] = _PROD_FAILURE_TEXT

    # Attempt 1: 504 on both models
    svc_fail, _ = _make_scripted_service(
        [
            genai_errors.APIError(504, {"error": {"message": "Timeout"}}),
            genai_errors.APIError(504, {"error": {"message": "Timeout"}}),
        ]
    )
    r1 = submit_decision_analysis(
        state,
        profile=abdul.profile,
        reference_time=ref,
        agent_runner=lambda **kw: run_decision_agent(gemini_service=svc_fail, **kw),
    )
    assert r1 is not None
    assert classify_agent_outcome(r1) == ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE
    # Preserved input & custom profile intact!
    assert state[KEY_DECISION_TEXT] == _PROD_FAILURE_TEXT
    assert state[KEY_CUSTOM_PROFILE] == abdul
    assert state[KEY_ACTIVE_PROFILE_ID] == CUSTOM_PROFILE_ID

    # Attempt 2 (Retry): mocked Gemini succeeds!
    ext_ok = ExtractedSituation(
        decision_summary="Handle today's assignment, tomorrow's presentation, and Rs. 3000 loss",
        tasks=[
            ExtractedTask(
                title="Today Assignment",
                remaining_minutes=120,
                deadline_iso="2026-12-20T16:00:00+05:00",
                deadline_text="today 4pm",
            ),
            ExtractedTask(
                title="Presentation Prep",
                remaining_minutes=120,
                deadline_iso="2026-12-21T11:00:00+05:00",
                deadline_text="tomorrow morning",
            ),
        ],
        available_balance_pkr=5000,
        days_until_allowance=7,
        essential_daily_expense_pkr=400,
        additional_expense_pkr=0,
    )
    props_ok = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_focus",
                title="Focus on Assignment & Presentation",
                category="conservative_alternative",
                actionable_summary="Complete both tasks with zero optional spend.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                justification="Protects budget and deadlines.",
            ),
            AIProposalOption(
                id="opt_coffee",
                title="Short Study Break (Rs. 200)",
                category="balanced_compromise",
                actionable_summary="Take a 30m break after submitting today's assignment.",
                cost_pkr=200,
                duration_minutes=30,
                start_iso="2026-12-20T16:30:00+05:00",
                end_iso="2026-12-20T17:00:00+05:00",
                justification="Light recharge.",
            ),
            AIProposalOption(
                id="opt_dinner",
                title="Evening Outing (Rs. 1500)",
                category="original_request",
                actionable_summary="Go out for Rs. 1500.",
                cost_pkr=1500,
                duration_minutes=90,
                start_iso="2026-12-20T19:00:00+05:00",
                end_iso="2026-12-20T20:30:00+05:00",
                justification="Reference option.",
            ),
        ]
    )
    svc_ok, _ = _make_scripted_service([ext_ok.model_dump_json(), props_ok.model_dump_json()])
    r2 = submit_decision_analysis(
        state,
        profile=abdul.profile,
        reference_time=ref,
        agent_runner=lambda **kw: run_decision_agent(gemini_service=svc_ok, **kw),
    )
    assert r2 is not None
    assert classify_agent_outcome(r2) == ResultOutcomeCategory.SUCCESSFUL_ANALYSIS
    assert r2.recommendation is not None
    assert r2.recommendation.recommended_option_id is not None


def test_missing_information_classified_as_missing_required_info() -> None:
    ref = _pkt(2026, 12, 20, 12, 0)
    ext_missing = ExtractedSituation(
        decision_summary="Dinner invite",
        tasks=[],
        available_balance_pkr=None,
        days_until_allowance=None,
        missing_critical_info=["balance", "days"],
        clarifying_questions=["How much money do you have?"],
    )
    svc, _ = _make_scripted_service([ext_missing.model_dump_json()])
    res = run_decision_agent(
        user_text="Should I go to dinner?",
        selected_profile=_build_abdul_profile(ref).profile,
        reference_time=ref,
        gemini_service=svc,
        personal_profile=None,
    )
    assert res.status == AgentStatus.NEEDS_INPUT
    assert classify_agent_outcome(res) == ResultOutcomeCategory.MISSING_REQUIRED_INFO


def test_apptest_504_failure_ui_hides_empty_kpis_shows_retry_and_runs_manual_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.testing.v1 import AppTest

    def _forbid_gemini(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("No live Gemini calls allowed during failure UI or manual fallback!")

    ref = _pkt(2026, 12, 20, 12, 0)
    abdul = _build_abdul_profile(ref)

    # Create genuine 504 failure result using mocked service first
    svc_504, _ = _make_scripted_service(
        [
            genai_errors.APIError(504, {"error": {"message": "Gateway timeout"}}),
            genai_errors.APIError(504, {"error": {"message": "Gateway timeout"}}),
        ]
    )
    failed_res = run_decision_agent(
        user_text=_PROD_FAILURE_TEXT,
        selected_profile=abdul.profile,
        reference_time=ref,
        gemini_service=svc_504,
        personal_profile=abdul,
    )

    monkeypatch.setattr(GeminiService, "extract_situation", _forbid_gemini)
    monkeypatch.setattr(GeminiService, "generate_proposals", _forbid_gemini)
    monkeypatch.setattr(GeminiService, "revise_proposals", _forbid_gemini)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Inject Abdul's saved profile, preserved input text, and the 504 failure result
    at.session_state[KEY_CUSTOM_PROFILE] = abdul
    at.session_state[KEY_ACTIVE_PROFILE_ID] = CUSTOM_PROFILE_ID
    at.session_state["ub_pending_profile_select"] = CUSTOM_PROFILE_ID
    at.session_state[KEY_DECISION_TEXT] = _PROD_FAILURE_TEXT
    at.session_state[KEY_AGENT_RESULT] = failed_res
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown if m.value)
    # 1. Never displays misleading "No Feasible Plan" on AI extraction failure
    assert "AI analysis is temporarily unavailable" in all_md
    assert "No Feasible Plan" not in all_md
    # 2. Hides meaningless empty KPI cards
    assert '<div class="ub-kpi-card">' not in all_md
    # 3. Preserved text shown and Retry AI Analysis button visible
    assert "3000 unexpected money lost" in all_md
    retry_btns = [b for b in at.button if b.label == "Retry AI Analysis"]
    assert len(retry_btns) == 1
    # 4. Saved profile baseline shown separately
    assert any("Saved Profile Baseline" in info.value for info in at.info)

    # 5. Complete Manual Planning Fallback: enter Rs. 3,000 unexpected loss and calculate locally (0 AI calls)
    at.number_input(key="ub_mf_unexpected_loss").set_value(3000)
    calc_btn = next(b for b in at.button if b.label == "Calculate Locally (0 AI calls)")
    calc_btn.click().run()
    assert not at.exception

    result_after = at.session_state[KEY_AGENT_RESULT]
    assert result_after.manual_fallback_used is True
    assert result_after.decision_result is not None
    fc = result_after.decision_result.option_evaluations[0].financial_forecast
    assert fc.current_balance_pkr == 2000
    assert fc.total_essential_expenses_pkr == 4200
    assert fc.reserved_upcoming_payments_pkr == 300
    assert fc.shortfall_pkr == 2500

    all_md_after = "\n".join(m.value for m in at.markdown if m.value)
    assert '<div class="ub-kpi-card">' in all_md_after
    assert "-Rs. 2,500" in all_md_after
    assert "Local Manual Plan" in all_md_after
