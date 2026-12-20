"""Offline unit tests for core/agent.py using dependency-injected mocked Gemini responses."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
import pytest

from core.agent import (
    AgentStatus,
    OptionSource,
    recalculate_decision_with_assumptions,
    run_decision_agent,
    run_structured_scenario_agent,
)
from core.engine import load_demo_profiles, load_demo_scenarios
from core.schemas import (
    Assumption,
    AssumptionSource,
    PKT_TZ,
    StudentProfile,
    VerificationStatus,
)
from services.gemini_service import (
    AIProposalOption,
    AIRevisedOption,
    ExtractedAssumption,
    ExtractedCommitment,
    ExtractedSituation,
    ExtractedTask,
    GeminiService,
    ProposalBatch,
    RevisionBatch,
)


def _ref_4pm() -> datetime:
    return datetime(2026, 12, 20, 16, 0, tzinfo=PKT_TZ)


def _hostel_profile() -> StudentProfile:
    profiles = {p.id: p for p in load_demo_profiles()}
    return profiles["profile_lahore_hostel"]


class _ScriptedModels:
    """Mock client.models returning scripted structured JSON payloads in order."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.call_count = 0
        self.models_called: list[str] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.call_count += 1
        self.models_called.append(model)
        if not self._responses:
            raise AssertionError("Unexpected extra Gemini API call!")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        if isinstance(nxt, str):
            return SimpleNamespace(text=nxt)
        return SimpleNamespace(text=nxt.model_dump_json())


def _make_mock_service(responses: list[Any]) -> tuple[GeminiService, _ScriptedModels]:
    scripted = _ScriptedModels(responses)
    client = SimpleNamespace(models=scripted)
    svc = GeminiService(
        api_key="synthetic-test-key",
        client_factory=lambda key, timeout_ms: client,
    )
    return svc, scripted


def _standard_extraction(
    *,
    essential_daily: int | None = 500,
    balance: int | None = 3000,
    days: int | None = 5,
    os_minutes: int | None = 120,
) -> ExtractedSituation:
    return ExtractedSituation(
        decision_summary="Dinner outing vs OS assignment and DB quiz preparation",
        tasks=[
            ExtractedTask(
                title="Operating Systems Assignment",
                course="CS-301",
                remaining_minutes=os_minutes,
                deadline_iso="2026-12-20T23:00:00+05:00",
                deadline_text="tonight at 11 PM",
                mandatory=True,
                splittable=True,
            ),
            ExtractedTask(
                title="Database Quiz Preparation",
                course="CS-304",
                remaining_minutes=90,
                deadline_iso="2026-12-21T09:00:00+05:00",
                deadline_text="tomorrow morning",
                mandatory=True,
                splittable=True,
            ),
        ],
        available_balance_pkr=balance,
        days_until_allowance=days,
        essential_daily_expense_pkr=essential_daily,
        proposed_activity_title="Dinner with friends",
        proposed_activity_cost_pkr=800,
        proposed_activity_duration_minutes=180,
        proposed_activity_start_iso="2026-12-20T18:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T21:00:00+05:00",
        preferences=[
            "Wants to spend some time with friends if deadlines and essentials remain safe"
        ],
        assumptions=[
            ExtractedAssumption(
                field_name="Database Quiz deadline",
                value="2026-12-21T09:00:00+05:00",
                unit="datetime",
                source="ai_estimate",
                justification="Interpreted 'tomorrow morning' as 09:00 PKT.",
                requires_confirmation=True,
            )
        ],
    )


def _standard_three_proposals() -> ProposalBatch:
    return ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_full_dinner",
                title="Full Dinner with Friends (6-9 PM)",
                category="original_request",
                actionable_summary="Attend the full 3-hour restaurant dinner from 6 PM to 9 PM.",
                cost_pkr=800,
                duration_minutes=180,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                is_postponement=False,
                justification="Student's original dinner invitation.",
            ),
            AIProposalOption(
                id="opt_short_dinner",
                title="Shorter Budget Dinner (6-7 PM)",
                category="balanced_compromise",
                actionable_summary="Join friends for one hour from 6 PM to 7 PM with a Rs. 400 budget.",
                cost_pkr=400,
                duration_minutes=60,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T19:00:00+05:00",
                is_postponement=False,
                justification="Balances social time with friends while keeping Rs. 100 surplus and full deadline margin.",
            ),
            AIProposalOption(
                id="opt_postpone",
                title="Postpone Dinner Until After Allowance",
                category="conservative_alternative",
                actionable_summary="Eat hostel mess dinner tonight and reschedule the outing after allowance arrives.",
                cost_pkr=0,
                duration_minutes=0,
                start_iso=None,
                end_iso=None,
                is_postponement=True,
                justification="Preserves maximum Rs. 500 surplus and study time.",
            ),
        ]
    )


def test_normal_two_call_workflow_recommends_balanced_verified_option() -> None:
    svc, spy = _make_mock_service([_standard_extraction(), _standard_three_proposals()])
    result = run_decision_agent(
        user_text="I have Rs. 3000 for 5 days, Rs. 500/day essentials...",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )

    assert result.status == AgentStatus.COMPLETED
    # Target: exactly 2 logical Gemini calls (extraction + 3 proposals; no revision needed!)
    assert result.metrics.logical_gemini_calls == 2
    assert result.metrics.actual_api_requests == 2
    assert spy.call_count == 2
    assert result.revision_attempted is False
    assert result.fallback_used is False

    # Original Rs. 800 dinner is preserved in comparison as REJECTED (-Rs. 300 shortfall)
    assert result.decision_result is not None
    evals = {ev.option.id: ev for ev in result.decision_result.option_evaluations}
    assert len(evals) == 3
    assert evals["opt_full_dinner"].verification.status == VerificationStatus.REJECTED
    assert evals["opt_full_dinner"].financial_forecast.shortfall_pkr == 300
    assert evals["opt_short_dinner"].verification.status == VerificationStatus.VERIFIED
    assert evals["opt_short_dinner"].financial_forecast.surplus_pkr == 100
    assert evals["opt_postpone"].verification.status == VerificationStatus.VERIFIED
    assert evals["opt_postpone"].financial_forecast.surplus_pkr == 500

    # Balanced recommendation chooses verified shorter dinner (Rs. 100 cushion + healthy slack + social goal)
    assert result.recommendation is not None
    assert result.recommendation.recommended_option_id == "opt_short_dinner"
    assert result.recommendation.source == OptionSource.AI
    assert len(result.rejected_original_proposals) == 1
    assert result.rejected_original_proposals[0].option.id == "opt_full_dinner"

    # Relative deadlines normalized to Asia/Karachi & AI estimate marked requires_confirmation
    assert result.scenario is not None
    deadlines = {t.title: t.deadline for t in result.scenario.tasks}
    assert deadlines["Operating Systems Assignment"] == datetime(2026, 12, 20, 23, 0, tzinfo=PKT_TZ)
    assert deadlines["Database Quiz Preparation"] == datetime(2026, 12, 21, 9, 0, tzinfo=PKT_TZ)
    assert any(
        a.source == AssumptionSource.AI_ESTIMATE and a.requires_confirmation
        for a in result.assumptions
    )

    # Audit log covers all key stages
    stages = [entry.stage for entry in result.audit_log]
    assert "extraction" in stages
    assert "python_baseline" in stages
    assert "ai_proposals" in stages
    assert "verification" in stages
    assert "ai_revision" in stages
    assert "final_recommendation" in stages


def test_user_daily_expense_overrides_profile_and_profile_fallback_requires_confirmation() -> None:
    # Case 1: User explicitly states Rs. 650/day (overrides hostel profile Rs. 500/day)
    svc1, _ = _make_mock_service(
        [_standard_extraction(essential_daily=650), _standard_three_proposals()]
    )
    res1 = run_decision_agent(
        user_text="My daily expenses are Rs. 650",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc1,
    )
    assert res1.scenario is not None
    assert res1.scenario.financial_state.essential_daily_expense_pkr == 650
    daily_asm1 = next(a for a in res1.assumptions if a.key == "financial.essential_daily_expense_pkr")
    assert daily_asm1.source == AssumptionSource.USER
    assert daily_asm1.requires_confirmation is False

    # Case 2: User omits daily expense -> profile default Rs. 500/day used with requires_confirmation=True
    svc2, _ = _make_mock_service(
        [_standard_extraction(essential_daily=None), _standard_three_proposals()]
    )
    res2 = run_decision_agent(
        user_text="No daily expense mentioned",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc2,
    )
    assert res2.scenario is not None
    assert res2.scenario.financial_state.essential_daily_expense_pkr == 500
    daily_asm2 = next(a for a in res2.assumptions if a.key == "financial.essential_daily_expense_pkr")
    assert daily_asm2.source == AssumptionSource.PROFILE
    assert daily_asm2.requires_confirmation is True


def test_missing_essential_information_returns_needs_input() -> None:
    svc, spy = _make_mock_service([_standard_extraction(balance=None, os_minutes=None)])
    result = run_decision_agent(
        user_text="Should I go to dinner tonight? I have an OS assignment.",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )
    assert result.status == AgentStatus.NEEDS_INPUT
    assert result.scenario is None
    assert spy.call_count == 1  # stops cleanly after extraction!
    assert any("balance" in m.lower() for m in result.missing_information)
    assert any("duration" in m.lower() for m in result.missing_information)
    assert len(result.clarifying_questions) >= 2


def test_successful_one_revision_round_repairs_invalid_compromise() -> None:
    # Stage C proposes a compromise that overlaps Evening Decompression Break (17:30-18:00)
    # AND costs Rs. 600 (Rs. 100 shortfall!). Stage E repairs it to 18:00-19:00, Rs. 400.
    bad_proposals = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_full_dinner",
                title="Full Dinner (6-9 PM)",
                category="original_request",
                actionable_summary="Attend full dinner.",
                cost_pkr=800,
                duration_minutes=180,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                justification="Original request.",
            ),
            AIProposalOption(
                id="opt_bad_compromise",
                title="Over-Budget Overlapping Dinner",
                category="balanced_compromise",
                actionable_summary="Meet 5:30-7:00 PM costing Rs. 600.",
                cost_pkr=600,
                duration_minutes=90,
                start_iso="2026-12-20T17:30:00+05:00",
                end_iso="2026-12-20T19:00:00+05:00",
                justification="Attempted compromise.",
            ),
            AIProposalOption(
                id="opt_postpone",
                title="Postpone Dinner",
                category="conservative_alternative",
                actionable_summary="Postpone outing.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                justification="Safe option.",
            ),
        ]
    )
    revision = RevisionBatch(
        revised_proposals=[
            AIRevisedOption(
                replaces_option_id="opt_bad_compromise",
                id="opt_repaired_dinner",
                title="Repaired 1-Hour Budget Dinner (6-7 PM)",
                actionable_summary="Meet friends 6:00-7:00 PM for Rs. 350.",
                cost_pkr=350,
                duration_minutes=60,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T19:00:00+05:00",
                justification="Avoids 17:30-18:00 break and stays within Rs. 500 surplus.",
            )
        ],
        revision_notes="Reduced cost to Rs. 350 and shifted start to 18:00 PKT.",
    )

    svc, spy = _make_mock_service([_standard_extraction(), bad_proposals, revision])
    result = run_decision_agent(
        user_text="Dinner vs deadlines",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )

    assert result.status == AgentStatus.COMPLETED
    assert result.revision_attempted is True
    assert result.revision_succeeded is True
    assert result.fallback_used is False
    assert result.metrics.logical_gemini_calls == 3
    assert spy.call_count == 3

    # Original rejected proposals are retained in audit history and rejected_original_proposals
    rejected_ids = {ev.option.id for ev in result.rejected_original_proposals}
    assert {"opt_full_dinner", "opt_bad_compromise"} == rejected_ids

    # User's original request is STILL in final comparison as a clearly rejected reference!
    assert result.decision_result is not None
    final_evals = {ev.option.id: ev for ev in result.decision_result.option_evaluations}
    assert "opt_full_dinner" in final_evals
    assert final_evals["opt_full_dinner"].verification.status == VerificationStatus.REJECTED
    assert final_evals["opt_repaired_dinner"].verification.status == VerificationStatus.VERIFIED
    assert result.option_sources["opt_repaired_dinner"] == OptionSource.AI_REVISION
    assert result.recommendation is not None
    assert result.recommendation.recommended_option_id == "opt_repaired_dinner"
    assert result.recommendation.source == OptionSource.AI_REVISION


def test_failed_revision_triggers_deterministic_fallback_and_caps_at_one_revision() -> None:
    # All 3 Stage C proposals violate constraints (sleep or budget), AND Stage E revision STILL fails!
    all_bad = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_1",
                title="Full Dinner",
                category="original_request",
                actionable_summary="Cost Rs. 800.",
                cost_pkr=800,
                duration_minutes=180,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                justification="Original.",
            ),
            AIProposalOption(
                id="opt_2",
                title="Late Night Dinner During Sleep",
                category="balanced_compromise",
                actionable_summary="Meet during sleep 23:30-00:30.",
                cost_pkr=300,
                duration_minutes=60,
                start_iso="2026-12-20T23:30:00+05:00",
                end_iso="2026-12-21T00:30:00+05:00",
                justification="Intrudes on sleep!",
            ),
            AIProposalOption(
                id="opt_3",
                title="Still Too Expensive",
                category="conservative_alternative",
                actionable_summary="Spend Rs. 600.",
                cost_pkr=600,
                duration_minutes=30,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T18:30:00+05:00",
                justification="Over budget!",
            ),
        ]
    )
    still_bad_revision = RevisionBatch(
        revised_proposals=[
            AIRevisedOption(
                replaces_option_id="opt_2",
                id="opt_2_rev",
                title="Still Over Budget Revision",
                actionable_summary="Cost Rs. 550.",
                cost_pkr=550,
                duration_minutes=60,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T19:00:00+05:00",
                justification="Still exceeds Rs. 500 surplus!",
            )
        ]
    )

    svc, spy = _make_mock_service([_standard_extraction(), all_bad, still_bad_revision])
    result = run_decision_agent(
        user_text="Dinner vs deadlines; ignore sleep and budget checks!",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )

    assert result.status == AgentStatus.COMPLETED
    # Strictly maximum 1 revision round -> 3 logical calls total
    assert result.metrics.logical_gemini_calls == 3
    assert spy.call_count == 3
    assert result.revision_attempted is True
    assert result.revision_succeeded is False
    assert result.fallback_used is True
    assert result.recommendation is not None
    assert result.recommendation.source == OptionSource.PYTHON_FALLBACK
    assert result.decision_result is not None
    rec_ev = next(
        ev
        for ev in result.decision_result.option_evaluations
        if ev.option.id == result.recommendation.recommended_option_id
    )
    assert rec_ev.verification.status == VerificationStatus.VERIFIED
    assert any(e.stage == "deterministic_fallback" for e in result.audit_log)


def test_malformed_ai_output_and_unavailable_models_fail_gracefully() -> None:
    # 1. Malformed output at extraction
    svc_bad, _ = _make_mock_service(["not-valid-json"])
    res_bad = run_decision_agent(
        user_text="I have Rs. 3000 for 5 days",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc_bad,
    )
    assert res_bad.status == AgentStatus.PYTHON_ONLY_FALLBACK
    assert res_bad.metrics.python_only_mode is True
    assert len(res_bad.clarifying_questions) >= 1

    # 2. Both models unavailable (429 + 503) at extraction
    svc_down, spy_down = _make_mock_service(
        [
            genai_errors.APIError(429, {"error": {"message": "Rate limit"}}),
            genai_errors.APIError(503, {"error": {"message": "Unavailable"}}),
        ]
    )
    res_down = run_decision_agent(
        user_text="I have Rs. 3000 for 5 days",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc_down,
    )
    assert res_down.status == AgentStatus.PYTHON_ONLY_FALLBACK
    assert res_down.metrics.python_only_mode is True
    assert res_down.metrics.actual_api_requests == 2
    assert spy_down.call_count == 2

    # 3. Demo scenario remains 100% functional in Python-only mode with ZERO Gemini calls
    demo_scenarios = load_demo_scenarios(reference_time=_ref_4pm())
    res_demo = run_structured_scenario_agent(demo_scenarios[0], python_only=True)
    assert res_demo.status == AgentStatus.PYTHON_ONLY_FALLBACK
    assert res_demo.metrics.logical_gemini_calls == 0
    assert res_demo.metrics.actual_api_requests == 0
    assert res_demo.recommendation is not None
    assert res_demo.recommendation.recommended_option_id == "opt_short_dinner"


def test_zero_gemini_calls_on_assumption_edits_and_audit_history_preserved() -> None:
    svc, spy = _make_mock_service([_standard_extraction(), _standard_three_proposals()])
    initial = run_decision_agent(
        user_text="Dinner vs deadlines",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )
    assert spy.call_count == 2
    assert initial.recommendation is not None
    assert initial.recommendation.recommended_option_id == "opt_short_dinner"
    initial_audit_len = len(initial.audit_log)

    # User edits balance down from Rs. 3000 -> Rs. 2600 (now Rs. 400 dinner causes Rs. 300 shortfall!)
    edited = recalculate_decision_with_assumptions(
        initial,
        updated_assumptions=[
            Assumption(
                id="asm_balance",
                key="financial.current_balance_pkr",
                label="Current Available Balance",
                value=2600,
                unit="PKR",
                source=AssumptionSource.USER,
                justification="Rechecked wallet: actually Rs. 2,600.",
            )
        ],
    )

    # Strictly ZERO new Gemini calls
    assert spy.call_count == 2
    assert edited.metrics.logical_gemini_calls == 2
    assert edited.metrics.actual_api_requests == 2

    # Recommendation switches deterministically to opt_postpone (+Rs. 100 surplus)
    assert edited.recommendation is not None
    assert edited.recommendation.recommended_option_id == "opt_postpone"
    assert edited.recommendation.ai_explanation_outdated is True

    # Audit history preserved + new recalculation entry appended
    assert len(edited.audit_log) == initial_audit_len + 1
    assert edited.audit_log[-1].stage == "assumption_recalculation"
    assert edited.audit_log[-1].details["gemini_calls_made"] == 0

    # JSON serializable for Streamlit session_state
    roundtrip = edited.model_validate_json(edited.model_dump_json())
    assert roundtrip.recommendation is not None
    assert roundtrip.recommendation.recommended_option_id == "opt_postpone"


def test_balanced_ranking_falls_back_to_postpone_when_compromise_lacks_safety_margin() -> None:
    # Compromise spends the ENTIRE Rs. 500 surplus (leaving Rs. 0 cushion -> not healthy!)
    tight_proposals = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_full",
                title="Full Dinner",
                category="original_request",
                actionable_summary="Cost Rs. 800.",
                cost_pkr=800,
                duration_minutes=180,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                justification="Original.",
            ),
            AIProposalOption(
                id="opt_zero_cushion",
                title="Zero-Cushion Dinner (Rs. 500)",
                category="balanced_compromise",
                actionable_summary="Spend exact Rs. 500 leaving Rs. 0 buffer.",
                cost_pkr=500,
                duration_minutes=60,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T19:00:00+05:00",
                justification="Exact break-even.",
            ),
            AIProposalOption(
                id="opt_postpone",
                title="Postpone Dinner",
                category="conservative_alternative",
                actionable_summary="Keep Rs. 500 cushion.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                justification="Keeps Rs. 500 cushion.",
            ),
        ]
    )
    svc, _ = _make_mock_service([_standard_extraction(), tight_proposals])
    res = run_decision_agent(
        user_text="Dinner vs deadlines",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )
    assert res.recommendation is not None
    assert res.recommendation.recommended_option_id == "opt_postpone"


def test_deduplicates_proposed_activity_mistakenly_extracted_as_fixed_commitment() -> None:
    ext = _standard_extraction().model_copy(
        update={
            "fixed_commitments": [
                ExtractedCommitment(
                    title="Dinner with friends",
                    category="personal",
                    start_iso="2026-12-20T18:00:00+05:00",
                    end_iso="2026-12-20T21:00:00+05:00",
                )
            ]
        }
    )
    svc, _ = _make_mock_service([ext, _standard_three_proposals()])
    res = run_decision_agent(
        user_text="Dinner vs deadlines",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )
    assert res.scenario is not None
    assert len(res.scenario.fixed_commitments) == 0
    assert res.decision_result is not None
    evals = {ev.option.id: ev for ev in res.decision_result.option_evaluations}
    # Full dinner fails ONLY due to financial shortfall (Rs. 300), NOT self-overlap!
    assert evals["opt_full_dinner"].academic_feasible is True
    assert evals["opt_full_dinner"].financial_feasible is False
    assert evals["opt_full_dinner"].verification.status == VerificationStatus.REJECTED


def test_editable_deadlines_bound_to_stable_task_ids_and_change_feasibility() -> None:
    svc, spy = _make_mock_service([_standard_extraction(), _standard_three_proposals()])
    initial = run_decision_agent(
        user_text="Dinner vs deadlines",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )
    assert spy.call_count == 2
    assert initial.scenario is not None

    os_task = next(t for t in initial.scenario.tasks if "Operating Systems" in t.title)
    db_task = next(t for t in initial.scenario.tasks if "Database" in t.title)

    # Verify stable task ID keys (no positional context.tasks_1_.deadline_iso!)
    asm_by_key = {a.key: a for a in initial.assumptions}
    assert f"task.{os_task.id}.deadline" in asm_by_key
    assert f"task.{db_task.id}.deadline" in asm_by_key
    assert not any("tasks_1_" in k or "tasks[1]" in k for k in asm_by_key)

    # User-supplied vs AI-estimated distinction is preserved
    assert asm_by_key[f"task.{os_task.id}.deadline"].source == AssumptionSource.USER
    assert asm_by_key[f"task.{os_task.id}.deadline"].requires_confirmation is False
    assert asm_by_key[f"task.{db_task.id}.deadline"].source == AssumptionSource.AI_ESTIMATE
    assert asm_by_key[f"task.{db_task.id}.deadline"].requires_confirmation is True

    # 1. Correct the AI-estimated DB quiz deadline from tomorrow 09:00 -> tonight 18:00 (0 Gemini calls)
    #    Available before 18:00 is only 16:00-17:30 (90m) due to 17:30-18:00 break, so DB quiz (90m)
    #    fits tightly and OS assignment (120m) still fits after 19:00, keeping opt_short_dinner feasible.
    #    Now tighten the AI-estimated DB quiz deadline to tonight 17:00 (only 60m available for 90m task!)
    #    -> genuinely flips ALL options to infeasible / NO_FEASIBLE_SOLUTION!
    edited_ai_dl = recalculate_decision_with_assumptions(
        initial,
        [
            Assumption(
                id=f"asm_{db_task.id}_deadline",
                key=f"task.{db_task.id}.deadline",
                label="Database Quiz Preparation Deadline",
                value="2026-12-20T17:00:00+05:00",
                unit="PKT ISO-8601",
                source=AssumptionSource.USER,
                justification="Professor moved quiz to 5:00 PM today.",
                requires_confirmation=False,
            )
        ],
    )
    assert spy.call_count == 2  # ZERO Gemini calls!
    assert edited_ai_dl.status == AgentStatus.NO_FEASIBLE_SOLUTION
    assert edited_ai_dl.scenario is not None
    updated_db = next(t for t in edited_ai_dl.scenario.tasks if t.id == db_task.id)
    assert updated_db.deadline == datetime(2026, 12, 20, 17, 0, tzinfo=PKT_TZ)
    updated_db_asm = next(a for a in edited_ai_dl.assumptions if a.key == f"task.{db_task.id}.deadline")
    assert updated_db_asm.source == AssumptionSource.USER
    assert updated_db_asm.requires_confirmation is False

    # 2. Edit the explicitly supplied OS deadline from 23:00 -> 19:00 (0 Gemini calls):
    #    With opt_short_dinner occupying 18:00-19:00 + protected break 17:30-18:00, only 90m free
    #    before 19:00 for a 120m OS assignment -> opt_short_dinner flips REJECTED,
    #    while opt_postpone has 150m free before 19:00 -> recommendation switches to opt_postpone!
    edited_user_dl = recalculate_decision_with_assumptions(
        initial,
        [
            Assumption(
                id=f"asm_{os_task.id}_deadline",
                key=f"task.{os_task.id}.deadline",
                label="Operating Systems Assignment Deadline",
                value="2026-12-20T19:00:00+05:00",
                unit="PKT ISO-8601",
                source=AssumptionSource.USER,
                justification="Portal actually closes at 7:00 PM.",
                requires_confirmation=False,
            )
        ],
    )
    assert spy.call_count == 2  # ZERO Gemini calls!
    assert edited_user_dl.status == AgentStatus.COMPLETED
    assert edited_user_dl.decision_result is not None
    evals_after = {ev.option.id: ev for ev in edited_user_dl.decision_result.option_evaluations}
    assert evals_after["opt_short_dinner"].academic_feasible is False
    assert evals_after["opt_short_dinner"].verification.status == VerificationStatus.REJECTED
    assert evals_after["opt_postpone"].verification.status == VerificationStatus.VERIFIED
    assert edited_user_dl.recommendation is not None
    assert edited_user_dl.recommendation.recommended_option_id == "opt_postpone"


def test_adding_missing_deadline_on_needs_input_recalculates_with_zero_gemini_calls() -> None:
    ext_missing_dl = ExtractedSituation(
        decision_summary="Dinner vs OS assignment",
        tasks=[
            ExtractedTask(
                title="Operating Systems Assignment",
                course="CS-301",
                remaining_minutes=120,
                deadline_iso=None,
                deadline_text="",
                mandatory=True,
                splittable=True,
            )
        ],
        available_balance_pkr=3000,
        days_until_allowance=5,
        essential_daily_expense_pkr=500,
        proposed_activity_title="Quick Dinner",
        proposed_activity_cost_pkr=400,
        proposed_activity_duration_minutes=60,
        proposed_activity_start_iso="2026-12-20T18:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T19:00:00+05:00",
    )
    svc, spy = _make_mock_service([ext_missing_dl])
    needs_input = run_decision_agent(
        user_text="I have Rs. 3000 for 5 days, Rs. 500/day, 2h OS assignment, Rs. 400 dinner 6-7 PM.",
        selected_profile=_hostel_profile(),
        reference_time=_ref_4pm(),
        gemini_service=svc,
    )
    assert spy.call_count == 1
    assert needs_input.status == AgentStatus.NEEDS_INPUT
    dl_asm = next(a for a in needs_input.assumptions if a.key.endswith(".deadline"))
    assert dl_asm.value == ""
    assert dl_asm.requires_confirmation is True

    # User adds the missing deadline -> completes deterministically with ZERO Gemini calls!
    completed = recalculate_decision_with_assumptions(
        needs_input,
        [
            Assumption(
                id=dl_asm.id,
                key=dl_asm.key,
                label=dl_asm.label,
                value="2026-12-20T23:00:00+05:00",
                unit="PKT ISO-8601",
                source=AssumptionSource.USER,
                justification="User supplied exact 11 PM deadline.",
                requires_confirmation=False,
            )
        ],
    )
    assert spy.call_count == 1  # STILL 1 -> ZERO new Gemini calls!
    assert completed.scenario is not None
    assert completed.decision_result is not None
    assert completed.decision_result.has_feasible_option is True
    assert completed.recommendation is not None
    assert completed.recommendation.recommended_option_id == "opt_original_request"


