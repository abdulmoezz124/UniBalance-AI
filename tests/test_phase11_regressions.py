"""Phase 11 regression tests: deadline slack accuracy, user-intent caveats, and textarea CSS."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

from google.genai import _transformers

from core.agent import AgentStatus, run_decision_agent, run_structured_scenario_agent
from core.engine import evaluate_option, load_demo_profiles
from core.schemas import (
    AcademicTask,
    CommitmentCategory,
    DailyWindow,
    DecisionOption,
    DecisionScenario,
    FinancialState,
    FixedCommitment,
    PKT_TZ,
    StudentProfile,
    VerificationStatus,
)
from services.gemini_service import (
    AIProposalOption,
    ExtractedSituation,
    ExtractedTask,
    GeminiService,
    ProposalBatch,
    RevisionBatch,
)
from ui.dashboard import build_kpi_summary
from ui.styles import CUSTOM_CSS


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _hostel_profile() -> StudentProfile:
    return {p.id: p for p in load_demo_profiles()}["profile_lahore_hostel"]


def test_deadline_slack_excludes_pre_completion_skipped_sliver_exact_movie_repro() -> None:
    """Reproduces the exact production 239m (3h 59m) vs 210m (3h 30m) slack case.

    At 12:46 PKT on Bilal's hostel profile (Lunch 13:00-13:45, Break 17:30-18:00, min_chunk 30m):
    - 12:46-13:00 (14m) and 13:45-14:00 (15m) are skipped pre-movie slivers (< 30m -> 29m total).
    - Movie runs 14:00-16:00; Assignment runs 16:00-17:30 + 18:00-19:30 (finishes 7:30 PM).
    Previously, _free_minutes_before summed those 29m pre-start slivers into deadline slack
    (29 + 210 = 239m / 3h 59m). Deadline slack must strictly equal the post-completion buffer
    [19:30, 23:00] = 210m (3h 30m), while Available Free Time remains 239m (3h 59m).
    """
    ref = _pkt(2026, 12, 20, 12, 46)
    deadline_11pm = _pkt(2026, 12, 20, 23, 0)
    assert deadline_11pm.hour == 23 and deadline_11pm.minute == 0 and deadline_11pm.second == 0

    scenario = DecisionScenario(
        id="sc_movie_repro",
        title="Movie vs Programming Assignment",
        reference_time=ref,
        profile=_hostel_profile(),  # Evening Decompression Break 17:30-18:00, min_chunk 30m
        financial_state=FinancialState(
            current_balance_pkr=2500,
            days_until_allowance=5,
            essential_daily_expense_pkr=400,  # 2000 essential -> 500 surplus
        ),
        tasks=[
            AcademicTask(
                id="task_prog",
                title="Programming Assignment",
                total_duration_minutes=180,
                deadline=deadline_11pm,
                mandatory=True,
                splittable=True,
                min_chunk_minutes=30,
            )
        ],
        options=[
            DecisionOption(
                id="opt_movie_6_9",
                title="Movie with Friends (6 PM - 9 PM)",
                cost_pkr=900,
                duration_minutes=180,
                start_time=_pkt(2026, 12, 20, 18, 0),
                end_time=_pkt(2026, 12, 20, 21, 0),
            ),
            DecisionOption(
                id="opt_matinee_2_4",
                title="Matinee Movie (2 PM - 4 PM)",
                cost_pkr=400,
                duration_minutes=120,
                start_time=_pkt(2026, 12, 20, 14, 0),
                end_time=_pkt(2026, 12, 20, 16, 0),
            ),
            DecisionOption(
                id="opt_postpone",
                title="Postpone Movie",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
            ),
        ],
    )

    matinee_ev = evaluate_option(scenario, scenario.options[1], verify=True)
    assert matinee_ev.verification.status == VerificationStatus.VERIFIED
    assert matinee_ev.financial_forecast.surplus_pkr == 100

    outcome = matinee_ev.task_outcomes[0]
    assert outcome.completion_time == _pkt(2026, 12, 20, 19, 30)
    assert outcome.slack_minutes == 210  # 19:30 -> 23:00 = exactly 210m (3h 30m)
    assert matinee_ev.remaining_free_minutes == 239  # 29m (13:31-14:00) + 210m (19:30-23:00)

    # Full UI dashboard KPI consistency
    agent_res = run_structured_scenario_agent(scenario, python_only=True)
    assert agent_res.recommendation is not None
    assert agent_res.recommendation.recommended_option_id == "opt_matinee_2_4"
    kpis = build_kpi_summary(agent_res)
    assert kpis["slack_value"] == "3h 30m"
    assert kpis["free_time_value"] == "3h 59m"
    assert kpis["balance_value"] == "+Rs. 100"
    assert "210 min minimum slack" in agent_res.recommendation.explanation


def test_non_splittable_task_finishing_on_deadline_has_zero_slack() -> None:
    profile = StudentProfile(
        id="p_ns",
        name="Test Student",
        city="Lahore",
        student_type="hostel_student",
        monthly_allowance_pkr=15000,
        default_daily_essential_pkr=500,
        protected_windows=[],
    )
    scenario = DecisionScenario(
        id="sc_ns_slack",
        title="Non-Splittable Exact Finish",
        reference_time=_pkt(2026, 12, 20, 6, 0),
        profile=profile,
        financial_state=FinancialState(
            current_balance_pkr=2000,
            days_until_allowance=2,
            essential_daily_expense_pkr=500,
        ),
        fixed_commitments=[
            FixedCommitment(
                id="c_class",
                title="Morning Quiz",
                category=CommitmentCategory.CLASS,
                start_time=_pkt(2026, 12, 20, 7, 0),
                end_time=_pkt(2026, 12, 20, 8, 0),
            )
        ],
        tasks=[
            AcademicTask(
                id="t_mock",
                title="90-Min Mock Exam",
                total_duration_minutes=90,
                deadline=_pkt(2026, 12, 20, 9, 30),
                splittable=False,
            )
        ],
        options=[DecisionOption(id="opt_focus", title="Focus", is_postponement=True)],
    )
    ev = evaluate_option(scenario, scenario.options[0], verify=True)
    assert ev.verification.status == VerificationStatus.VERIFIED
    # Task skipped 06:00-07:00 (60m) and ran 08:00-09:30 -> 0m slack before 09:30 deadline!
    assert ev.task_outcomes[0].completion_time == _pkt(2026, 12, 20, 9, 30)
    assert ev.task_outcomes[0].slack_minutes == 0
    assert ev.remaining_free_minutes == 60


def test_user_intent_coordination_caveats_ai_and_deterministic_safeguard() -> None:
    ref = _pkt(2026, 12, 20, 13, 31)
    extraction = ExtractedSituation(
        decision_summary="Movie with friends (6-9 PM, Rs. 900) vs 3h programming assignment due 11 PM",
        tasks=[
            ExtractedTask(
                title="Programming Assignment",
                remaining_minutes=180,
                deadline_iso="2026-12-20T23:00:00+05:00",
                deadline_text="tonight at 11 PM",
                mandatory=True,
                splittable=True,
            )
        ],
        available_balance_pkr=2500,
        days_until_allowance=5,
        essential_daily_expense_pkr=400,
        proposed_activity_title="Movie with friends",
        proposed_activity_cost_pkr=900,
        proposed_activity_duration_minutes=180,
        proposed_activity_start_iso="2026-12-20T18:00:00+05:00",
        proposed_activity_end_iso="2026-12-20T21:00:00+05:00",
        preferences=["Wants to attend with friends without missing 11 PM deadline"],
        social_or_external_context="Group movie invitation with friends from 6 PM to 9 PM",
        flexibility_notes=["Hard constraint: 11 PM deadline", "Social timing involves friends"],
    )

    # Proposal batch where opt_matinee shifts outside 6-9 PM WITHOUT setting requires_coordination,
    # while still keeping estimated_cost_assumption=True -> deterministic safeguard MUST add caveat!
    proposals = ProposalBatch(
        proposals=[
            AIProposalOption(
                id="opt_orig_movie",
                title="Movie with Friends (6-9 PM)",
                category="original_request",
                actionable_summary="Attend the 6 PM-9 PM movie costing Rs. 900.",
                cost_pkr=900,
                duration_minutes=180,
                start_iso="2026-12-20T18:00:00+05:00",
                end_iso="2026-12-20T21:00:00+05:00",
                justification="Original invitation.",
            ),
            AIProposalOption(
                id="opt_matinee",
                title="Earlier Matinee Show (2-4 PM)",
                category="balanced_compromise",
                actionable_summary="Watch an earlier 2 PM-4 PM show for Rs. 400.",
                cost_pkr=400,
                duration_minutes=120,
                start_iso="2026-12-20T14:00:00+05:00",
                end_iso="2026-12-20T16:00:00+05:00",
                requires_coordination=False,  # intentionally omitted by model!
                coordination_note="",
                estimated_cost_assumption=True,
                justification="Fits Rs. 500 surplus and leaves evening study time.",
            ),
            AIProposalOption(
                id="opt_postpone",
                title="Skip Movie Tonight",
                category="conservative_alternative",
                actionable_summary="Focus on assignment and hang out after allowance.",
                cost_pkr=0,
                duration_minutes=0,
                is_postponement=True,
                justification="Preserves Rs. 500 surplus.",
            ),
        ]
    )

    scripted = [extraction.model_dump_json(), proposals.model_dump_json()]
    seen_prompts: list[str] = []

    class _SpyModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            seen_prompts.append(contents)
            return SimpleNamespace(text=scripted.pop(0))

    svc = GeminiService(
        api_key="synthetic-test-key",
        client_factory=lambda key, timeout_ms: SimpleNamespace(models=_SpyModels()),
    )
    res = run_decision_agent(
        user_text="Movie vs programming assignment",
        selected_profile=_hostel_profile(),
        reference_time=ref,
        gemini_service=svc,
    )
    assert res.status == AgentStatus.COMPLETED
    assert res.metrics.actual_api_requests == 2
    # Stage C prompt includes the extracted social/external context
    assert "Group movie invitation with friends" in seen_prompts[1]
    # Deterministic safeguard caught the shift outside 6-9 PM AND surfaced estimated cost!
    caveats = res.option_caveats.get("opt_matinee", [])
    assert any("outside your requested" in c.lower() for c in caveats)
    assert any("estimated price" in c.lower() for c in caveats)
    # Original Rs. 900 movie rejected for Rs. 400 financial shortfall
    assert res.decision_result is not None
    evals = {ev.option.id: ev for ev in res.decision_result.option_evaluations}
    assert evals["opt_orig_movie"].financial_forecast.shortfall_pkr == 400
    assert evals["opt_orig_movie"].verification.status == VerificationStatus.REJECTED


def test_updated_ai_schemas_still_convert_for_google_genai_offline() -> None:
    for cls in (ExtractedSituation, ProposalBatch, RevisionBatch):
        schema = _transformers.t_schema(None, cls)
        assert schema is not None


def test_textarea_css_scopes_input_instructions_cleanly() -> None:
    assert '[data-testid="stTextArea"] [data-testid="InputInstructions"]' in CUSTOM_CSS
    assert "position: static !important;" in CUSTOM_CSS
    assert '[data-testid="stTextArea"] textarea' in CUSTOM_CSS


def test_rejected_option_card_html_has_no_blank_line_markdown_escape() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    dinner_btn = next(b for b in at.button if "Dinner vs Deadlines" in b.label)
    dinner_btn.click().run()
    assert not at.exception

    reason_blocks = [
        m.value
        for m in at.markdown
        if '<div class="ub-opt-card' in (m.value or "")
        and "ub-opt-reason" in (m.value or "")
    ]
    assert reason_blocks, "Expected at least one rejected option card on Dinner vs Deadlines"
    for html in reason_blocks:
        # Must not contain blank-line + 4-space indentation that CommonMark turns into a code block
        assert "\n\n    " not in html
        assert '<div class="ub-opt-reason">' in html
