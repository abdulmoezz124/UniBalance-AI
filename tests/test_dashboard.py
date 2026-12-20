"""Phase 6 regression tests for dashboard transformations, zero-API edits, recovery, and AppTest."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

from core.agent import (
    AgentDecisionResult,
    AgentStatus,
    OptionSource,
    apply_recovery_replan,
    recalculate_decision_with_assumptions,
    run_structured_scenario_agent,
)
from core.engine import load_demo_profiles, load_demo_scenarios
from core.schemas import (
    Assumption,
    AssumptionSource,
    DecisionOption,
    DecisionScenario,
    FinancialState,
    PKT_TZ,
    VerificationStatus,
)
from ui.dashboard import (
    KEY_BASE_AGENT_RESULT,
    KEY_SCHEDULE_SELECTED_OPTION,
    build_daily_balance_projection,
    build_financial_comparison_rows,
    build_kpi_summary,
    build_recovery_comparison,
    build_schedule_timeline_rows,
    collect_changed_assumptions,
    format_audit_entry_human,
    resolve_schedule_selection,
    sync_schedule_selection_to_recommended,
)
from ui.styles import escape_text, format_days, format_minutes, format_pkr
from ui.voice_input import (
    KEY_ACTIVE_DEMO_ID,
    KEY_ACTIVE_DEMO_PROFILE_ID,
    KEY_ACTIVE_PROFILE_ID,
    KEY_AGENT_RESULT,
    KEY_DECISION_TEXT,
    KEY_SELECTED_PROFILE_ID,
    activate_demo_scenario,
    clear_input_state,
    handle_profile_change,
    init_input_state,
    return_to_home,
)


def _fixed_ref() -> datetime:
    return datetime(2026, 12, 20, 16, 0, tzinfo=PKT_TZ)


def test_human_formatters_and_html_escaping() -> None:
    assert format_pkr(3000) == "Rs. 3,000"
    assert format_pkr(500, signed=True) == "+Rs. 500"
    assert format_pkr(-300, signed=True) == "-Rs. 300"
    assert format_pkr(None) == "Not provided"

    assert format_minutes(150) == "2h 30m"
    assert format_minutes(60) == "1h"
    assert format_minutes(45) == "45m"
    assert format_minutes(-30) == "-30m"

    assert format_days(5) == "5 days"
    assert format_days(1) == "1 day"
    assert format_days(None, zero_expense=True) == "Unlimited"

    # Untrusted user/AI HTML must always be escaped
    assert "&lt;script&gt;" in escape_text("<script>alert(1)</script>")


def test_demo_scenario_selection_and_data_transformations() -> None:
    scenarios = load_demo_scenarios(reference_time=_fixed_ref())
    assert len(scenarios) == 3

    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id=scenarios[0].profile.id)

    # Activate Scenario A (Dinner vs Deadlines) with 0 AI calls
    res_a = activate_demo_scenario(state, scenarios[0])
    assert res_a.metrics.logical_gemini_calls == 0
    assert res_a.metrics.actual_api_requests == 0
    assert res_a.metrics.python_only_mode is True
    assert state[KEY_ACTIVE_DEMO_ID] == "scenario_a_dinner_vs_deadlines"
    assert state[KEY_AGENT_RESULT] is res_a
    assert state[KEY_BASE_AGENT_RESULT] is res_a

    # Preset options are explicitly labeled as SCENARIO_PRESET (never disguised as AI)
    assert all(
        src == OptionSource.SCENARIO_PRESET for src in res_a.option_sources.values()
    )

    # KPI summary & Plotly transformations
    kpis = build_kpi_summary(res_a)
    assert kpis["balance_value"] == "+Rs. 100"
    assert kpis["runway_value"] == "5 days"

    assert res_a.decision_result is not None
    assert res_a.scenario is not None
    rec_ev = next(
        ev
        for ev in res_a.decision_result.option_evaluations
        if ev.option.id == res_a.recommendation.recommended_option_id
    )
    timeline_rows = build_schedule_timeline_rows(rec_ev)
    assert len(timeline_rows) > 0
    # Wall-clock PKT timestamps (no timezone offset suffix that browsers shift)
    assert "+" not in timeline_rows[0]["Start"]

    fin_rows = build_financial_comparison_rows(res_a.decision_result.option_evaluations)
    assert len(fin_rows) == 3
    assert any(r["ProjectedBalancePKR"] == -300 for r in fin_rows)

    proj_rows = build_daily_balance_projection(res_a.scenario, rec_ev)
    assert len(proj_rows) == 6  # Day 0 through Day 5
    assert proj_rows[-1]["BalancePKR"] == 100

    audit_items = [format_audit_entry_human(e) for e in res_a.audit_log]
    assert len(audit_items) >= 4
    assert all(item["title"] and item["summary"] for item in audit_items)


def test_original_activity_cost_and_duration_editing_zero_ai_calls() -> None:
    scenarios = {s.id: s for s in load_demo_scenarios(reference_time=_fixed_ref())}
    sc_a = scenarios["scenario_a_dinner_vs_deadlines"]

    initial = run_structured_scenario_agent(sc_a, python_only=True)
    assert initial.metrics.actual_api_requests == 0

    # Verify original activity cost and duration are exposed as editable assumptions
    asm_by_key = {a.key: a for a in initial.assumptions}
    assert "option.opt_full_dinner.cost_pkr" in asm_by_key
    assert "option.opt_full_dinner.duration_minutes" in asm_by_key
    assert asm_by_key["option.opt_full_dinner.cost_pkr"].value == 800
    assert asm_by_key["option.opt_full_dinner.duration_minutes"].value == 180

    # User corrects misinterpreted original activity cost (800 -> 350) and duration (180 -> 60)
    recalc = recalculate_decision_with_assumptions(
        initial,
        [
            asm_by_key["option.opt_full_dinner.cost_pkr"].model_copy(
                update={"value": 350, "source": AssumptionSource.USER}
            ),
            asm_by_key["option.opt_full_dinner.duration_minutes"].model_copy(
                update={"value": 60, "source": AssumptionSource.USER}
            ),
        ],
    )
    assert recalc.metrics.logical_gemini_calls == 0
    assert recalc.metrics.actual_api_requests == 0
    assert recalc.decision_result is not None

    evals = {ev.option.id: ev for ev in recalc.decision_result.option_evaluations}
    assert evals["opt_full_dinner"].option.cost_pkr == 350
    assert evals["opt_full_dinner"].option.duration_minutes == 60
    assert evals["opt_full_dinner"].financial_forecast.surplus_pkr == 150
    assert evals["opt_full_dinner"].verification.status == VerificationStatus.VERIFIED
    # Audit history preserved + local recalculation appended
    assert len(recalc.audit_log) == len(initial.audit_log) + 1
    assert recalc.audit_log[-1].stage == "assumption_recalculation"


def test_deadline_editing_changes_demo_feasibility_with_zero_ai_calls() -> None:
    scenarios = {s.id: s for s in load_demo_scenarios(reference_time=_fixed_ref())}
    sc_a = scenarios["scenario_a_dinner_vs_deadlines"]
    initial = run_structured_scenario_agent(sc_a, python_only=True)

    asm_by_key = {a.key: a for a in initial.assumptions}
    os_dl_asm = asm_by_key["task.task_os_lab.deadline"]

    # Move OS Lab deadline earlier to 19:30 -> only 90m free before 19:30 for 180m task -> impossible
    recalc = recalculate_decision_with_assumptions(
        initial,
        [
            os_dl_asm.model_copy(
                update={
                    "value": "2026-12-20T19:30:00+05:00",
                    "source": AssumptionSource.USER,
                    "requires_confirmation": False,
                }
            )
        ],
    )
    assert recalc.metrics.actual_api_requests == 0
    assert recalc.status == AgentStatus.NO_FEASIBLE_SOLUTION
    assert recalc.recommendation is not None
    assert recalc.recommendation.recommended_option_id is None


def test_recovery_replan_without_double_counting_or_invented_work() -> None:
    scenarios = {s.id: s for s in load_demo_scenarios(reference_time=_fixed_ref())}
    sc_a = scenarios["scenario_a_dinner_vs_deadlines"]
    base = run_structured_scenario_agent(sc_a, python_only=True)

    # Apply disruption twice against `base` (simulating rerun / repeated click)
    rec_1 = apply_recovery_replan(base, lost_minutes=60, additional_expense_pkr=300)
    rec_2 = apply_recovery_replan(base, lost_minutes=60, additional_expense_pkr=300)

    # Zero Gemini calls & strictly identical (no double counting!)
    assert rec_1.metrics.actual_api_requests == 0
    assert rec_1.scenario is not None and rec_2.scenario is not None
    assert rec_1.scenario.reference_time == rec_2.scenario.reference_time
    assert (
        rec_1.scenario.financial_state.reserved_upcoming_payments_pkr
        == rec_2.scenario.financial_state.reserved_upcoming_payments_pkr
        == 300
    )
    # Completed work is NEVER invented
    assert all(t.completed_minutes == 0 for t in rec_1.scenario.tasks)

    # Shorter Rs. 400 dinner becomes infeasible (Rs. 3000 - 2500 - 300 - 400 = -Rs. 200)
    comp = build_recovery_comparison(base, rec_1)
    assert comp["recommendation_changed"] is True
    assert any(item["option_id"] == "opt_short_dinner" for item in comp["newly_infeasible"])
    assert rec_1.recommendation is not None
    assert rec_1.recommendation.recommended_option_id == "opt_postpone_dinner"


def test_needs_input_empty_schedule_and_profile_switch_clears_stale_results() -> None:
    # 1. NEEDS_INPUT KPI summary handles missing data gracefully
    needs_res = AgentDecisionResult(
        status=AgentStatus.NEEDS_INPUT,
        missing_information=["current available balance (PKR)"],
        clarifying_questions=["How much money do you have available?"],
    )
    kpis = build_kpi_summary(needs_res)
    assert kpis["balance_value"] == "Not available"

    # 2. Empty schedule handling (zero tasks, zero commitments, zero protected windows)
    empty_profile = load_demo_profiles()[0].model_copy(update={"protected_windows": []})
    empty_scenario = DecisionScenario(
        id="sc_empty",
        title="Empty Schedule Scenario",
        reference_time=_fixed_ref(),
        profile=empty_profile,
        financial_state=FinancialState(
            current_balance_pkr=1000,
            days_until_allowance=0,
            essential_daily_expense_pkr=0,
        ),
        tasks=[],
        fixed_commitments=[],
        options=[DecisionOption(id="opt_zero", title="Do Nothing", is_postponement=True)],
    )
    empty_res = run_structured_scenario_agent(empty_scenario, python_only=True)
    assert empty_res.decision_result is not None
    rows = build_schedule_timeline_rows(empty_res.decision_result.option_evaluations[0])
    assert rows == []

    # 3. Switching profiles clears stale results while preserving typed text (0 AI calls)
    state: dict[str, Any] = {}
    profiles = load_demo_profiles()
    init_input_state(state, default_profile_id=profiles[0].id)
    state[KEY_DECISION_TEXT] = "My draft question"
    scenarios = load_demo_scenarios(reference_time=_fixed_ref())
    activate_demo_scenario(state, scenarios[0])
    assert state[KEY_AGENT_RESULT] is not None

    cleared = handle_profile_change(state, profiles[1].id)
    assert cleared is True
    assert state[KEY_AGENT_RESULT] is None
    assert state[KEY_BASE_AGENT_RESULT] is None
    assert state[KEY_DECISION_TEXT] == "My draft question"


def test_streamlit_apptest_homepage_demo_and_back_navigation() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Initial homepage shows heading, guidance, sample student names on cards, and 3 demo buttons
    all_md = "\n".join(m.value for m in at.markdown)
    assert "What decision are you facing?" in all_md
    assert "Describe your decision, budget, deadlines and available time." in all_md
    assert "Bilal Ahmed" in all_md
    assert "Ayesha Tariq" in all_md
    assert "Hamza Raza" in all_md

    # User selects custom profile (Hamza Raza) and types a draft note before opening a demo
    at.selectbox[0].select("profile_freelancer").run()
    at.text_area[0].set_value("My custom draft decision").run()
    assert at.session_state[KEY_SELECTED_PROFILE_ID] == "profile_freelancer"

    # Click one-click Dinner vs Deadlines demo (Bilal Ahmed) -> 0 AI calls, custom profile untouched!
    demo_btn = next(b for b in at.button if "Explore Dinner vs Deadlines" in b.label)
    demo_btn.click().run()
    assert not at.exception
    result = at.session_state[KEY_AGENT_RESULT]
    assert result is not None
    assert result.metrics.actual_api_requests == 0
    assert result.recommendation is not None
    assert result.recommendation.recommended_option_id == "opt_short_dinner"
    assert at.session_state[KEY_ACTIVE_DEMO_PROFILE_ID] == "profile_lahore_hostel"
    assert at.session_state[KEY_ACTIVE_PROFILE_ID] == "profile_freelancer"
    assert any("Demo Student · Read-only" in m.value for m in at.markdown)

    # Click Back to Home -> returns to home preserving custom profile AND draft text (0 AI calls)
    back_btn = next(b for b in at.button if b.label == "← Back to Home")
    back_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_AGENT_RESULT] is None
    assert at.session_state[KEY_ACTIVE_DEMO_ID] is None
    assert at.session_state[KEY_SELECTED_PROFILE_ID] == "profile_freelancer"
    assert at.session_state[KEY_DECISION_TEXT] == "My custom draft decision"

    # Open Lost Three Hours demo, then click New Decision -> clears text and starts fresh
    demo_b = next(b for b in at.button if "Explore Lost Three Hours" in b.label)
    demo_b.click().run()
    assert not at.exception
    assert at.session_state[KEY_ACTIVE_DEMO_PROFILE_ID] == "profile_day_scholar"
    new_btn = next(b for b in at.button if b.label == "New Decision")
    new_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_AGENT_RESULT] is None
    assert at.session_state[KEY_DECISION_TEXT] == ""
    assert at.session_state[KEY_SELECTED_PROFILE_ID] == "profile_freelancer"


def test_demo_activation_preserves_custom_profile_across_all_three_demos() -> None:
    scenarios = load_demo_scenarios(reference_time=_fixed_ref())
    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id="profile_freelancer")
    state[KEY_DECISION_TEXT] = "Keep my custom text"

    for sc in scenarios:
        res = activate_demo_scenario(state, sc)
        assert res.metrics.actual_api_requests == 0
        assert state[KEY_ACTIVE_DEMO_PROFILE_ID] == sc.profile.id
        assert state[KEY_SELECTED_PROFILE_ID] == "profile_freelancer"

        return_to_home(state)
        assert state[KEY_AGENT_RESULT] is None
        assert state[KEY_ACTIVE_DEMO_PROFILE_ID] is None
        assert state[KEY_SELECTED_PROFILE_ID] == "profile_freelancer"
        assert state[KEY_DECISION_TEXT] == "Keep my custom text"

    clear_input_state(state)
    assert state[KEY_DECISION_TEXT] == ""
    assert state[KEY_SELECTED_PROFILE_ID] == "profile_freelancer"


def test_schedule_selection_sync_manual_override_and_recovery_restore() -> None:
    scenarios = {s.id: s for s in load_demo_scenarios(reference_time=_fixed_ref())}
    sc_a = scenarios["scenario_a_dinner_vs_deadlines"]

    state: dict[str, Any] = {}
    init_input_state(state, default_profile_id=sc_a.profile.id)

    # 1. Demo load defaults My Schedule to recommended option (opt_short_dinner)
    base_res = activate_demo_scenario(state, sc_a)
    assert base_res.recommendation is not None
    assert base_res.recommendation.recommended_option_id == "opt_short_dinner"
    selected, is_manual_other = resolve_schedule_selection(state, base_res)
    assert selected == "opt_short_dinner"
    assert is_manual_other is False

    # 2. User manually selects another option -> preserved across unrelated reruns
    state[KEY_SCHEDULE_SELECTED_OPTION] = "opt_full_dinner"
    selected_manual, is_manual_other = resolve_schedule_selection(state, base_res)
    assert selected_manual == "opt_full_dinner"
    assert is_manual_other is True

    # 3. 3-hour disruption changes recommendation to opt_postpone_dinner -> schedule syncs!
    recovered = apply_recovery_replan(base_res, lost_minutes=180, additional_expense_pkr=0)
    assert recovered.recommendation is not None
    assert recovered.recommendation.recommended_option_id == "opt_postpone_dinner"
    sync_schedule_selection_to_recommended(state, recovered)
    selected_after, is_manual_after = resolve_schedule_selection(state, recovered)
    assert selected_after == "opt_postpone_dinner"
    assert is_manual_after is False

    # 4. Return to original plan -> schedule syncs back to opt_short_dinner
    sync_schedule_selection_to_recommended(state, base_res)
    selected_restored, _ = resolve_schedule_selection(state, base_res)
    assert selected_restored == "opt_short_dinner"

    # 5. Result with no feasible recommendation safely falls back to first available option
    impossible = apply_recovery_replan(base_res, lost_minutes=360, additional_expense_pkr=0)
    assert impossible.recommendation is not None
    assert impossible.recommendation.recommended_option_id is None
    sync_schedule_selection_to_recommended(state, impossible)
    sel_imp, manual_imp = resolve_schedule_selection(state, impossible)
    assert sel_imp == "opt_full_dinner"
    assert manual_imp is False


def test_audit_counts_only_actually_changed_assumptions() -> None:
    scenarios = {s.id: s for s in load_demo_scenarios(reference_time=_fixed_ref())}
    sc_a = scenarios["scenario_a_dinner_vs_deadlines"]
    initial = run_structured_scenario_agent(sc_a, python_only=True)
    assert len(initial.assumptions) >= 6

    # Simulate form submission where ONLY 1 assumption (current_balance_pkr) changed
    draft_edits = [
        (asm, 3500 if asm.key == "financial.current_balance_pkr" else asm.value)
        for asm in initial.assumptions
    ]
    changed_only = collect_changed_assumptions(draft_edits)
    assert len(changed_only) == 1
    assert changed_only[0].key == "financial.current_balance_pkr"

    # Even if ALL assumptions are passed to recalculate_decision_with_assumptions,
    # the audit entry must count ONLY the 1 assumption that actually changed (0 AI calls)
    all_passed = [
        asm.model_copy(update={"value": 3500})
        if asm.key == "financial.current_balance_pkr"
        else asm
        for asm in initial.assumptions
    ]
    recalc = recalculate_decision_with_assumptions(initial, all_passed)
    assert recalc.metrics.actual_api_requests == 0
    last_entry = recalc.audit_log[-1]
    assert last_entry.stage == "assumption_recalculation"
    assert last_entry.details["edited_count"] == 1
    assert last_entry.details["edited_keys"] == ["financial.current_balance_pkr"]
    assert "with 1 edited assumption(s)" in last_entry.summary


def test_apptest_recovery_updates_schedule_and_restores() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Load Dinner vs Deadlines
    demo_btn = next(b for b in at.button if "Explore Dinner vs Deadlines" in b.label)
    demo_btn.click().run()
    assert not at.exception
    assert at.session_state[KEY_SCHEDULE_SELECTED_OPTION] == "opt_short_dinner"

    # Apply 3-hour disruption via recovery inputs & click Replan Now
    hrs_input = next(n for n in at.number_input if n.key == "ub_rec_input_hours")
    hrs_input.set_value(3).run()
    replan_btn = next(b for b in at.button if b.label == "Replan Now")
    replan_btn.click().run()
    assert not at.exception
    res_after = at.session_state[KEY_AGENT_RESULT]
    assert res_after.metrics.actual_api_requests == 0
    assert res_after.recommendation.recommended_option_id == "opt_postpone_dinner"
    assert at.session_state[KEY_SCHEDULE_SELECTED_OPTION] == "opt_postpone_dinner"

    # Click Return to Original Plan -> restores recommendation AND schedule selector
    restore_btn = next(b for b in at.button if b.label == "Return to Original Plan")
    restore_btn.click().run()
    assert not at.exception
    res_restored = at.session_state[KEY_AGENT_RESULT]
    assert res_restored.recommendation.recommended_option_id == "opt_short_dinner"
    assert at.session_state[KEY_SCHEDULE_SELECTED_OPTION] == "opt_short_dinner"

