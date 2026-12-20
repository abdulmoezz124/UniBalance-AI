"""Tests for demo student profiles, relative-date demo scenarios, and architecture rules."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from core.engine import (
    compare_options,
    load_demo_profiles,
    load_demo_scenarios,
    replan_after_disruption,
)
from core.schemas import PKT_TZ, VerificationStatus


def test_demo_profiles_load_and_validate() -> None:
    profiles = load_demo_profiles()
    assert len(profiles) == 3
    student_types = {p.student_type for p in profiles}
    assert student_types == {"hostel_student", "day_scholar", "freelancer_student"}
    assert any(p.city == "Lahore" and p.student_type == "hostel_student" for p in profiles)


def test_demo_scenarios_resolve_on_arbitrary_dates() -> None:
    june_ref = datetime(2026, 6, 15, 11, 0, tzinfo=PKT_TZ)
    dec_ref = datetime(2026, 12, 20, 9, 30, tzinfo=PKT_TZ)

    june_scenarios = load_demo_scenarios(reference_time=june_ref)
    dec_scenarios = load_demo_scenarios(reference_time=dec_ref)

    assert len(june_scenarios) == 3
    assert len(dec_scenarios) == 3
    assert all(sc.reference_time.date() == june_ref.date() for sc in june_scenarios)
    assert all(sc.reference_time.date() == dec_ref.date() for sc in dec_scenarios)


def test_scenario_a_dinner_vs_deadlines_outcomes() -> None:
    fixed_ref = datetime(2026, 12, 20, 12, 0, tzinfo=PKT_TZ)
    scenarios = {s.id: s for s in load_demo_scenarios(reference_time=fixed_ref)}
    sc_a = scenarios["scenario_a_dinner_vs_deadlines"]

    result = compare_options(sc_a)
    assert result.has_feasible_option is True
    assert result.recommended_option_id == "opt_postpone_dinner"

    evals = {ev.option.id: ev for ev in result.option_evaluations}

    # Full dinner: Rs. 300 shortfall & academic deadline violation -> REJECTED
    full = evals["opt_full_dinner"]
    assert full.financial_forecast.shortfall_pkr == 300
    assert full.financial_forecast.projected_remaining_balance_pkr == -300
    assert full.financial_feasible is False
    assert full.academic_feasible is False
    assert full.verification.status == VerificationStatus.REJECTED

    # Cheaper shorter dinner (Rs. 400): Rs. 100 surplus & academically feasible -> VERIFIED
    short = evals["opt_short_dinner"]
    assert short.financial_forecast.surplus_pkr == 100
    assert short.financial_forecast.projected_remaining_balance_pkr == 100
    assert short.financial_feasible is True
    assert short.academic_feasible is True
    assert short.verification.status == VerificationStatus.VERIFIED

    # Postponement (Rs. 0): Rs. 500 surplus & academically feasible -> VERIFIED
    postpone = evals["opt_postpone_dinner"]
    assert postpone.financial_forecast.surplus_pkr == 500
    assert postpone.financial_forecast.projected_remaining_balance_pkr == 500
    assert postpone.financial_feasible is True
    assert postpone.academic_feasible is True
    assert postpone.verification.status == VerificationStatus.VERIFIED


def test_scenario_b_lost_three_hours_and_further_disruption() -> None:
    fixed_ref = datetime(2026, 12, 20, 12, 0, tzinfo=PKT_TZ)
    scenarios = {s.id: s for s in load_demo_scenarios(reference_time=fixed_ref)}
    sc_b = scenarios["scenario_b_lost_three_hours"]

    result = compare_options(sc_b)
    assert result.has_feasible_option is True
    evals = {ev.option.id: ev for ev in result.option_evaluations}

    # 90-min society meetup breaks next-morning deadline -> REJECTED
    assert evals["opt_society_meetup"].academic_feasible is False
    assert evals["opt_society_meetup"].verification.status == VerificationStatus.REJECTED

    # 30-min check-in and full recovery both verified feasible
    assert evals["opt_brief_checkin"].verification.status == VerificationStatus.VERIFIED
    assert evals["opt_recovery_focus"].verification.status == VerificationStatus.VERIFIED
    assert result.recommended_option_id == "opt_recovery_focus"

    # Simulate an additional 3-hour loss from 17:00 -> 20:00 (only 150 min left for 180 min task)
    severe = replan_after_disruption(
        sc_b, lost_minutes=180, disruption_reason="Additional 3-hour outage"
    )
    assert severe.has_feasible_option is False
    assert severe.recommended_option_id is None


def test_scenario_c_purchase_vs_financial_survival() -> None:
    fixed_ref = datetime(2026, 12, 20, 12, 0, tzinfo=PKT_TZ)
    scenarios = {s.id: s for s in load_demo_scenarios(reference_time=fixed_ref)}
    sc_c = scenarios["scenario_c_purchase_vs_survival"]

    result = compare_options(sc_c)
    assert result.has_feasible_option is True
    assert result.recommended_option_id == "opt_postpone_purchase"

    evals = {ev.option.id: ev for ev in result.option_evaluations}

    # Premium headphones (Rs. 5,500): Rs. 3,000 shortfall -> REJECTED
    premium = evals["opt_premium_headphones"]
    assert premium.financial_forecast.shortfall_pkr == 3000
    assert premium.financial_feasible is False
    assert premium.verification.status == VerificationStatus.REJECTED

    # Budget earphones (Rs. 1,800): Rs. 700 surplus -> VERIFIED
    budget = evals["opt_budget_earphones"]
    assert budget.financial_forecast.surplus_pkr == 700
    assert budget.financial_feasible is True
    assert budget.verification.status == VerificationStatus.VERIFIED

    # Postpone purchase (Rs. 0): Rs. 2,500 surplus -> VERIFIED
    postpone = evals["opt_postpone_purchase"]
    assert postpone.financial_forecast.surplus_pkr == 2500
    assert postpone.financial_feasible is True
    assert postpone.verification.status == VerificationStatus.VERIFIED


def test_no_streamlit_or_genai_imports_inside_core() -> None:
    core_dir = Path(__file__).resolve().parent.parent / "core"
    for py_file in core_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "import streamlit" not in content, f"Streamlit import found in {py_file.name}"
        assert "from streamlit" not in content, f"Streamlit import found in {py_file.name}"
        assert "google.genai" not in content, f"Gemini import found in {py_file.name}"
