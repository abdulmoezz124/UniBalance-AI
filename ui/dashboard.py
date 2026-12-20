"""Executive decision dashboard components and pure data transformers for UniBalance AI.

All data-transformation helpers are pure Python (no Streamlit runtime dependency)
so they are directly unit-testable. Every rendered dynamic string inside custom
HTML blocks is escaped via `escape_text`.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import date, datetime, time as dt_time, timedelta
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from core.agent import (
    AgentDecisionResult,
    AgentStatus,
    OptionSource,
    ResultOutcomeCategory,
    apply_recovery_replan,
    classify_agent_outcome,
    recalculate_decision_with_assumptions,
    run_manual_fallback_plan,
)
from core.profiles import (
    CUSTOM_PROFILE_ID,
    PersonalProfileData,
    evaluate_custom_profile_baseline,
    make_stable_slug,
)
from core.schemas import (
    AcademicTask,
    Assumption,
    AssumptionSource,
    AuditEntry,
    BlockType,
    DecisionScenario,
    OptionEvaluation,
    PKT_TZ,
    StudentProfile,
    VerificationStatus,
)
from ui.styles import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_NAVY,
    COLOR_RED,
    COLOR_TEAL,
    escape_text,
    format_days,
    format_minutes,
    format_pkt_datetime,
    format_pkr,
    friendly_assumption_source,
    friendly_option_source,
    status_badge_html,
    verification_tone,
)

# Dashboard-specific session keys
KEY_BASE_AGENT_RESULT = "ub_base_agent_result"
KEY_INITIAL_AGENT_RESULT = "ub_initial_agent_result"
KEY_LOCAL_RECALC_BANNER = "ub_local_recalc_banner"
KEY_RECOVERY_ACTIVE = "ub_recovery_active"
KEY_RECOVERY_LOST_MIN = "ub_recovery_lost_min"
KEY_RECOVERY_EXTRA_PKR = "ub_recovery_extra_pkr"
KEY_ASSUMPTION_FORM_VERSION = "ub_assumption_form_version"
KEY_SCHEDULE_SELECTED_OPTION = "ub_schedule_selected_option"
KEY_SCHEDULE_PENDING_OPTION = "ub_schedule_pending_option"
KEY_MANUAL_FALLBACK_TASKS = "ub_manual_fallback_tasks"
KEY_MANUAL_FALLBACK_INIT_SIG = "ub_manual_fallback_init_sig"
KEY_MANUAL_TASK_ADDER_VERSION = "ub_manual_task_adder_version"

_BLOCK_CATEGORY_LABELS: dict[BlockType, str] = {
    BlockType.ACADEMIC_TASK: "Academic Work",
    BlockType.DECISION_OPTION: "Selected Decision",
    BlockType.FIXED_COMMITMENT: "Fixed Commitment",
    BlockType.SLEEP: "Protected Sleep",
    BlockType.MEAL: "Protected Rest / Meal",
    BlockType.BREAK: "Protected Rest / Meal",
}

_BLOCK_CATEGORY_COLORS: dict[str, str] = {
    "Academic Work": "#0D9488",
    "Selected Decision": "#2563EB",
    "Fixed Commitment": "#475569",
    "Protected Sleep": "#6366F1",
    "Protected Rest / Meal": "#F59E0B",
}

_AUDIT_STAGE_TITLES: dict[str, str] = {
    "extraction": "AI Information Extraction",
    "python_baseline": "Python Baseline Calculation",
    "ai_proposals": "AI Alternative Generation",
    "verification": "Independent Constraint Verification",
    "ai_revision": "AI Plan Revision",
    "revision_verification": "Revised Plan Verification",
    "deterministic_fallback": "Python Deterministic Fallback",
    "manual_fallback": "Manual Planning Fallback (Local)",
    "final_recommendation": "Final Recommendation",
    "assumption_recalculation": "Local Assumption Recalculation",
    "recovery_replan": "Adaptive Recovery Replan",
}


# ---------------------------------------------------------------------------
# Pure, Unit-Testable Data Transformation Helpers
# ---------------------------------------------------------------------------


def default_schedule_option_id(result: Optional[AgentDecisionResult]) -> Optional[str]:
    """Return the recommended option ID for My Schedule, or first option if none is feasible."""
    if result is None or result.decision_result is None:
        return None
    evals = result.decision_result.option_evaluations
    if not evals:
        return None
    option_ids = [ev.option.id for ev in evals]
    rec_id = (
        result.recommendation.recommended_option_id
        if result.recommendation is not None
        else result.decision_result.recommended_option_id
    )
    if rec_id in option_ids:
        return rec_id
    return option_ids[0]


def sync_schedule_selection_to_recommended(
    state: MutableMapping[str, Any],
    result: Optional[AgentDecisionResult],
) -> Optional[str]:
    """Queue a reset of the My Schedule selector to the active result's recommended option.

    Uses a non-widget pending key so callers invoked after the selectbox renders
    (e.g., Edit Assumptions or Adaptive Recovery) never trigger Streamlit's
    widget-already-instantiated error before `st.rerun()`.
    """
    target_id = default_schedule_option_id(result)
    state[KEY_SCHEDULE_PENDING_OPTION] = target_id
    return target_id


def resolve_schedule_selection(
    state: MutableMapping[str, Any],
    result: AgentDecisionResult,
) -> tuple[Optional[str], bool]:
    """Return (selected_option_id, is_manual_non_recommended) without clobbering manual picks."""
    if result.decision_result is None or not result.decision_result.option_evaluations:
        return None, False
    option_ids = [ev.option.id for ev in result.decision_result.option_evaluations]
    rec_id = (
        result.recommendation.recommended_option_id
        if result.recommendation is not None
        else result.decision_result.recommended_option_id
    )
    if KEY_SCHEDULE_PENDING_OPTION in state:
        pending = state.pop(KEY_SCHEDULE_PENDING_OPTION)
        if pending in option_ids:
            state[KEY_SCHEDULE_SELECTED_OPTION] = pending
        else:
            state[KEY_SCHEDULE_SELECTED_OPTION] = default_schedule_option_id(result)

    current = state.get(KEY_SCHEDULE_SELECTED_OPTION)
    if current not in option_ids:
        current = default_schedule_option_id(result)
        state[KEY_SCHEDULE_SELECTED_OPTION] = current
    is_manual_other = (rec_id is not None) and (current != rec_id)
    return current, is_manual_other


def collect_changed_assumptions(
    draft_edits: list[tuple[Assumption, Any]],
) -> list[Assumption]:
    """Return ONLY assumptions whose value changed or whose confirmation flag was cleared."""
    changed_list: list[Assumption] = []
    for asm, new_val in draft_edits:
        value_changed = str(new_val) != str(asm.value)
        confirmed = bool(asm.requires_confirmation)
        if not value_changed and not confirmed:
            continue
        changed_list.append(
            asm.model_copy(
                update={
                    "value": new_val,
                    "source": AssumptionSource.USER if value_changed else asm.source,
                    "requires_confirmation": False,
                    "justification": (
                        f"Updated by user from {asm.value} to {new_val}."
                        if value_changed
                        else f"Confirmed by user ({asm.justification})"
                    ),
                }
            )
        )
    return changed_list


def get_focus_evaluation(result: AgentDecisionResult) -> Optional[OptionEvaluation]:
    """Return the recommended OptionEvaluation, or the first evaluated option if none."""
    if result.decision_result is None or not result.decision_result.option_evaluations:
        return None
    evals = result.decision_result.option_evaluations
    rec_id = (
        result.recommendation.recommended_option_id
        if result.recommendation is not None
        else result.decision_result.recommended_option_id
    )
    if rec_id:
        matched = next((ev for ev in evals if ev.option.id == rec_id), None)
        if matched is not None:
            return matched
    return evals[0]


def get_unconfirmed_assumptions(result: AgentDecisionResult) -> list[Assumption]:
    """Return assumptions marked as requiring user confirmation."""
    return [a for a in result.assumptions if a.requires_confirmation]


def build_kpi_summary(result: AgentDecisionResult) -> dict[str, Any]:
    """Extract the 4 executive KPI values and tones from an AgentDecisionResult."""
    ev = get_focus_evaluation(result)
    if ev is None:
        return {
            "balance_label": "Projected Balance",
            "balance_value": "Not available",
            "balance_sub": "Supply missing details to compute",
            "balance_tone": "amber",
            "free_time_value": "Not available",
            "free_time_sub": "No schedule calculated yet",
            "free_time_tone": "neutral",
            "slack_value": "Not available",
            "slack_sub": "No tasks evaluated yet",
            "slack_tone": "neutral",
            "runway_value": "Not available",
            "runway_sub": "Pending financial inputs",
            "runway_tone": "neutral",
        }

    f = ev.financial_forecast
    if f.shortfall_pkr > 0:
        bal_label = "Projected Shortfall"
        bal_val = format_pkr(f.projected_remaining_balance_pkr)
        bal_sub = f"Short by {format_pkr(f.shortfall_pkr)} before allowance"
        bal_tone = "red"
    else:
        bal_label = "Projected Surplus"
        bal_val = format_pkr(f.surplus_pkr, signed=f.surplus_pkr > 0)
        bal_sub = f"{format_pkr(f.daily_affordable_spending_pkr)}/day affordable"
        bal_tone = "green" if f.surplus_pkr >= 100 else "amber"

    free_val = format_minutes(ev.remaining_free_minutes)
    is_multi_day_horizon = False
    if result.scenario is not None and ev.task_outcomes:
        ref_day = result.scenario.reference_time.astimezone(PKT_TZ).date()
        max_dl_day = max(o.deadline.astimezone(PKT_TZ).date() for o in ev.task_outcomes)
        is_multi_day_horizon = max_dl_day > ref_day
    free_label = "Free Time Until Deadline" if is_multi_day_horizon else "Available Free Time"
    free_sub = (
        f"{format_minutes(ev.total_unfinished_minutes)} unfinished"
        if ev.total_unfinished_minutes > 0
        else (
            "Across planning horizon (excl. sleep & tasks)"
            if is_multi_day_horizon
            else "Remaining today before deadlines"
        )
    )
    free_tone = "red" if ev.total_unfinished_minutes > 0 else "neutral"

    mandatory_outcomes = [o for o in ev.task_outcomes if o.mandatory]
    if not mandatory_outcomes:
        slack_val = "No deadlines"
        slack_sub = "No mandatory academic tasks"
        slack_tone = "neutral"
    else:
        min_slack = min(o.slack_minutes for o in mandatory_outcomes)
        if min_slack < 0:
            slack_val = format_minutes(min_slack)
            slack_sub = "Deadline cannot be met"
            slack_tone = "red"
        elif min_slack < 30:
            slack_val = format_minutes(min_slack)
            slack_sub = "Very tight buffer (< 30m)"
            slack_tone = "amber"
        else:
            slack_val = format_minutes(min_slack)
            slack_sub = f"Risk level: {ev.deadline_risk.value.title()}"
            slack_tone = "green" if min_slack >= 90 else "amber"

    zero_exp = f.essential_daily_expense_pkr == 0 and f.projected_remaining_balance_pkr >= 0
    runway_val = format_days(f.estimated_runway_days, zero_expense=zero_exp)
    if f.days_until_allowance > 0 and f.estimated_runway_days is not None:
        runway_sub = f"Target horizon: {format_days(f.days_until_allowance)}"
        runway_tone = "green" if f.estimated_runway_days >= f.days_until_allowance else "red"
    else:
        runway_sub = f.runway_note or "Based on daily essential costs"
        runway_tone = "green" if f.is_feasible else "red"

    return {
        "balance_label": bal_label,
        "balance_value": bal_val,
        "balance_sub": bal_sub,
        "balance_tone": bal_tone,
        "free_time_label": free_label,
        "free_time_value": free_val,
        "free_time_sub": free_sub,
        "free_time_tone": free_tone,
        "slack_value": slack_val,
        "slack_sub": slack_sub,
        "slack_tone": slack_tone,
        "runway_value": runway_val,
        "runway_sub": runway_sub,
        "runway_tone": runway_tone,
    }


def compute_option_opportunity_cost(
    evaluation: OptionEvaluation,
    evaluations: list[OptionEvaluation],
) -> dict[str, Any]:
    """Compare an option's balance and free time against the highest-saving option."""
    if not evaluations:
        return {"cash_delta_pkr": 0, "time_delta_minutes": 0, "summary": ""}
    best_cash = max(e.financial_forecast.projected_remaining_balance_pkr for e in evaluations)
    best_free = max(e.remaining_free_minutes for e in evaluations)
    cash_tradeoff = best_cash - evaluation.financial_forecast.projected_remaining_balance_pkr
    time_tradeoff = best_free - evaluation.remaining_free_minutes

    parts: list[str] = []
    if cash_tradeoff > 0:
        parts.append(f"{format_pkr(cash_tradeoff)} less balance")
    if time_tradeoff > 0:
        parts.append(f"{format_minutes(time_tradeoff)} less free time")
    summary = (
        f"Trade-off vs max-saving option: {', '.join(parts)}"
        if parts
        else "Preserves maximum cash & free time"
    )
    return {
        "cash_delta_pkr": cash_tradeoff,
        "time_delta_minutes": time_tradeoff,
        "summary": summary,
    }


def build_schedule_timeline_rows(evaluation: OptionEvaluation) -> list[dict[str, Any]]:
    """Convert ScheduleBlocks into PKT wall-clock rows safe from browser TZ shifting."""
    rows: list[dict[str, Any]] = []
    for blk in sorted(evaluation.schedule_blocks, key=lambda b: (b.start_time, b.end_time)):
        start_pkt = blk.start_time.astimezone(PKT_TZ)
        end_pkt = blk.end_time.astimezone(PKT_TZ)
        category = _BLOCK_CATEGORY_LABELS.get(blk.block_type, "Personal Activity")
        rows.append(
            {
                "Activity": blk.title,
                "Category": category,
                "Start": start_pkt.strftime("%Y-%m-%d %H:%M:%S"),
                "End": end_pkt.strftime("%Y-%m-%d %H:%M:%S"),
                "StartDisplay": format_pkt_datetime(start_pkt),
                "EndDisplay": format_pkt_datetime(end_pkt),
                "Duration": format_minutes(blk.duration_minutes),
                "DurationMinutes": blk.duration_minutes,
                "Protected": "Yes" if blk.is_protected else "No",
            }
        )
    return rows


def build_financial_comparison_rows(
    evaluations: list[OptionEvaluation],
) -> list[dict[str, Any]]:
    """Build clean per-option financial comparison data for Plotly bar charts."""
    rows: list[dict[str, Any]] = []
    for ev in evaluations:
        f = ev.financial_forecast
        rows.append(
            {
                "Option": ev.option.title,
                "OptionId": ev.option.id,
                "ProjectedBalancePKR": f.projected_remaining_balance_pkr,
                "ActivityCostPKR": ev.option.cost_pkr,
                "SurplusPKR": f.surplus_pkr,
                "ShortfallPKR": f.shortfall_pkr,
                "Status": ev.verification.status.value,
                "Feasible": f.is_feasible,
            }
        )
    return rows


def build_daily_balance_projection(
    scenario: DecisionScenario,
    evaluation: OptionEvaluation,
) -> list[dict[str, Any]]:
    """Compute day-by-day projected balance from Day 0 to allowance day.

    Assumes reserved upcoming payments and optional decision spending are
    deducted upfront on Day 0 so minimum available cash is never overstated.
    """
    f = evaluation.financial_forecast
    days = f.days_until_allowance
    start_after_upfront = (
        f.current_balance_pkr
        - f.reserved_upcoming_payments_pkr
        - f.proposed_optional_spending_pkr
    )
    rows: list[dict[str, Any]] = [
        {
            "DayIndex": 0,
            "DayLabel": "Today (after upfront costs)",
            "BalancePKR": start_after_upfront,
        }
    ]
    for day in range(1, days + 1):
        bal = start_after_upfront - (day * f.essential_daily_expense_pkr)
        rows.append(
            {
                "DayIndex": day,
                "DayLabel": f"Day {day}",
                "BalancePKR": bal,
            }
        )
    return rows


def build_recovery_comparison(
    before: AgentDecisionResult,
    after: AgentDecisionResult,
) -> dict[str, Any]:
    """Compare pre-disruption and post-recovery evaluations cleanly."""
    before_rec_id = (
        before.recommendation.recommended_option_id if before.recommendation else None
    )
    after_rec_id = (
        after.recommendation.recommended_option_id if after.recommendation else None
    )
    before_rec_title = (
        before.recommendation.recommended_option_title
        if before.recommendation and before.recommendation.recommended_option_title
        else "None"
    )
    after_rec_title = (
        after.recommendation.recommended_option_title
        if after.recommendation and after.recommendation.recommended_option_title
        else "No feasible plan"
    )

    before_map = (
        {ev.option.id: ev for ev in before.decision_result.option_evaluations}
        if before.decision_result
        else {}
    )
    after_map = (
        {ev.option.id: ev for ev in after.decision_result.option_evaluations}
        if after.decision_result
        else {}
    )

    newly_infeasible: list[dict[str, Any]] = []
    for opt_id, b_ev in before_map.items():
        a_ev = after_map.get(opt_id)
        if (
            b_ev.verification.status == VerificationStatus.VERIFIED
            and a_ev is not None
            and a_ev.verification.status != VerificationStatus.VERIFIED
        ):
            newly_infeasible.append(
                {
                    "option_id": opt_id,
                    "title": a_ev.option.title,
                    "reasons": a_ev.verification.rejection_reasons,
                }
            )

    return {
        "recommendation_changed": before_rec_id != after_rec_id,
        "before_title": before_rec_title,
        "after_title": after_rec_title,
        "newly_infeasible": newly_infeasible,
    }


def format_audit_entry_human(entry: AuditEntry) -> dict[str, Any]:
    """Translate a recorded AuditEntry into a clean human-readable item."""
    title = _AUDIT_STAGE_TITLES.get(
        entry.stage, entry.stage.replace("_", " ").title()
    )
    status_upper = entry.status.upper()
    if status_upper in ("VERIFIED", "COMPLETED", "FEASIBLE", "RECOVERED"):
        tone = "green"
        badge = status_upper.title()
    elif status_upper in ("REJECTED", "FAILED", "NO_FEASIBLE_SOLUTION", "IMPOSSIBLE_DEADLINE"):
        tone = "red"
        badge = status_upper.replace("_", " ").title()
    elif status_upper in ("NEEDS_INPUT", "PYTHON_ONLY_FALLBACK", "ATTEMPTED"):
        tone = "amber"
        badge = status_upper.replace("_", " ").title()
    else:
        tone = "blue"
        badge = status_upper.replace("_", " ").title()

    return {
        "title": title,
        "badge": badge,
        "tone": tone,
        "timestamp": format_pkt_datetime(entry.timestamp),
        "summary": entry.summary,
        "details": entry.details,
    }


# ---------------------------------------------------------------------------
# Section A: Recommended Decision
# ---------------------------------------------------------------------------


def _filter_actionable_caveats(caveats: list[str]) -> tuple[list[str], Optional[str], str]:
    """Filter out negative coordination strings and classify badge label truthfully.

    Returns `(actionable_caveats, badge_label_or_None, info_prefix)`.
    """
    neg_phrases = (
        "no coordination",
        "not required",
        "none required",
        "solo activity",
        "doesn't require",
        "does not require",
        "no agreement needed",
        "no rescheduling",
    )
    cleaned = [
        c.strip()
        for c in caveats
        if c and c.strip() and not any(p in c.lower() for p in neg_phrases)
    ]
    if not cleaned:
        return [], None, ""
    joined = " ".join(cleaned).lower()
    has_coord = any(
        kw in joined
        for kw in ("coordinat", "reschedul", "agree", "friends", "availab", "window", "check with")
    )
    has_est = any(kw in joined for kw in ("estimate", "conditional", "price", "cap"))
    if has_coord:
        return cleaned, "Needs coordination", "Requires coordination / estimate check:"
    if has_est:
        return cleaned, "Estimated price", "Estimate check:"
    return cleaned, "Note", "Note:"


def render_recommended_decision(result: AgentDecisionResult) -> None:
    """Render Section A: Prominent Recommended Decision or honest failure/input card."""
    import streamlit as st

    rec = result.recommendation
    ev = get_focus_evaluation(result)
    unconfirmed = get_unconfirmed_assumptions(result)
    outcome = classify_agent_outcome(result)

    if outcome == ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE:
        err_detail = (
            f"Service notice: {result.metrics.gemini_error}"
            if result.metrics.gemini_error
            else "The AI service could not be reached in time."
        )
        st.markdown(
            (
                '<div class="ub-rec-card ub-rec-amber">'
                '<div class="ub-rec-top">'
                '<span class="ub-rec-eyebrow" style="color:#B45309;">AI Service Unavailable</span>'
                f'{status_badge_html("AI Temporarily Unavailable", "amber")}'
                "</div>"
                '<div class="ub-rec-title">AI analysis is temporarily unavailable</div>'
                '<p class="ub-rec-body">'
                "Your input and selected profile have been preserved. "
                "Click <strong>Retry AI Analysis</strong> above or continue below using "
                "<strong>Manual Planning</strong> (calculated locally with 0 AI calls)."
                "</p>"
                f'<p class="ub-profile-hint" style="margin:0.35rem 0 0 0;">{escape_text(err_detail)}</p>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        return

    if outcome == ResultOutcomeCategory.INVALID_AI_RESPONSE:
        err_detail = (
            f"Validation notice: {result.metrics.gemini_error}"
            if result.metrics.gemini_error
            else "The AI returned a response that failed local schema validation."
        )
        st.markdown(
            (
                '<div class="ub-rec-card ub-rec-amber">'
                '<div class="ub-rec-top">'
                '<span class="ub-rec-eyebrow" style="color:#B45309;">Invalid AI Response</span>'
                f'{status_badge_html("Invalid AI Response", "amber")}'
                "</div>"
                '<div class="ub-rec-title">AI returned an unreadable response</div>'
                '<p class="ub-rec-body">'
                "Your input and selected profile have been preserved. "
                "Click <strong>Retry AI Analysis</strong> above or continue below using "
                "<strong>Manual Planning</strong> (calculated locally with 0 AI calls)."
                "</p>"
                f'<p class="ub-profile-hint" style="margin:0.35rem 0 0 0;">{escape_text(err_detail)}</p>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        return

    if outcome == ResultOutcomeCategory.MISSING_REQUIRED_INFO:
        st.markdown(
            f"""
            <div class="ub-rec-card ub-rec-amber">
                <div class="ub-rec-top">
                    <span class="ub-rec-eyebrow" style="color:#B45309;">Input Required</span>
                    {status_badge_html("Needs Input", "amber")}
                </div>
                <div class="ub-rec-title">A few details are needed before verifying your plan</div>
                <p class="ub-rec-body">
                    UniBalance will not guess missing balances, allowance days, or deadlines.
                    Fill in the highlighted fields in <strong>Edit Assumptions</strong> below to calculate locally with 0 AI calls.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result.clarifying_questions:
            for q in result.clarifying_questions:
                st.markdown(f"- {q}")
        return

    if rec is None or ev is None or rec.recommended_option_id is None:
        reason = (
            rec.explanation
            if rec is not None
            else "No evaluated option satisfied all academic and financial constraints."
        )
        extra_badge = (
            f" {status_badge_html('Local Manual Plan · 0 AI calls', 'blue')}"
            if result.manual_fallback_used
            else ""
        )
        st.markdown(
            (
                '<div class="ub-rec-card ub-rec-red">'
                '<div class="ub-rec-top">'
                '<span class="ub-rec-eyebrow" style="color:#B91C1C;">Constraint Alert</span>'
                f'<div>{status_badge_html("No Feasible Plan", "red")}{extra_badge}</div>'
                "</div>"
                '<div class="ub-rec-title">No verified feasible option under current constraints</div>'
                f'<p class="ub-rec-body">{escape_text(reason)}</p>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        return

    f = ev.financial_forecast
    badge_label, badge_tone = verification_tone(
        ev.verification.status, unconfirmed=len(unconfirmed) > 0
    )
    src_label = (
        "Local Manual Plan (0 AI calls)"
        if result.manual_fallback_used
        else friendly_option_source(result.option_sources.get(ev.option.id))
    )
    card_modifier = "ub-rec-amber" if badge_tone == "amber" else ""

    # Derive concise trade-off, financial, and academic consequences
    evals = result.decision_result.option_evaluations if result.decision_result else [ev]
    opp = compute_option_opportunity_cost(ev, evals)
    fin_consequence = (
        f"Leaves {format_pkr(f.surplus_pkr)} surplus ({format_pkr(f.daily_affordable_spending_pkr)}/day affordable, "
        f"runway: {format_days(f.estimated_runway_days, zero_expense=f.essential_daily_expense_pkr == 0)})."
        if f.shortfall_pkr == 0
        else f"Creates a {format_pkr(f.shortfall_pkr)} shortfall before allowance."
    )
    mandatory = [o for o in ev.task_outcomes if o.mandatory]
    is_multi_day = (
        result.scenario is not None
        and bool(ev.task_outcomes)
        and max(o.deadline.astimezone(PKT_TZ).date() for o in ev.task_outcomes)
        > result.scenario.reference_time.astimezone(PKT_TZ).date()
    )
    free_scope = "until final deadline" if is_multi_day else "today"
    if mandatory:
        min_slack = min(o.slack_minutes for o in mandatory)
        acad_consequence = (
            f"All {len(mandatory)} mandatory deadline(s) met with {format_minutes(min_slack)} minimum slack "
            f"and {format_minutes(ev.remaining_free_minutes)} free time {free_scope}."
        )
    else:
        acad_consequence = (
            f"No mandatory deadlines blocked; {format_minutes(ev.remaining_free_minutes)} free time remains {free_scope}."
        )

    st.markdown(
        f"""
        <div class="ub-rec-card {card_modifier}">
            <div class="ub-rec-top">
                <span class="ub-rec-eyebrow">Recommended Decision</span>
                <div>
                    {status_badge_html(badge_label, badge_tone)}
                    {status_badge_html(src_label, "blue")}
                </div>
            </div>
            <div class="ub-rec-title">{escape_text(rec.recommended_option_title)}</div>
            <p class="ub-rec-body">{escape_text(rec.explanation)}</p>
            <div class="ub-rec-grid">
                <div>
                    <div class="ub-rec-fact-label">Financial Consequence</div>
                    <div class="ub-rec-fact-val">{escape_text(fin_consequence)}</div>
                </div>
                <div>
                    <div class="ub-rec-fact-label">Academic Consequence</div>
                    <div class="ub-rec-fact-val">{escape_text(acad_consequence)}</div>
                </div>
                <div>
                    <div class="ub-rec-fact-label">Main Trade-Off</div>
                    <div class="ub-rec-fact-val">{escape_text(opp["summary"])}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Conditional verification notice, coordination caveats & warnings
    rec_caveats, _rec_badge, rec_prefix = _filter_actionable_caveats(
        result.option_caveats.get(ev.option.id, [])
    )
    if rec_caveats:
        st.info(f"**{rec_prefix}** " + " · ".join(rec_caveats))

    if unconfirmed:
        labels = ", ".join(a.label for a in unconfirmed)
        st.warning(
            f"**Confirm estimated details:** Results depend on unconfirmed "
            f"values ({labels}). Review or adjust them in **Edit Assumptions**."
        )
    else:
        st.caption("Checks are based on the details in Edit Assumptions.")

    if rec.ai_explanation_outdated:
        st.info(
            "Numbers and recommendation updated locally after your edits. "
            "Earlier AI option notes may reflect prior inputs."
        )


# ---------------------------------------------------------------------------
# Section B: Four Executive KPI Cards
# ---------------------------------------------------------------------------


def render_key_metrics(result: AgentDecisionResult) -> None:
    """Render Section B: 4 compact responsive KPI cards."""
    import streamlit as st

    kpis = build_kpi_summary(result)
    cols = st.columns(4)
    cards = [
        (kpis["balance_label"], kpis["balance_value"], kpis["balance_sub"], kpis["balance_tone"]),
        (kpis.get("free_time_label", "Available Free Time"), kpis["free_time_value"], kpis["free_time_sub"], kpis["free_time_tone"]),
        ("Min Deadline Slack", kpis["slack_value"], kpis["slack_sub"], kpis["slack_tone"]),
        ("Financial Runway", kpis["runway_value"], kpis["runway_sub"], kpis["runway_tone"]),
    ]
    for col, (label, val, sub, tone) in zip(cols, cards):
        tone_cls = f"tone-{tone}" if tone in ("green", "amber", "red") else ""
        with col:
            st.markdown(
                f"""
                <div class="ub-kpi-card">
                    <div class="ub-kpi-label">{escape_text(label)}</div>
                    <div class="ub-kpi-value {tone_cls}">{escape_text(val)}</div>
                    <div class="ub-kpi-sub">{escape_text(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Section C: Side-by-Side Option Comparison
# ---------------------------------------------------------------------------


def render_option_comparison(result: AgentDecisionResult) -> None:
    """Render Section C: Compare all evaluated options side by side."""
    import streamlit as st

    if result.decision_result is None or not result.decision_result.option_evaluations:
        return

    evals = result.decision_result.option_evaluations
    rec_id = (
        result.recommendation.recommended_option_id if result.recommendation else None
    )
    unconfirmed_exist = len(get_unconfirmed_assumptions(result)) > 0

    st.markdown('<div class="ub-section-title">Compare Your Options</div>', unsafe_allow_html=True)

    cols = st.columns(min(3, len(evals)))
    for idx, ev in enumerate(evals):
        col = cols[idx % len(cols)]
        is_rec = rec_id is not None and ev.option.id == rec_id
        is_rej = ev.verification.status != VerificationStatus.VERIFIED
        card_cls = (
            "ub-opt-recommended"
            if is_rec
            else ("ub-opt-rejected" if is_rej else "")
        )
        ver_label, ver_tone = verification_tone(
            ev.verification.status,
            unconfirmed=unconfirmed_exist and not is_rej,
        )
        src_label = (
        "Local Manual Plan (0 AI calls)"
        if result.manual_fallback_used
        else friendly_option_source(result.option_sources.get(ev.option.id))
    )

        badges = ""
        if is_rec:
            badges += status_badge_html("Recommended", "green") + " "
        badges += status_badge_html(ver_label, ver_tone) + " "
        badges += status_badge_html(src_label, "neutral")

        f = ev.financial_forecast
        bal_tone = "tone-red" if f.projected_remaining_balance_pkr < 0 else "tone-green"
        fin_text = "Feasible" if ev.financial_feasible else f"Short {format_pkr(f.shortfall_pkr)}"
        fin_tone = "tone-green" if ev.financial_feasible else "tone-red"

        if ev.academic_feasible:
            mandatory = [o for o in ev.task_outcomes if o.mandatory]
            if mandatory:
                min_slack = min(o.slack_minutes for o in mandatory)
                deadline_impact = f"All met ({format_minutes(min_slack)} slack)"
            else:
                deadline_impact = "No conflicts"
            acad_text = "Feasible"
            acad_tone = "tone-green"
        else:
            if ev.total_unfinished_minutes > 0:
                deadline_impact = f"{format_minutes(ev.total_unfinished_minutes)} unfinished"
            else:
                deadline_impact = "Schedule conflict"
            acad_text = "Conflict"
            acad_tone = "tone-red"

        opp = compute_option_opportunity_cost(ev, evals)
        caveats, caveat_badge, _ = _filter_actionable_caveats(
            result.option_caveats.get(ev.option.id, [])
        )
        if caveats and caveat_badge and not is_rej:
            badges += " " + status_badge_html(caveat_badge, "amber")
        caveat_html = ""
        if caveats:
            caveat_html = (
                f'<div class="ub-opt-caveat"><strong>Note:</strong> '
                f"{escape_text(' · '.join(caveats))}</div>"
            )
        reason_html = ""
        extra_reasons: list[str] = []
        if is_rej and ev.verification.rejection_reasons:
            primary_reason = ev.verification.rejection_reasons[0]
            extra_reasons = ev.verification.rejection_reasons[1:]
            reason_html = (
                f'<div class="ub-opt-reason"><strong>Why rejected:</strong> '
                f"{escape_text(primary_reason)}"
                + (
                    f" (+{len(extra_reasons)} more)"
                    if extra_reasons
                    else ""
                )
                + "</div>"
            )

        footer_html = "".join(part for part in (caveat_html, reason_html) if part)

        with col:
            st.markdown(
                (
                    f'<div class="ub-opt-card {card_cls}">'
                    f'<div class="ub-opt-header">{badges}</div>'
                    f'<div class="ub-opt-title">{escape_text(ev.option.title)}</div>'
                    f'<div class="ub-opt-row"><span class="ub-opt-k">Activity cost</span>'
                    f'<span class="ub-opt-v">{escape_text(format_pkr(ev.option.cost_pkr))}</span></div>'
                    f'<div class="ub-opt-row"><span class="ub-opt-k">Activity duration</span>'
                    f'<span class="ub-opt-v">{escape_text(format_minutes(ev.option.duration_minutes))}</span></div>'
                    f'<div class="ub-opt-row"><span class="ub-opt-k">Projected balance</span>'
                    f'<span class="ub-opt-v {bal_tone}">{escape_text(format_pkr(f.projected_remaining_balance_pkr, signed=True))}</span></div>'
                    f'<div class="ub-opt-row"><span class="ub-opt-k">Deadline impact</span>'
                    f'<span class="ub-opt-v {acad_tone}">{escape_text(deadline_impact)}</span></div>'
                    f'<div class="ub-opt-row"><span class="ub-opt-k">Remaining free time</span>'
                    f'<span class="ub-opt-v">{escape_text(format_minutes(ev.remaining_free_minutes))}</span></div>'
                    f'<div class="ub-opt-row"><span class="ub-opt-k">Financial / Academic</span>'
                    f'<span class="ub-opt-v"><span class="{fin_tone}">{escape_text(fin_text)}</span> · '
                    f'<span class="{acad_tone}">{escape_text(acad_text)}</span></span></div>'
                    f'<div class="ub-opt-opp">{escape_text(opp["summary"])}</div>'
                    f"{footer_html}"
                    f"</div>"
                ),
                unsafe_allow_html=True,
            )
            if is_rej and extra_reasons:
                with st.expander("Full rejection details", expanded=False):
                    for r in ev.verification.rejection_reasons:
                        st.markdown(f"- {r}")


# ---------------------------------------------------------------------------
# Tab A: My Schedule (Plotly PKT Timeline + Chronological List)
# ---------------------------------------------------------------------------


def render_schedule_tab(
    result: AgentDecisionResult,
    state: MutableMapping[str, Any],
) -> None:
    """Render interactive Plotly schedule timeline and readable agenda."""
    import streamlit as st

    if result.decision_result is None or not result.decision_result.option_evaluations:
        st.info("No schedule available yet. Complete missing inputs to generate a timeline.")
        return

    evals = result.decision_result.option_evaluations
    eval_by_id = {ev.option.id: ev for ev in evals}
    option_ids = [ev.option.id for ev in evals]
    rec_id = (
        result.recommendation.recommended_option_id if result.recommendation else None
    )

    # Ensure session state holds a valid option ID (preserving manual selections across reruns)
    resolve_schedule_selection(state, result)

    def _format_sched_option(oid: str) -> str:
        ev_item = eval_by_id[oid]
        tag = (
            "Recommended"
            if oid == rec_id
            else ev_item.verification.status.value.title()
        )
        return f"{ev_item.option.title} ({tag})"

    selected_id = st.selectbox(
        "Inspect schedule for",
        options=option_ids,
        format_func=_format_sched_option,
        key=KEY_SCHEDULE_SELECTED_OPTION,
    )
    ev = eval_by_id[selected_id]

    if rec_id is None:
        st.warning(
            f"No option is currently feasible. Inspecting **{ev.option.title}** to review conflicts."
        )
    elif selected_id != rec_id:
        rec_title = eval_by_id[rec_id].option.title if rec_id in eval_by_id else "your recommended plan"
        st.info(
            f"Viewing alternative: **{ev.option.title}** · Recommended plan: **{rec_title}**."
        )

    rows = build_schedule_timeline_rows(ev)
    if not rows:
        st.info(
            "No scheduled blocks fall inside the current planning horizon for this option."
        )
    else:
        df = pd.DataFrame(rows)
        fig = px.timeline(
            df,
            x_start="Start",
            x_end="End",
            y="Activity",
            color="Category",
            color_discrete_map=_BLOCK_CATEGORY_COLORS,
            hover_data={
                "Start": False,
                "End": False,
                "StartDisplay": True,
                "EndDisplay": True,
                "Duration": True,
                "Category": True,
            },
        )
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_xaxes(
            title="Timeline (Asia/Karachi — PKT)",
            tickformat="%b %d\n%I:%M %p",
            gridcolor="#E2E8F0",
        )
        fig.update_layout(
            height=max(280, min(460, 70 + 38 * len(df["Activity"].unique()))),
            margin=dict(l=10, r=15, t=20, b=35),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            font=dict(color=COLOR_NAVY, size=12),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                title="",
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Chronological Schedule (Asia/Karachi)**")
        agenda_df = pd.DataFrame(
            [
                {
                    "Start": r["StartDisplay"],
                    "End": r["EndDisplay"],
                    "Duration": r["Duration"],
                    "Activity": r["Activity"],
                    "Type": r["Category"],
                }
                for r in rows
            ]
        )
        st.dataframe(agenda_df, use_container_width=True, hide_index=True)

    # Deadlines, pending workload, unfinished work, and conflicts
    if ev.task_outcomes:
        st.markdown("**Academic Deadlines & Workload**")
        task_rows = []
        for o in ev.task_outcomes:
            status_str = (
                "Overdue"
                if o.is_overdue_at_reference
                else ("On Track" if o.meets_deadline else "Insufficient Time")
            )
            task_rows.append(
                {
                    "Task": o.title,
                    "Finishes (PKT)": (
                        format_pkt_datetime(o.completion_time)
                        if o.completion_time is not None
                        else "—"
                    ),
                    "Deadline (PKT)": format_pkt_datetime(o.deadline),
                    "Pending": format_minutes(o.required_minutes),
                    "Scheduled": format_minutes(o.scheduled_minutes),
                    "Unfinished": format_minutes(o.unfinished_minutes),
                    "Slack": format_minutes(o.slack_minutes),
                    "Status": status_str,
                }
            )
        st.dataframe(pd.DataFrame(task_rows), use_container_width=True, hide_index=True)

    if ev.conflicts:
        st.error("**Detected Schedule Conflicts:**\n" + "\n".join(f"- {c}" for c in ev.conflicts))


# ---------------------------------------------------------------------------
# Tab B: Financial Outlook (Plotly Option Bar + Daily Balance Projection)
# ---------------------------------------------------------------------------


def render_financial_tab(result: AgentDecisionResult) -> None:
    """Render interactive Plotly financial comparison and balance runway charts."""
    import streamlit as st

    if result.scenario is None or result.decision_result is None or not result.decision_result.option_evaluations:
        st.info("Financial charts will appear once financial inputs are complete.")
        return

    evals = result.decision_result.option_evaluations
    focus_ev = get_focus_evaluation(result)
    assert focus_ev is not None
    f = focus_ev.financial_forecast

    # Compact financial summary metrics for focus option
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Balance", format_pkr(f.current_balance_pkr))
    c2.metric(
        f"Essentials ({format_days(f.days_until_allowance)})",
        format_pkr(f.total_essential_expenses_pkr),
        help=f"{format_pkr(f.essential_daily_expense_pkr)}/day",
    )
    c3.metric("Reserved + Option", format_pkr(f.reserved_upcoming_payments_pkr + f.proposed_optional_spending_pkr))
    c4.metric(
        "Projected Remaining",
        format_pkr(f.projected_remaining_balance_pkr, signed=True),
    )

    col_left, col_right = st.columns(2)

    # Chart 1: Option Comparison Bar Chart
    with col_left:
        st.markdown("**Projected Balance by Option (PKR)**")
        comp_rows = build_financial_comparison_rows(evals)
        comp_df = pd.DataFrame(comp_rows)
        bar_colors = [
            COLOR_RED if val < 0 else (COLOR_TEAL if feasible else COLOR_AMBER)
            for val, feasible in zip(comp_df["ProjectedBalancePKR"], comp_df["Feasible"])
        ]
        bar_fig = go.Figure(
            go.Bar(
                x=comp_df["Option"],
                y=comp_df["ProjectedBalancePKR"],
                marker_color=bar_colors,
                text=[format_pkr(int(v), signed=True) for v in comp_df["ProjectedBalancePKR"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Projected balance: Rs. %{y:,}<extra></extra>",
            )
        )
        bar_fig.add_hline(y=0, line_color="#64748B", line_width=1.5, line_dash="dash")
        y_vals = list(comp_df["ProjectedBalancePKR"])
        y_min = min(min(y_vals), 0)
        y_max = max(max(y_vals), 0)
        pad = max(250, int((y_max - y_min) * 0.25))
        bar_fig.update_layout(
            height=320,
            margin=dict(l=15, r=15, t=25, b=35),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            font=dict(color=COLOR_NAVY, size=12),
            yaxis=dict(title="PKR", range=[y_min - pad, y_max + pad], gridcolor="#E2E8F0"),
            xaxis=dict(title=""),
            showlegend=False,
        )
        st.plotly_chart(bar_fig, use_container_width=True)

    # Chart 2: Daily Balance Projection
    with col_right:
        st.markdown(f"**Daily Balance Projection ({focus_ev.option.title})**")
        if f.days_until_allowance == 0:
            st.info(
                f"Allowance horizon is 0 days. After upfront costs, remaining balance is "
                f"{format_pkr(f.projected_remaining_balance_pkr, signed=True)}."
            )
        else:
            proj_rows = build_daily_balance_projection(result.scenario, focus_ev)
            proj_df = pd.DataFrame(proj_rows)
            line_color = (
                COLOR_RED
                if proj_df["BalancePKR"].min() < 0
                else COLOR_BLUE
            )
            line_fig = go.Figure(
                go.Scatter(
                    x=proj_df["DayLabel"],
                    y=proj_df["BalancePKR"],
                    mode="lines+markers",
                    line=dict(color=line_color, width=3),
                    marker=dict(size=8),
                    hovertemplate="<b>%{x}</b><br>Projected cash: Rs. %{y:,}<extra></extra>",
                )
            )
            line_fig.add_hline(y=0, line_color=COLOR_RED, line_width=1.2, line_dash="dot")
            line_fig.update_layout(
                height=320,
                margin=dict(l=15, r=15, t=25, b=35),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                font=dict(color=COLOR_NAVY, size=12),
                yaxis=dict(title="PKR", gridcolor="#E2E8F0"),
                xaxis=dict(title=""),
            )
            st.plotly_chart(line_fig, use_container_width=True)

    st.caption(
        f"Assumption: Proposed decision spending ({format_pkr(f.proposed_optional_spending_pkr)}) and "
        f"reserved upcoming payments ({format_pkr(f.reserved_upcoming_payments_pkr)}) are deducted "
        f"upfront on Day 0 so minimum available cash is never overstated. "
        f"Daily affordable living budget: {format_pkr(f.daily_affordable_spending_pkr)}/day · "
        f"Runway: {f.runway_note}."
    )


# ---------------------------------------------------------------------------
# Tab C: Edit Assumptions ("What UniBalance understood") — 0 Gemini Calls
# ---------------------------------------------------------------------------


def render_assumptions_tab(
    result: AgentDecisionResult,
    state: MutableMapping[str, Any],
) -> None:
    """Render editable assumptions panel recalculating strictly locally in Python."""
    import streamlit as st

    st.markdown('<div class="ub-section-title">What UniBalance understood</div>', unsafe_allow_html=True)
    st.caption(
        "Adjust any number or deadline below and click Recalculate Plan. "
        "Updates run locally without AI requests."
    )

    banner = state.get(KEY_LOCAL_RECALC_BANNER)
    if banner:
        st.success(banner)

    editable_assumptions = [a for a in result.assumptions if a.editable]
    if not editable_assumptions:
        st.info("No editable assumptions are available for this session.")
        return

    form_ver = int(state.get(KEY_ASSUMPTION_FORM_VERSION, 0))
    prefix = f"ub_asm_{form_ver}"

    with st.form(key=f"{prefix}_form", clear_on_submit=False):
        draft_edits: list[tuple[Assumption, Any]] = []

        for asm in editable_assumptions:
            src_label = friendly_assumption_source(asm.source)
            src_tone = "amber" if asm.source == AssumptionSource.AI_ESTIMATE else (
                "blue" if asm.source == AssumptionSource.PROFILE else "neutral"
            )
            confirm_badge = (
                " " + status_badge_html("Confirm", "amber")
                if asm.requires_confirmation
                else ""
            )

            col_meta, col_input = st.columns([3, 2])
            with col_meta:
                st.markdown(
                    f"**{escape_text(asm.label)}** "
                    f"{status_badge_html(src_label, src_tone)}{confirm_badge}<br>"
                    f"<span style='font-size:0.82rem;color:#64748B;'>{escape_text(asm.justification)}</span>",
                    unsafe_allow_html=True,
                )

            with col_input:
                key_str = asm.key.strip()
                wkey = f"{prefix}_{asm.id}"

                if key_str.endswith(".deadline") or key_str.endswith(".deadline_iso"):
                    # Date + Time controls in Asia/Karachi
                    parsed_dt: Optional[datetime] = None
                    if isinstance(asm.value, str) and asm.value.strip():
                        try:
                            dt_obj = datetime.fromisoformat(asm.value.replace("Z", "+00:00"))
                            parsed_dt = (
                                dt_obj.astimezone(PKT_TZ)
                                if dt_obj.tzinfo is not None
                                else dt_obj.replace(tzinfo=PKT_TZ)
                            )
                        except ValueError:
                            parsed_dt = None

                    fallback_ref = (
                        result.scenario.reference_time.astimezone(PKT_TZ)
                        if result.scenario is not None
                        else datetime.now(PKT_TZ)
                    )
                    default_date: date = parsed_dt.date() if parsed_dt else fallback_ref.date()
                    default_time: dt_time = (
                        dt_time(parsed_dt.hour, parsed_dt.minute)
                        if parsed_dt
                        else dt_time(23, 0)
                    )
                    dcol, tcol = st.columns(2)
                    chosen_date = dcol.date_input(
                        f"{asm.label} date",
                        value=default_date,
                        key=f"{wkey}_date",
                        label_visibility="collapsed",
                    )
                    chosen_time = tcol.time_input(
                        f"{asm.label} time (PKT)",
                        value=default_time,
                        key=f"{wkey}_time",
                        label_visibility="collapsed",
                    )
                    combined_dt = datetime(
                        chosen_date.year,
                        chosen_date.month,
                        chosen_date.day,
                        chosen_time.hour,
                        chosen_time.minute,
                        tzinfo=PKT_TZ,
                    )
                    draft_edits.append((asm, combined_dt.isoformat()))

                elif (
                    key_str.startswith("financial.")
                    or key_str.endswith(".cost_pkr")
                    or key_str.endswith(".duration_minutes")
                    or key_str.endswith(".remaining_minutes")
                    or key_str.endswith(".total_duration_minutes")
                    or key_str.endswith(".completed_minutes")
                    or key_str == "profile.min_sleep_minutes"
                ):
                    try:
                        cur_int = int(asm.value)
                    except (TypeError, ValueError):
                        cur_int = 0
                    min_val = 240 if key_str == "profile.min_sleep_minutes" else (
                        1 if key_str.endswith(".total_duration_minutes") else 0
                    )
                    step = 50 if asm.unit.upper() == "PKR" else (
                        15 if "min" in asm.unit.lower() else 1
                    )
                    new_val = st.number_input(
                        f"{asm.label} ({asm.unit})" if asm.unit else asm.label,
                        min_value=min_val,
                        value=max(min_val, cur_int),
                        step=step,
                        key=wkey,
                        label_visibility="collapsed",
                    )
                    draft_edits.append((asm, int(new_val)))
                else:
                    new_text = st.text_input(
                        asm.label,
                        value=str(asm.value),
                        key=wkey,
                        label_visibility="collapsed",
                    )
                    draft_edits.append((asm, new_text))

            st.markdown(
                "<hr style='margin:0.35rem 0;border:none;border-top:1px solid #F1F5F9;'>",
                unsafe_allow_html=True,
            )

        btn_recalc, btn_reset = st.columns([2, 1])
        recalc_submitted = btn_recalc.form_submit_button(
            "Recalculate Plan",
            type="primary",
            use_container_width=True,
        )
        reset_submitted = btn_reset.form_submit_button(
            "Reset Changes",
            use_container_width=True,
        )

    if reset_submitted:
        initial = state.get(KEY_INITIAL_AGENT_RESULT)
        if initial is not None:
            state["ub_agent_result"] = initial
            state[KEY_BASE_AGENT_RESULT] = initial
            state[KEY_RECOVERY_ACTIVE] = False
            state[KEY_RECOVERY_LOST_MIN] = 0
            state[KEY_RECOVERY_EXTRA_PKR] = 0
            state[KEY_LOCAL_RECALC_BANNER] = "Restored original details — 0 AI requests."
            sync_schedule_selection_to_recommended(state, initial)
            state[KEY_ASSUMPTION_FORM_VERSION] = form_ver + 1
            st.rerun()

    if recalc_submitted:
        changed_list = collect_changed_assumptions(draft_edits)
        if not changed_list:
            st.info("No assumption values were changed.")
            return
        try:
            active_personal = state.get("ub_custom_profile")
            recalculated = recalculate_decision_with_assumptions(
                result,
                changed_list,
                personal_profile=(
                    active_personal
                    if isinstance(active_personal, PersonalProfileData)
                    else None
                ),
            )
        except Exception as exc:
            st.error(f"Could not recalculate with those values: {exc}")
            return

        state["ub_agent_result"] = recalculated
        state[KEY_BASE_AGENT_RESULT] = recalculated
        state[KEY_RECOVERY_ACTIVE] = False
        state[KEY_RECOVERY_LOST_MIN] = 0
        state[KEY_RECOVERY_EXTRA_PKR] = 0
        state[KEY_LOCAL_RECALC_BANNER] = (
            f"Updated locally ({len(changed_list)} change"
            f"{'s' if len(changed_list) != 1 else ''}) — 0 AI requests."
        )
        sync_schedule_selection_to_recommended(state, recalculated)
        state[KEY_ASSUMPTION_FORM_VERSION] = form_ver + 1
        st.rerun()


# ---------------------------------------------------------------------------
# Tab D: Verification Audit Log (Flagship Feature)
# ---------------------------------------------------------------------------


def render_audit_tab(result: AgentDecisionResult) -> None:
    """Render human-readable Verification Audit Log and collapsed technical details."""
    import streamlit as st

    st.markdown('<div class="ub-section-title">Verification Audit Log</div>', unsafe_allow_html=True)
    st.caption(
        "Every calculation, rejection, revision, fallback, and local recalculation recorded by Python."
    )

    if not result.audit_log:
        st.info("No audit entries recorded yet.")
    else:
        for idx, entry in enumerate(result.audit_log):
            item = format_audit_entry_human(entry)
            st.markdown(
                f"""
                <div class="ub-audit-row">
                    <div class="ub-audit-top">
                        <span class="ub-audit-stage">{idx + 1}. {escape_text(item["title"])}</span>
                        <div>
                            {status_badge_html(item["badge"], item["tone"])}
                            <span style="font-size:0.76rem;color:#64748B;margin-left:0.35rem;">{escape_text(item["timestamp"])}</span>
                        </div>
                    </div>
                    <p class="ub-audit-summary">{escape_text(item["summary"])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Expandable per-option expected vs proposed verification checks
    if result.decision_result and result.decision_result.option_evaluations:
        with st.expander("Detailed Rule-by-Rule Verification Checks", expanded=False):
            for ev in result.decision_result.option_evaluations:
                src = friendly_option_source(result.option_sources.get(ev.option.id))
                st.markdown(
                    f"**{ev.option.title}** ({src}) — `{ev.verification.status.value}`"
                )
                check_rows = [
                    {
                        "Check": c.check_name.replace("_", " ").title(),
                        "Outcome": "PASS" if c.passed else "FAIL",
                        "Expected": "" if c.expected is None else str(c.expected),
                        "Proposed": "" if c.proposed is None else str(c.proposed),
                        "Detail": c.message,
                    }
                    for c in ev.verification.checks
                ]
                if check_rows:
                    st.dataframe(
                        pd.DataFrame(check_rows),
                        use_container_width=True,
                        hide_index=True,
                    )

    if result.rejected_original_proposals:
        with st.expander(
            f"Retained Original Rejected Proposals ({len(result.rejected_original_proposals)})",
            expanded=False,
        ):
            for rej in result.rejected_original_proposals:
                st.markdown(
                    f"- **{rej.option.title}** ({format_pkr(rej.option.cost_pkr)}, "
                    f"{format_minutes(rej.option.duration_minutes)}): "
                    + "; ".join(rej.verification.rejection_reasons)
                )

    # Collapsed Technical Metadata panel
    m = result.metrics
    with st.expander("Technical Metadata", expanded=False):
        t1, t2, t3, t4 = st.columns(4)
        attempted_label = ", ".join(m.models_attempted) if m.models_attempted else "None"
        succeeded_label = (
            ", ".join(m.models_used) if m.models_used else "None (Python-only)"
        )
        t1.metric("Models Attempted", attempted_label)
        t2.metric("Model(s) Succeeded", succeeded_label)
        t3.metric("API Requests", f"{m.actual_api_requests} ({m.logical_gemini_calls} logical)")
        t4.metric("Total Duration", f"{m.total_elapsed_ms / 1000.0:.2f}s")

        outcome_cat = classify_agent_outcome(result)
        st.markdown(
            f"- **Outcome classification:** `{outcome_cat.value}`\n"
            f"- **Revision attempted:** {'Yes' if result.revision_attempted else 'No'} "
            f"(succeeded: {'Yes' if result.revision_succeeded else 'No'})\n"
            f"- **Deterministic fallback used:** {'Yes' if result.fallback_used else 'No'}\n"
            f"- **Manual fallback used:** {'Yes' if result.manual_fallback_used else 'No'}\n"
            f"- **Python-only mode:** {'Yes' if m.python_only_mode else 'No'}"
        )
        if m.request_log:
            attempt_rows = [
                {
                    "Stage": str(row.get("stage", "")),
                    "Model": str(row.get("model", "")),
                    "Outcome": str(row.get("outcome", "ok" if row.get("ok") else "failed")),
                    "HTTP": "" if row.get("http_status") is None else str(row.get("http_status")),
                    "Duration (ms)": int(row.get("elapsed_ms", 0)),
                    "Fallback / Error": str(
                        row.get("fallback_reason")
                        or row.get("error_code")
                        or ("Succeeded" if row.get("ok") else "")
                    ),
                }
                for row in m.request_log
            ]
            st.markdown("**Per-Attempt API Telemetry**")
            st.dataframe(
                pd.DataFrame(attempt_rows),
                use_container_width=True,
                hide_index=True,
            )
        if m.gemini_error:
            st.warning(f"Last sanitized AI notice: {m.gemini_error}")


# ---------------------------------------------------------------------------
# Section 5: Adaptive Recovery ("Plans changed?")
# ---------------------------------------------------------------------------


def render_adaptive_recovery_section(state: MutableMapping[str, Any]) -> None:
    """Render 'Plans changed?' disruption recovery panel without double-counting."""
    import streamlit as st

    base_result: Optional[AgentDecisionResult] = state.get(KEY_BASE_AGENT_RESULT)
    active_result: Optional[AgentDecisionResult] = state.get("ub_agent_result")
    if base_result is None or base_result.scenario is None or active_result is None:
        return

    st.divider()
    with st.expander(
        "Plans changed? Simulate lost time or an unexpected expense",
        expanded=bool(state.get(KEY_RECOVERY_ACTIVE, False)),
    ):
        st.caption(
            "Recalculates from your baseline plan without double-counting disruptions or making AI requests."
        )
        c_hrs, c_mins, c_exp = st.columns(3)
        saved_total_min = int(state.get(KEY_RECOVERY_LOST_MIN, 0))
        default_hrs, default_rem_min = divmod(saved_total_min, 60)

        lost_hours = c_hrs.number_input(
            "Unexpected time lost (hours)",
            min_value=0,
            max_value=24,
            value=default_hrs,
            step=1,
            key="ub_rec_input_hours",
        )
        lost_rem_mins = c_mins.number_input(
            "Additional minutes lost",
            min_value=0,
            max_value=59,
            value=default_rem_min,
            step=15,
            key="ub_rec_input_mins",
        )
        extra_pkr = c_exp.number_input(
            "Unexpected additional expense (PKR)",
            min_value=0,
            value=int(state.get(KEY_RECOVERY_EXTRA_PKR, 0)),
            step=100,
            key="ub_rec_input_pkr",
        )

        total_lost = int(lost_hours) * 60 + int(lost_rem_mins)
        b_replan, b_restore = st.columns([2, 1])
        replan_clicked = b_replan.button(
            "Replan Now",
            type="primary",
            use_container_width=True,
            disabled=(total_lost == 0 and int(extra_pkr) == 0),
        )
        restore_clicked = b_restore.button(
            "Return to Original Plan",
            use_container_width=True,
            disabled=not bool(state.get(KEY_RECOVERY_ACTIVE, False)),
        )

        if replan_clicked:
            active_personal = state.get("ub_custom_profile")
            recovered = apply_recovery_replan(
                base_result,
                lost_minutes=total_lost,
                additional_expense_pkr=int(extra_pkr),
                disruption_reason=(
                    f"Lost {format_minutes(total_lost)} and added {format_pkr(int(extra_pkr))}"
                ),
                personal_profile=(
                    active_personal
                    if isinstance(active_personal, PersonalProfileData)
                    else None
                ),
            )
            state["ub_agent_result"] = recovered
            state[KEY_RECOVERY_ACTIVE] = True
            state[KEY_RECOVERY_LOST_MIN] = total_lost
            state[KEY_RECOVERY_EXTRA_PKR] = int(extra_pkr)
            state[KEY_LOCAL_RECALC_BANNER] = (
                f"Replanned locally after losing {format_minutes(total_lost)} and "
                f"adding {format_pkr(int(extra_pkr))} — 0 AI requests."
            )
            sync_schedule_selection_to_recommended(state, recovered)
            st.rerun()

        if restore_clicked:
            state["ub_agent_result"] = base_result
            state[KEY_RECOVERY_ACTIVE] = False
            state[KEY_RECOVERY_LOST_MIN] = 0
            state[KEY_RECOVERY_EXTRA_PKR] = 0
            state[KEY_LOCAL_RECALC_BANNER] = "Returned to original plan — 0 AI requests."
            sync_schedule_selection_to_recommended(state, base_result)
            st.rerun()

        if state.get(KEY_RECOVERY_ACTIVE):
            comp = build_recovery_comparison(base_result, active_result)
            st.info(
                f"**Before disruption:** {comp['before_title']}  →  "
                f"**After disruption (+{format_minutes(int(state.get(KEY_RECOVERY_LOST_MIN, 0)))}, "
                f"+{format_pkr(int(state.get(KEY_RECOVERY_EXTRA_PKR, 0)))}):** {comp['after_title']}"
            )
            if comp["newly_infeasible"]:
                lines = [
                    f"- **{item['title']}** became infeasible: {'; '.join(item['reasons'])}"
                    for item in comp["newly_infeasible"]
                ]
                st.warning("**Options impacted by disruption:**\n" + "\n".join(lines))


# ---------------------------------------------------------------------------
# Manual Fallback Planning Form (When AI Extraction Is Unavailable)
# ---------------------------------------------------------------------------


def render_manual_fallback_panel(
    result: AgentDecisionResult,
    state: MutableMapping[str, Any],
    *,
    selected_profile: Optional[StudentProfile] = None,
    personal_profile: Optional[PersonalProfileData] = None,
) -> None:
    """Render compact local planning form prefilled from active profile (0 AI calls)."""
    import streamlit as st

    preserved_text = str(state.get("ub_decision_text", "")).strip()
    if preserved_text:
        st.markdown(
            (
                '<div class="ub-readonly-profile" style="display:block;">'
                '<div class="ub-rec-fact-label" style="margin-bottom:0.2rem;">'
                "Your Preserved Input (not yet extracted by AI)"
                "</div>"
                f'<div style="font-size:0.88rem;color:#0F172A;">{escape_text(preserved_text)}</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )

    active_personal = (
        personal_profile
        if (
            personal_profile is not None
            and (selected_profile is None or selected_profile.id == CUSTOM_PROFILE_ID)
        )
        else None
    )
    active_profile = (
        active_personal.profile if active_personal is not None else selected_profile
    )

    if active_personal is not None:
        base = evaluate_custom_profile_baseline(active_personal)
        fc = base["financial_forecast"]
        fs = active_personal.financial_state
        surplus_txt = (
            f"+Rs. {fc.surplus_pkr:,} surplus"
            if fc.shortfall_pkr == 0
            else f"-Rs. {fc.shortfall_pkr:,} shortfall"
        )
        st.info(
            f"**Saved Profile Baseline ({active_personal.profile.name} — Verified Locally, before new text details):** "
            f"Balance Rs. {fs.current_balance_pkr:,} · Essentials Rs. {fs.essential_daily_expense_pkr:,}/day × "
            f"{fs.days_until_allowance}d · Reserved Rs. {fs.reserved_upcoming_payments_pkr:,} · "
            f"Baseline {surplus_txt} · {len(active_personal.tasks)} saved task(s) · "
            f"{len(active_personal.fixed_commitments)} commitment(s)."
        )
    elif active_profile is not None:
        st.info(
            f"**Selected Profile Defaults ({active_profile.name}):** "
            f"Daily essentials Rs. {active_profile.default_daily_essential_pkr:,}/day · "
            f"Protected sleep {active_profile.min_sleep_minutes // 60}h. "
            "Enter your actual current balance, remaining days, and tasks below."
        )

    if active_profile is None:
        st.warning("Select a student profile above or return home to continue.")
        return

    now_pkt = datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    tomorrow_date = (now_pkt + timedelta(days=1)).date()

    # Initialize editable manual task list once per failure instance from saved personal profile
    init_sig = (id(result), active_profile.id)
    if state.get(KEY_MANUAL_FALLBACK_INIT_SIG) != init_sig:
        state[KEY_MANUAL_FALLBACK_INIT_SIG] = init_sig
        state[KEY_MANUAL_FALLBACK_TASKS] = (
            [
                {
                    "id": t.id,
                    "title": t.title,
                    "remaining_minutes": t.remaining_minutes,
                    "deadline_iso": t.deadline.astimezone(PKT_TZ).isoformat(),
                    "priority": t.priority,
                }
                for t in active_personal.tasks
            ]
            if active_personal is not None
            else []
        )
        state[KEY_MANUAL_TASK_ADDER_VERSION] = (
            int(state.get(KEY_MANUAL_TASK_ADDER_VERSION, 0)) + 1
        )

    st.markdown('<div class="ub-section-title">Manual Planning Fallback</div>', unsafe_allow_html=True)
    st.caption(
        "Because AI extraction could not run, confirm any new expenses, unexpected losses, "
        "or deadlines below to calculate your schedule and budget locally with 0 AI calls."
    )

    default_bal = active_personal.financial_state.current_balance_pkr if active_personal else 0
    default_daily = (
        active_personal.financial_state.essential_daily_expense_pkr
        if active_personal
        else active_profile.default_daily_essential_pkr
    )
    default_days = active_personal.financial_state.days_until_allowance if active_personal else 0
    default_res = (
        active_personal.financial_state.reserved_upcoming_payments_pkr if active_personal else 0
    )

    f1, f2, f3, f4 = st.columns(4)
    bal_val = int(
        f1.number_input(
            "Available Balance (PKR)",
            min_value=0,
            max_value=10_000_000,
            value=int(default_bal),
            step=100,
            key="ub_mf_balance",
        )
    )
    daily_val = int(
        f2.number_input(
            "Daily Essentials (PKR)",
            min_value=0,
            max_value=500_000,
            value=int(default_daily),
            step=50,
            key="ub_mf_daily",
        )
    )
    days_val = int(
        f3.number_input(
            "Remaining Days",
            min_value=0,
            max_value=365,
            value=int(default_days),
            step=1,
            key="ub_mf_days",
        )
    )
    res_val = int(
        f4.number_input(
            "Reserved Expenses (PKR)",
            min_value=0,
            max_value=10_000_000,
            value=int(default_res),
            step=100,
            key="ub_mf_reserved",
        )
    )

    d1, d2 = st.columns(2)
    loss_val = int(
        d1.number_input(
            "Unexpected Money Lost / Extra Expense (PKR)",
            min_value=0,
            max_value=10_000_000,
            value=0,
            step=100,
            key="ub_mf_unexpected_loss",
            help="Subtracted once from your available balance (never double-counted in reserved expenses).",
        )
    )
    time_lost_val = int(
        d2.number_input(
            "Unexpected Time Lost (minutes)",
            min_value=0,
            max_value=1440,
            value=0,
            step=15,
            key="ub_mf_time_lost",
        )
    )

    # Live deterministic financial preview (exact formula, 0 AI calls)
    rem_cash = max(0, bal_val - loss_val)
    overflow = max(0, loss_val - bal_val)
    eff_res = res_val + overflow
    ess_total = daily_val * days_val
    proj_bal = rem_cash - ess_total - eff_res
    if proj_bal >= 0:
        st.caption(
            f"Local preview: Remaining cash **Rs. {rem_cash:,}** · Essentials **Rs. {ess_total:,}** · "
            f"Reserved **Rs. {eff_res:,}** → **+Rs. {proj_bal:,} surplus**"
        )
    else:
        st.caption(
            f"Local preview: Remaining cash **Rs. {rem_cash:,}** · Essentials **Rs. {ess_total:,}** · "
            f"Reserved **Rs. {eff_res:,}** → **-Rs. {abs(proj_bal):,} shortfall**"
        )

    # Academic Tasks (prefilled + add/remove)
    st.markdown("**Academic Tasks & Deadlines**")
    manual_tasks: list[dict[str, Any]] = list(state.get(KEY_MANUAL_FALLBACK_TASKS, []))
    if manual_tasks:
        for idx, t_item in enumerate(manual_tasks):
            tc1, tc2 = st.columns([4.5, 1.0], vertical_alignment="center")
            dl_dt = datetime.fromisoformat(t_item["deadline_iso"]).astimezone(PKT_TZ)
            tc1.markdown(
                f"- **{t_item['title']}** — {format_minutes(int(t_item['remaining_minutes']))} · "
                f"Due {format_pkt_datetime(dl_dt)}"
            )
            if tc2.button(
                "Remove",
                key=f"ub_mf_rm_task_{idx}_{t_item['id']}",
                use_container_width=True,
            ):
                state[KEY_MANUAL_FALLBACK_TASKS] = [
                    x for i, x in enumerate(manual_tasks) if i != idx
                ]
                st.rerun()
    else:
        st.caption("No academic tasks listed yet. Add any assignment or presentation prep below.")

    mv = int(state.get(KEY_MANUAL_TASK_ADDER_VERSION, 0))
    mt1, mt2, mt3, mt4, mt5 = st.columns([2.0, 0.75, 0.75, 1.15, 1.0])
    new_title = mt1.text_input(
        "Add Task",
        placeholder="e.g., Presentation Prep",
        key=f"ub_mf_nt_title_{mv}",
    )
    new_hrs = int(
        mt2.number_input("Hours", min_value=0, max_value=100, value=2, step=1, key=f"ub_mf_nt_hrs_{mv}")
    )
    new_mins = int(
        mt3.number_input("Mins", min_value=0, max_value=59, value=0, step=15, key=f"ub_mf_nt_mins_{mv}")
    )
    new_date = mt4.date_input("Deadline Date", value=tomorrow_date, key=f"ub_mf_nt_date_{mv}")
    new_time = mt5.time_input(
        "Deadline Time",
        value=dt_time(16, 0),
        step=timedelta(minutes=15),
        key=f"ub_mf_nt_time_{mv}",
    )
    if st.button("+ Add Task to Manual Plan", key=f"ub_mf_add_task_{mv}"):
        tot = new_hrs * 60 + new_mins
        if not new_title.strip():
            st.error("Enter a task name before adding.")
        elif tot <= 0:
            st.error("Task workload must be greater than 0 minutes.")
        else:
            used_ids = {x["id"] for x in manual_tasks}
            tid = make_stable_slug("manual_task", new_title, used_ids)
            dl_comb = datetime.combine(
                new_date if isinstance(new_date, date) else tomorrow_date,
                new_time,
                tzinfo=PKT_TZ,
            )
            manual_tasks.append(
                {
                    "id": tid,
                    "title": new_title.strip(),
                    "remaining_minutes": tot,
                    "deadline_iso": dl_comb.isoformat(),
                    "priority": 1,
                }
            )
            state[KEY_MANUAL_FALLBACK_TASKS] = manual_tasks
            state[KEY_MANUAL_TASK_ADDER_VERSION] = mv + 1
            st.rerun()

    with st.expander("Optional: Proposed Activity Cost & Duration", expanded=False):
        oa1, oa2, oa3 = st.columns([2.0, 1.0, 1.0])
        act_title = oa1.text_input(
            "Activity Name (optional)",
            placeholder="e.g., Dinner with friends",
            key="ub_mf_act_title",
        )
        act_cost = int(
            oa2.number_input("Cost (PKR)", min_value=0, value=0, step=100, key="ub_mf_act_cost")
        )
        act_dur = int(
            oa3.number_input("Duration (min)", min_value=0, value=0, step=15, key="ub_mf_act_dur")
        )

    if st.button(
        "Calculate Locally (0 AI calls)",
        type="primary",
        key="ub_mf_calculate_btn",
        use_container_width=True,
    ):
        final_tasks = list(manual_tasks)
        if new_title.strip():
            tot = new_hrs * 60 + new_mins
            if tot <= 0:
                st.error("Pending task workload must be greater than 0 minutes.")
                return
            used_ids = {x["id"] for x in final_tasks}
            tid = make_stable_slug("manual_task", new_title, used_ids)
            dl_comb = datetime.combine(
                new_date if isinstance(new_date, date) else tomorrow_date,
                new_time,
                tzinfo=PKT_TZ,
            )
            final_tasks.append(
                {
                    "id": tid,
                    "title": new_title.strip(),
                    "remaining_minutes": tot,
                    "deadline_iso": dl_comb.isoformat(),
                    "priority": 1,
                }
            )

        task_models = [
            AcademicTask(
                id=t["id"],
                title=t["title"],
                total_duration_minutes=int(t["remaining_minutes"]),
                completed_minutes=0,
                deadline=datetime.fromisoformat(t["deadline_iso"]),
                mandatory=True,
                splittable=True,
                min_chunk_minutes=min(30, int(t["remaining_minutes"])),
                priority=int(t.get("priority", 1)),
            )
            for t in final_tasks
        ]
        if active_personal is not None:
            from core.timetable import build_effective_commitments

            commitments = build_effective_commitments(
                active_personal,
                reference_time=now_pkt,
                tasks=task_models,
            )
        else:
            commitments = []

        manual_res = run_manual_fallback_plan(
            profile=active_profile,
            current_balance_pkr=bal_val,
            essential_daily_expense_pkr=daily_val,
            days_until_allowance=days_val,
            reserved_upcoming_payments_pkr=res_val,
            unexpected_loss_pkr=loss_val,
            unexpected_time_lost_minutes=time_lost_val,
            tasks=task_models,
            fixed_commitments=commitments,
            proposed_activity_title=act_title,
            proposed_activity_cost_pkr=act_cost,
            proposed_activity_duration_minutes=act_dur,
            reference_time=now_pkt,
            prior_result=result,
        )
        state["ub_agent_result"] = manual_res
        state[KEY_BASE_AGENT_RESULT] = manual_res
        state[KEY_INITIAL_AGENT_RESULT] = manual_res
        state[KEY_RECOVERY_ACTIVE] = False
        state[KEY_RECOVERY_LOST_MIN] = 0
        state[KEY_RECOVERY_EXTRA_PKR] = 0
        state[KEY_LOCAL_RECALC_BANNER] = (
            "Calculated locally via Manual Planning Fallback — 0 AI requests."
        )
        sync_schedule_selection_to_recommended(state, manual_res)
        state[KEY_ASSUMPTION_FORM_VERSION] = (
            int(state.get(KEY_ASSUMPTION_FORM_VERSION, 0)) + 1
        )
        st.rerun()


# ---------------------------------------------------------------------------
# Master Dashboard Renderer
# ---------------------------------------------------------------------------


def render_decision_dashboard(
    result: AgentDecisionResult,
    state: MutableMapping[str, Any],
    *,
    selected_profile: Optional[StudentProfile] = None,
    personal_profile: Optional[PersonalProfileData] = None,
) -> None:
    """Render the complete executive results dashboard or actionable failure fallback."""
    import streamlit as st

    outcome = classify_agent_outcome(result)

    # Section A — Recommended Decision / Honest Status Card
    render_recommended_decision(result)

    # AI Extraction Failure (504/429/timeout/malformed): skip empty KPI cards and show Manual Fallback
    if outcome in (
        ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE,
        ResultOutcomeCategory.INVALID_AI_RESPONSE,
    ):
        tab_manual, tab_audit = st.tabs(
            ["Manual Planning (0 AI calls)", "Verification Audit"]
        )
        with tab_manual:
            render_manual_fallback_panel(
                result,
                state,
                selected_profile=selected_profile,
                personal_profile=personal_profile,
            )
        with tab_audit:
            render_audit_tab(result)
        return

    # Needs Input (no complete calculation yet): skip empty KPI cards
    if outcome == ResultOutcomeCategory.MISSING_REQUIRED_INFO:
        tab_assumptions, tab_audit = st.tabs(["Edit Assumptions", "Verification Audit"])
        with tab_assumptions:
            render_assumptions_tab(result, state)
        with tab_audit:
            render_audit_tab(result)
        return

    # Section B — Key Metrics (4 KPI cards; only when calculation actually occurred)
    render_key_metrics(result)

    # Section C — Compare Your Options
    render_option_comparison(result)

    tab_schedule, tab_finance, tab_assumptions, tab_audit = st.tabs(
        ["My Schedule", "Financial Outlook", "Edit Assumptions", "Verification Audit"]
    )
    with tab_schedule:
        render_schedule_tab(result, state)
    with tab_finance:
        render_financial_tab(result)
    with tab_assumptions:
        render_assumptions_tab(result, state)
    with tab_audit:
        render_audit_tab(result)

    # Adaptive Recovery ("Plans changed?")
    render_adaptive_recovery_section(state)
