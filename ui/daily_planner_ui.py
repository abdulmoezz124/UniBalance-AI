"""Personalized Today Dashboard, Eisenhower Priority Matrix, Day Replanner & Planned Distribution UI.

All calculations delegate to `core.daily_planner` (pure Python, ZERO Gemini calls).
All dynamic user or task text inside custom HTML blocks is escaped via `escape_text`.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import datetime, time as dt_time
from typing import Any, Callable, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from core.daily_planner import (
    DailyPlanResult,
    EisenhowerQuadrant,
    MatrixTaskItem,
    QUADRANT_METADATA,
    build_daily_plan,
    build_hostel_evening_demo,
    compare_daily_replan,
)
from core.profiles import PersonalProfileData
from core.schemas import BlockType, PKT_TZ
from ui.behavior_ui import (
    KEY_BEHAVIOR_DEMO_ACTIVE,
    init_behavior_ui_state,
    render_activity_and_insights_panel,
    render_quick_log_activity_panel,
)
from ui.spending_ui import render_my_spending_tab
from ui.voice_commands_ui import render_update_preview_panel
from ui.styles import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_NAVY,
    COLOR_RED,
    COLOR_TEAL,
    escape_text,
    format_minutes,
    format_pkt_datetime,
    format_pkr,
    status_badge_html,
)

# Per-session keys for daily replanner & Hostel Evening demo (isolated from custom profile)
KEY_DAILY_DISRUPTION_MIN = "ub_daily_disruption_min"
KEY_DAILY_DISRUPTION_MODE = "ub_daily_disruption_mode"  # "none" | "future_block" | "past_delay"
KEY_DAILY_DISRUPTION_REASON = "ub_daily_disruption_reason"
KEY_HOSTEL_DEMO_ACTIVE = "ub_hostel_demo_active"
KEY_HOSTEL_DEMO_GAMING = "ub_hostel_demo_gaming_disruption"
KEY_HOSTEL_DEMO_CUSTOM_MIN = "ub_hostel_demo_custom_min"
KEY_HOSTEL_DEMO_CUSTOM_REASON = "ub_hostel_demo_custom_reason"

_TIMELINE_LABELS: dict[BlockType, str] = {
    BlockType.ACADEMIC_TASK: "Academics",
    BlockType.FIXED_COMMITMENT: "Commitment / Disruption",
    BlockType.SLEEP: "Protected Sleep",
    BlockType.MEAL: "Meals & Relaxation",
    BlockType.BREAK: "Relaxation",
    BlockType.DECISION_OPTION: "Activity",
}

_TIMELINE_COLORS: dict[str, str] = {
    "Academics": "#0D9488",
    "Commitment / Disruption": "#475569",
    "Disruption": "#DC2626",
    "Protected Sleep": "#6366F1",
    "Meals & Relaxation": "#F59E0B",
    "Relaxation": "#D97706",
    "Activity": "#2563EB",
}

_DIST_COLORS: dict[str, str] = {
    "Academics": "#0D9488",
    "Classes": "#334155",
    "Transport": "#64748B",
    "Meals": "#F59E0B",
    "Meals & Relaxation": "#F59E0B",
    "Relaxation": "#D97706",
    "Sleep": "#6366F1",
    "Disruption / Lost Time": "#DC2626",
    "Fixed Commitments": "#475569",
    "Unallocated Time": "#CBD5E1",
}


def init_daily_planner_state(state: MutableMapping[str, Any]) -> None:
    """Initialize daily replanner and Hostel Evening simulation state keys."""
    state.setdefault(KEY_DAILY_DISRUPTION_MIN, 0)
    state.setdefault(KEY_DAILY_DISRUPTION_MODE, "none")
    state.setdefault(KEY_DAILY_DISRUPTION_REASON, "")
    state.setdefault(KEY_HOSTEL_DEMO_ACTIVE, False)
    state.setdefault(KEY_HOSTEL_DEMO_GAMING, False)
    state.setdefault(KEY_HOSTEL_DEMO_CUSTOM_MIN, 0)
    state.setdefault(KEY_HOSTEL_DEMO_CUSTOM_REASON, "")


def reset_daily_replan_state(state: MutableMapping[str, Any]) -> None:
    """Return the user's personalized daily planner to its baseline plan."""
    state[KEY_DAILY_DISRUPTION_MIN] = 0
    state[KEY_DAILY_DISRUPTION_MODE] = "none"
    state[KEY_DAILY_DISRUPTION_REASON] = ""


def activate_hostel_evening_demo(state: MutableMapping[str, Any]) -> None:
    """Enter the isolated 'Hostel Evening — Can I Still Finish?' demo (0 AI calls)."""
    init_daily_planner_state(state)
    state[KEY_BEHAVIOR_DEMO_ACTIVE] = False
    state[KEY_HOSTEL_DEMO_ACTIVE] = True
    state[KEY_HOSTEL_DEMO_GAMING] = False
    state[KEY_HOSTEL_DEMO_CUSTOM_MIN] = 0
    state[KEY_HOSTEL_DEMO_CUSTOM_REASON] = ""


def exit_hostel_evening_demo(state: MutableMapping[str, Any]) -> None:
    """Exit the Hostel Evening demo without affecting any saved custom profile."""
    state[KEY_HOSTEL_DEMO_ACTIVE] = False
    state[KEY_HOSTEL_DEMO_GAMING] = False
    state[KEY_HOSTEL_DEMO_CUSTOM_MIN] = 0
    state[KEY_HOSTEL_DEMO_CUSTOM_REASON] = ""


def _greeting_for_hour(hour: int) -> str:
    if hour < 12:
        return "Good morning"
    if hour < 17:
        return "Good afternoon"
    return "Good evening"


def _format_pkt_clock(dt: datetime) -> str:
    pkt = dt.astimezone(PKT_TZ)
    return f"{pkt.strftime('%I:%M %p').lstrip('0')} PKT"


# ---------------------------------------------------------------------------
# Sub-Components: Greeting, KPIs, Next Action, Timeline, Matrix, Distribution
# ---------------------------------------------------------------------------


def render_daily_greeting_bar(plan: DailyPlanResult) -> None:
    """Render compact personalized greeting with current PKT date/time or simulation badge."""
    import streamlit as st

    ref = plan.reference_time.astimezone(PKT_TZ)
    date_str = ref.strftime("%A, %b %d, %Y")
    clock_str = _format_pkt_clock(ref)

    if plan.is_simulation:
        badge = status_badge_html(f"Simulation Clock: {plan.simulation_label or clock_str}", "amber")
        mode_pill = status_badge_html("Demo · Python-only · 0 AI calls", "blue")
        st.markdown(
            (
                '<div class="ub-today-greet">'
                '<div>'
                '<div class="ub-home-heading" style="margin:0;">Hostel Evening — Can I Still Finish?</div>'
                f'<div class="ub-today-sub">{escape_text(date_str)} · Isolated hostel routine demonstration (never modifies your saved profile).</div>'
                "</div>"
                f'<div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;">{badge}{mode_pill}</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
    else:
        greeting = _greeting_for_hour(ref.hour)
        badge = status_badge_html("Live Daily Plan · 0 AI calls", "green")
        st.markdown(
            (
                '<div class="ub-today-greet">'
                '<div>'
                f'<div class="ub-home-heading" style="margin:0;">{escape_text(greeting)}, {escape_text(plan.profile_name)}</div>'
                f'<div class="ub-today-sub">{escape_text(date_str)} · {escape_text(clock_str)} · Bedtime target: {escape_text(_format_pkt_clock(plan.bedtime_target))}</div>'
                "</div>"
                f"<div>{badge}</div>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )


def render_next_action_card(plan: DailyPlanResult) -> None:
    """Render the prominent 'What should I do next?' card."""
    import streamlit as st

    na = plan.next_action
    mod_cls = (
        "ub-rec-red"
        if na.tone == "red"
        else ("ub-rec-amber" if na.tone == "amber" else "")
    )
    badge_label = (
        "Deadline Shortage"
        if na.tone == "red"
        else ("On Track" if na.tone == "green" else "Open Schedule")
    )
    badge_tone = na.tone if na.tone in ("green", "amber", "red", "blue") else "green"

    sugg_html = ""
    if na.recovery_suggestions:
        items = "".join(
            f"<li>{escape_text(s)}</li>" for s in na.recovery_suggestions
        )
        sugg_html = f'<ul class="ub-next-list">{items}</ul>'

    st.markdown(
        (
            f'<div class="ub-rec-card {mod_cls}" style="margin-bottom:0.65rem;">'
            '<div class="ub-rec-top">'
            '<span class="ub-rec-eyebrow">What Should I Do Next?</span>'
            f"{status_badge_html(badge_label, badge_tone)}"
            "</div>"
            f'<div class="ub-rec-title" style="font-size:1.05rem;">{escape_text(na.headline)}</div>'
            f'<p class="ub-rec-body">{escape_text(na.detail)}</p>'
            f"{sugg_html}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_daily_kpis(plan: DailyPlanResult, *, columns: int = 4) -> None:
    """Render 4 concise daily KPI cards (4-across full width or 2x2 inside split hero)."""
    import streamlit as st

    fits_all_tonight = (
        plan.pending_workload_minutes > 0
        and plan.scheduled_before_bedtime_minutes >= plan.pending_workload_minutes
        and plan.total_unfinished_minutes == 0
    )
    prod_tone = (
        "red"
        if plan.total_unfinished_minutes > 0
        else (
            "amber"
            if fits_all_tonight and plan.remaining_buffer_minutes < 45
            else "green"
        )
    )
    if plan.total_unfinished_minutes > 0:
        prod_sub = f"Short by {format_minutes(plan.total_unfinished_minutes)} (sleep protected)"
    elif plan.pending_workload_minutes > 0 and not fits_all_tonight:
        prod_sub = (
            f"{format_minutes(plan.scheduled_before_bedtime_minutes)} scheduled tonight · "
            f"before {_format_pkt_clock(plan.bedtime_target)}"
        )
    else:
        prod_sub = (
            f"Before {_format_pkt_clock(plan.bedtime_target)} "
            f"({format_minutes(plan.remaining_buffer_minutes)} buffer)"
        )

    work_tone = "red" if plan.total_unfinished_minutes > 0 else "neutral"
    if not plan.task_outcomes:
        work_sub = "No pending deadlines"
    elif fits_all_tonight:
        work_sub = f"{len(plan.task_outcomes)} active task(s) · fits tonight"
    else:
        work_sub = (
            f"{len(plan.task_outcomes)} active task(s) across upcoming dates · "
            f"{format_minutes(plan.scheduled_before_bedtime_minutes)} tonight"
        )

    infeasible_n = plan.infeasible_or_overdue_count
    tight_n = plan.tight_margin_count
    risk_tone = (
        "red"
        if infeasible_n > 0
        else ("amber" if tight_n > 0 else "green")
    )
    if infeasible_n > 0 and tight_n > 0:
        risk_val = f"{infeasible_n} infeasible · {tight_n} tight"
        risk_sub = (
            f"{infeasible_n} cannot meet deadline ({format_minutes(plan.total_unfinished_minutes)} short) "
            f"· {tight_n} feasible with <1h slack"
        )
    elif infeasible_n > 0:
        risk_val = f"{infeasible_n} infeasible"
        risk_sub = (
            f"{plan.priority_matrix.overdue_count} overdue · {format_minutes(plan.total_unfinished_minutes)} unfinished"
        )
    elif tight_n > 0:
        risk_val = f"{tight_n} tight"
        risk_sub = f"{tight_n} feasible deadline(s) with <1h slack"
    else:
        risk_val = "0"
        risk_sub = "All deadlines safe"

    fc = plan.financial_forecast
    fin_val = (
        format_pkr(fc.surplus_pkr, signed=True)
        if fc.shortfall_pkr == 0
        else f"-{format_pkr(fc.shortfall_pkr)}"
    )
    fin_tone = "green" if fc.shortfall_pkr == 0 else "red"
    fin_sub = (
        f"Supporting · {format_pkr(fc.daily_affordable_spending_pkr)}/day"
        if fc.shortfall_pkr == 0
        else "Supporting · budget shortfall"
    )

    cards = [
        ("Remaining Productive Time", format_minutes(plan.remaining_productive_minutes), prod_sub, prod_tone),
        ("Pending Academic Workload", format_minutes(plan.pending_workload_minutes), work_sub, work_tone),
        ("Deadlines at Risk", risk_val, risk_sub, risk_tone),
        ("Financial Outlook", fin_val, fin_sub, fin_tone),
    ]
    per_row = 2 if columns == 2 else 4
    for row_start in range(0, len(cards), per_row):
        row_cards = cards[row_start : row_start + per_row]
        cols = st.columns(len(row_cards))
        for col, (label, val, sub, tone) in zip(cols, row_cards):
            tone_cls = f"tone-{tone}" if tone in ("green", "amber", "red") else ""
            with col:
                st.markdown(
                    (
                        '<div class="ub-kpi-card" style="margin-bottom:0.5rem;">'
                        f'<div class="ub-kpi-label">{escape_text(label)}</div>'
                        f'<div class="ub-kpi-value {tone_cls}">{escape_text(val)}</div>'
                        f'<div class="ub-kpi-sub">{escape_text(sub)}</div>'
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )


def render_daily_timeline(plan: DailyPlanResult) -> None:
    """Render Today's chronological Plotly timeline and readable PKT agenda."""
    import streamlit as st

    blocks = plan.today_timeline_blocks
    if not blocks:
        st.info("No scheduled blocks between now and wake-up. Add tasks or routine windows in Edit Profile.")
        return

    chart_rows: list[dict[str, Any]] = []
    agenda_rows: list[dict[str, Any]] = []
    for blk in blocks:
        is_disruption = bool(blk.source_id and blk.source_id.startswith("comm_disruption_"))
        cat = "Disruption" if is_disruption else _TIMELINE_LABELS.get(blk.block_type, "Activity")
        s_pkt = blk.start_time.astimezone(PKT_TZ)
        e_pkt = blk.end_time.astimezone(PKT_TZ)
        chart_rows.append(
            {
                "Category": cat,
                "Activity": blk.title,
                "Start": s_pkt.replace(tzinfo=None),
                "End": e_pkt.replace(tzinfo=None),
                "Duration": format_minutes(blk.duration_minutes),
                "Window": f"{_format_pkt_clock(s_pkt)} – {_format_pkt_clock(e_pkt)}",
            }
        )
        agenda_rows.append(
            {
                "Start (PKT)": format_pkt_datetime(s_pkt),
                "End (PKT)": format_pkt_datetime(e_pkt),
                "Duration": format_minutes(blk.duration_minutes),
                "Activity": blk.title,
                "Category": cat,
            }
        )

    df = pd.DataFrame(chart_rows)
    fig = px.timeline(
        df,
        x_start="Start",
        x_end="End",
        y="Category",
        color="Category",
        text="Activity",
        hover_data={"Activity": True, "Window": True, "Duration": True, "Start": False, "End": False},
        color_discrete_map=_TIMELINE_COLORS,
    )
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(title="Time (Asia/Karachi — PKT)", tickformat="%I:%M %p")
    fig.update_traces(textposition="inside", insidetextanchor="middle")
    fig.update_layout(
        height=max(220, 62 * len(df["Category"].unique()) + 65),
        margin=dict(l=8, r=12, t=12, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color=COLOR_NAVY, size=12),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame(agenda_rows), use_container_width=True, hide_index=True)

    # Per-task deadline summary
    if plan.task_outcomes:
        task_rows = [
            {
                "Task": o.title,
                "Deadline (PKT)": format_pkt_datetime(o.deadline),
                "Required": format_minutes(o.required_minutes),
                "Scheduled": format_minutes(o.scheduled_minutes),
                "Unfinished": format_minutes(o.unfinished_minutes),
                "Slack": format_minutes(o.slack_minutes) if o.meets_deadline else "Shortfall",
                "Status": (
                    "Overdue"
                    if o.is_overdue_at_reference
                    else (
                        f"Short {format_minutes(o.unfinished_minutes)}"
                        if not o.meets_deadline
                        else (
                            f"Tight ({format_minutes(o.slack_minutes)} slack)"
                            if o.slack_minutes < 60
                            else "On Track"
                        )
                    )
                ),
            }
            for o in plan.task_outcomes
        ]
        st.markdown("**Deadline Feasibility Check**")
        st.dataframe(pd.DataFrame(task_rows), use_container_width=True, hide_index=True)


def render_eisenhower_matrix(plan: DailyPlanResult) -> None:
    """Render compact four-quadrant Eisenhower Priority Matrix."""
    import streamlit as st

    matrix = plan.priority_matrix
    total_active = (
        len(matrix.do_now)
        + len(matrix.schedule)
        + len(matrix.delegate_or_minimize)
        + len(matrix.defer)
    )
    if total_active == 0:
        if matrix.completed_titles:
            st.success(
                f"All {len(matrix.completed_titles)} task(s) completed: "
                + ", ".join(matrix.completed_titles)
            )
        else:
            st.info(
                "No pending academic tasks to prioritize. Add tasks with deadlines and "
                "priorities (1–5) in **Edit Profile** to populate your Eisenhower Matrix."
            )
        return

    st.caption(
        "Deterministic classification: **Important** = mandatory or Priority 1–2; "
        "**Urgent** = overdue, shortfall, due within 24h, or tight slack (≤2h). "
        "Mandatory academic deadlines are never delegated or dropped."
    )

    quads: list[tuple[EisenhowerQuadrant, list[MatrixTaskItem]]] = [
        (EisenhowerQuadrant.DO_NOW, matrix.do_now),
        (EisenhowerQuadrant.SCHEDULE, matrix.schedule),
        (EisenhowerQuadrant.DELEGATE_OR_MINIMIZE, matrix.delegate_or_minimize),
        (EisenhowerQuadrant.DEFER, matrix.defer),
    ]

    for row_pair in (quads[:2], quads[2:]):
        c_left, c_right = st.columns(2)
        for col, (q_enum, items) in zip((c_left, c_right), row_pair):
            meta = QUADRANT_METADATA[q_enum]
            with col:
                if items:
                    rows_html = "".join(
                        (
                            '<div class="ub-matrix-item">'
                            f'<div class="ub-matrix-item-top"><strong>{escape_text(it.title)}</strong>'
                            f'<span>{escape_text(format_minutes(it.remaining_minutes))} · P{it.priority}</span></div>'
                            f'<div class="ub-matrix-item-reason">{escape_text(it.reason)}</div>'
                            "</div>"
                        )
                        for it in items
                    )
                else:
                    rows_html = f'<div class="ub-matrix-empty">{escape_text(meta["guidance"])}</div>'

                st.markdown(
                    (
                        f'<div class="ub-matrix-card ub-matrix-{meta["tone"]}">'
                        '<div class="ub-matrix-head">'
                        f'<span class="ub-matrix-title">{escape_text(meta["title"])}</span>'
                        f'{status_badge_html(meta["subtitle"], meta["tone"])}'
                        "</div>"
                        f"{rows_html}"
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )

    if matrix.completed_titles:
        st.caption(
            "Completed tasks (excluded from active quadrants): "
            + ", ".join(matrix.completed_titles)
        )


def render_planned_time_distribution(plan: DailyPlanResult) -> None:
    """Render compact Plotly 'Planned Time Distribution' from actual non-overlapping blocks."""
    import streamlit as st

    if not plan.planned_distribution or plan.distribution_window_minutes <= 0:
        st.info("No planned schedule blocks available for time distribution.")
        return

    st.caption(
        f"Planned Time Distribution for the next {format_minutes(plan.distribution_window_minutes)} "
        f"({_format_pkt_clock(plan.reference_time)} through wake-up). Calculated strictly from "
        f"non-overlapping planned schedule blocks — not historical activity tracking."
    )

    df = pd.DataFrame(
        [
            {
                "Category": s.category,
                "Minutes": s.minutes,
                "Hours": round(s.minutes / 60.0, 2),
                "Label": f"{format_minutes(s.minutes)} ({s.percentage:.0f}%)",
            }
            for s in plan.planned_distribution
        ]
    )
    colors = [_DIST_COLORS.get(cat, COLOR_TEAL) for cat in df["Category"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Minutes"],
                y=df["Category"],
                orientation="h",
                marker_color=colors,
                text=df["Label"],
                textposition="outside",
                hovertemplate="%{y}: %{x} min<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(
        title="Planned Minutes (Non-Overlapping)",
        range=[0, max(df["Minutes"]) * 1.28],
    )
    fig.update_layout(
        title=dict(text="Planned Time Distribution", font=dict(size=14, color=COLOR_NAVY)),
        height=max(220, 44 * len(df) + 75),
        margin=dict(l=10, r=20, t=38, b=32),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color=COLOR_NAVY, size=12),
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Priority 4 — Adaptive Day Replanner ("Plans changed? Replan my day")
# ---------------------------------------------------------------------------


def render_daily_replan_controls(
    baseline_plan: DailyPlanResult,
    active_plan: DailyPlanResult,
    state: MutableMapping[str, Any],
    *,
    is_hostel_demo: bool = False,
) -> None:
    """Render 'Plans changed? Replan my day' with before-vs-after impact (0 AI calls)."""
    import streamlit as st

    init_daily_planner_state(state)

    if is_hostel_demo:
        gaming_on = bool(state.get(KEY_HOSTEL_DEMO_GAMING, False))
        custom_min = int(state.get(KEY_HOSTEL_DEMO_CUSTOM_MIN, 0))
        d1, d2, d3 = st.columns([1.8, 1.2, 1.2])
        if d1.button(
            "Simulate 2-Hour Gaming Disruption (5–7 PM)"
            if not gaming_on
            else "Gaming Disruption Active (5–7 PM)",
            type="primary" if not gaming_on else "secondary",
            key="ub_hostel_sim_gaming_btn",
            disabled=gaming_on,
            use_container_width=True,
        ):
            state[KEY_HOSTEL_DEMO_GAMING] = True
            state[KEY_HOSTEL_DEMO_CUSTOM_MIN] = 0
            st.rerun()
        if d2.button(
            "Return to Original Plan",
            key="ub_hostel_reset_btn",
            disabled=(not gaming_on and custom_min == 0),
            use_container_width=True,
        ):
            state[KEY_HOSTEL_DEMO_GAMING] = False
            state[KEY_HOSTEL_DEMO_CUSTOM_MIN] = 0
            state[KEY_HOSTEL_DEMO_CUSTOM_REASON] = ""
            st.rerun()
        with d3:
            st.caption("0 AI calls · Sleep & meals protected")

    # One-click action to simulate the engine-verified shorter duration when an upcoming activity causes a shortfall
    rec_short = active_plan.recommended_shorter_activity_minutes
    max_feas = active_plan.max_feasible_activity_minutes
    if (
        active_plan.disruption_mode == "future_block"
        and active_plan.total_unfinished_minutes > 0
        and max_feas is not None
        and max_feas > 0
    ):
        s_cols = st.columns([1.6, 1.6, 1.2])
        if rec_short is not None and rec_short > 0:
            buf_str = format_minutes(active_plan.recommended_shorter_buffer_minutes or 0)
            if s_cols[0].button(
                f"Try Recommended {format_minutes(rec_short)} ({buf_str} buffer)",
                type="primary",
                key=f"ub_try_rec_short_{'hd' if is_hostel_demo else 'dp'}",
                use_container_width=True,
            ):
                if is_hostel_demo:
                    state[KEY_HOSTEL_DEMO_GAMING] = False
                    state[KEY_HOSTEL_DEMO_CUSTOM_MIN] = rec_short
                    state[KEY_HOSTEL_DEMO_CUSTOM_REASON] = f"Shorter Gaming Break ({format_minutes(rec_short)})"
                    state[KEY_DAILY_DISRUPTION_MODE] = "future_block"
                else:
                    state[KEY_DAILY_DISRUPTION_MIN] = rec_short
                    state[KEY_DAILY_DISRUPTION_MODE] = "future_block"
                st.rerun()
        if s_cols[1].button(
            f"Try Verified Max {format_minutes(max_feas)} (0m buffer)",
            key=f"ub_try_max_feas_{'hd' if is_hostel_demo else 'dp'}",
            use_container_width=True,
        ):
            if is_hostel_demo:
                state[KEY_HOSTEL_DEMO_GAMING] = False
                state[KEY_HOSTEL_DEMO_CUSTOM_MIN] = max_feas
                state[KEY_HOSTEL_DEMO_CUSTOM_REASON] = f"Max Feasible Gaming ({format_minutes(max_feas)})"
                state[KEY_DAILY_DISRUPTION_MODE] = "future_block"
            else:
                state[KEY_DAILY_DISRUPTION_MIN] = max_feas
                state[KEY_DAILY_DISRUPTION_MODE] = "future_block"
            st.rerun()

    with st.expander(
        "Plans changed? Replan my day",
        expanded=bool(active_plan.disruption_applied),
    ):
        st.caption(
            "Recalculates your remaining schedule locally (0 AI calls) while protecting sleep, "
            "meals, and fixed commitments. Never double-deducts already elapsed time."
        )
        key_prefix = "ub_hd_rp" if is_hostel_demo else "ub_dp_rp"
        c1, c2, c3 = st.columns([1.1, 1.6, 1.8])
        lost_min = int(
            c1.number_input(
                "Lost time (minutes)",
                min_value=0,
                max_value=720,
                value=int(
                    state.get(KEY_HOSTEL_DEMO_CUSTOM_MIN, 0)
                    if is_hostel_demo
                    else state.get(KEY_DAILY_DISRUPTION_MIN, 0)
                ),
                step=15,
                key=f"{key_prefix}_mins",
            )
        )
        reason_txt = c2.text_input(
            "Reason (optional)",
            value=str(
                state.get(KEY_HOSTEL_DEMO_CUSTOM_REASON, "")
                if is_hostel_demo
                else state.get(KEY_DAILY_DISRUPTION_REASON, "")
            ),
            placeholder="e.g., Gaming break, unexpected errand",
            key=f"{key_prefix}_reason",
        )
        mode_choice = c3.radio(
            "Timing",
            options=["future_block", "past_delay"],
            format_func=lambda m: (
                "Upcoming / blocked window"
                if m == "future_block"
                else "Already elapsed before now (do not re-deduct)"
            ),
            horizontal=False,
            key=f"{key_prefix}_mode",
        )

        b1, b2 = st.columns([1.6, 1.2])
        if b1.button(
            "Replan My Day (0 AI calls)",
            type="primary",
            key=f"{key_prefix}_apply",
            disabled=lost_min <= 0,
            use_container_width=True,
        ):
            if is_hostel_demo:
                state[KEY_HOSTEL_DEMO_GAMING] = False
                state[KEY_HOSTEL_DEMO_CUSTOM_MIN] = lost_min
                state[KEY_HOSTEL_DEMO_CUSTOM_REASON] = reason_txt
                state[KEY_DAILY_DISRUPTION_MODE] = mode_choice
            else:
                state[KEY_DAILY_DISRUPTION_MIN] = lost_min
                state[KEY_DAILY_DISRUPTION_REASON] = reason_txt
                state[KEY_DAILY_DISRUPTION_MODE] = mode_choice
            st.rerun()

        if b2.button(
            "Return to Original Plan",
            key=f"{key_prefix}_restore",
            disabled=not active_plan.disruption_applied,
            use_container_width=True,
        ):
            if is_hostel_demo:
                state[KEY_HOSTEL_DEMO_GAMING] = False
                state[KEY_HOSTEL_DEMO_CUSTOM_MIN] = 0
                state[KEY_HOSTEL_DEMO_CUSTOM_REASON] = ""
            else:
                reset_daily_replan_state(state)
            st.rerun()

        if active_plan.disruption_applied:
            comp = compare_daily_replan(baseline_plan, active_plan)
            if active_plan.disruption_mode == "past_delay":
                st.info(
                    f"**Past delay noted ({format_minutes(active_plan.disruption_minutes)} already elapsed):** "
                    f"Elapsed time before {_format_pkt_clock(active_plan.reference_time)} is NOT deducted a second time. "
                    f"Remaining productive time: **{format_minutes(comp.after_productive_minutes)}**."
                )
            else:
                delta_str = format_minutes(abs(comp.productive_delta_minutes))
                st.info(
                    f"**Before vs After Disruption ({active_plan.disruption_reason or 'Blocked time'}):** "
                    f"Available productive time **{format_minutes(comp.before_productive_minutes)} → "
                    f"{format_minutes(comp.after_productive_minutes)}** (−{delta_str}) · "
                    f"Sleep protected: **{'Yes' if comp.sleep_protected else 'No'}**"
                )
            if comp.newly_threatened_tasks:
                st.warning(
                    "**Newly threatened deadline(s):** "
                    + ", ".join(comp.newly_threatened_tasks)
                    + f" ({format_minutes(comp.after_unfinished_minutes)} unfinished before bedtime)."
                )


# ---------------------------------------------------------------------------
# Master Views: Personalized Today Dashboard & Hostel Evening Simulation
# ---------------------------------------------------------------------------


def render_personalized_today_dashboard(
    *,
    personal: PersonalProfileData,
    state: MutableMapping[str, Any],
    render_voice_input_fn: Callable[[], bool],
    on_analyze_fn: Callable[[], None],
    render_demo_cards_fn: Callable[[], None],
    analysis_error: Optional[str] = None,
) -> None:
    """Render the personalized Today Dashboard for a selected custom profile (0 AI calls on load)."""
    import streamlit as st

    init_daily_planner_state(state)
    init_behavior_ui_state(state)
    now_pkt = datetime.now(PKT_TZ).replace(second=0, microsecond=0)

    baseline_plan = build_daily_plan(personal, reference_time=now_pkt)
    disruption_min = int(state.get(KEY_DAILY_DISRUPTION_MIN, 0))
    disruption_mode = str(state.get(KEY_DAILY_DISRUPTION_MODE, "none"))
    disruption_reason = str(state.get(KEY_DAILY_DISRUPTION_REASON, ""))

    if disruption_min > 0 and disruption_mode in ("future_block", "past_delay"):
        active_plan = build_daily_plan(
            personal,
            reference_time=now_pkt,
            disruption_minutes=disruption_min,
            disruption_mode=disruption_mode,  # type: ignore[arg-type]
            disruption_reason=disruption_reason,
        )
    else:
        active_plan = baseline_plan

    # Top-level primary 5-section navigation
    t_today, t_plan, t_money, t_insights, t_explore = st.tabs(
        ["Today", "My Plan", "Money", "Insights", "Explore"]
    )

    with t_today:
        render_daily_greeting_bar(active_plan)
        col_focus, col_voice = st.columns([1.3, 1.25], gap="large")
        with col_focus:
            render_next_action_card(active_plan)
            render_daily_kpis(active_plan, columns=2)
            st.caption("Need to replan? Open **My Plan**. Want to log time? Open **Insights**.")
        with col_voice:
            analyze_clicked = render_voice_input_fn()
            if analyze_clicked:
                on_analyze_fn()
            if analysis_error:
                st.error(analysis_error)
            render_update_preview_panel(
                personal=personal,
                state=state,
                current_text=str(state.get("ub_decision_text", "")),
                reference_time=now_pkt,
            )

    with t_plan:
        render_daily_replan_controls(
            baseline_plan, active_plan, state, is_hostel_demo=False
        )
        p_timeline, p_matrix, p_dist = st.tabs(
            ["Today's Timeline", "Priority Matrix", "Planned Time Distribution"]
        )
        with p_timeline:
            render_daily_timeline(active_plan)
        with p_matrix:
            render_eisenhower_matrix(active_plan)
        with p_dist:
            render_planned_time_distribution(active_plan)

    with t_money:
        render_my_spending_tab(
            personal=personal,
            state=state,
            reference_time=now_pkt,
        )

    with t_insights:
        render_quick_log_activity_panel(
            personal=personal,
            state=state,
            reference_time=now_pkt,
            expanded=False,
        )
        render_activity_and_insights_panel(
            personal=personal,
            state=state,
            reference_time=now_pkt,
            is_demo=False,
        )

    with t_explore:
        render_demo_cards_fn()


def render_hostel_evening_demo_view(state: MutableMapping[str, Any]) -> None:
    """Render the isolated reproducible 'Hostel Evening — Can I Still Finish?' view."""
    import streamlit as st

    init_daily_planner_state(state)
    bundle, sim_ref = build_hostel_evening_demo()

    nav_l, _sp = st.columns([1.3, 3.7])
    nav_l.button(
        "← Back to Home",
        key="ub_hostel_back_home",
        use_container_width=True,
        on_click=exit_hostel_evening_demo,
        args=(state,),
        help="Return home without modifying your personal profile or input.",
    )

    baseline_plan = build_daily_plan(
        bundle,
        reference_time=sim_ref,
        is_simulation=True,
        simulation_label="4:00 PM PKT",
    )

    gaming_on = bool(state.get(KEY_HOSTEL_DEMO_GAMING, False))
    custom_min = int(state.get(KEY_HOSTEL_DEMO_CUSTOM_MIN, 0))
    if gaming_on:
        gaming_start = sim_ref.replace(hour=17, minute=0)
        active_plan = build_daily_plan(
            bundle,
            reference_time=sim_ref,
            disruption_minutes=120,
            disruption_mode="future_block",
            disruption_start=gaming_start,
            disruption_reason="Gaming Disruption (5 PM – 7 PM)",
            is_simulation=True,
            simulation_label="4:00 PM PKT",
        )
    elif custom_min > 0:
        custom_mode = str(state.get(KEY_DAILY_DISRUPTION_MODE, "future_block"))
        if custom_mode not in ("future_block", "past_delay"):
            custom_mode = "future_block"
        gaming_start = sim_ref.replace(hour=17, minute=0) if custom_mode == "future_block" else None
        active_plan = build_daily_plan(
            bundle,
            reference_time=sim_ref,
            disruption_minutes=custom_min,
            disruption_mode=custom_mode,  # type: ignore[arg-type]
            disruption_start=gaming_start,
            disruption_reason=str(state.get(KEY_HOSTEL_DEMO_CUSTOM_REASON, "")),
            is_simulation=True,
            simulation_label="4:00 PM PKT",
        )
    else:
        active_plan = baseline_plan

    render_daily_greeting_bar(active_plan)
    st.caption(
        "Routine: Classes 8:30 AM–3:30 PM · Transport 3:30–4:00 PM · Lunch & Relaxation 4:00–5:00 PM · "
        "Dinner 8:30–9:10 PM · Protected Sleep 11:30 PM–6:30 AM. "
        "Tasks: Quiz Preparation (90m, due 10:00 PM) + Programming Assignment (180m, due 11:30 PM)."
    )

    render_next_action_card(active_plan)
    render_daily_kpis(active_plan)
    render_daily_replan_controls(
        baseline_plan, active_plan, state, is_hostel_demo=True
    )

    t_timeline, t_matrix, t_dist = st.tabs(
        ["Today's Timeline", "Priority Matrix", "Planned Time Distribution"]
    )
    with t_timeline:
        render_daily_timeline(active_plan)
    with t_matrix:
        render_eisenhower_matrix(active_plan)
    with t_dist:
        render_planned_time_distribution(active_plan)
