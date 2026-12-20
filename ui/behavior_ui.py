"""Quick Activity Recording, My Activity & Insights Analytics, and Behavior Learning Demo UI.

All calculations run locally via `core.behavior_learning` with ZERO Gemini API calls.
All dynamic text inside HTML blocks is escaped with `escape_text`.
Demo state is strictly isolated from `KEY_CUSTOM_PROFILE` and browser `localStorage`.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import date, datetime
from typing import Any, Callable, Optional
import uuid

import pandas as pd
import plotly.graph_objects as go

from core.behavior_learning import (
    BEHAVIOR_DEMO_PROFILE_ID,
    BehaviorInsight,
    BehaviorLearningSummary,
    PeriodActivitySummary,
    RoutineUpdatePreview,
    add_activity_record,
    analyze_behavior_history,
    apply_routine_duration_suggestion,
    build_behavior_learning_demo,
    build_scheduled_prefill_options,
    edit_activity_record,
    preview_routine_duration_suggestion,
    remove_activity_record,
)
from core.profiles import CUSTOM_PROFILE_ID, PersonalProfileData, ProfileValidationError
from core.schemas import (
    ACTIVITY_CATEGORY_LABELS,
    ActivityCategory,
    ActivityInputSource,
    ActivityRecord,
    PKT_TZ,
)
from ui.profile_manager import persist_custom_profile_update
from ui.styles import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_NAVY,
    COLOR_RED,
    COLOR_TEAL,
    escape_text,
    format_minutes,
    status_badge_html,
)

# Per-session UI state keys (isolated per user session)
KEY_LOG_FORM_VERSION = "ub_act_log_form_version"
KEY_LOG_SUBMISSION_TOKEN = "ub_act_log_submission_token"
KEY_LOG_FEEDBACK = "ub_act_log_feedback"  # None | ("success"|"error", str)
KEY_LOG_EDIT_ID = "ub_act_edit_id"
KEY_LOG_DELETE_CONFIRM_ID = "ub_act_delete_confirm_id"
KEY_PREVIEW_INSIGHT_ID = "ub_act_preview_insight_id"

# Isolated Behavior Learning Demo state (NEVER written to KEY_CUSTOM_PROFILE or localStorage)
KEY_BEHAVIOR_DEMO_ACTIVE = "ub_behavior_demo_active"
KEY_BEHAVIOR_DEMO_PROFILE = "ub_behavior_demo_profile"
KEY_BEHAVIOR_DEMO_REF = "ub_behavior_demo_ref"
KEY_BEHAVIOR_DEMO_PREVIEW_ID = "ub_behavior_demo_preview_id"
KEY_BEHAVIOR_DEMO_FEEDBACK = "ub_behavior_demo_feedback"

_RECORDED_CAT_COLORS: dict[str, str] = {
    "Academic study": "#0D9488",
    "University classes": "#334155",
    "Transportation": "#64748B",
    "Meals": "#F59E0B",
    "Rest and relaxation": "#059669",
    "Gaming": "#DC2626",
    "Social activities": "#2563EB",
    "Other": "#94A3B8",
}

_ALL_CATEGORIES: list[ActivityCategory] = list(ActivityCategory)


def init_behavior_ui_state(state: MutableMapping[str, Any]) -> None:
    """Initialize per-session activity logging and behavior demo keys safely."""
    state.setdefault(KEY_LOG_FORM_VERSION, 0)
    state.setdefault(KEY_LOG_SUBMISSION_TOKEN, f"tok_{uuid.uuid4().hex[:10]}")
    state.setdefault(KEY_LOG_FEEDBACK, None)
    state.setdefault(KEY_LOG_EDIT_ID, None)
    state.setdefault(KEY_LOG_DELETE_CONFIRM_ID, None)
    state.setdefault(KEY_PREVIEW_INSIGHT_ID, None)
    state.setdefault(KEY_BEHAVIOR_DEMO_ACTIVE, False)
    state.setdefault(KEY_BEHAVIOR_DEMO_PROFILE, None)
    state.setdefault(KEY_BEHAVIOR_DEMO_REF, None)
    state.setdefault(KEY_BEHAVIOR_DEMO_PREVIEW_ID, None)
    state.setdefault(KEY_BEHAVIOR_DEMO_FEEDBACK, None)


def activate_behavior_learning_demo(state: MutableMapping[str, Any]) -> None:
    """Open the isolated synthetic Behavior Learning Demo (0 AI calls, never touches personal history)."""
    init_behavior_ui_state(state)
    demo_profile, sim_ref = build_behavior_learning_demo()
    state[KEY_BEHAVIOR_DEMO_ACTIVE] = True
    state[KEY_BEHAVIOR_DEMO_PROFILE] = demo_profile
    state[KEY_BEHAVIOR_DEMO_REF] = sim_ref
    state[KEY_BEHAVIOR_DEMO_PREVIEW_ID] = None
    state[KEY_BEHAVIOR_DEMO_FEEDBACK] = None


def exit_behavior_learning_demo(state: MutableMapping[str, Any]) -> None:
    """Return home from Behavior Learning Demo without altering any personal profile."""
    state[KEY_BEHAVIOR_DEMO_ACTIVE] = False
    state[KEY_BEHAVIOR_DEMO_PREVIEW_ID] = None
    state[KEY_BEHAVIOR_DEMO_FEEDBACK] = None


def reset_behavior_learning_demo(state: MutableMapping[str, Any]) -> None:
    """Reset the isolated synthetic Behavior Learning Demo back to its initial sample data."""
    demo_profile, sim_ref = build_behavior_learning_demo()
    state[KEY_BEHAVIOR_DEMO_PROFILE] = demo_profile
    state[KEY_BEHAVIOR_DEMO_REF] = sim_ref
    state[KEY_BEHAVIOR_DEMO_PREVIEW_ID] = None
    state[KEY_BEHAVIOR_DEMO_FEEDBACK] = (
        "success",
        "Demo data reset to original synthetic observations.",
    )


def _advance_log_form(state: MutableMapping[str, Any]) -> None:
    """Rotate form version and submission token after a successful save to prevent duplicates."""
    state[KEY_LOG_FORM_VERSION] = int(state.get(KEY_LOG_FORM_VERSION, 0)) + 1
    state[KEY_LOG_SUBMISSION_TOKEN] = f"tok_{uuid.uuid4().hex[:10]}"


def _format_num(value: Optional[float]) -> str:
    if value is None:
        return "—"
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}m"
    return f"{value:.1f}m"


# ---------------------------------------------------------------------------
# 1. Quick Activity Recording ("Log Activity — What actually happened?")
# ---------------------------------------------------------------------------


def render_quick_log_activity_panel(
    personal: PersonalProfileData,
    state: MutableMapping[str, Any],
    *,
    reference_time: Optional[datetime] = None,
    expanded: bool = False,
) -> None:
    """Compact 'Log Activity / What actually happened?' recorder for the active custom profile."""
    import streamlit as st

    init_behavior_ui_state(state)
    if personal.profile.id != CUSTOM_PROFILE_ID:
        return

    now_pkt = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )

    fb = state.get(KEY_LOG_FEEDBACK)
    if isinstance(fb, tuple) and len(fb) == 2:
        kind, msg = fb
        if kind == "success":
            st.success(msg)
        else:
            st.error(msg)
        state[KEY_LOG_FEEDBACK] = None

    with st.expander("Log Activity — What actually happened?", expanded=expanded):
        st.caption(
            "Record what you actually did so UniBalance can learn your routine locally (0 AI calls). "
            "Scheduled items are never marked completed automatically."
        )
        fv = int(state.get(KEY_LOG_FORM_VERSION, 0))
        prefills = build_scheduled_prefill_options(personal, reference_time=now_pkt)

        prefill_labels = ["Custom activity (enter manually)"] + [p.label for p in prefills]
        prefill_idx = st.selectbox(
            "Prefill from today's schedule (optional)",
            options=list(range(len(prefill_labels))),
            format_func=lambda i: prefill_labels[i],
            key=f"ub_log_prefill_{fv}",
        )
        selected_prefill = prefills[prefill_idx - 1] if prefill_idx > 0 else None
        p_tag = selected_prefill.option_id if selected_prefill else "custom"

        default_name = selected_prefill.activity_name if selected_prefill else ""
        default_cat = (
            selected_prefill.category
            if selected_prefill
            else ActivityCategory.MEALS
        )
        default_planned = (
            int(selected_prefill.planned_duration_minutes)
            if (selected_prefill and selected_prefill.planned_duration_minutes)
            else 0
        )
        default_actual = default_planned if default_planned > 0 else 30

        c1, c2 = st.columns([1.6, 1.2])
        with c1:
            act_name = st.text_input(
                "Activity name",
                value=default_name,
                placeholder="e.g., Lunch, Gaming, University Commute, Studied programming",
                key=f"ub_log_name_{fv}_{p_tag}",
            )
        with c2:
            cat_idx = _ALL_CATEGORIES.index(default_cat)
            act_cat = st.selectbox(
                "Category",
                options=_ALL_CATEGORIES,
                index=cat_idx,
                format_func=lambda c: ACTIVITY_CATEGORY_LABELS[c],
                key=f"ub_log_cat_{fv}_{p_tag}",
            )

        d1, d2, d3 = st.columns([1.1, 1.2, 1.1])
        with d1:
            actual_min = int(
                st.number_input(
                    "Actual duration (min)",
                    min_value=1,
                    max_value=1440,
                    value=default_actual,
                    step=5,
                    key=f"ub_log_actual_{fv}_{p_tag}",
                )
            )
        with d2:
            planned_raw = int(
                st.number_input(
                    "Planned duration (min, 0 if unknown)",
                    min_value=0,
                    max_value=1440,
                    value=default_planned,
                    step=5,
                    key=f"ub_log_planned_{fv}_{p_tag}",
                    help="Leave 0 if you did not have a planned duration — UniBalance will not invent one.",
                )
            )
        with d3:
            act_date = st.date_input(
                "Date (PKT)",
                value=now_pkt.date(),
                key=f"ub_log_date_{fv}",
            )

        linked_task_id: Optional[str] = None
        apply_task_progress = False
        if personal.tasks:
            task_opts: list[tuple[Optional[str], str]] = [(None, "None (do not link to a task)")] + [
                (t.id, f"{t.title} ({format_minutes(t.remaining_minutes)} remaining)")
                for t in personal.tasks
            ]
            default_t_idx = 0
            if selected_prefill and selected_prefill.linked_task_id:
                for i, (tid, _) in enumerate(task_opts):
                    if tid == selected_prefill.linked_task_id:
                        default_t_idx = i
                        break
            chosen_t_idx = st.selectbox(
                "Associated academic task (optional)",
                options=list(range(len(task_opts))),
                index=default_t_idx,
                format_func=lambda i: task_opts[i][1],
                key=f"ub_log_task_{fv}_{p_tag}",
            )
            linked_task_id = task_opts[chosen_t_idx][0]
            if linked_task_id is not None:
                apply_task_progress = st.checkbox(
                    "Confirm progress: count this duration toward the linked task's completed work",
                    value=False,
                    key=f"ub_log_apply_prog_{fv}_{p_tag}",
                    help="Unchecked by default. Academic workload is only reduced when you explicitly confirm.",
                )

        notes_txt = st.text_input(
            "Notes (optional)",
            value="",
            placeholder="e.g., Mess queue was long, traffic delay, focused session",
            key=f"ub_log_notes_{fv}",
        )

        btn_c, info_c = st.columns([1.3, 2.7], vertical_alignment="center")
        save_clicked = btn_c.button(
            "Save Activity Log",
            type="primary",
            key=f"ub_log_save_btn_{fv}",
            use_container_width=True,
        )
        info_c.caption("Saved locally to your profile (and browser if Remember Me is enabled).")

        if save_clicked:
            try:
                planned_val = planned_raw if planned_raw > 0 else None
                source = (
                    ActivityInputSource.SCHEDULED_PREFILL
                    if selected_prefill is not None
                    else ActivityInputSource.MANUAL
                )
                token = str(state.get(KEY_LOG_SUBMISSION_TOKEN, f"tok_{fv}"))
                updated_personal, rec, was_dup = add_activity_record(
                    personal,
                    activity_name=act_name,
                    category=act_cat,
                    actual_duration_minutes=actual_min,
                    activity_date=act_date if isinstance(act_date, date) else now_pkt.date(),
                    planned_duration_minutes=planned_val,
                    linked_task_id=linked_task_id,
                    apply_task_progress=apply_task_progress,
                    notes=notes_txt,
                    input_source=source,
                    submission_token=token,
                    reference_time=now_pkt,
                )
                if was_dup:
                    state[KEY_LOG_FEEDBACK] = (
                        "success",
                        f"'{rec.activity_name}' was already recorded (duplicate prevented).",
                    )
                else:
                    persist_custom_profile_update(state, updated_personal)
                    prog_note = (
                        " and updated linked task progress."
                        if apply_task_progress and linked_task_id
                        else "."
                    )
                    state[KEY_LOG_FEEDBACK] = (
                        "success",
                        f"Logged '{rec.activity_name}' ({format_minutes(rec.actual_duration_minutes)})"
                        f"{prog_note}",
                    )
                _advance_log_form(state)
                st.rerun()
            except ProfileValidationError as exc:
                st.error(str(exc))


# ---------------------------------------------------------------------------
# 2. Insight Cards, Pre-Apply Preview, Charts & Editable History
# ---------------------------------------------------------------------------


def _render_routine_preview_box(
    *,
    personal: PersonalProfileData,
    insight: BehaviorInsight,
    preview: RoutineUpdatePreview,
    reference_time: datetime,
    on_confirm_apply: Callable[[PersonalProfileData, RoutineUpdatePreview], None],
    on_cancel: Callable[[], None],
    key_prefix: str,
) -> None:
    import streamlit as st

    tone = "green" if preview.safe_to_apply else "amber"
    badge = status_badge_html(
        "Safe to Apply" if preview.safe_to_apply else "Review Scheduling Impact",
        tone,
    )
    sleep_txt = "Preserved" if preview.sleep_preserved else "Conflict"
    comm_txt = (
        "No conflicts"
        if preview.commitments_conflict_free
        else f"{len(preview.commitment_conflicts)} conflict(s)"
    )
    dl_txt = (
        "All deadlines feasible"
        if preview.deadlines_still_feasible
        else f"Shortfall ({format_minutes(preview.unfinished_minutes_after)})"
    )
    st.markdown(
        (
            '<div class="ub-rec-card" style="margin:0.45rem 0 0.6rem 0;border-left:4px solid '
            f'{COLOR_GREEN if preview.safe_to_apply else COLOR_AMBER};">'
            '<div class="ub-rec-top">'
            f'<span class="ub-rec-eyebrow">Preview: Update {escape_text(preview.target_label)} '
            f'({preview.current_duration_minutes}m → {preview.suggested_duration_minutes}m)</span>'
            f"{badge}"
            "</div>"
            f'<p class="ub-rec-body">{escape_text(preview.summary_message)}</p>'
            '<div style="font-size:0.82rem;color:#334155;margin-top:0.35rem;">'
            f"<strong>Protected Sleep:</strong> {escape_text(sleep_txt)} · "
            f"<strong>Fixed Commitments:</strong> {escape_text(comm_txt)} · "
            f"<strong>Deadlines:</strong> {escape_text(dl_txt)} · "
            f"<strong>Productive Time:</strong> {escape_text(format_minutes(preview.productive_minutes_before))} → "
            f"{escape_text(format_minutes(preview.productive_minutes_after))}"
            "</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    if preview.commitment_conflicts:
        for c_msg in preview.commitment_conflicts:
            st.warning(c_msg)
    if preview.newly_at_risk_tasks:
        st.warning(
            "Newly affected deadline(s): " + ", ".join(preview.newly_at_risk_tasks)
        )

    b1, b2, _sp = st.columns([1.5, 1.0, 2.0])
    if b1.button(
        f"Confirm Apply ({preview.suggested_duration_minutes}m)",
        type="primary",
        key=f"{key_prefix}_confirm_{insight.id}",
        disabled=not preview.sleep_preserved,
        use_container_width=True,
    ):
        try:
            updated_personal, applied_preview = apply_routine_duration_suggestion(
                personal,
                insight,
                reference_time=reference_time,
            )
            on_confirm_apply(updated_personal, applied_preview)
            st.rerun()
        except ProfileValidationError as exc:
            st.error(str(exc))
    if b2.button(
        "Cancel",
        key=f"{key_prefix}_cancel_{insight.id}",
        use_container_width=True,
    ):
        on_cancel()
        st.rerun()


def _render_recorded_time_distribution_chart(period: PeriodActivitySummary) -> None:
    """Render Plotly 'Recorded Time Distribution' (strictly logged activities only)."""
    import streamlit as st

    if not period.recorded_distribution or period.total_recorded_minutes <= 0:
        st.info(f"No recorded activities for {period.period_label.lower()} yet.")
        return

    df = pd.DataFrame(
        [
            {
                "Category": s.category,
                "Minutes": s.minutes,
                "Label": f"{format_minutes(s.minutes)} ({s.percentage:.0f}%)",
            }
            for s in period.recorded_distribution
        ]
    )
    colors = [_RECORDED_CAT_COLORS.get(cat, COLOR_TEAL) for cat in df["Category"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Minutes"],
                y=df["Category"],
                orientation="h",
                marker_color=colors,
                text=df["Label"],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: %{x} min logged<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(
        title="Recorded Minutes (Logged Only)",
        range=[0, max(df["Minutes"]) * 1.5],
    )
    fig.update_layout(
        title=dict(
            text=f"Recorded Time Distribution ({period.period_label})",
            font=dict(size=14, color=COLOR_NAVY),
        ),
        height=max(220, 42 * len(df) + 75),
        margin=dict(l=8, r=32, t=42, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color=COLOR_NAVY, size=12),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Recorded Time Distribution reflects only activities you explicitly logged — distinct from "
        "Planned Time Distribution. Unlogged hours are never treated as wasted time."
    )


def _render_planned_vs_actual_chart(period: PeriodActivitySummary) -> None:
    """Render grouped bar chart comparing mean Planned vs Actual duration where planned data exists."""
    import streamlit as st

    if not period.planned_vs_actual_rows:
        st.info(
            "No activities with a planned duration in this window. Add a planned duration when "
            "logging activities to compare planned vs actual times."
        )
        return

    df = pd.DataFrame(
        [
            {
                "Activity": r.display_name,
                "Planned": r.mean_planned_minutes,
                "Actual": r.mean_actual_minutes,
                "Overrun": r.mean_overrun_minutes,
            }
            for r in period.planned_vs_actual_rows
        ]
    )
    fig = go.Figure(
        data=[
            go.Bar(
                name="Planned (avg)",
                y=df["Activity"],
                x=df["Planned"],
                orientation="h",
                marker_color="#94A3B8",
                text=[_format_num(v) for v in df["Planned"]],
                textposition="outside",
                cliponaxis=False,
            ),
            go.Bar(
                name="Actual (avg)",
                y=df["Activity"],
                x=df["Actual"],
                orientation="h",
                marker_color=COLOR_TEAL,
                text=[_format_num(v) for v in df["Actual"]],
                textposition="outside",
                cliponaxis=False,
            ),
        ]
    )
    max_x = max(df["Planned"].max(), df["Actual"].max())
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_layout(
        barmode="group",
        bargap=0.28,
        bargroupgap=0.12,
        title=dict(
            text=f"Planned vs Actual ({period.period_label})",
            font=dict(size=14, color=COLOR_NAVY),
            x=0.0,
            y=0.97,
            yanchor="top",
        ),
        xaxis=dict(title="Minutes", range=[0, max_x * 1.38]),
        height=max(245, 52 * len(df) + 92),
        margin=dict(l=8, r=28, t=68, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color=COLOR_NAVY, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    if period.records_without_plan_count > 0:
        st.caption(
            f"{period.records_without_plan_count} logged activity(ies) had no planned duration "
            "and are excluded from planned-vs-actual deltas (never invented)."
        )


def _render_activity_history_manager(
    personal: PersonalProfileData,
    records: list[ActivityRecord],
    state: MutableMapping[str, Any],
    *,
    is_demo: bool,
    reference_time: datetime,
) -> None:
    """Render recent activity history with inline Edit and confirmed Delete for personal profiles."""
    import streamlit as st

    if not records:
        st.info("No activities logged in this time window.")
        return

    edit_id = None if is_demo else state.get(KEY_LOG_EDIT_ID)
    del_id = None if is_demo else state.get(KEY_LOG_DELETE_CONFIRM_ID)

    for rec in records:
        cat_label = ACTIVITY_CATEGORY_LABELS[rec.category]
        plan_txt = (
            f"Planned {format_minutes(rec.planned_duration_minutes)} · "
            if rec.planned_duration_minutes is not None
            else "No plan · "
        )
        delta_txt = ""
        if rec.planned_duration_minutes is not None:
            diff = rec.actual_duration_minutes - rec.planned_duration_minutes
            if diff > 0:
                delta_txt = f" (+{diff}m overrun)"
            elif diff < 0:
                delta_txt = f" ({diff}m under)"
            else:
                delta_txt = " (on target)"
        notes_part = f" — {rec.notes}" if rec.notes else ""

        if is_demo:
            st.markdown(
                f"- **{escape_text(rec.activity_name)}** ({escape_text(cat_label)}, {rec.activity_date.strftime('%b %d')}) · "
                f"{plan_txt}**Actual {format_minutes(rec.actual_duration_minutes)}**{delta_txt}{escape_text(notes_part)}",
                unsafe_allow_html=False,
            )
            continue

        row_l, row_e, row_d = st.columns([4.4, 0.8, 0.85], vertical_alignment="center")
        row_l.markdown(
            f"**{rec.activity_name}** · `{cat_label}` · {rec.activity_date.strftime('%b %d')} · "
            f"{plan_txt}**Actual {format_minutes(rec.actual_duration_minutes)}**{delta_txt}"
            + (f" — *{rec.notes}*" if rec.notes else "")
        )
        if row_e.button("Edit", key=f"ub_act_edit_btn_{rec.id}", use_container_width=True):
            state[KEY_LOG_EDIT_ID] = rec.id
            state[KEY_LOG_DELETE_CONFIRM_ID] = None
            st.rerun()
        if row_d.button("Delete", key=f"ub_act_del_btn_{rec.id}", use_container_width=True):
            state[KEY_LOG_DELETE_CONFIRM_ID] = rec.id
            state[KEY_LOG_EDIT_ID] = None
            st.rerun()

        if edit_id == rec.id:
            with st.container(border=True):
                st.markdown(f"**Edit Activity: {rec.activity_name}**")
                ec1, ec2 = st.columns([1.6, 1.2])
                new_name = ec1.text_input(
                    "Activity name",
                    value=rec.activity_name,
                    key=f"ub_act_ed_name_{rec.id}",
                )
                new_cat = ec2.selectbox(
                    "Category",
                    options=_ALL_CATEGORIES,
                    index=_ALL_CATEGORIES.index(rec.category),
                    format_func=lambda c: ACTIVITY_CATEGORY_LABELS[c],
                    key=f"ub_act_ed_cat_{rec.id}",
                )
                ed1, ed2, ed3 = st.columns([1.1, 1.2, 1.1])
                new_actual = int(
                    ed1.number_input(
                        "Actual (min)",
                        min_value=1,
                        max_value=1440,
                        value=int(rec.actual_duration_minutes),
                        step=5,
                        key=f"ub_act_ed_actual_{rec.id}",
                    )
                )
                new_planned_raw = int(
                    ed2.number_input(
                        "Planned (min, 0 if none)",
                        min_value=0,
                        max_value=1440,
                        value=int(rec.planned_duration_minutes or 0),
                        step=5,
                        key=f"ub_act_ed_planned_{rec.id}",
                    )
                )
                new_date = ed3.date_input(
                    "Date (PKT)",
                    value=rec.activity_date,
                    key=f"ub_act_ed_date_{rec.id}",
                )
                new_notes = st.text_input(
                    "Notes",
                    value=rec.notes,
                    key=f"ub_act_ed_notes_{rec.id}",
                )
                eb1, eb2, _ = st.columns([1.2, 1.0, 2.2])
                if eb1.button(
                    "Save Changes",
                    type="primary",
                    key=f"ub_act_ed_save_{rec.id}",
                    use_container_width=True,
                ):
                    try:
                        updated_p, updated_r = edit_activity_record(
                            personal,
                            rec.id,
                            activity_name=new_name,
                            category=new_cat,
                            actual_duration_minutes=new_actual,
                            planned_duration_minutes=(
                                new_planned_raw if new_planned_raw > 0 else None
                            ),
                            activity_date=(
                                new_date if isinstance(new_date, date) else rec.activity_date
                            ),
                            notes=new_notes,
                            reference_time=reference_time,
                        )
                        persist_custom_profile_update(state, updated_p)
                        state[KEY_LOG_EDIT_ID] = None
                        state[KEY_LOG_FEEDBACK] = (
                            "success",
                            f"Updated '{updated_r.activity_name}' ({format_minutes(updated_r.actual_duration_minutes)}).",
                        )
                        st.rerun()
                    except ProfileValidationError as exc:
                        st.error(str(exc))
                if eb2.button("Cancel", key=f"ub_act_ed_cancel_{rec.id}", use_container_width=True):
                    state[KEY_LOG_EDIT_ID] = None
                    st.rerun()

        if del_id == rec.id:
            with st.container(border=True):
                st.warning(
                    f"Delete **{rec.activity_name}** ({format_minutes(rec.actual_duration_minutes)}, "
                    f"{rec.activity_date.strftime('%b %d')}) from your history?"
                )
                dc1, dc2, _ = st.columns([1.3, 1.0, 2.2])
                if dc1.button(
                    "Confirm Delete",
                    type="primary",
                    key=f"ub_act_del_confirm_{rec.id}",
                    use_container_width=True,
                ):
                    try:
                        updated_p, removed_r = remove_activity_record(
                            personal, rec.id, reference_time=reference_time
                        )
                        persist_custom_profile_update(state, updated_p)
                        state[KEY_LOG_DELETE_CONFIRM_ID] = None
                        state[KEY_LOG_FEEDBACK] = (
                            "success",
                            f"Deleted '{removed_r.activity_name}' from your activity history.",
                        )
                        st.rerun()
                    except ProfileValidationError as exc:
                        st.error(str(exc))
                if dc2.button("Cancel", key=f"ub_act_del_cancel_{rec.id}", use_container_width=True):
                    state[KEY_LOG_DELETE_CONFIRM_ID] = None
                    st.rerun()


def render_activity_and_insights_panel(
    personal: PersonalProfileData,
    state: MutableMapping[str, Any],
    *,
    reference_time: Optional[datetime] = None,
    is_demo: bool = False,
    demo_profile_key: Optional[str] = None,
    demo_preview_key: Optional[str] = None,
    demo_feedback_key: Optional[str] = None,
    key_prefix_override: Optional[str] = None,
) -> None:
    """Render the complete 'My Activity & Insights' analytics & recommendations section."""
    import streamlit as st

    init_behavior_ui_state(state)
    ref = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    summary: BehaviorLearningSummary = analyze_behavior_history(
        personal, reference_time=ref
    )

    st.caption(
        "Learned locally from activities you log (0 AI calls). No background tracking."
    )

    if summary.total_records == 0:
        st.markdown(
            (
                '<div class="ub-rec-card" style="margin:0.4rem 0 0.7rem 0;">'
                '<div class="ub-rec-top">'
                '<span class="ub-rec-eyebrow">Historical Behavior Learning</span>'
                f'{status_badge_html("No History Yet", "neutral")}'
                "</div>"
                '<div class="ub-rec-title" style="font-size:1.02rem;">'
                "Log a few activities so UniBalance can learn your routine."
                "</div>"
                '<p class="ub-rec-body">'
                "Use <strong>Log Activity — What actually happened?</strong> above to record "
                "real durations for meals, commute, study sessions, or gaming. After 3+ comparable "
                "observations, UniBalance computes robust median patterns and checks routine "
                "improvements against your deadlines and protected sleep."
                "</p>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        if not is_demo:
            c_demo, _sp = st.columns([1.8, 3.0])
            c_demo.button(
                "Explore Behavior Learning Demo",
                key="ub_open_bl_demo_from_empty",
                use_container_width=True,
                on_click=activate_behavior_learning_demo,
                args=(state,),
                help="See multi-day lunch, commute, and gaming learning instantly using isolated synthetic data.",
            )
        return

    # Period toggle: Today vs Last 7 Days
    default_period_idx = (
        1 if (is_demo or summary.today_summary.total_recorded_minutes == 0) else 0
    )
    key_prefix = key_prefix_override or ("ub_bl_demo" if is_demo else "ub_bl_user")
    period_choice = st.radio(
        "Activity window",
        options=["Today", "Last 7 Days"],
        index=default_period_idx,
        horizontal=True,
        key=f"{key_prefix}_period",
    )
    active_period = (
        summary.today_summary
        if period_choice == "Today"
        else summary.last_7_days_summary
    )

    # 4 Concise Activity KPI Cards
    kpi_items = [
        (
            f"Recorded Study ({period_choice})",
            format_minutes(active_period.study_minutes),
            "Confirmed academic study",
            "green" if active_period.study_minutes > 0 else "neutral",
        ),
        (
            f"Recorded Entertainment ({period_choice})",
            format_minutes(active_period.entertainment_minutes),
            "Gaming & social logged",
            "amber" if active_period.entertainment_minutes >= 90 else "neutral",
        ),
        (
            f"Total Logged ({period_choice})",
            format_minutes(active_period.total_recorded_minutes),
            f"{len(active_period.records)} activity record(s)",
            "neutral",
        ),
        (
            "Learned Insights",
            str(len(summary.insights)),
            f"From {summary.total_records} total observation(s)",
            "green" if summary.insights else "neutral",
        ),
    ]
    k_cols = st.columns(4)
    for col, (lbl, val, sub, tone) in zip(k_cols, kpi_items):
        tone_cls = f"tone-{tone}" if tone in ("green", "amber", "red") else ""
        with col:
            st.markdown(
                (
                    '<div class="ub-kpi-card" style="margin-bottom:0.55rem;">'
                    f'<div class="ub-kpi-label">{escape_text(lbl)}</div>'
                    f'<div class="ub-kpi-value {tone_cls}">{escape_text(val)}</div>'
                    f'<div class="ub-kpi-sub">{escape_text(sub)}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

    # Personalized Insight Cards + Preview & Apply Action
    if summary.insights:
        st.markdown("**Personalized Insights**")
        preview_key = (
            demo_preview_key
            if demo_preview_key is not None
            else (KEY_BEHAVIOR_DEMO_PREVIEW_ID if is_demo else KEY_PREVIEW_INSIGHT_ID)
        )
        active_preview_id = state.get(preview_key)

        for ins in summary.insights:
            type_label = {
                "routine_overrun": "Routine Pattern",
                "commute_buffer": "Commute Buffer",
                "entertainment_overrun": "Entertainment Guardrail",
                "study_summary": "Study Summary",
                "pattern_note": "Pattern Note",
            }.get(ins.insight_type, "Insight")
            mod_cls = (
                "ub-rec-amber"
                if ins.tone == "amber"
                else ("ub-rec-red" if ins.tone == "red" else "")
            )
            st.markdown(
                (
                    f'<div class="ub-rec-card {mod_cls}" style="margin-bottom:0.45rem;">'
                    '<div class="ub-rec-top">'
                    f'<span class="ub-rec-eyebrow">{escape_text(type_label)}</span>'
                    f"{status_badge_html('No auto-increase' if ins.insight_type == 'entertainment_overrun' else type_label, ins.tone)}"
                    "</div>"
                    f'<div class="ub-rec-title" style="font-size:0.98rem;">{escape_text(ins.headline)}</div>'
                    f'<p class="ub-rec-body">{escape_text(ins.detail)}</p>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
            if ins.can_apply and ins.suggested_duration_minutes is not None:
                if active_preview_id != ins.id:
                    a_btn, _sp = st.columns([2.2, 2.6])
                    if a_btn.button(
                        f"Apply Suggested Duration ({ins.current_duration_minutes}m → {ins.suggested_duration_minutes}m)",
                        key=f"{key_prefix}_apply_btn_{ins.id}",
                        use_container_width=True,
                    ):
                        state[preview_key] = ins.id
                        st.rerun()
                else:
                    try:
                        preview = preview_routine_duration_suggestion(
                            personal, ins, reference_time=ref
                        )

                        def _handle_confirm(
                            updated_p: PersonalProfileData,
                            applied_prev: RoutineUpdatePreview,
                        ) -> None:
                            if is_demo:
                                target_prof_key = demo_profile_key or KEY_BEHAVIOR_DEMO_PROFILE
                                target_fb_key = demo_feedback_key or KEY_BEHAVIOR_DEMO_FEEDBACK
                                state[target_prof_key] = updated_p
                                state[preview_key] = None
                                state[target_fb_key] = (
                                    "success",
                                    f"Applied in demo only: {applied_prev.target_label} updated "
                                    f"from {applied_prev.current_duration_minutes}m to "
                                    f"{applied_prev.suggested_duration_minutes}m (personal profile untouched).",
                                )
                            else:
                                persist_custom_profile_update(state, updated_p)
                                state[KEY_PREVIEW_INSIGHT_ID] = None
                                state[KEY_LOG_FEEDBACK] = (
                                    "success",
                                    f"Updated {applied_prev.target_label} from "
                                    f"{applied_prev.current_duration_minutes}m to "
                                    f"{applied_prev.suggested_duration_minutes}m in your profile.",
                                )

                        def _handle_cancel() -> None:
                            state[preview_key] = None

                        _render_routine_preview_box(
                            personal=personal,
                            insight=ins,
                            preview=preview,
                            reference_time=ref,
                            on_confirm_apply=_handle_confirm,
                            on_cancel=_handle_cancel,
                            key_prefix=key_prefix,
                        )
                    except ProfileValidationError as exc:
                        st.error(str(exc))
                        state[preview_key] = None
    else:
        st.info(
            "Keep logging! UniBalance needs at least 3 comparable observations of a routine "
            "activity (like Lunch or Commute) before suggesting duration updates."
        )

    # Charts: Recorded Time Distribution + Planned vs Actual
    ch_l, ch_r = st.columns(2, gap="medium")
    with ch_l:
        _render_recorded_time_distribution_chart(active_period)
    with ch_r:
        _render_planned_vs_actual_chart(active_period)

    # Comparable Pattern Statistics Table
    if summary.patterns:
        with st.expander("Learned Activity Statistics (Recent Window)", expanded=is_demo):
            pat_rows = [
                {
                    "Activity": p.display_name,
                    "Category": p.category_label,
                    "Obs": p.observation_count,
                    "Mean Actual": _format_num(p.mean_actual_minutes),
                    "Median Actual": _format_num(p.median_actual_minutes),
                    "Mean Planned": _format_num(p.mean_planned_minutes),
                    "Avg Overrun": (
                        f"{p.mean_overrun_minutes:+.1f}m"
                        if p.mean_overrun_minutes is not None
                        else "—"
                    ),
                    "Suggested": (
                        "Cap recommended"
                        if (p.is_entertainment and p.suggested_duration_minutes is not None)
                        else (
                            f"{p.suggested_duration_minutes}m"
                            if p.suggested_duration_minutes is not None
                            else "Need 3+ obs"
                        )
                    ),
                    "Trend": p.recent_trend.replace("_", " ").title(),
                }
                for p in summary.patterns
            ]
            st.dataframe(pd.DataFrame(pat_rows), use_container_width=True, hide_index=True)

    # Activity History List
    st.markdown(f"**Recorded Activities ({period_choice})**")
    _render_activity_history_manager(
        personal=personal,
        records=active_period.records,
        state=state,
        is_demo=is_demo,
        reference_time=ref,
    )


# ---------------------------------------------------------------------------
# 3. Isolated Synthetic Behavioral Learning Demo View
# ---------------------------------------------------------------------------


def render_behavior_learning_demo_view(state: MutableMapping[str, Any]) -> None:
    """Render the isolated synthetic Behavior Learning Demo (0 AI calls, never alters user profile)."""
    import streamlit as st

    init_behavior_ui_state(state)
    demo_profile = state.get(KEY_BEHAVIOR_DEMO_PROFILE)
    sim_ref = state.get(KEY_BEHAVIOR_DEMO_REF)
    if (
        not isinstance(demo_profile, PersonalProfileData)
        or demo_profile.profile.id != BEHAVIOR_DEMO_PROFILE_ID
        or not isinstance(sim_ref, datetime)
    ):
        demo_profile, sim_ref = build_behavior_learning_demo()
        state[KEY_BEHAVIOR_DEMO_PROFILE] = demo_profile
        state[KEY_BEHAVIOR_DEMO_REF] = sim_ref

    nav_l, nav_r, _sp = st.columns([1.3, 1.3, 2.4])
    nav_l.button(
        "← Back to Home",
        key="ub_bl_demo_back_home",
        use_container_width=True,
        on_click=exit_behavior_learning_demo,
        args=(state,),
        help="Return home without altering your saved personal profile or history.",
    )
    nav_r.button(
        "Reset Demo Data",
        key="ub_bl_demo_reset",
        use_container_width=True,
        on_click=reset_behavior_learning_demo,
        args=(state,),
    )

    badge_iso = status_badge_html("Synthetic Demo · 0 AI calls", "blue")
    badge_safe = status_badge_html("Isolated from Personal History", "green")
    st.markdown(
        (
            '<div class="ub-today-greet">'
            "<div>"
            '<div class="ub-home-heading" style="margin:0;">Historical Behavior Learning Demo</div>'
            '<div class="ub-today-sub">'
            "Multi-day synthetic routine history (5 lunches: 45, 50, 55, 50, 60m vs 30m planned; "
            "3 gaming overruns; 3 commutes; 4h 30m study). Never modifies your personal profile."
            "</div>"
            "</div>"
            f'<div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;">{badge_iso}{badge_safe}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    fb = state.get(KEY_BEHAVIOR_DEMO_FEEDBACK)
    if isinstance(fb, tuple) and len(fb) == 2:
        kind, msg = fb
        if kind == "success":
            st.success(msg)
        else:
            st.error(msg)
        state[KEY_BEHAVIOR_DEMO_FEEDBACK] = None

    render_activity_and_insights_panel(
        personal=demo_profile,
        state=state,
        reference_time=sim_ref,
        is_demo=True,
    )
