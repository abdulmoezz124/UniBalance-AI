"""Strictly isolated one-click Student Demo Dashboard & 8-step Contextual Tour host.

Isolation guarantees:
- Never writes to `KEY_CUSTOM_PROFILE` or browser `localStorage`.
- Never executes live Gemini calls, speech transcription, or profile JSON export.
- Uses its own namespaced session-state keys, widget keys, frozen PKT simulation clock,
  preview key, feedback key, and isolated input draft.
- Reuses real deterministic calculations (`build_daily_plan`, `render_activity_and_insights_panel`,
  `render_spending_analytics_view`, `render_daily_timeline`, `render_eisenhower_matrix`,
  `render_planned_time_distribution`).
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import datetime
from typing import Any, Callable, Optional

from core.daily_planner import build_daily_plan
from core.guided_demo import (
    GUIDED_DEMO_PROFILE_ID,
    build_guided_demo_profile,
    format_demo_clock_label,
)
from core.profiles import PersonalProfileData
from core.schemas import PKT_TZ
from core.spending_analytics import SpendingPeriod
from core.timetable import format_minute_of_day_pkt, format_weekdays_compact
from ui.behavior_ui import render_activity_and_insights_panel
from ui.daily_planner_ui import (
    render_daily_kpis,
    render_daily_timeline,
    render_eisenhower_matrix,
    render_next_action_card,
    render_planned_time_distribution,
)
from ui.onboarding_tour import (
    KEY_TOUR_ACTIVE,
    KEY_TOUR_STEP,
    KEY_WELCOME_DISMISSED,
    TOTAL_TOUR_STEPS,
    advance_tour_step,
    finish_tour,
    init_onboarding_state,
    skip_welcome_or_tour,
    start_tour,
)
from ui.spending_ui import render_spending_analytics_view
from ui.styles import escape_text, status_badge_html

# Strictly isolated namespaced session keys (never touch personal profile or storage)
KEY_GUIDED_DEMO_ACTIVE = "ub_gdemo_active"
KEY_GUIDED_DEMO_PROFILE = "ub_gdemo_profile"
KEY_GUIDED_DEMO_REF = "ub_gdemo_ref"
KEY_GUIDED_DEMO_SECTION = "ub_gdemo_section"
KEY_GUIDED_DEMO_PREVIEW_ID = "ub_gdemo_preview_id"
KEY_GUIDED_DEMO_FEEDBACK = "ub_gdemo_feedback"
KEY_GUIDED_DEMO_INPUT_DRAFT = "ub_gdemo_input_draft"

DEMO_SECTIONS: list[tuple[str, str]] = [
    ("overview", "Overview"),
    ("timeline", "Today's Timeline"),
    ("priority", "Priority Matrix"),
    ("insights", "My Activity & Insights"),
    ("spending", "My Spending"),
    ("planned", "Planned Time"),
    ("scenarios", "Try a Scenario"),
]

_TOUR_STEP_COPY: dict[int, tuple[str, str, str]] = {
    1: (
        "Where do your classes, sleep and deadlines live?",
        "overview",
        "UniBalance protects your sleep, weekly classes, and deadlines before fitting study blocks so every plan respects real limits.",
    ),
    2: (
        "What should you do right now before bed?",
        "overview",
        "UniBalance isolates tonight's realistic window from your multi-day backlog so you know what to tackle first.",
    ),
    3: (
        "How do you ask a question or report a change?",
        "overview",
        "Speak using offline voice transcription or type naturally, then review and edit your words before anything runs.",
    ),
    4: (
        "Should you ask for advice or save a real change?",
        "overview",
        "Use Analyze Decision for what-if advice without changing data, or Preview Update to review and confirm a real change.",
    ),
    5: (
        "How does tonight's timeline fit around sleep and dinner?",
        "timeline",
        "Dinner and sleep stay protected while study blocks fill only the remaining time before bed.",
    ),
    6: (
        "Why do plans slip—and how does UniBalance learn?",
        "insights",
        "Confirmed activity logs reveal where routines run longer than planned so you can adjust future estimates.",
    ),
    7: (
        "How much money is truly safe to spend?",
        "spending",
        "UniBalance separates daily essentials and reserved dues from your balance so you see what is actually spare.",
    ),
    8: (
        "What happens if you take two hours off tonight?",
        "scenarios",
        "Stress-test a two-hour break to see which deadline slips and what shorter break still fits safely.",
    ),
}


def _fmt_hm(minutes: int) -> str:
    """Format integer minutes as compact 'Xh Ym' or 'Ym'."""
    mins = max(0, int(minutes))
    h, m = divmod(mins, 60)
    if h and m:
        return f"{h}h {m}m"
    if h:
        return f"{h}h"
    return f"{m}m"


def _build_tour_step_details(
    step: int,
    demo_profile: Optional[PersonalProfileData],
    plan: Any,
) -> tuple[str, str, str]:
    """Return (question_heading, body_text, inspect_instruction) populated with live demo values."""
    heading, _sec, fallback_tip = _TOUR_STEP_COPY[step]
    if demo_profile is None or plan is None:
        return heading, fallback_tip, "Inspect the highlighted section below."

    avail_hm = _fmt_hm(getattr(plan, "remaining_productive_minutes", 0))
    sched_hm = _fmt_hm(getattr(plan, "scheduled_before_bedtime_minutes", 0))
    total_hm = _fmt_hm(getattr(plan, "pending_workload_minutes", 0))
    task_count = len(demo_profile.tasks)
    rule_count = len(demo_profile.weekly_timetable)
    sleep_start = format_minute_of_day_pkt(demo_profile.bedtime_minute_of_day)
    sleep_end = format_minute_of_day_pkt(demo_profile.wake_minute_of_day)

    if step == 1:
        body = (
            f"UniBalance protects your sleep ({sleep_start}–{sleep_end}), {rule_count} weekly timetable rules, "
            f"and {task_count} deadlines before fitting study blocks. Keeping your profile accurate means every plan "
            "respects real limits instead of wishful thinking. In your own workspace, these settings live in Profile & Settings at the top."
        )
        inspect = "Inspect: Review the sample student summary below, or leave the demo later to create your own profile."
        return heading, body, inspect

    if step == 2:
        body = (
            f"Instead of staring at {total_hm} of total pending work across {task_count} tasks, UniBalance isolates "
            f"tonight's window: {avail_hm} free before bed, with {sched_hm} scheduled now. "
            "Focusing on the top recommended block keeps tonight realistic and prevents late-night burnout."
        )
        inspect = "Inspect: Read What Should I Do Next? and the four color-coded summary cards right below."
        return heading, body, inspect

    if step == 3:
        body = (
            "Speak naturally using offline voice transcription—your audio never leaves your device—or type directly into the box. "
            f"For example, ask about tonight's {avail_hm} window or report finishing 30 minutes of study. "
            "You always review and edit your words before anything runs."
        )
        inspect = "Inspect: Edit the isolated sample draft below to see how natural-language requests start."
        return heading, body, inspect

    if step == 4:
        body = (
            "Use Analyze Decision to test a what-if—like spending Rs. 350 or taking 2 hours off—without touching your saved plan. "
            "Use Preview Update when something actually happened, so you can verify before-and-after numbers first. "
            "Both buttons are disabled here so the tour stays 100% safe."
        )
        inspect = "Inspect: Compare the two button roles and example prompts shown below."
        return heading, body, inspect

    if step == 5:
        body = (
            f"Tonight you have {avail_hm} available before {sleep_start} bedtime, with {sched_hm} placed into study blocks "
            f"while dinner and sleep stay protected. Seeing exact time blocks—rather than an unscheduled {total_hm} list—"
            "reveals right away what fits tonight and what belongs tomorrow."
        )
        inspect = "Inspect: Scan Today's Timeline below to see protected blocks and your next study slot."
        return heading, body, inspect

    if step == 6:
        lunch_logs = [
            e for e in demo_profile.activity_history if "lunch" in (e.activity_name or "").lower()
        ]
        lunch_count = len(lunch_logs) or 10
        planned_lunch = (
            next((e.planned_duration_minutes for e in lunch_logs if e.planned_duration_minutes), None)
            or 30
        )
        avg_lunch = (
            round(sum(e.actual_duration_minutes for e in lunch_logs) / len(lunch_logs))
            if lunch_logs
            else 53
        )
        body = (
            f"This student planned {planned_lunch}m for lunch, yet {lunch_count} logged lunches averaged {avg_lunch}m. "
            "When habits run longer than planned, schedules quietly break. "
            "UniBalance spots the pattern from your confirmed history and lets you preview an updated duration before saving it."
        )
        inspect = "Inspect: Open See my lunch pattern below and click Apply Suggested Duration (30m → 50m) to preview."
        return heading, body, inspect

    if step == 7:
        fin = demo_profile.financial_state
        bal = fin.current_balance_pkr
        daily = fin.essential_daily_expense_pkr
        days = fin.days_until_allowance
        essentials = daily * days
        reserved = fin.reserved_upcoming_payments_pkr
        surplus = getattr(plan, "financial_surplus_pkr", bal - essentials - reserved)
        body = (
            f"A Rs. {bal:,} balance looks comfortable until you subtract Rs. {essentials:,} for {days} days of "
            f"essentials (Rs. {daily:,} × {days}) and Rs. {reserved:,} in reserved dues, leaving Rs. {surplus:,} truly spare. "
            "Separating spare cash from essentials prevents one outing from breaking your week."
        )
        inspect = "Inspect: Check the My Spending totals and category breakdown below."
        return heading, body, inspect

    body = (
        f"With {avail_hm} free before bed and {sched_hm} of study tonight, a two-hour gaming break creates a deadline shortfall. "
        "Stress-testing the scenario shows the exact impact and finds the maximum safe break you can take "
        "without missing tomorrow's deadlines."
    )
    inspect = "Inspect: Click Explore Hostel Evening below to test the 2-hour gaming scenario and see the safe limit."
    return heading, body, inspect


# ---------------------------------------------------------------------------
# Pure, Testable State Helpers (Zero Streamlit Calls, Zero Gemini Calls)
# ---------------------------------------------------------------------------


def init_guided_demo_state(state: MutableMapping[str, Any]) -> None:
    """Initialize isolated guided-demo state keys without overwriting existing data."""
    init_onboarding_state(state)
    state.setdefault(KEY_GUIDED_DEMO_ACTIVE, False)
    state.setdefault(KEY_GUIDED_DEMO_PROFILE, None)
    state.setdefault(KEY_GUIDED_DEMO_REF, None)
    state.setdefault(KEY_GUIDED_DEMO_SECTION, "overview")
    state.setdefault(KEY_GUIDED_DEMO_PREVIEW_ID, None)
    state.setdefault(KEY_GUIDED_DEMO_FEEDBACK, None)
    state.setdefault(
        KEY_GUIDED_DEMO_INPUT_DRAFT,
        "Can I spend Rs. 350 on lunch?",
    )


def _ensure_demo_bundle(state: MutableMapping[str, Any]) -> tuple[PersonalProfileData, datetime]:
    """Return active frozen sample profile + clock, building once if absent or invalid."""
    prof = state.get(KEY_GUIDED_DEMO_PROFILE)
    ref = state.get(KEY_GUIDED_DEMO_REF)
    if (
        isinstance(prof, PersonalProfileData)
        and prof.profile.id == GUIDED_DEMO_PROFILE_ID
        and isinstance(ref, datetime)
    ):
        return prof, ref
    fresh_prof, fresh_ref = build_guided_demo_profile()
    state[KEY_GUIDED_DEMO_PROFILE] = fresh_prof
    state[KEY_GUIDED_DEMO_REF] = fresh_ref
    return fresh_prof, fresh_ref


def activate_guided_demo(
    state: MutableMapping[str, Any],
    *,
    start_with_tour: bool = False,
    section: str = "overview",
) -> None:
    """Open the isolated populated sample dashboard cleanly (0 AI calls, 0 storage writes)."""
    init_guided_demo_state(state)
    _ensure_demo_bundle(state)
    state[KEY_GUIDED_DEMO_ACTIVE] = True
    state[KEY_GUIDED_DEMO_SECTION] = section
    state[KEY_GUIDED_DEMO_PREVIEW_ID] = None
    state[KEY_GUIDED_DEMO_FEEDBACK] = None
    state[KEY_WELCOME_DISMISSED] = True
    # Ensure other standalone demo views yield cleanly
    state["ub_hostel_demo_active"] = False
    state["ub_behavior_demo_active"] = False
    if start_with_tour:
        start_tour(state, step=1)
    else:
        state[KEY_TOUR_ACTIVE] = False


def reset_guided_demo(state: MutableMapping[str, Any]) -> None:
    """Rebuild a clean isolated sample profile without touching personal data."""
    init_guided_demo_state(state)
    fresh_prof, fresh_ref = build_guided_demo_profile()
    state[KEY_GUIDED_DEMO_PROFILE] = fresh_prof
    state[KEY_GUIDED_DEMO_REF] = fresh_ref
    state[KEY_GUIDED_DEMO_PREVIEW_ID] = None
    state[KEY_GUIDED_DEMO_FEEDBACK] = (
        "success",
        "Sample student reset to original two-week synthetic data.",
    )


def exit_guided_demo(
    state: MutableMapping[str, Any],
    *,
    open_create_profile: bool = False,
) -> None:
    """Exit demo mode cleanly without modifying real profile, inputs, or storage consent."""
    state[KEY_GUIDED_DEMO_ACTIVE] = False
    state[KEY_TOUR_ACTIVE] = False
    state[KEY_GUIDED_DEMO_PREVIEW_ID] = None
    state[KEY_GUIDED_DEMO_FEEDBACK] = None
    if open_create_profile:
        from ui.profile_manager import open_profile_editor

        open_profile_editor(state, "create")


def set_guided_demo_section(state: MutableMapping[str, Any], section: str) -> None:
    """Switch the active visible section inside the sample dashboard."""
    valid = {k for k, _ in DEMO_SECTIONS}
    state[KEY_GUIDED_DEMO_SECTION] = section if section in valid else "overview"


def _render_tour_tip_banner(
    step: int,
    state: MutableMapping[str, Any],
    *,
    demo_profile: Optional[PersonalProfileData] = None,
    plan: Any = None,
) -> None:
    """Render Step N of 8 educational guide card & navigation bar directly above the active target."""
    import streamlit as st

    heading, body, inspect = _build_tour_step_details(step, demo_profile, plan)
    st.markdown(
        (
            '<div class="ub-tour-target">'
            f'<div class="ub-tour-eyebrow">Step {step} of {TOTAL_TOUR_STEPS} · Guided Walkthrough</div>'
            f'<div class="ub-tour-question">{escape_text(heading)}</div>'
            f'<p class="ub-tour-meta">{escape_text(body)}</p>'
            f'<p class="ub-tour-inspect">{escape_text(inspect)}</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    cols = st.columns([1.0, 1.1, 1.0, 2.3])
    if step > 1:
        cols[0].button(
            "Back",
            key=f"ub_gdemo_tour_back_{step}",
            use_container_width=True,
            on_click=advance_tour_step,
            args=(state, -1),
        )
    if step < TOTAL_TOUR_STEPS:
        cols[1].button(
            "Next",
            type="primary",
            key=f"ub_gdemo_tour_next_{step}",
            use_container_width=True,
            on_click=advance_tour_step,
            args=(state, 1),
        )
    else:
        cols[1].button(
            "Finish",
            type="primary",
            key="ub_gdemo_tour_finish",
            use_container_width=True,
            on_click=finish_tour,
            args=(state,),
        )
    cols[2].button(
        "Skip",
        key=f"ub_gdemo_tour_skip_{step}",
        use_container_width=True,
        on_click=skip_welcome_or_tour,
        args=(state,),
    )


def _render_sample_profile_summary(
    demo_profile: PersonalProfileData,
    state: MutableMapping[str, Any],
) -> None:
    """Render the real sample profile summary (weekly rules, sleep, deadlines) + safe Exit-to-Create."""
    import streamlit as st

    sleep_txt = (
        f"{format_minute_of_day_pkt(demo_profile.bedtime_minute_of_day)}–"
        f"{format_minute_of_day_pkt(demo_profile.wake_minute_of_day)} PKT"
    )
    rule_parts = [
        f"{r.label} ({format_weekdays_compact(r.weekdays)} {format_minute_of_day_pkt(r.start_minute_of_day)}–{format_minute_of_day_pkt(r.end_minute_of_day)})"
        for r in demo_profile.weekly_timetable
    ]
    st.markdown(
        (
            '<div class="ub-readonly-profile">'
            '<div class="ub-readonly-profile-main">'
            f'{status_badge_html("Sample Profile · Isolated", "blue")}'
            f'<strong>{escape_text(demo_profile.profile.name)}</strong>'
            f'<span>— Hostel Student ({escape_text(demo_profile.profile.city)})</span>'
            '</div>'
            f'<div class="ub-readonly-profile-meta">'
            f'Sleep: {escape_text(sleep_txt)} · '
            f'{len(demo_profile.tasks)} active task(s) · '
            f'{len(demo_profile.fixed_commitments)} one-off(s) · '
            f'Weekly: {escape_text("; ".join(rule_parts))}'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    c_new, _sp = st.columns([1.8, 3.2])
    c_new.button(
        "Leave Demo & Create My Profile",
        key="ub_gdemo_leave_create",
        use_container_width=True,
        on_click=exit_guided_demo,
        kwargs={"state": state, "open_create_profile": True},
    )


def _render_demo_input_showcase(state: MutableMapping[str, Any], *, highlight_step: int) -> None:
    """Show the real voice/text input concept with an isolated draft (no mic start, no real submissions)."""
    import streamlit as st

    if highlight_step == 3:
        st.caption("Microphone recording is paused inside the sample walkthrough. Try editing the isolated draft below:")
        st.text_area(
            "Sample draft (isolated — does not change your real profile or input)",
            key=KEY_GUIDED_DEMO_INPUT_DRAFT,
            height=96,
        )
    else:
        st.markdown(
            "- **Compare only:** `Can I spend Rs. 350 on lunch?` → **Analyze Decision** (compares options without changing data)\n"
            "- **Save a change:** `I spent Rs. 350 on lunch` → **Preview Update** (shows before/after, waits for **Confirm Update**)"
        )
        b1, b2, b3 = st.columns([1.55, 1.5, 1.15])
        b1.button("Analyze Decision", type="primary", key="ub_gdemo_ex_analyze", disabled=True, use_container_width=True)
        b2.button("Preview Update", key="ub_gdemo_ex_preview", disabled=True, use_container_width=True)
        b3.button("Clear Input", key="ub_gdemo_ex_clear", disabled=True, use_container_width=True)
        st.caption("Disabled inside the guided sample so no AI request or real change is ever sent.")


def render_guided_demo_view(
    state: MutableMapping[str, Any],
    *,
    on_launch_hostel_demo: Callable[[], None],
    on_launch_behavior_demo: Callable[[], None],
    render_original_scenarios_fn: Optional[Callable[[], None]] = None,
) -> None:
    """Render the complete isolated Student Demo Dashboard & contextual 8-step tour."""
    import streamlit as st

    init_guided_demo_state(state)
    demo_profile, sim_now = _ensure_demo_bundle(state)
    tour_active = bool(state.get(KEY_TOUR_ACTIVE, False))
    tour_step = max(1, min(TOTAL_TOUR_STEPS, int(state.get(KEY_TOUR_STEP, 1))))

    # Top bar: truthful clock label + Exit / Reset / Replay tour
    clock_label = format_demo_clock_label(sim_now)
    st.markdown(
        (
            '<div class="ub-today-greet">'
            '<div>'
            '<div class="ub-home-heading" style="margin:0;">Student Demo Dashboard</div>'
            f'<div class="ub-today-sub">{escape_text(clock_label)}</div>'
            '</div>'
            f'<div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;">'
            f'{status_badge_html("0 AI calls · Isolated Sample", "blue")}'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    top_exit, top_reset, top_tour, _sp = st.columns([1.15, 1.2, 1.3, 2.0])
    top_exit.button(
        "Exit demo",
        key="ub_gdemo_exit",
        use_container_width=True,
        on_click=exit_guided_demo,
        args=(state,),
    )
    top_reset.button(
        "Reset demo",
        key="ub_gdemo_reset",
        use_container_width=True,
        on_click=reset_guided_demo,
        args=(state,),
    )
    if not tour_active:
        top_tour.button(
            "Replay tour",
            key="ub_gdemo_replay_tour",
            use_container_width=True,
            on_click=start_tour,
            args=(state, 1),
        )

    fb = state.get(KEY_GUIDED_DEMO_FEEDBACK)
    if isinstance(fb, tuple) and len(fb) == 2:
        kind, msg = fb
        if kind == "success":
            st.success(msg)
        else:
            st.error(msg)
        state[KEY_GUIDED_DEMO_FEEDBACK] = None

    plan = build_daily_plan(
        demo_profile,
        reference_time=sim_now,
        is_simulation=True,
        simulation_label="8:08 PM PKT",
    )

    # Determine which real section is rendered right now
    if tour_active:
        _title, active_section, _tip = _TOUR_STEP_COPY[tour_step]
    else:
        active_section = str(state.get(KEY_GUIDED_DEMO_SECTION, "overview"))
        # Compact native section navigation (real visible swap, never hidden tabs)
        _nav_weights = {
            "overview": 0.95,
            "timeline": 1.28,
            "priority": 1.15,
            "insights": 1.72,
            "spending": 1.02,
            "planned": 1.08,
            "scenarios": 1.18,
        }
        nav_cols = st.columns([_nav_weights[k] for k, _ in DEMO_SECTIONS])
        for col, (sec_key, sec_label) in zip(nav_cols, DEMO_SECTIONS):
            col.button(
                sec_label,
                key=f"ub_gdemo_nav_{sec_key}",
                type="primary" if active_section == sec_key else "secondary",
                use_container_width=True,
                on_click=set_guided_demo_section,
                args=(state, sec_key),
            )

    # --- Contextual Tour Rendering (tip sits directly adjacent to the real target) ---
    if tour_active:
        st.progress(tour_step / float(TOTAL_TOUR_STEPS))
        _render_tour_tip_banner(tour_step, state, demo_profile=demo_profile, plan=plan)
        if tour_step == 1:
            with st.container(border=True):
                _render_sample_profile_summary(demo_profile, state)
        elif tour_step == 2:
            with st.container(border=True):
                render_next_action_card(plan)
                render_daily_kpis(plan, columns=4)
        elif tour_step == 3:
            with st.container(border=True):
                _render_demo_input_showcase(state, highlight_step=3)
        elif tour_step == 4:
            with st.container(border=True):
                _render_demo_input_showcase(state, highlight_step=4)
        elif tour_step == 5:
            with st.container(border=True):
                render_daily_timeline(plan)
        elif tour_step == 6:
            with st.container(border=True):
                render_activity_and_insights_panel(
                    personal=demo_profile,
                    state=state,
                    reference_time=sim_now,
                    is_demo=True,
                    demo_profile_key=KEY_GUIDED_DEMO_PROFILE,
                    demo_preview_key=KEY_GUIDED_DEMO_PREVIEW_ID,
                    demo_feedback_key=KEY_GUIDED_DEMO_FEEDBACK,
                    key_prefix_override="ub_gdemo_bl",
                )
        elif tour_step == 7:
            with st.container(border=True):
                render_spending_analytics_view(
                    personal=demo_profile,
                    reference_time=sim_now,
                    key_prefix="ub_gdemo_spend",
                    default_period=SpendingPeriod.TODAY,
                )
        elif tour_step == 8:
            with st.container(border=True):
                if render_original_scenarios_fn is not None:
                    render_original_scenarios_fn()
                else:
                    c_h, c_b = st.columns(2)
                    c_h.button(
                        "Explore Hostel Evening",
                        type="primary",
                        key="ub_gdemo_tour_launch_hostel",
                        use_container_width=True,
                        on_click=on_launch_hostel_demo,
                    )
                    c_b.button(
                        "Explore Behavior Learning",
                        key="ub_gdemo_tour_launch_behavior",
                        use_container_width=True,
                        on_click=on_launch_behavior_demo,
                    )
        return

    # --- Normal Isolated Demo Navigation Mode ---
    if active_section == "overview":
        _render_sample_profile_summary(demo_profile, state)
        render_next_action_card(plan)
        cta_l, cta_s, _sp = st.columns([1.8, 1.5, 2.2])
        cta_l.button(
            "See my lunch pattern",
            type="primary",
            key="ub_gdemo_cta_lunch",
            use_container_width=True,
            on_click=set_guided_demo_section,
            args=(state, "insights"),
        )
        cta_s.button(
            "Open My Spending",
            key="ub_gdemo_cta_spending",
            use_container_width=True,
            on_click=set_guided_demo_section,
            args=(state, "spending"),
        )
        render_daily_kpis(plan, columns=4)
        st.caption(
            "Isolated two-week sample (110 logged activities, 50 financial entries, 6 tasks, "
            "2 weekday rules, 4 one-offs). Use the buttons above to inspect Timeline, Priority Matrix, "
            "My Activity & Insights, My Spending, Planned Time, or Try a Scenario."
        )
    elif active_section == "timeline":
        render_daily_timeline(plan)
    elif active_section == "priority":
        render_eisenhower_matrix(plan)
    elif active_section == "insights":
        render_activity_and_insights_panel(
            personal=demo_profile,
            state=state,
            reference_time=sim_now,
            is_demo=True,
            demo_profile_key=KEY_GUIDED_DEMO_PROFILE,
            demo_preview_key=KEY_GUIDED_DEMO_PREVIEW_ID,
            demo_feedback_key=KEY_GUIDED_DEMO_FEEDBACK,
            key_prefix_override="ub_gdemo_bl",
        )
    elif active_section == "spending":
        render_spending_analytics_view(
            personal=demo_profile,
            reference_time=sim_now,
            key_prefix="ub_gdemo_spend",
            default_period=SpendingPeriod.TODAY,
        )
    elif active_section == "planned":
        render_planned_time_distribution(plan)
    elif active_section == "scenarios":
        if render_original_scenarios_fn is not None:
            render_original_scenarios_fn()
        else:
            c_h, c_b = st.columns(2)
            c_h.button("Explore Hostel Evening", type="primary", key="ub_gdemo_sc_hostel", use_container_width=True, on_click=on_launch_hostel_demo)
            c_b.button("Explore Behavior Learning", key="ub_gdemo_sc_behavior", use_container_width=True, on_click=on_launch_behavior_demo)
