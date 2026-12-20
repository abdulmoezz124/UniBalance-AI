"""UniBalance AI — Professional Student Decision & Digital Wellbeing Dashboard."""

from __future__ import annotations

from datetime import datetime
import time

import streamlit as st

from core.agent import (
    ResultOutcomeCategory,
    classify_agent_outcome,
    run_structured_scenario_agent,
)
from core.engine import load_demo_profiles, load_demo_scenarios
from core.profiles import CUSTOM_PROFILE_ID
from core.schemas import DecisionScenario, PKT_TZ
from services.browser_storage import mount_browser_storage_bridge
from services.gemini_service import GeminiService
from ui.behavior_ui import (
    KEY_BEHAVIOR_DEMO_ACTIVE,
    activate_behavior_learning_demo,
    init_behavior_ui_state,
    render_behavior_learning_demo_view,
)
from ui.voice_commands_ui import (
    init_voice_command_state,
    request_update_preview,
)
from ui.daily_planner_ui import (
    KEY_HOSTEL_DEMO_ACTIVE,
    activate_hostel_evening_demo,
    init_daily_planner_state,
    render_hostel_evening_demo_view,
    render_personalized_today_dashboard,
)
from ui.dashboard import (
    KEY_ASSUMPTION_FORM_VERSION,
    KEY_BASE_AGENT_RESULT,
    KEY_INITIAL_AGENT_RESULT,
    KEY_LOCAL_RECALC_BANNER,
    KEY_RECOVERY_ACTIVE,
    KEY_RECOVERY_EXTRA_PKR,
    KEY_RECOVERY_LOST_MIN,
    render_decision_dashboard,
    sync_schedule_selection_to_recommended,
)
from ui.profile_manager import (
    KEY_CUSTOM_PROFILE,
    KEY_PENDING_PROFILE_SELECT,
    KEY_PROFILE_FEEDBACK,
    get_available_profiles,
    get_custom_profile,
    open_profile_editor,
)
from ui.guided_demo_ui import (
    KEY_GUIDED_DEMO_ACTIVE,
    activate_guided_demo,
    init_guided_demo_state,
    render_guided_demo_view,
)
from ui.onboarding_tour import (
    init_onboarding_state,
    render_home_welcome_and_tour,
)
from ui.styles import (
    escape_text,
    inject_styles,
    render_brand_header,
    status_badge_html,
)
from ui.voice_input import (
    KEY_ACTIVE_DEMO_ID,
    KEY_ACTIVE_DEMO_PROFILE_ID,
    KEY_ACTIVE_PROFILE_ID,
    KEY_AGENT_RESULT,
    KEY_ANALYSIS_ELAPSED_MS,
    KEY_ANALYSIS_ERROR,
    KEY_DECISION_TEXT,
    KEY_SELECTED_PROFILE_ID,
    activate_demo_scenario,
    clear_input_state,
    clear_result_state,
    init_input_state,
    render_profile_selector,
    render_readonly_demo_profile,
    render_voice_and_text_input,
    return_to_home,
    submit_decision_analysis,
)

st.set_page_config(
    page_title="UniBalance AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_DEMO_ICONS: dict[str, str] = {
    "scenario_a_dinner_vs_deadlines": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/>'
        '<line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>'
    ),
    "scenario_b_lost_three_hours": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'
    ),
    "scenario_c_purchase_vs_survival": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 12V7H5a2 2 0 0 1 0-4h14v4"/><path d="M3 5v14a2 2 0 0 0 2 2h16v-5"/>'
        '<path d="M18 12a2 2 0 0 0 0 4h4v-4Z"/></svg>'
    ),
}

_DEMO_METADATA: dict[str, dict[str, str]] = {
    "scenario_a_dinner_vs_deadlines": {
        "short_title": "Dinner vs Deadlines",
        "tag": "Budget & Time",
        "blurb": "Rs. 3,000 for 5 days, two deadlines, and an Rs. 800 dinner invite.",
        "cta": "Explore Dinner vs Deadlines",
    },
    "scenario_b_lost_three_hours": {
        "short_title": "Lost Three Hours",
        "tag": "Recovery",
        "blurb": "Three hours lost to delays with a case study due tonight.",
        "cta": "Explore Lost Three Hours",
    },
    "scenario_c_purchase_vs_survival": {
        "short_title": "Purchase vs Financial Survival",
        "tag": "Runway",
        "blurb": "Rs. 5,500 headphones vs 10 days of essentials and reserved dues.",
        "cta": "Explore Purchase vs Survival",
    },
}


@st.cache_data(show_spinner=False)
def _load_profiles():
    return load_demo_profiles()


def _load_current_demo_scenarios() -> list[DecisionScenario]:
    """Resolve relative demo scenarios dynamically for today's date in Asia/Karachi."""
    return load_demo_scenarios(reference_time=datetime.now(PKT_TZ))


def _on_select_demo(scenario: DecisionScenario) -> None:
    """Callback running before widgets instantiate so profile selector updates cleanly."""
    st.session_state[KEY_HOSTEL_DEMO_ACTIVE] = False
    st.session_state[KEY_BEHAVIOR_DEMO_ACTIVE] = False
    activate_demo_scenario(st.session_state, scenario)


def _on_select_behavior_demo() -> None:
    """Open the isolated synthetic Behavior Learning Demo cleanly."""
    st.session_state[KEY_HOSTEL_DEMO_ACTIVE] = False
    activate_behavior_learning_demo(st.session_state)


def _render_demo_cards(
    scenarios: list[DecisionScenario],
    *,
    compact: bool = False,
    stacked: bool = False,
) -> None:
    """Render one-click Hostel Evening simulation + three decision demo cards (Python-only, 0 AI calls)."""
    st.markdown(
        '<div class="ub-field-head" style="margin-bottom:0.2rem;">'
        '<span class="ub-home-heading" style="margin:0;">Try a Scenario</span>'
        f'{status_badge_html("Demo · Python-only", "blue")}'
        "</div>"
        '<p class="ub-home-sub">'
        "Explore realistic student schedules and decisions with instant calculations. "
        "Each demo uses its own sample student and never alters your personal profile."
        "</p>",
        unsafe_allow_html=True,
    )

    hostel_icon = (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'
    )
    behavior_icon = (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/></svg>'
    )
    hostel_card_html = (
        '<div class="ub-demo-card">'
        '<div class="ub-demo-top">'
        f'<span class="ub-demo-icon">{hostel_icon}</span>'
        '<span class="ub-demo-title">Hostel Evening — Can I Still Finish?</span>'
        f'<span style="margin-left:auto;">{status_badge_html("Daily Planner", "green")}</span>'
        "</div>"
        '<p class="ub-demo-desc">4 PM hostel routine, Quiz Prep (90m) + Assignment (3h), and a 2h gaming disruption.</p>'
        '<p class="ub-demo-student">Hostel Student · Simulation Clock 4:00 PM PKT</p>'
        "</div>"
    )
    behavior_card_html = (
        '<div class="ub-demo-card">'
        '<div class="ub-demo-top">'
        f'<span class="ub-demo-icon">{behavior_icon}</span>'
        '<span class="ub-demo-title">Behavior Learning Demo</span>'
        f'<span style="margin-left:auto;">{status_badge_html("Habit Insights", "blue")}</span>'
        "</div>"
        '<p class="ub-demo-desc">Multi-day logged lunch (52m avg vs 30m planned), commute, and gaming overrun insights.</p>'
        '<p class="ub-demo-student">Saad · Synthetic History (Isolated from Personal Data)</p>'
        "</div>"
    )

    if stacked:
        st.markdown(hostel_card_html, unsafe_allow_html=True)
        st.button(
            "Explore Hostel Evening",
            key=f"ub_demo_btn_hostel_evening_{'c' if compact else 'h'}",
            use_container_width=True,
            on_click=activate_hostel_evening_demo,
            args=(st.session_state,),
        )
        st.markdown('<div class="ub-demo-spacer"></div>', unsafe_allow_html=True)
        st.markdown(behavior_card_html, unsafe_allow_html=True)
        st.button(
            "Explore Behavior Learning",
            key=f"ub_demo_btn_behavior_learning_{'c' if compact else 'h'}",
            use_container_width=True,
            on_click=_on_select_behavior_demo,
        )
        st.markdown('<div class="ub-demo-spacer"></div>', unsafe_allow_html=True)
        containers = [st.container() for _ in scenarios]
    else:
        top_c1, top_c2 = st.columns(2)
        with top_c1:
            st.markdown(hostel_card_html, unsafe_allow_html=True)
            st.button(
                "Explore Hostel Evening",
                key=f"ub_demo_btn_hostel_evening_{'c' if compact else 'h'}",
                use_container_width=True,
                on_click=activate_hostel_evening_demo,
                args=(st.session_state,),
            )
        with top_c2:
            st.markdown(behavior_card_html, unsafe_allow_html=True)
            st.button(
                "Explore Behavior Learning",
                key=f"ub_demo_btn_behavior_learning_{'c' if compact else 'h'}",
                use_container_width=True,
                on_click=_on_select_behavior_demo,
            )
        st.markdown('<div class="ub-demo-spacer"></div>', unsafe_allow_html=True)
        containers = list(st.columns(len(scenarios)))

    for idx, (container, sc) in enumerate(zip(containers, scenarios)):
        meta = _DEMO_METADATA.get(
            sc.id,
            {
                "short_title": sc.title,
                "tag": "Demo",
                "blurb": sc.description,
                "cta": f"Load {sc.title}",
            },
        )
        icon_svg = _DEMO_ICONS.get(sc.id, "")
        role_label = sc.profile.student_type.replace("_", " ").title()
        student_line = f"{sc.profile.name} · {role_label} ({sc.profile.city})"
        with container:
            st.markdown(
                f"""
                <div class="ub-demo-card">
                    <div class="ub-demo-top">
                        <span class="ub-demo-icon">{icon_svg}</span>
                        <span class="ub-demo-title">{escape_text(meta["short_title"])}</span>
                        <span style="margin-left:auto;">{status_badge_html(meta["tag"], "neutral")}</span>
                    </div>
                    <p class="ub-demo-desc">{escape_text(meta["blurb"])}</p>
                    <p class="ub-demo-student">{escape_text(student_line)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                meta["cta"],
                key=f"ub_demo_btn_{sc.id}_{'c' if compact else 'h'}",
                use_container_width=True,
                on_click=_on_select_demo,
                args=(sc,),
            )
            if stacked and idx < len(scenarios) - 1:
                st.markdown('<div class="ub-demo-spacer"></div>', unsafe_allow_html=True)


def _run_ai_on_active_demo(scenario: DecisionScenario) -> None:
    """Explicitly invoke Gemini proposal generation on the currently loaded demo scenario."""
    start_perf = time.perf_counter()
    with st.spinner("Generating AI alternatives with Gemini and verifying in Python..."):
        ai_result = run_structured_scenario_agent(
            scenario,
            gemini_service=GeminiService(),
            user_preferences=[
                "Balance academic deadlines, financial survival, and reasonable personal wellbeing."
            ],
            python_only=False,
        )
    elapsed = int((time.perf_counter() - start_perf) * 1000)
    st.session_state[KEY_AGENT_RESULT] = ai_result
    st.session_state[KEY_BASE_AGENT_RESULT] = ai_result
    st.session_state[KEY_INITIAL_AGENT_RESULT] = ai_result
    st.session_state[KEY_LOCAL_RECALC_BANNER] = None
    st.session_state[KEY_RECOVERY_ACTIVE] = False
    st.session_state[KEY_RECOVERY_LOST_MIN] = 0
    st.session_state[KEY_RECOVERY_EXTRA_PKR] = 0
    st.session_state[KEY_ANALYSIS_ELAPSED_MS] = elapsed
    sync_schedule_selection_to_recommended(st.session_state, ai_result)
    st.session_state[KEY_ASSUMPTION_FORM_VERSION] = (
        int(st.session_state.get(KEY_ASSUMPTION_FORM_VERSION, 0)) + 1
    )
    st.rerun()


def main() -> None:
    inject_styles()

    profiles = _load_profiles()
    demo_scenarios = _load_current_demo_scenarios()
    init_input_state(
        st.session_state,
        default_profile_id=profiles[0].id if profiles else None,
    )
    init_daily_planner_state(st.session_state)
    init_behavior_ui_state(st.session_state)
    init_voice_command_state(st.session_state)
    init_onboarding_state(st.session_state)
    init_guided_demo_state(st.session_state)

    # Mount invisible localStorage bridge BEFORE profile selector so restoration & save confirmations apply immediately
    mount_browser_storage_bridge(
        st.session_state,
        custom_profile_key=KEY_CUSTOM_PROFILE,
        active_profile_key=KEY_ACTIVE_PROFILE_ID,
        pending_select_key=KEY_PENDING_PROFILE_SELECT,
        feedback_key=KEY_PROFILE_FEEDBACK,
    )

    active_result = st.session_state.get(KEY_AGENT_RESULT)
    active_demo_id = st.session_state.get(KEY_ACTIVE_DEMO_ID)
    hostel_demo_active = bool(st.session_state.get(KEY_HOSTEL_DEMO_ACTIVE, False))
    behavior_demo_active = bool(st.session_state.get(KEY_BEHAVIOR_DEMO_ACTIVE, False))
    guided_demo_active = bool(st.session_state.get(KEY_GUIDED_DEMO_ACTIVE, False))

    # Compact brand header with official wordmark logo and truthful contextual mode badge
    header_badge = None
    active_outcome = (
        classify_agent_outcome(active_result) if active_result is not None else None
    )
    if behavior_demo_active and active_result is None:
        header_badge = ("Behavior Learning Demo", "blue")
    elif hostel_demo_active and active_result is None:
        header_badge = ("Hostel Simulation · 4 PM", "amber")
    elif guided_demo_active and active_result is None:
        header_badge = ("Sample Demo · Simulated", "blue")
    elif active_result is not None:
        if active_outcome == ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE:
            header_badge = ("AI Unavailable", "amber")
        elif active_outcome == ResultOutcomeCategory.INVALID_AI_RESPONSE:
            header_badge = ("Invalid AI Output", "amber")
        elif active_outcome == ResultOutcomeCategory.MISSING_REQUIRED_INFO:
            header_badge = ("Needs Input", "amber")
        elif active_result.manual_fallback_used:
            header_badge = ("Local Manual Plan", "blue")
        elif active_outcome == ResultOutcomeCategory.GENUINE_INFEASIBILITY:
            header_badge = ("No Feasible Plan", "red")
        elif active_demo_id and active_result.metrics.python_only_mode:
            header_badge = ("Demo Scenario", "blue")
        elif active_outcome == ResultOutcomeCategory.DETERMINISTIC_FALLBACK or active_result.metrics.python_only_mode:
            header_badge = ("Local Fallback", "amber")
        elif (
            active_result.recommendation is not None
            and active_result.recommendation.recommended_option_id is not None
        ):
            header_badge = ("AI + Verified", "green")
        else:
            header_badge = ("Analysis Pending", "amber")
    is_new_visitor_home = (
        active_result is None
        and not hostel_demo_active
        and not behavior_demo_active
        and not guided_demo_active
        and get_custom_profile(st.session_state) is None
    )
    _hdr_custom = get_custom_profile(st.session_state)
    _hdr_student_label: str | None = None
    _hdr_status_badge: tuple[str, str] | None = None
    if _hdr_custom is not None and not guided_demo_active and not hostel_demo_active and not behavior_demo_active:
        from services.browser_storage import get_storage_status_badge

        _hdr_student_label = _hdr_custom.profile.name
        _hdr_status_badge = get_storage_status_badge(st.session_state)
    elif not guided_demo_active and not hostel_demo_active and not behavior_demo_active:
        _hdr_status_badge = ("Demo", "blue")

    render_brand_header(
        mode_badge=header_badge,
        prominent=is_new_visitor_home,
        student_label=_hdr_student_label,
        status_badge=_hdr_status_badge,
    )

    if guided_demo_active and active_result is None and not hostel_demo_active and not behavior_demo_active:
        def _launch_hostel_from_guided() -> None:
            # Keep KEY_GUIDED_DEMO_ACTIVE + KEY_TOUR_ACTIVE + KEY_TOUR_STEP intact so Back resumes!
            activate_hostel_evening_demo(st.session_state)

        def _launch_behavior_from_guided() -> None:
            activate_behavior_learning_demo(st.session_state)

        render_guided_demo_view(
            st.session_state,
            on_launch_hostel_demo=_launch_hostel_from_guided,
            on_launch_behavior_demo=_launch_behavior_from_guided,
            render_original_scenarios_fn=lambda: _render_demo_cards(
                demo_scenarios, compact=True, stacked=False
            ),
        )
        return

    all_profiles = get_available_profiles(st.session_state, profiles)
    profiles_by_id = {p.id: p for p in all_profiles}
    is_viewing_demo = active_result is not None and active_demo_id is not None

    if is_viewing_demo and active_result.scenario is not None:
        # Read-only active demo student profile (never overwrites user's custom profile)
        render_readonly_demo_profile(active_result.scenario.profile)
        custom_pid = st.session_state.get(KEY_ACTIVE_PROFILE_ID)
        selected_profile = profiles_by_id.get(custom_pid, profiles[0])
    else:
        # Editable custom student profile selector (0 AI calls on switch)
        selected_profile = render_profile_selector(profiles)
        active_result = st.session_state.get(KEY_AGENT_RESULT)
        active_demo_id = st.session_state.get(KEY_ACTIVE_DEMO_ID)

    if behavior_demo_active and active_result is None:
        render_behavior_learning_demo_view(st.session_state)
        return

    if hostel_demo_active and active_result is None:
        render_hostel_evening_demo_view(st.session_state)
        return

    if active_result is None:
        active_personal = (
            get_custom_profile(st.session_state)
            if selected_profile.id == CUSTOM_PROFILE_ID
            else None
        )
        render_home_welcome_and_tour(
            st.session_state,
            has_custom_profile=active_personal is not None,
            on_explore_demo=lambda: activate_guided_demo(
                st.session_state, start_with_tour=False, section="overview"
            ),
            on_start_guided_tour=lambda: activate_guided_demo(
                st.session_state, start_with_tour=True, section="overview"
            ),
            on_open_create_profile=lambda: open_profile_editor(st.session_state, "create"),
            on_open_restore_backup=lambda: open_profile_editor(st.session_state, "load"),
            on_launch_hostel_demo=lambda: activate_hostel_evening_demo(st.session_state),
            on_launch_behavior_demo=_on_select_behavior_demo,
        )
        if active_personal is not None:
            def _trigger_custom_analysis() -> None:
                with st.spinner("Analyzing decision with Gemini and verifying in Python..."):
                    submit_decision_analysis(
                        st.session_state,
                        profile=selected_profile,
                    )
                st.rerun()

            def _trigger_preview_update() -> None:
                with st.spinner("Previewing update with Gemini and validating in Python..."):
                    request_update_preview(
                        st.session_state,
                        personal=active_personal,
                        user_text=str(st.session_state.get(KEY_DECISION_TEXT, "")),
                    )
                st.rerun()

            render_personalized_today_dashboard(
                personal=active_personal,
                state=st.session_state,
                render_voice_input_fn=lambda: render_voice_and_text_input(
                    show_heading=True,
                    on_preview_update=_trigger_preview_update,
                ),
                on_analyze_fn=_trigger_custom_analysis,
                render_demo_cards_fn=lambda: _render_demo_cards(
                    demo_scenarios, compact=False, stacked=False
                ),
                analysis_error=st.session_state.get(KEY_ANALYSIS_ERROR),
            )
            return

        # Initial Home Experience (no custom profile active) — compact 2-column desktop layout
        st.info(
            "Using a sample demo profile. Click **Create My Profile** above to unlock your "
            "automatic **Today Dashboard**, **Eisenhower Priority Matrix**, and **Adaptive Day Replanner** (0 AI calls)."
        )
        col_input, col_demos = st.columns([1.42, 1], gap="large")
        with col_input:
            analyze_clicked = render_voice_and_text_input(show_heading=True)
            if analyze_clicked:
                with st.spinner("Analyzing decision with Gemini and verifying in Python..."):
                    submit_decision_analysis(
                        st.session_state,
                        profile=selected_profile,
                    )
                st.rerun()

            analysis_error = st.session_state.get(KEY_ANALYSIS_ERROR)
            if analysis_error:
                st.error(analysis_error)

        with col_demos:
            _render_demo_cards(demo_scenarios, compact=False, stacked=True)
        return

    # ------------------------------------------------------------------
    # Active Results Experience — clear Back to Home + primary actions
    # ------------------------------------------------------------------
    show_run_ai = bool(
        active_demo_id
        and active_result.metrics.python_only_mode
        and active_result.scenario is not None
    )
    show_retry_ai = bool(
        active_outcome
        in (
            ResultOutcomeCategory.AI_SERVICE_UNAVAILABLE,
            ResultOutcomeCategory.INVALID_AI_RESPONSE,
        )
        and str(st.session_state.get(KEY_DECISION_TEXT, "")).strip()
    )
    if show_retry_ai:
        nav_c1, nav_c2, nav_c3 = st.columns([1.2, 1.4, 1.2])
        nav_c1.button(
            "← Back to Home",
            use_container_width=True,
            on_click=return_to_home,
            args=(st.session_state,),
            help="Return to your home input screen without losing your text or selected profile.",
        )
        if nav_c2.button(
            "Retry AI Analysis",
            type="primary",
            key="ub_btn_retry_ai_analysis",
            use_container_width=True,
            help="Retry Gemini analysis once using your preserved input and active profile.",
        ):
            with st.spinner("Retrying Gemini analysis and verifying in Python..."):
                submit_decision_analysis(
                    st.session_state,
                    profile=selected_profile,
                )
            st.rerun()
        nav_c3.button(
            "New Decision",
            use_container_width=True,
            on_click=clear_input_state,
            args=(st.session_state,),
            help="Clear results and input text to start a fresh decision.",
        )
    elif show_run_ai:
        nav_c1, nav_c2, nav_c3 = st.columns([1.2, 1.3, 1.2])
        nav_c1.button(
            "← Back to Home",
            use_container_width=True,
            on_click=return_to_home,
            args=(st.session_state,),
            help="Return to your home input screen without losing your text or selected profile.",
        )
        if nav_c2.button(
            "Run AI Analysis",
            use_container_width=True,
            help="Call Gemini to propose custom AI alternatives for this demo scenario.",
        ):
            assert active_result.scenario is not None
            _run_ai_on_active_demo(active_result.scenario)
        nav_c3.button(
            "New Decision",
            use_container_width=True,
            on_click=clear_input_state,
            args=(st.session_state,),
            help="Clear results and input text to start a fresh decision.",
        )
        st.caption(
            "Demo scenario with preset options. Use Run AI Analysis for custom AI alternatives."
        )
    else:
        nav_c1, nav_spacer, nav_c2 = st.columns([1.3, 2.2, 1.3])
        nav_c1.button(
            "← Back to Home",
            use_container_width=True,
            on_click=return_to_home,
            args=(st.session_state,),
            help="Return to your home input screen without losing your text or selected profile.",
        )
        nav_c2.button(
            "New Decision",
            use_container_width=True,
            on_click=clear_input_state,
            args=(st.session_state,),
            help="Clear results and input text to start a fresh decision.",
        )

    # Collapsible input & demo switcher so input remains 1 click away without clutter
    with st.expander("Modify Decision Input or Switch Demo Scenario", expanded=False):
        analyze_clicked = render_voice_and_text_input(show_heading=False)
        if analyze_clicked:
            with st.spinner("Analyzing decision with Gemini and verifying in Python..."):
                submit_decision_analysis(
                    st.session_state,
                    profile=selected_profile,
                )
            st.rerun()
        st.divider()
        _render_demo_cards(demo_scenarios, compact=True)

    analysis_error = st.session_state.get(KEY_ANALYSIS_ERROR)
    if analysis_error:
        st.error(analysis_error)

    # Render complete dashboard (Recommendation, KPIs, Comparison, Tabs, Recovery)
    active_personal = (
        get_custom_profile(st.session_state)
        if selected_profile.id == CUSTOM_PROFILE_ID
        else None
    )
    render_decision_dashboard(
        active_result,
        st.session_state,
        selected_profile=selected_profile,
        personal_profile=active_personal,
    )


if __name__ == "__main__":
    main()
