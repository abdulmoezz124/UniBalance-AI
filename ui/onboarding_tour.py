"""Native Streamlit first-use landing card and 8-step contextual tour state.

Guarantees:
- Pure native Streamlit controls (zero JS overlays, zero brittle DOM selectors).
- Session-scoped state only (zero new profile/schema fields, zero tracking, zero AI calls).
- Never blocks existing actions, never overwrites typed text, profile selection,
  activity/transaction history, or saved data.
- Tour runs against the real isolated Student Demo Dashboard (steps 1..8) and keeps
  the current step intact when launching Hostel Evening / Behavior Learning so
  `← Back to Home` resumes seamlessly.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any, Callable, Optional

# Per-session namespaced onboarding keys
KEY_WELCOME_DISMISSED = "ub_tour_welcome_dismissed"
KEY_TOUR_ACTIVE = "ub_tour_active"
KEY_TOUR_STEP = "ub_tour_step"  # 1..8

TOTAL_TOUR_STEPS = 8


def init_onboarding_state(state: MutableMapping[str, Any]) -> None:
    """Initialize first-use welcome and 8-step tour keys without overwriting existing state."""
    if KEY_WELCOME_DISMISSED not in state:
        state[KEY_WELCOME_DISMISSED] = False
    if KEY_TOUR_ACTIVE not in state:
        state[KEY_TOUR_ACTIVE] = False
    if KEY_TOUR_STEP not in state:
        state[KEY_TOUR_STEP] = 1


def start_tour(state: MutableMapping[str, Any], step: int = 1) -> None:
    """Start or replay the contextual 8-step tour cleanly."""
    init_onboarding_state(state)
    state[KEY_WELCOME_DISMISSED] = True
    state[KEY_TOUR_ACTIVE] = True
    state[KEY_TOUR_STEP] = max(1, min(TOTAL_TOUR_STEPS, int(step)))


def skip_welcome_or_tour(state: MutableMapping[str, Any]) -> None:
    """Dismiss welcome or active tour for this session without touching user data."""
    init_onboarding_state(state)
    state[KEY_WELCOME_DISMISSED] = True
    state[KEY_TOUR_ACTIVE] = False


def advance_tour_step(state: MutableMapping[str, Any], delta: int) -> None:
    """Move tour forward or backward safely within steps 1..8."""
    init_onboarding_state(state)
    cur = int(state.get(KEY_TOUR_STEP, 1))
    state[KEY_TOUR_STEP] = max(1, min(TOTAL_TOUR_STEPS, cur + int(delta)))


def finish_tour(state: MutableMapping[str, Any]) -> None:
    """Complete the tour and keep the sample dashboard open for free exploration."""
    init_onboarding_state(state)
    state[KEY_TOUR_ACTIVE] = False
    state[KEY_WELCOME_DISMISSED] = True
    state[KEY_TOUR_STEP] = 1


def render_home_welcome_and_tour(
    state: MutableMapping[str, Any],
    *,
    has_custom_profile: bool,
    on_explore_demo: Optional[Callable[[], None]] = None,
    on_start_guided_tour: Optional[Callable[[], None]] = None,
    on_open_create_profile: Optional[Callable[[], None]] = None,
    on_open_restore_backup: Optional[Callable[[], None]] = None,
    on_launch_hostel_demo: Optional[Callable[[], None]] = None,
    on_launch_behavior_demo: Optional[Callable[[], None]] = None,
) -> None:
    """Render streamlined first screen (3 obvious actions) or compact returning-user bar."""
    import streamlit as st

    init_onboarding_state(state)
    dismissed = bool(state.get(KEY_WELCOME_DISMISSED, False))

    if not has_custom_profile and not dismissed:
        with st.container(border=True):
            st.markdown(
                "**Find out how much time you can spare before your next deadline.**"
            )
            c1, c2, c3 = st.columns([1.45, 1.15, 1.25])
            with c1:
                st.button(
                    "Explore Student Demo",
                    type="primary",
                    key="ub_btn_explore_student_demo",
                    use_container_width=True,
                    on_click=on_explore_demo if on_explore_demo is not None else on_launch_hostel_demo,
                )
                st.caption("See two weeks of student activity. No setup required.")
            with c2:
                st.button(
                    "Create My Profile",
                    key="ub_btn_welcome_create_profile",
                    use_container_width=True,
                    on_click=on_open_create_profile,
                )
            with c3:
                st.button(
                    "Take a Guided Tour",
                    key="ub_btn_take_tour",
                    use_container_width=True,
                    on_click=on_start_guided_tour if on_start_guided_tour is not None else (lambda: start_tour(state, 1)),
                )

            f1, f2, _sp = st.columns([1.2, 0.9, 3.0])
            if on_open_restore_backup is not None:
                f1.button(
                    "Restore Backup",
                    key="ub_btn_welcome_restore_backup",
                    use_container_width=True,
                    on_click=on_open_restore_backup,
                )
            f2.button(
                "Skip",
                key="ub_btn_skip_welcome",
                use_container_width=True,
                on_click=skip_welcome_or_tour,
                args=(state,),
            )
        return

    # Compact access bar for returning custom profiles or after Skip/Finish
    _sp, d_col, r_col = st.columns([3.4, 1.2, 1.1])
    if on_explore_demo is not None:
        d_col.button(
            "Student Demo",
            key="ub_btn_home_student_demo",
            use_container_width=True,
            help="Open the isolated two-week sample student dashboard (0 AI calls)",
            on_click=on_explore_demo,
        )
    r_col.button(
        "Replay tour",
        key="ub_btn_replay_tour",
        use_container_width=True,
        help="Walk through 8 real sections of the sample dashboard",
        on_click=on_start_guided_tour if on_start_guided_tour is not None else (lambda: start_tour(state, 1)),
    )
