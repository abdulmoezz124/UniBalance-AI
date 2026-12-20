"""Reusable Streamlit voice-input, state-management, and preliminary-result components.

Pure state-transition helpers accept any MutableMapping (e.g., st.session_state or
a dict in unit tests) so duplicate-recording protection, edit preservation, clear
resets, and explicit-only Gemini submission are deterministically testable.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import datetime
import time
from typing import Any, Callable, Optional

from core.agent import (
    AgentDecisionResult,
    AgentStatus,
    run_decision_agent,
    run_structured_scenario_agent,
)
from core.profiles import CUSTOM_PROFILE_ID, PersonalProfileData
from core.schemas import DecisionScenario, PKT_TZ, StudentProfile, VerificationStatus
from ui.profile_manager import (
    KEY_PENDING_PROFILE_SELECT,
    KEY_PROFILE_EDITOR_MODE,
    get_available_profiles,
    get_custom_profile,
    init_profile_manager_state,
    render_custom_profile_summary_html,
    render_profile_action_bar,
)
from ui.dashboard import (
    KEY_ASSUMPTION_FORM_VERSION,
    KEY_BASE_AGENT_RESULT,
    KEY_INITIAL_AGENT_RESULT,
    KEY_LOCAL_RECALC_BANNER,
    KEY_RECOVERY_ACTIVE,
    KEY_RECOVERY_EXTRA_PKR,
    KEY_RECOVERY_LOST_MIN,
    KEY_SCHEDULE_SELECTED_OPTION,
    default_schedule_option_id,
)
from services.browser_storage import get_storage_status_badge
from services.voice_service import (
    TranscriptionResult,
    compute_audio_hash,
    load_whisper_model,
    transcribe_audio_bytes,
)

# Session-state keys (isolated per user session; never globally cached)
KEY_AUDIO_WIDGET_VERSION = "ub_audio_widget_version"
KEY_LAST_AUDIO_HASH = "ub_last_audio_hash"
KEY_LAST_AUDIO_BYTES = "ub_last_audio_bytes"
KEY_LAST_TRANSCRIPTION = "ub_last_transcription"
KEY_DECISION_TEXT = "ub_decision_text"
KEY_SELECTED_PROFILE_ID = "ub_selected_profile_id"
KEY_ACTIVE_PROFILE_ID = "ub_active_profile_id"
KEY_ACTIVE_DEMO_ID = "ub_active_demo_id"
KEY_ACTIVE_DEMO_PROFILE_ID = "ub_active_demo_profile_id"
KEY_AGENT_RESULT = "ub_agent_result"
KEY_ANALYSIS_ELAPSED_MS = "ub_analysis_elapsed_ms"
KEY_ANALYSIS_ERROR = "ub_analysis_error"


# ---------------------------------------------------------------------------
# Pure, Testable State Management Helpers (No Streamlit Calls)
# ---------------------------------------------------------------------------


def init_input_state(
    state: MutableMapping[str, Any],
    default_profile_id: Optional[str] = None,
) -> None:
    """Initialize all per-session state keys without overwriting existing values."""
    state.setdefault(KEY_AUDIO_WIDGET_VERSION, 0)
    state.setdefault(KEY_LAST_AUDIO_HASH, None)
    state.setdefault(KEY_LAST_AUDIO_BYTES, None)
    state.setdefault(KEY_LAST_TRANSCRIPTION, None)
    state.setdefault(KEY_DECISION_TEXT, "")
    state.setdefault(KEY_SELECTED_PROFILE_ID, default_profile_id)
    state.setdefault(KEY_ACTIVE_PROFILE_ID, default_profile_id)
    state.setdefault(KEY_ACTIVE_DEMO_ID, None)
    state.setdefault(KEY_ACTIVE_DEMO_PROFILE_ID, None)
    state.setdefault(KEY_AGENT_RESULT, None)
    state.setdefault(KEY_BASE_AGENT_RESULT, None)
    state.setdefault(KEY_INITIAL_AGENT_RESULT, None)
    state.setdefault(KEY_LOCAL_RECALC_BANNER, None)
    state.setdefault(KEY_RECOVERY_ACTIVE, False)
    state.setdefault(KEY_RECOVERY_LOST_MIN, 0)
    state.setdefault(KEY_RECOVERY_EXTRA_PKR, 0)
    state.setdefault(KEY_ASSUMPTION_FORM_VERSION, 0)
    state.setdefault(KEY_SCHEDULE_SELECTED_OPTION, None)
    state.setdefault(KEY_ANALYSIS_ELAPSED_MS, None)
    state.setdefault(KEY_ANALYSIS_ERROR, None)
    init_profile_manager_state(state)


def should_transcribe_audio(
    state: MutableMapping[str, Any],
    audio_bytes: Optional[bytes],
) -> bool:
    """Return True only when non-empty audio differs from the last processed hash."""
    if not audio_bytes:
        return False
    current_hash = compute_audio_hash(audio_bytes)
    return current_hash != state.get(KEY_LAST_AUDIO_HASH)


def handle_new_audio_recording(
    state: MutableMapping[str, Any],
    audio_bytes: Optional[bytes],
    *,
    transcriber: Callable[[bytes], TranscriptionResult],
) -> Optional[TranscriptionResult]:
    """Process a recording at most once per unique audio content hash.

    - Identical audio on ordinary reruns is ignored (preserves user edits).
    - A new recording transcribes once and populates KEY_DECISION_TEXT on success.
    - Failed/silent transcriptions store a friendly error without erasing existing text.
    """
    if not audio_bytes:
        return None

    current_hash = compute_audio_hash(audio_bytes)
    if current_hash == state.get(KEY_LAST_AUDIO_HASH):
        return None

    state[KEY_LAST_AUDIO_HASH] = current_hash
    state[KEY_LAST_AUDIO_BYTES] = audio_bytes

    result = transcriber(audio_bytes)
    state[KEY_LAST_TRANSCRIPTION] = result.model_dump()

    if result.ok and result.transcript.strip():
        state[KEY_DECISION_TEXT] = result.transcript.strip()

    return result


def clear_result_state(state: MutableMapping[str, Any]) -> None:
    """Clear active decision results and demo state while preserving input text and custom profile."""
    state[KEY_AGENT_RESULT] = None
    state[KEY_BASE_AGENT_RESULT] = None
    state[KEY_INITIAL_AGENT_RESULT] = None
    state[KEY_ACTIVE_DEMO_ID] = None
    state[KEY_ACTIVE_DEMO_PROFILE_ID] = None
    state[KEY_LOCAL_RECALC_BANNER] = None
    state[KEY_RECOVERY_ACTIVE] = False
    state[KEY_RECOVERY_LOST_MIN] = 0
    state[KEY_RECOVERY_EXTRA_PKR] = 0
    state[KEY_ANALYSIS_ELAPSED_MS] = None
    state[KEY_ANALYSIS_ERROR] = None
    state[KEY_SCHEDULE_SELECTED_OPTION] = None
    state[KEY_ASSUMPTION_FORM_VERSION] = int(state.get(KEY_ASSUMPTION_FORM_VERSION, 0)) + 1
    state["ub_voice_update_preview"] = None
    state["ub_manual_expense_preview"] = None


def _restore_custom_profile_widget_key(state: MutableMapping[str, Any]) -> None:
    """Restore custom profile key from non-widget storage before widgets instantiate."""
    saved_custom = state.get(KEY_ACTIVE_PROFILE_ID)
    if saved_custom is not None:
        state[KEY_SELECTED_PROFILE_ID] = saved_custom


def return_to_home(state: MutableMapping[str, Any]) -> None:
    """Return to the home input screen with 0 API calls, preserving user input and custom profile."""
    _restore_custom_profile_widget_key(state)
    clear_result_state(state)


def handle_profile_change(
    state: MutableMapping[str, Any],
    new_profile_id: str,
) -> bool:
    """Clear stale analysis results whenever the user switches to a different profile.

    Makes ZERO Gemini calls and preserves user-typed input text.
    """
    prev_id = state.get(KEY_ACTIVE_PROFILE_ID)
    state[KEY_ACTIVE_PROFILE_ID] = new_profile_id
    if prev_id is not None and prev_id != new_profile_id:
        clear_result_state(state)
        return True
    return False


def clear_input_state(state: MutableMapping[str, Any]) -> None:
    """Reset recording, transcript text, and analysis result cleanly.

    Incrementing KEY_AUDIO_WIDGET_VERSION rotates the st.audio_input widget key
    so the browser recorder resets cleanly without Streamlit widget mutation errors.
    """
    _restore_custom_profile_widget_key(state)
    state[KEY_AUDIO_WIDGET_VERSION] = int(state.get(KEY_AUDIO_WIDGET_VERSION, 0)) + 1
    state[KEY_LAST_AUDIO_HASH] = None
    state[KEY_LAST_AUDIO_BYTES] = None
    state[KEY_LAST_TRANSCRIPTION] = None
    state[KEY_DECISION_TEXT] = ""
    clear_result_state(state)


def activate_demo_scenario(
    state: MutableMapping[str, Any],
    scenario: DecisionScenario,
) -> AgentDecisionResult:
    """Run instant Python-only evaluation for a synthetic demo scenario (0 AI calls).

    Stores the demo's sample student profile separately in KEY_ACTIVE_DEMO_PROFILE_ID
    so the user's previously selected custom profile is never overwritten.
    """
    start_perf = time.perf_counter()
    result = run_structured_scenario_agent(scenario, python_only=True)
    elapsed = int((time.perf_counter() - start_perf) * 1000)

    state[KEY_ACTIVE_DEMO_ID] = scenario.id
    state[KEY_ACTIVE_DEMO_PROFILE_ID] = scenario.profile.id
    state[KEY_PROFILE_EDITOR_MODE] = None
    state[KEY_AGENT_RESULT] = result
    state[KEY_BASE_AGENT_RESULT] = result
    state[KEY_INITIAL_AGENT_RESULT] = result
    state[KEY_LOCAL_RECALC_BANNER] = None
    state[KEY_RECOVERY_ACTIVE] = False
    state[KEY_RECOVERY_LOST_MIN] = 0
    state[KEY_RECOVERY_EXTRA_PKR] = 0
    state[KEY_ANALYSIS_ELAPSED_MS] = elapsed
    state[KEY_ANALYSIS_ERROR] = None
    state[KEY_SCHEDULE_SELECTED_OPTION] = default_schedule_option_id(result)
    state[KEY_ASSUMPTION_FORM_VERSION] = int(state.get(KEY_ASSUMPTION_FORM_VERSION, 0)) + 1
    state["ub_voice_update_preview"] = None
    state["ub_manual_expense_preview"] = None
    return result


def submit_decision_analysis(
    state: MutableMapping[str, Any],
    *,
    profile: StudentProfile,
    reference_time: Optional[datetime] = None,
    agent_runner: Callable[..., AgentDecisionResult] = run_decision_agent,
    personal_profile: Optional[PersonalProfileData] = None,
) -> Optional[AgentDecisionResult]:
    """Explicitly run the decision agent using the final edited text in session state.

    Returns None without calling the agent if the decision text is blank.
    When the active profile is the user's custom profile, attaches PersonalProfileData
    so saved finances, tasks, and commitments are used while explicit text overrides them.
    """
    final_text = str(state.get(KEY_DECISION_TEXT, "")).strip()
    if not final_text:
        return None

    ref_pkt = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )

    active_personal: Optional[PersonalProfileData] = None
    if profile.id == CUSTOM_PROFILE_ID:
        active_personal = (
            personal_profile
            if personal_profile is not None
            else get_custom_profile(state)
        )

    state[KEY_ANALYSIS_ERROR] = None
    start_perf = time.perf_counter()
    try:
        if active_personal is not None:
            result = agent_runner(
                user_text=final_text,
                selected_profile=profile,
                reference_time=ref_pkt,
                personal_profile=active_personal,
            )
        else:
            result = agent_runner(
                user_text=final_text,
                selected_profile=profile,
                reference_time=ref_pkt,
            )
    except Exception:
        elapsed = int((time.perf_counter() - start_perf) * 1000)
        state[KEY_ANALYSIS_ELAPSED_MS] = elapsed
        state[KEY_ANALYSIS_ERROR] = (
            "Analysis could not be completed due to an unexpected internal error. "
            "Please check your input and try again."
        )
        return None

    elapsed = int((time.perf_counter() - start_perf) * 1000)
    state[KEY_AGENT_RESULT] = result
    state[KEY_BASE_AGENT_RESULT] = result
    state[KEY_INITIAL_AGENT_RESULT] = result
    state[KEY_ACTIVE_DEMO_ID] = None
    state[KEY_ACTIVE_DEMO_PROFILE_ID] = None
    state[KEY_LOCAL_RECALC_BANNER] = None
    state[KEY_RECOVERY_ACTIVE] = False
    state[KEY_RECOVERY_LOST_MIN] = 0
    state[KEY_RECOVERY_EXTRA_PKR] = 0
    state[KEY_ANALYSIS_ELAPSED_MS] = elapsed
    state[KEY_SCHEDULE_SELECTED_OPTION] = default_schedule_option_id(result)
    state[KEY_ASSUMPTION_FORM_VERSION] = int(state.get(KEY_ASSUMPTION_FORM_VERSION, 0)) + 1
    state["ub_voice_update_preview"] = None
    state["ub_manual_expense_preview"] = None
    return result


# ---------------------------------------------------------------------------
# Streamlit UI Components (Lazy Whisper Cache + Mobile-Friendly Layout)
# ---------------------------------------------------------------------------


_STREAMLIT_WHISPER_LOADER: Optional[Callable[[], Any]] = None


def _get_cached_whisper_model() -> Any:
    """Load and cache the WhisperModel across reruns via @st.cache_resource."""
    global _STREAMLIT_WHISPER_LOADER
    if _STREAMLIT_WHISPER_LOADER is None:
        import streamlit as st

        @st.cache_resource(show_spinner=False)
        def _load_whisper_resource() -> Any:
            return load_whisper_model()

        _STREAMLIT_WHISPER_LOADER = _load_whisper_resource
    return _STREAMLIT_WHISPER_LOADER()


def render_profile_selector(profiles: list[StudentProfile]) -> StudentProfile:
    """Render student profile selector (My Profile + synthetic Demo Profiles) and actions."""
    import streamlit as st

    if not profiles:
        st.error("No student profiles found in data/profiles.json.")
        st.stop()

    init_profile_manager_state(st.session_state)
    all_profiles = get_available_profiles(st.session_state, profiles)
    profiles_by_id = {p.id: p for p in all_profiles}
    profile_ids = [p.id for p in all_profiles]

    # Apply any pending profile selection BEFORE instantiating the selectbox widget
    pending_id = st.session_state.get(KEY_PENDING_PROFILE_SELECT)
    if pending_id is not None:
        st.session_state[KEY_PENDING_PROFILE_SELECT] = None
        if pending_id in profiles_by_id:
            st.session_state[KEY_SELECTED_PROFILE_ID] = pending_id

    current_id = st.session_state.get(KEY_SELECTED_PROFILE_ID)
    if current_id not in profiles_by_id:
        persisted = st.session_state.get(KEY_ACTIVE_PROFILE_ID)
        st.session_state[KEY_SELECTED_PROFILE_ID] = (
            persisted if persisted in profiles_by_id else profile_ids[0]
        )

    def _format_profile(pid: str) -> str:
        p = profiles_by_id[pid]
        role = p.student_type.replace("_", " ").title()
        if pid == CUSTOM_PROFILE_ID:
            return f"{p.name} — My Profile ({role}, {p.city})"
        return f"{p.name} — {role} ({p.city}) · Demo"

    from ui.styles import escape_text, status_badge_html

    active_preview_id = st.session_state.get(KEY_SELECTED_PROFILE_ID, profile_ids[0])
    is_custom_selected = active_preview_id == CUSTOM_PROFILE_ID
    preview_profile = profiles_by_id.get(active_preview_id, profiles[0])
    if is_custom_selected:
        st_label, st_tone = get_storage_status_badge(st.session_state)
        exp_label = f"Profile & Settings · {preview_profile.name} ({st_label})"
        badge_html = (
            status_badge_html("My Profile", "green")
            + " "
            + status_badge_html(st_label, st_tone)
        )
    else:
        exp_label = f"Profile & Settings · {preview_profile.name} (Demo)"
        badge_html = status_badge_html("Demo Profile", "blue")

    from ui.profile_manager import KEY_PROFILE_FEEDBACK
    from services.browser_storage import KEY_FORGET_CONFIRM_OPEN, KEY_STORAGE_WARNING

    auto_expand_settings = bool(
        st.session_state.get(KEY_PROFILE_EDITOR_MODE)
        or st.session_state.get(KEY_FORGET_CONFIRM_OPEN)
        or st.session_state.get(KEY_STORAGE_WARNING)
        or st.session_state.get(KEY_PROFILE_FEEDBACK)
    )

    with st.expander(exp_label, expanded=auto_expand_settings):
        # Place label + badge cleanly above the dropdown row with clear vertical separation
        st.markdown(
            '<div class="ub-field-head">'
            '<span class="ub-field-label">Student Profile</span>'
            f"{badge_html}"
            "</div>",
            unsafe_allow_html=True,
        )
        col_sel, col_meta = st.columns([2.1, 2.9], vertical_alignment="center")
        with col_sel:
            selected_id = st.selectbox(
                "Student Profile",
                options=profile_ids,
                format_func=_format_profile,
                key=KEY_SELECTED_PROFILE_ID,
                label_visibility="collapsed",
            )
        handle_profile_change(st.session_state, selected_id)
        profile = profiles_by_id[selected_id]
        custom_data = get_custom_profile(st.session_state)

        with col_meta:
            if selected_id == CUSTOM_PROFILE_ID and custom_data is not None:
                st.markdown(
                    render_custom_profile_summary_html(custom_data, st.session_state),
                    unsafe_allow_html=True,
                )
            else:
                meta_text = (
                    f"{profile.university_year} · Essentials: Rs. {profile.default_daily_essential_pkr:,}/day · "
                    f"Protected sleep: {profile.min_sleep_minutes // 60}h"
                )
                st.markdown(
                    f'<div class="ub-profile-meta">{escape_text(meta_text)}'
                    f'<div class="ub-profile-hint">Sample defaults can be overridden by the details you provide.</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

        render_profile_action_bar(
            st.session_state,
            clear_results_fn=clear_result_state,
            selected_profile_key=KEY_SELECTED_PROFILE_ID,
            active_profile_key=KEY_ACTIVE_PROFILE_ID,
            default_demo_profile_id=profiles[0].id,
        )
    return profile


def render_readonly_demo_profile(profile: StudentProfile) -> None:
    """Render the active demo's sample student profile as read-only during demo view."""
    import streamlit as st
    from ui.styles import escape_text, status_badge_html

    role = profile.student_type.replace("_", " ").title()
    meta_text = (
        f"{profile.university_year} · Essentials: Rs. {profile.default_daily_essential_pkr:,}/day · "
        f"Protected sleep: {profile.min_sleep_minutes // 60}h"
    )
    st.markdown(
        f"""
        <div class="ub-readonly-profile">
            <div class="ub-readonly-profile-main">
                {status_badge_html("Demo Student · Read-only", "blue")}
                <strong>{escape_text(profile.name)}</strong>
                <span>— {escape_text(role)} ({escape_text(profile.city)})</span>
            </div>
            <div class="ub-readonly-profile-meta">{escape_text(meta_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_voice_and_text_input(
    *,
    show_heading: bool = True,
    on_preview_update: Optional[Callable[[], None]] = None,
) -> bool:
    """Render recorder, playback, editable text box, Clear, Analyze, and optional Preview Update.

    Returns True only when the user explicitly clicks Analyze Decision with non-empty text.
    """
    import streamlit as st

    if show_heading:
        st.markdown(
            '<div class="ub-home-heading">What would you like to do?</div>'
            '<p class="ub-home-sub">'
            "Ask a question or log an update using voice or text."
            "</p>",
            unsafe_allow_html=True,
        )
    else:
        st.caption(
            "Ask a question or log an update using voice or text. Review your words before submitting."
        )

    recorder_key = f"ub_audio_recorder_{st.session_state[KEY_AUDIO_WIDGET_VERSION]}"
    if hasattr(st, "audio_input"):
        try:
            recorded_audio = st.audio_input(
                "Record your decision in English (press Stop when finished)",
                key=recorder_key,
            )
        except Exception:
            recorded_audio = None
            st.warning(
                "Microphone recorder could not be initialized. Please type your decision "
                "directly in the text box below."
            )
    else:
        recorded_audio = None
        st.info(
            "Native microphone recording is unavailable in this environment. "
            "Type your decision directly below."
        )

    # Transcribe new recording once BEFORE instantiating the editable text_area
    if recorded_audio is not None:
        raw_bytes = recorded_audio.getvalue()
        if should_transcribe_audio(st.session_state, raw_bytes):
            with st.spinner("Transcribing recording on server with offline Whisper..."):
                handle_new_audio_recording(
                    st.session_state,
                    raw_bytes,
                    transcriber=lambda b: transcribe_audio_bytes(
                        b, model_loader=_get_cached_whisper_model
                    ),
                )

    # Playback for the active recording in this user's session
    active_audio = st.session_state.get(KEY_LAST_AUDIO_BYTES)
    if active_audio:
        st.audio(active_audio)

    # Show transcription status / friendly actionable error
    last_tx = st.session_state.get(KEY_LAST_TRANSCRIPTION)
    if isinstance(last_tx, dict):
        if last_tx.get("ok"):
            tx_sec = last_tx.get("processing_ms", 0) / 1000.0
            st.success(
                f"Transcribed offline in {tx_sec:.2f}s. Review or edit the text below before submitting."
            )
            st.caption("If the browser recorder shows an error, your editable text is kept — you can continue by typing.")
        elif last_tx.get("error_message"):
            st.warning(last_tx["error_message"])

    # Editable multiline decision text box (supports both edited transcript & direct typing)
    st.text_area(
        "Your decision details",
        key=KEY_DECISION_TEXT,
        height=112,
        placeholder="Can I spend Rs. 350 and still manage this week?",
        help="Review and edit your transcript, or type directly without using the microphone.",
    )

    has_text = bool(str(st.session_state.get(KEY_DECISION_TEXT, "")).strip())
    preview_clicked = False
    if on_preview_update is not None:
        col_analyze, col_preview, col_clear = st.columns([1.55, 1.5, 1.15])
        with col_analyze:
            analyze_clicked = st.button(
                "Analyze Decision",
                type="primary",
                use_container_width=True,
                disabled=not has_text,
            )
        with col_preview:
            preview_clicked = st.button(
                "Preview Update",
                key="ub_btn_preview_update",
                use_container_width=True,
                disabled=not has_text,
                help="Parse one profile update (activity, task, priority, progress, sleep schedule, or balance/expense/income) and review it before confirming.",
            )
        with col_clear:
            st.button(
                "Clear Input",
                use_container_width=True,
                on_click=clear_input_state,
                args=(st.session_state,),
            )
        st.caption(
            "**Analyze Decision** — Explore what happens without changing your data. "
            "**Preview Update** — Review a change before saving it."
        )
        st.caption(
            "Examples: `Can I spend Rs. 350?` → Analyze Decision · `I spent Rs. 350.` → Preview Update"
        )
    else:
        col_analyze, col_clear = st.columns([2.2, 1.1])
        with col_analyze:
            analyze_clicked = st.button(
                "Analyze Decision",
                type="primary",
                use_container_width=True,
                disabled=not has_text,
            )
        with col_clear:
            st.button(
                "Clear Input",
                use_container_width=True,
                on_click=clear_input_state,
                args=(st.session_state,),
            )
        st.caption(
            "**Analyze Decision** — Explore what happens without changing your data. "
            "Create a profile in **Profile & Settings** to save updates with **Preview Update**."
        )

    if preview_clicked and has_text and on_preview_update is not None:
        on_preview_update()

    with st.expander("Privacy & Processing", expanded=False):
        st.markdown(
            "- **Voice transcription:** English audio is transcribed on the application "
            "server using offline Whisper (`base`, CPU). Recordings are processed in memory, "
            "never permanently stored, and never sent to Gemini or external speech APIs.\n"
            "- **AI analysis & updates:** Text is sent to Gemini only when you click "
            "**Analyze Decision** (for advice) or **Preview Update** (to propose one update "
            "you must explicitly confirm before anything changes). Raw transcripts are never saved.\n"
            "- **Verification:** All budgets, schedules, deadlines, and profile updates are "
            "validated and calculated independently in Python."
        )

    return bool(analyze_clicked and has_text)


def render_preliminary_result(
    result: AgentDecisionResult,
    elapsed_ms: Optional[int] = None,
) -> None:
    """Display compact Phase 5 preliminary decision summary (not the full dashboard)."""
    import streamlit as st

    st.divider()
    st.subheader("Preliminary Analysis Result")

    rec = result.recommendation
    metrics = result.metrics
    duration_ms = elapsed_ms if elapsed_ms is not None else metrics.total_elapsed_ms
    models_label = ", ".join(metrics.models_used) if metrics.models_used else "None"

    # Derive verification status label for recommended option
    ver_label = result.status.value
    if result.decision_result and rec and rec.recommended_option_id:
        matched_ev = next(
            (
                ev
                for ev in result.decision_result.option_evaluations
                if ev.option.id == rec.recommended_option_id
            ),
            None,
        )
        if matched_ev is not None:
            ver_label = matched_ev.verification.status.value

    if result.status == AgentStatus.COMPLETED and rec and rec.recommended_option_id:
        st.success(f"**Recommended Option:** {rec.recommended_option_title}")
        st.write(rec.explanation)
    elif result.status == AgentStatus.NEEDS_INPUT:
        st.warning("More information is needed for a reliable calculation.")
        if result.missing_information:
            st.markdown(
                "**Missing details:** " + ", ".join(result.missing_information)
            )
        for q in result.clarifying_questions:
            st.markdown(f"- {q}")
    elif result.status == AgentStatus.NO_FEASIBLE_SOLUTION:
        st.error("No feasible verified plan was found under the current constraints.")
        if rec:
            st.write(rec.explanation)
    elif result.status == AgentStatus.PYTHON_ONLY_FALLBACK:
        st.warning(
            "Gemini is currently unavailable; running in Python-only fallback mode."
        )
        if metrics.gemini_error:
            st.caption(f"Details: {metrics.gemini_error}")
        for q in result.clarifying_questions:
            st.markdown(f"- {q}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Verification Status", ver_label)
    m2.metric("API Requests", str(metrics.actual_api_requests))
    m3.metric("Processing Time", f"{duration_ms / 1000.0:.2f}s")

    st.caption(
        f"Logical Gemini calls: {metrics.logical_gemini_calls} · "
        f"Model(s): {models_label}"
        + (
            f" · Recommended source: {rec.source.value}"
            if rec and rec.source
            else ""
        )
    )
