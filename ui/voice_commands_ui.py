"""Session-scoped Preview Update UI, confirmation guards, and truthful persistence feedback.

All confirmation, cancellation, staleness checks, and dashboard recalculations execute
locally in Python with ZERO Gemini API calls.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from core.profiles import PersonalProfileData, ProfileValidationError
from core.schemas import PKT_TZ
from core.voice_commands import (
    CommandPreview,
    generate_update_preview,
    is_preview_stale,
    validate_and_commit_preview,
)
from services.browser_storage import (
    KEY_REMEMBER_DEVICE,
    KEY_STORAGE_AVAILABLE,
    KEY_STORAGE_WARNING,
)
from services.gemini_service import GeminiService, VoiceCommandAction
from ui.profile_manager import persist_custom_profile_update
from ui.styles import (
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    escape_text,
    status_badge_html,
)

# Per-session keys (isolated per user session; never stores raw transcripts or API keys)
KEY_UPDATE_PREVIEW = "ub_voice_update_preview"
KEY_UPDATE_FEEDBACK = "ub_voice_update_feedback"  # None | ("success"|"info"|"error", str)
KEY_APPLIED_COMMAND_IDS = "ub_voice_applied_command_ids"


# ---------------------------------------------------------------------------
# Pure, Testable State Helpers (Accept dict or st.session_state)
# ---------------------------------------------------------------------------


def init_voice_command_state(state: MutableMapping[str, Any]) -> None:
    """Initialize voice update preview keys safely without overwriting existing state."""
    if KEY_UPDATE_PREVIEW not in state:
        state[KEY_UPDATE_PREVIEW] = None
    if KEY_UPDATE_FEEDBACK not in state:
        state[KEY_UPDATE_FEEDBACK] = None
    if KEY_APPLIED_COMMAND_IDS not in state:
        state[KEY_APPLIED_COMMAND_IDS] = set()


def clear_update_preview(state: MutableMapping[str, Any]) -> None:
    """Clear any pending voice command preview safely."""
    state[KEY_UPDATE_PREVIEW] = None


def request_update_preview(
    state: MutableMapping[str, Any],
    *,
    personal: PersonalProfileData,
    user_text: str,
    gemini_service: Optional[GeminiService] = None,
    reference_time: Optional[datetime] = None,
) -> CommandPreview:
    """Generate and store a validated CommandPreview without mutating `personal`."""
    init_voice_command_state(state)
    state[KEY_UPDATE_FEEDBACK] = None
    preview = generate_update_preview(
        personal,
        user_text=user_text,
        gemini_service=gemini_service,
        reference_time=reference_time,
    )
    state[KEY_UPDATE_PREVIEW] = preview
    return preview


def cancel_active_update_preview(state: MutableMapping[str, Any]) -> None:
    """Dismiss the active preview without modifying profile data or input text (0 AI calls)."""
    init_voice_command_state(state)
    state[KEY_UPDATE_PREVIEW] = None
    state[KEY_UPDATE_FEEDBACK] = (
        "info",
        "Update cancelled. No changes were made to your profile.",
    )


def confirm_active_update_preview(
    state: MutableMapping[str, Any],
    *,
    personal: PersonalProfileData,
    current_text: str,
) -> tuple[bool, str]:
    """Atomically commit the active ready preview once (0 Gemini calls).

    Guards against staleness, duplicate clicks/replays, demo mutation, and capacity errors.
    Reports truthful persistence status (never claims durable saving without browser ack).
    """
    init_voice_command_state(state)
    preview = state.get(KEY_UPDATE_PREVIEW)
    if not isinstance(preview, CommandPreview):
        msg = "No pending update preview to confirm."
        state[KEY_UPDATE_FEEDBACK] = ("error", msg)
        return (False, msg)

    applied_ids = set(state.get(KEY_APPLIED_COMMAND_IDS) or set())
    try:
        committed = validate_and_commit_preview(
            personal,
            preview,
            current_text=current_text,
            applied_command_ids=applied_ids,
            expected_source="voice",
        )
    except ProfileValidationError as exc:
        state[KEY_UPDATE_PREVIEW] = None
        msg = str(exc)
        state[KEY_UPDATE_FEEDBACK] = ("error", msg)
        return (False, msg)

    # Record command ID and clear preview immediately before queueing persistence
    applied_ids.add(preview.command_id)
    state[KEY_APPLIED_COMMAND_IDS] = applied_ids
    state[KEY_UPDATE_PREVIEW] = None

    # Invalidate stale decision/replan views immediately when recurring sleep schedule changes
    if preview.action == VoiceCommandAction.UPDATE_SLEEP_SCHEDULE:
        state["ub_agent_result"] = None
        state["ub_daily_disruption_min"] = 0
        state["ub_daily_disruption_mode"] = "none"
        state["ub_daily_disruption_reason"] = ""

    queued_browser_save = persist_custom_profile_update(state, committed)
    if queued_browser_save:
        msg = (
            f"Confirmed: {preview.title}. Saving to this browser — "
            "your dashboard has been updated."
        )
    elif state.get(KEY_STORAGE_WARNING) or not bool(state.get(KEY_STORAGE_AVAILABLE, True)):
        msg = (
            f"Confirmed: {preview.title}. Active in this session only "
            "(browser storage unavailable — use Download Backup to keep a copy)."
        )
    elif not bool(state.get(KEY_REMEMBER_DEVICE, False)):
        msg = (
            f"Confirmed: {preview.title}. Saved for this session only "
            "(enable 'Remember me on this device' or use Download Backup to keep a copy)."
        )
    else:
        msg = f"Confirmed: {preview.title}. Your dashboard has been updated."

    state[KEY_UPDATE_FEEDBACK] = ("success", msg)
    return (True, msg)


# ---------------------------------------------------------------------------
# Streamlit UI Component
# ---------------------------------------------------------------------------


def render_update_preview_panel(
    personal: PersonalProfileData,
    state: MutableMapping[str, Any],
    *,
    current_text: str,
    reference_time: Optional[datetime] = None,
) -> None:
    """Render pending Preview Update card, clarification, rejection, or confirmation status."""
    import streamlit as st

    init_voice_command_state(state)

    preview = state.get(KEY_UPDATE_PREVIEW)
    if isinstance(preview, CommandPreview):
        stale, reason = is_preview_stale(
            preview,
            personal=personal,
            current_text=current_text,
        )
        if stale:
            state[KEY_UPDATE_PREVIEW] = None
            preview = None
            state[KEY_UPDATE_FEEDBACK] = (
                "info",
                f"{reason} Click Preview Update to generate a fresh preview.",
            )

    fb = state.get(KEY_UPDATE_FEEDBACK)
    if isinstance(fb, tuple) and len(fb) == 2:
        kind, msg = fb
        if kind == "success":
            st.success(msg)
        elif kind == "error":
            st.error(msg)
        else:
            st.info(msg)
        state[KEY_UPDATE_FEEDBACK] = None

    if not isinstance(preview, CommandPreview):
        return

    if preview.status == "ready" and preview.candidate_profile is not None:
        meta_parts = []
        if preview.model_used:
            meta_parts.append(f"Parsed by {preview.model_used}")
        if preview.request_count > 0:
            meta_parts.append(f"{preview.request_count} API request(s)")
        meta_str = " · ".join(meta_parts) if meta_parts else "Validated locally"

        st.markdown(
            (
                f'<div class="ub-rec-card" style="margin:0.55rem 0 0.45rem 0;border-left:4px solid {COLOR_GREEN};">'
                '<div class="ub-rec-top">'
                '<span class="ub-rec-eyebrow">Preview Update — Confirm Once</span>'
                f'{status_badge_html("No Changes Yet", "amber")}'
                "</div>"
                f'<div class="ub-rec-title" style="font-size:1.0rem;">{escape_text(preview.title)}</div>'
                f'<p class="ub-rec-body">{escape_text(preview.summary)}</p>'
                f'<div style="font-size:0.75rem;color:#64748B;margin-top:0.2rem;">{escape_text(meta_str)} · Confirm/Cancel uses 0 AI calls</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )

        if preview.before_after_rows:
            df = pd.DataFrame(
                [
                    {"Field": r.field, "Before": r.before, "After": r.after}
                    for r in preview.before_after_rows
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

        if preview.consequences:
            st.caption(" ".join(preview.consequences))
        for warn in preview.warnings:
            st.warning(warn)

        c_ok, c_cancel = st.columns([1.5, 1.0])
        if c_ok.button(
            "Confirm Update",
            type="primary",
            key=f"ub_btn_confirm_update_{preview.command_id}",
            use_container_width=True,
        ):
            confirm_active_update_preview(
                state,
                personal=personal,
                current_text=current_text,
            )
            st.rerun()
        if c_cancel.button(
            "Cancel",
            key=f"ub_btn_cancel_update_{preview.command_id}",
            use_container_width=True,
        ):
            cancel_active_update_preview(state)
            st.rerun()
        return

    if preview.status == "needs_clarification":
        st.markdown(
            (
                f'<div class="ub-rec-card ub-rec-amber" style="margin:0.55rem 0 0.4rem 0;border-left:4px solid {COLOR_AMBER};">'
                '<div class="ub-rec-top">'
                '<span class="ub-rec-eyebrow">Clarification Needed</span>'
                f'{status_badge_html("No Changes Made", "amber")}'
                "</div>"
                f'<div class="ub-rec-title" style="font-size:0.98rem;">{escape_text(preview.title)}</div>'
                f'<p class="ub-rec-body">{escape_text(preview.clarification_question or preview.summary)}</p>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        if st.button("Dismiss", key=f"ub_btn_dismiss_clar_{preview.command_id}"):
            clear_update_preview(state)
            st.rerun()
        return

    if preview.status == "ai_unavailable":
        detail = f" ({preview.error_message})" if preview.error_message else ""
        st.warning(f"**{preview.title}:** {preview.summary}{detail}")
        if st.button("Dismiss", key=f"ub_btn_dismiss_ai_{preview.command_id}"):
            clear_update_preview(state)
            st.rerun()
        return

    # Rejected (question/hypothetical, negated, read-only, negative balance, excess progress, etc.)
    st.markdown(
        (
            f'<div class="ub-rec-card" style="margin:0.55rem 0 0.4rem 0;border-left:4px solid {COLOR_RED};">'
            '<div class="ub-rec-top">'
            '<span class="ub-rec-eyebrow">Update Not Applied</span>'
            f'{status_badge_html("No Changes Made", "neutral")}'
            "</div>"
            f'<div class="ub-rec-title" style="font-size:0.98rem;">{escape_text(preview.title)}</div>'
            f'<p class="ub-rec-body">{escape_text(preview.summary)}</p>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    if st.button("Dismiss", key=f"ub_btn_dismiss_rej_{preview.command_id}"):
        clear_update_preview(state)
        st.rerun()
