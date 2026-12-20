"""Isolated browser localStorage persistence adapter using Streamlit components v2.

Security & reliability guarantees:
- Accesses EXCLUSIVELY the namespaced key `unibalance.profile.v1`.
- Never enumerates unrelated localStorage keys and never calls `localStorage.clear()`.
- Never interpolates untrusted profile data into executable JS or HTML (all payloads
  pass strictly through structured `data` arguments).
- Validates every restored payload with `import_profile_json` (Pydantic v2 + size limit).
- Persists ONLY validated custom `PersonalProfileData` (never demo profiles, API keys,
  credentials, audio recordings, raw transcripts, prompts, or AI logs).
- Uses monotonic `op_id` tokens and `KEY_SESSION_PROFILE_MODIFIED` guards to prevent
  infinite reruns, duplicate callbacks, startup overwrites, or stale async overwrites.
- Zero external dependencies and zero Gemini API calls.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from enum import Enum
from typing import Any, Callable, Optional

from core.profiles import (
    CUSTOM_PROFILE_ID,
    MAX_PROFILE_UPLOAD_BYTES,
    PersonalProfileData,
    ProfileValidationError,
    export_profile_json,
    import_profile_json,
)

# Strictly isolated namespaced localStorage key
BROWSER_STORAGE_KEY = "unibalance.profile.v1"
_COMPONENT_NAME = "unibalance_browser_storage_v1"
_COMPONENT_INSTANCE_KEY = "ub_browser_storage_bridge"

# Per-session storage state keys (never globally cached)
KEY_REMEMBER_DEVICE = "ub_remember_on_device"
KEY_STORAGE_STATUS = "ub_storage_status"
KEY_STORAGE_AVAILABLE = "ub_storage_available"
KEY_STORAGE_WARNING = "ub_storage_warning"
KEY_STORAGE_RESTORE_DONE = "ub_storage_restore_done"
KEY_STORAGE_PENDING_OP = "ub_storage_pending_op"
KEY_STORAGE_NEXT_OP_ID = "ub_storage_next_op_id"
KEY_STORAGE_LAST_ACK_OP_ID = "ub_storage_last_ack_op_id"
KEY_STORAGE_LAST_EVENT_SIG = "ub_storage_last_event_sig"
KEY_SESSION_PROFILE_MODIFIED = "ub_session_profile_modified"
KEY_FORGET_CONFIRM_OPEN = "ub_forget_confirm_open"


class StorageStatus(str, Enum):
    """Truthful browser persistence state for the user's custom profile."""

    SAVED = "saved"  # Confirmed by browser write read-back
    RESTORED = "restored"  # Restored and validated from browser on startup
    SAVING = "saving"  # Write queued, awaiting browser confirmation
    SESSION_ONLY = "session_only"  # Active in session only (not stored in browser)
    UNAVAILABLE = "unavailable"  # Browser storage blocked, disabled, or full


STORAGE_STATUS_DISPLAY: dict[str, tuple[str, str]] = {
    StorageStatus.SAVED.value: ("Saved on this device", "green"),
    StorageStatus.RESTORED.value: ("Restored from this device", "green"),
    StorageStatus.SAVING.value: ("Saving to device...", "blue"),
    StorageStatus.SESSION_ONLY.value: ("Session only", "neutral"),
    StorageStatus.UNAVAILABLE.value: ("Storage unavailable", "amber"),
}

# Trusted static component JS — accesses ONLY `unibalance.profile.v1`, never enumerates
# or clears unrelated storage, and receives all payloads via structured `data`.
_STORAGE_COMPONENT_JS = """
const STORAGE_KEY = "unibalance.profile.v1";
const handledOps = new Set();

function testStorageAccess() {
    try {
        if (typeof window === "undefined" || !window.localStorage) {
            return { available: false, error: "storage_unavailable" };
        }
        // Probe read access strictly on our own namespaced key
        window.localStorage.getItem(STORAGE_KEY);
        return { available: true, error: null };
    } catch (err) {
        return { available: false, error: "storage_blocked" };
    }
}

export default function(component) {
    const { data, setTriggerValue } = component;
    if (!data || typeof data !== "object") {
        return;
    }
    const op = data.op;
    const opId = Number(data.op_id || 0);
    if (!op || op === "noop" || opId <= 0 || handledOps.has(opId)) {
        return;
    }
    handledOps.add(opId);

    const probe = testStorageAccess();
    if (!probe.available) {
        setTriggerValue("storage_event", {
            op: op,
            op_id: opId,
            ok: false,
            available: false,
            found: false,
            payload: null,
            error: probe.error
        });
        return;
    }

    if (op === "read") {
        try {
            const raw = window.localStorage.getItem(STORAGE_KEY);
            setTriggerValue("storage_event", {
                op: "read",
                op_id: opId,
                ok: true,
                available: true,
                found: raw !== null,
                payload: raw,
                error: null
            });
        } catch (err) {
            setTriggerValue("storage_event", {
                op: "read",
                op_id: opId,
                ok: false,
                available: false,
                found: false,
                payload: null,
                error: "read_failed"
            });
        }
        return;
    }

    if (op === "write") {
        const payload = typeof data.payload === "string" ? data.payload : "";
        if (!payload) {
            setTriggerValue("storage_event", {
                op: "write",
                op_id: opId,
                ok: false,
                available: true,
                found: false,
                payload: null,
                error: "empty_payload"
            });
            return;
        }
        try {
            window.localStorage.setItem(STORAGE_KEY, payload);
            const verified = window.localStorage.getItem(STORAGE_KEY);
            const persisted = verified === payload;
            setTriggerValue("storage_event", {
                op: "write",
                op_id: opId,
                ok: persisted,
                available: persisted,
                found: persisted,
                payload: null,
                error: persisted ? null : "verify_failed"
            });
        } catch (err) {
            const isQuota = err && (err.name === "QuotaExceededError" || err.code === 22);
            setTriggerValue("storage_event", {
                op: "write",
                op_id: opId,
                ok: false,
                available: isQuota ? true : false,
                found: false,
                payload: null,
                error: isQuota ? "quota_exceeded" : "write_blocked"
            });
        }
        return;
    }

    if (op === "remove") {
        try {
            window.localStorage.removeItem(STORAGE_KEY);
            const remaining = window.localStorage.getItem(STORAGE_KEY);
            const removed = remaining === null;
            setTriggerValue("storage_event", {
                op: "remove",
                op_id: opId,
                ok: removed,
                available: true,
                found: false,
                payload: null,
                error: removed ? null : "remove_failed"
            });
        } catch (err) {
            setTriggerValue("storage_event", {
                op: "remove",
                op_id: opId,
                ok: false,
                available: false,
                found: false,
                payload: null,
                error: "remove_blocked"
            });
        }
    }
}
"""

_STORAGE_COMPONENT_CSS = """
:host {
    display: none !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}
"""

_REGISTERED_COMPONENT: Any = None


def _get_storage_component() -> Any:
    """Lazily register the Streamlit components v2 localStorage bridge once."""
    global _REGISTERED_COMPONENT
    if _REGISTERED_COMPONENT is None:
        import streamlit as st

        if not hasattr(st, "components") or not hasattr(st.components, "v2"):
            return None
        _REGISTERED_COMPONENT = st.components.v2.component(
            _COMPONENT_NAME,
            html="",
            css=_STORAGE_COMPONENT_CSS,
            js=_STORAGE_COMPONENT_JS,
        )
    return _REGISTERED_COMPONENT


# ---------------------------------------------------------------------------
# Pure, Testable State Machine Helpers (Zero Streamlit Calls, Zero AI Calls)
# ---------------------------------------------------------------------------


def _next_op_id(state: MutableMapping[str, Any]) -> int:
    op_id = int(state.get(KEY_STORAGE_NEXT_OP_ID, 2))
    state[KEY_STORAGE_NEXT_OP_ID] = op_id + 1
    return op_id


def init_storage_state(state: MutableMapping[str, Any]) -> None:
    """Initialize browser persistence state and queue a single startup read."""
    state.setdefault(KEY_REMEMBER_DEVICE, True)
    state.setdefault(KEY_STORAGE_STATUS, StorageStatus.SESSION_ONLY.value)
    state.setdefault(KEY_STORAGE_AVAILABLE, True)
    state.setdefault(KEY_STORAGE_WARNING, None)
    state.setdefault(KEY_STORAGE_RESTORE_DONE, False)
    state.setdefault(KEY_STORAGE_LAST_ACK_OP_ID, 0)
    state.setdefault(KEY_STORAGE_LAST_EVENT_SIG, None)
    state.setdefault(KEY_SESSION_PROFILE_MODIFIED, False)
    state.setdefault(KEY_FORGET_CONFIRM_OPEN, False)
    state.setdefault(KEY_STORAGE_NEXT_OP_ID, 2)
    if KEY_STORAGE_PENDING_OP not in state:
        # Queue exactly ONE initial read (never writes empty defaults during startup)
        state[KEY_STORAGE_PENDING_OP] = {
            "op": "read",
            "op_id": 1,
            "payload": None,
        }


def get_storage_status_badge(state: MutableMapping[str, Any]) -> tuple[str, str]:
    """Return truthful (label, color_tone) badge tuple for current persistence state."""
    raw = str(state.get(KEY_STORAGE_STATUS, StorageStatus.SESSION_ONLY.value))
    return STORAGE_STATUS_DISPLAY.get(
        raw, STORAGE_STATUS_DISPLAY[StorageStatus.SESSION_ONLY.value]
    )


def queue_profile_save(
    state: MutableMapping[str, Any],
    personal: PersonalProfileData,
) -> bool:
    """Queue a browser localStorage write for a validated custom profile.

    Refuses to persist demo profiles or run when 'Remember me on this device' is off.
    Does NOT mark status as 'Saved on this device' until browser confirms persistence.
    """
    init_storage_state(state)
    state[KEY_SESSION_PROFILE_MODIFIED] = True
    state[KEY_FORGET_CONFIRM_OPEN] = False

    # Never save demo profiles over personal storage
    if personal.profile.id != CUSTOM_PROFILE_ID:
        return False

    if not bool(state.get(KEY_REMEMBER_DEVICE, False)):
        if state.get(KEY_STORAGE_STATUS) != StorageStatus.UNAVAILABLE.value:
            state[KEY_STORAGE_STATUS] = StorageStatus.SESSION_ONLY.value
        return False

    if not bool(state.get(KEY_STORAGE_AVAILABLE, True)):
        state[KEY_STORAGE_STATUS] = StorageStatus.UNAVAILABLE.value
        return False

    payload_json = export_profile_json(personal)
    payload_bytes = len(payload_json.encode("utf-8"))
    if payload_bytes > MAX_PROFILE_UPLOAD_BYTES:
        limit_kb = MAX_PROFILE_UPLOAD_BYTES // 1024
        actual_kb = (payload_bytes + 1023) // 1024
        state[KEY_STORAGE_STATUS] = StorageStatus.UNAVAILABLE.value
        state[KEY_STORAGE_WARNING] = (
            f"Your profile and activity history ({actual_kb} KB) exceed the {limit_kb} KB browser "
            "storage limit, so automatic device saving was skipped without discarding any records. "
            "Use Download Backup or remove older activity logs to reduce size."
        )
        return False

    op_id = _next_op_id(state)
    state[KEY_STORAGE_PENDING_OP] = {
        "op": "write",
        "op_id": op_id,
        "payload": payload_json,
    }
    state[KEY_STORAGE_STATUS] = StorageStatus.SAVING.value
    state[KEY_STORAGE_WARNING] = None
    return True


def queue_profile_forget(state: MutableMapping[str, Any]) -> int:
    """Queue removal of `unibalance.profile.v1` and disable immediate auto-resaving."""
    init_storage_state(state)
    state[KEY_SESSION_PROFILE_MODIFIED] = True
    state[KEY_REMEMBER_DEVICE] = False
    state[KEY_FORGET_CONFIRM_OPEN] = False
    state[KEY_STORAGE_WARNING] = None
    op_id = _next_op_id(state)
    state[KEY_STORAGE_PENDING_OP] = {
        "op": "remove",
        "op_id": op_id,
        "payload": None,
    }
    state[KEY_STORAGE_STATUS] = StorageStatus.SESSION_ONLY.value
    return op_id


def handle_storage_event(
    state: MutableMapping[str, Any],
    event: Optional[dict[str, Any]],
    *,
    custom_profile_key: str,
    active_profile_key: str,
    pending_select_key: str,
    feedback_key: str,
    on_profile_restored: Optional[Callable[[PersonalProfileData], None]] = None,
) -> Optional[str]:
    """Process a single event emitted by the browser localStorage component.

    Guards against duplicate callbacks, stale async startup reads after user edits,
    corrupted/malformed browser payloads, and blocked/full storage.
    Returns a short action tag ('restored', 'saved', 'removed', 'ignored', 'unavailable',
    'corrupted', 'empty', or None).
    """
    init_storage_state(state)
    if not isinstance(event, dict):
        return None

    op = str(event.get("op", ""))
    try:
        op_id = int(event.get("op_id", 0))
    except (TypeError, ValueError):
        return None

    if op_id <= 0:
        return None

    last_ack = int(state.get(KEY_STORAGE_LAST_ACK_OP_ID, 0))
    event_sig = (op, op_id)
    if op_id <= last_ack or state.get(KEY_STORAGE_LAST_EVENT_SIG) == event_sig:
        return "ignored"

    state[KEY_STORAGE_LAST_ACK_OP_ID] = op_id
    state[KEY_STORAGE_LAST_EVENT_SIG] = event_sig

    # Clear pending op ONLY if it matches this acknowledged op_id (preserves newer queued ops)
    pending = state.get(KEY_STORAGE_PENDING_OP)
    if isinstance(pending, dict) and int(pending.get("op_id", 0)) == op_id:
        state[KEY_STORAGE_PENDING_OP] = {"op": "noop", "op_id": 0, "payload": None}

    ok = bool(event.get("ok", False))
    available = bool(event.get("available", False))
    err_code = str(event.get("error") or "")

    if op == "read":
        state[KEY_STORAGE_RESTORE_DONE] = True
        if not available or not ok:
            state[KEY_STORAGE_AVAILABLE] = False
            state[KEY_STORAGE_STATUS] = StorageStatus.UNAVAILABLE.value
            state[KEY_STORAGE_WARNING] = (
                "Browser storage is blocked or unavailable on this device. "
                "UniBalance will run in session-only mode — use Download Backup to keep a copy."
            )
            return "unavailable"

        # Critical race guard: never overwrite user edits made while startup read was in flight
        if bool(state.get(KEY_SESSION_PROFILE_MODIFIED, False)):
            return "ignored"

        found = bool(event.get("found", False))
        raw_payload = event.get("payload")
        if not found or not isinstance(raw_payload, str) or not raw_payload.strip():
            state[KEY_STORAGE_STATUS] = StorageStatus.SESSION_ONLY.value
            return "empty"

        try:
            restored = import_profile_json(raw_payload)
        except ProfileValidationError:
            state[KEY_STORAGE_STATUS] = StorageStatus.SESSION_ONLY.value
            state[KEY_STORAGE_WARNING] = (
                "Saved browser profile data could not be read (corrupted or incompatible format). "
                "Running in session-only mode — use Restore Backup or Create My Profile."
            )
            return "corrupted"

        state[custom_profile_key] = restored
        state[active_profile_key] = CUSTOM_PROFILE_ID
        state[pending_select_key] = CUSTOM_PROFILE_ID
        state[KEY_REMEMBER_DEVICE] = True
        state[KEY_STORAGE_STATUS] = StorageStatus.RESTORED.value
        state[KEY_STORAGE_WARNING] = None
        if on_profile_restored is not None:
            on_profile_restored(restored)
        return "restored"

    if op == "write":
        if ok:
            state[KEY_STORAGE_AVAILABLE] = True
            state[KEY_STORAGE_STATUS] = StorageStatus.SAVED.value
            state[KEY_STORAGE_WARNING] = None
            return "saved"

        if not available:
            state[KEY_STORAGE_AVAILABLE] = False
        state[KEY_STORAGE_STATUS] = StorageStatus.UNAVAILABLE.value
        if err_code == "quota_exceeded":
            state[KEY_STORAGE_WARNING] = (
                "Browser storage is full, so your profile could not be saved on this device. "
                "It remains active for this session — use Download Backup to keep a copy."
            )
        else:
            state[KEY_STORAGE_WARNING] = (
                "Browser storage is unavailable or blocked. Your profile remains active for "
                "this session only — use Download Backup to keep a copy."
            )
        return "unavailable"

    if op == "remove":
        if ok:
            state[KEY_STORAGE_STATUS] = StorageStatus.SESSION_ONLY.value
            state[KEY_STORAGE_WARNING] = None
            state[feedback_key] = (
                "success",
                "Removed your saved profile from this device.",
            )
            return "removed"

        state[KEY_STORAGE_STATUS] = StorageStatus.UNAVAILABLE.value
        state[KEY_STORAGE_WARNING] = (
            "Could not clear browser storage automatically (storage may be blocked). "
            "Your remembered state in this session has been cleared."
        )
        return "unavailable"

    return None


def mount_browser_storage_bridge(
    state: MutableMapping[str, Any],
    *,
    custom_profile_key: str,
    active_profile_key: str,
    pending_select_key: str,
    feedback_key: str,
) -> Optional[str]:
    """Mount the invisible Streamlit v2 localStorage component and process its event.

    Safe to call at the top of `app.py` before `render_profile_selector`.
    Falls back cleanly to session-only mode if components v2 is unavailable.
    """
    init_storage_state(state)
    comp = _get_storage_component()
    if comp is None:
        state[KEY_STORAGE_AVAILABLE] = False
        state[KEY_STORAGE_RESTORE_DONE] = True
        state[KEY_STORAGE_STATUS] = StorageStatus.UNAVAILABLE.value
        return None

    pending = state.get(KEY_STORAGE_PENDING_OP) or {
        "op": "noop",
        "op_id": 0,
        "payload": None,
    }
    try:
        result = comp(
            key=_COMPONENT_INSTANCE_KEY,
            data=pending,
            height="content",
            on_storage_event_change=lambda: None,
        )
    except Exception:
        state[KEY_STORAGE_AVAILABLE] = False
        state[KEY_STORAGE_RESTORE_DONE] = True
        state[KEY_STORAGE_STATUS] = StorageStatus.UNAVAILABLE.value
        state[KEY_STORAGE_WARNING] = (
            "Browser storage component could not initialize. Running in session-only mode — "
            "use Download Backup to keep a copy."
        )
        return "unavailable"

    event = None
    if result is not None:
        try:
            event = result.get("storage_event")
        except Exception:
            event = getattr(result, "storage_event", None)

    return handle_storage_event(
        state,
        event,
        custom_profile_key=custom_profile_key,
        active_profile_key=active_profile_key,
        pending_select_key=pending_select_key,
        feedback_key=feedback_key,
    )
