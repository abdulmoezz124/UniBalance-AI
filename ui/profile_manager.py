"""Session-scoped Custom Student Profile UI and portable JSON save/load helpers.

All profile state lives strictly in per-user `st.session_state` (never globally
cached, never written to the repository or shared disk, and requires 0 Gemini calls).
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import date, datetime, time as dt_time, timedelta
from typing import Any, Optional

from core.profiles import (
    CUSTOM_PROFILE_ID,
    PROFILE_EXPORT_FILENAME,
    PersonalProfileData,
    ProfileValidationError,
    STUDENT_TYPE_LABELS,
    STUDENT_TYPE_OPTIONS,
    build_custom_profile,
    compute_sleep_duration_minutes,
    evaluate_custom_profile_baseline,
    export_profile_json,
    import_profile_json,
    make_stable_slug,
)
from core.schemas import (
    AcademicTask,
    CommitmentCategory,
    DailyWindow,
    FixedCommitment,
    PKT_TZ,
    StudentProfile,
)

# Per-session state keys (isolated per Streamlit session)
KEY_CUSTOM_PROFILE = "ub_custom_profile"
KEY_PROFILE_EDITOR_MODE = "ub_profile_editor_mode"  # None | "create" | "edit" | "load"
KEY_PROFILE_FORM_VERSION = "ub_profile_form_version"
KEY_PROFILE_TASK_ADDER_VERSION = "ub_profile_task_adder_version"
KEY_PROFILE_COMM_ADDER_VERSION = "ub_profile_comm_adder_version"
KEY_PROFILE_UPLOAD_VERSION = "ub_profile_upload_version"
KEY_PROFILE_DRAFT_TASKS = "ub_profile_draft_tasks"
KEY_PROFILE_DRAFT_COMMITMENTS = "ub_profile_draft_commitments"
KEY_PROFILE_FEEDBACK = "ub_profile_feedback"  # None | ("success"|"error", message)
KEY_PENDING_PROFILE_SELECT = "ub_pending_profile_select"

_COMMITMENT_CATEGORIES: list[tuple[str, str]] = [
    (CommitmentCategory.CLASS.value, "Class / Lecture"),
    (CommitmentCategory.COMMUTE.value, "Commute"),
    (CommitmentCategory.FREELANCE.value, "Freelance / Work"),
    (CommitmentCategory.FAMILY.value, "Family"),
    (CommitmentCategory.PERSONAL.value, "Personal"),
    (CommitmentCategory.OTHER.value, "Other"),
]

_OPTIONAL_ROUTINES: list[tuple[str, str, str, int, int]] = [
    ("meal_breakfast", "Breakfast", "meal", 8 * 60, 30),
    ("meal_lunch", "Lunch", "meal", 13 * 60, 45),
    ("meal_dinner", "Dinner", "meal", 20 * 60, 45),
    ("break_evening", "Evening Break", "break", 17 * 60 + 30, 30),
]


# ---------------------------------------------------------------------------
# Pure, Testable State Helpers (Zero Streamlit Calls, Zero Gemini Calls)
# ---------------------------------------------------------------------------


def init_profile_manager_state(state: MutableMapping[str, Any]) -> None:
    """Initialize custom-profile session keys without overwriting existing values."""
    state.setdefault(KEY_CUSTOM_PROFILE, None)
    state.setdefault(KEY_PROFILE_EDITOR_MODE, None)
    state.setdefault(KEY_PROFILE_FORM_VERSION, 0)
    state.setdefault(KEY_PROFILE_TASK_ADDER_VERSION, 0)
    state.setdefault(KEY_PROFILE_COMM_ADDER_VERSION, 0)
    state.setdefault(KEY_PROFILE_UPLOAD_VERSION, 0)
    state.setdefault(KEY_PROFILE_DRAFT_TASKS, [])
    state.setdefault(KEY_PROFILE_DRAFT_COMMITMENTS, [])
    state.setdefault(KEY_PROFILE_FEEDBACK, None)
    state.setdefault(KEY_PENDING_PROFILE_SELECT, None)


def get_custom_profile(state: MutableMapping[str, Any]) -> Optional[PersonalProfileData]:
    """Return the active session's custom PersonalProfileData, if created or loaded."""
    val = state.get(KEY_CUSTOM_PROFILE)
    return val if isinstance(val, PersonalProfileData) else None


def get_available_profiles(
    state: MutableMapping[str, Any],
    demo_profiles: list[StudentProfile],
) -> list[StudentProfile]:
    """Return custom profile (first, if present) followed by all original demo profiles."""
    custom = get_custom_profile(state)
    if custom is None:
        return list(demo_profiles)
    return [custom.profile] + [p for p in demo_profiles if p.id != CUSTOM_PROFILE_ID]


def save_custom_profile_to_state(
    state: MutableMapping[str, Any],
    personal: PersonalProfileData,
    *,
    clear_results_fn: Any,
    selected_profile_key: str,
    active_profile_key: str,
    feedback_message: Optional[str] = None,
) -> None:
    """Persist custom profile in session state, queue its selection, and clear stale results.

    Uses KEY_PENDING_PROFILE_SELECT rather than mutating the already-instantiated
    selectbox widget key during the same Streamlit run.
    """
    state[KEY_CUSTOM_PROFILE] = personal
    state[active_profile_key] = CUSTOM_PROFILE_ID
    state[KEY_PENDING_PROFILE_SELECT] = CUSTOM_PROFILE_ID
    if isinstance(state, dict):
        state[selected_profile_key] = CUSTOM_PROFILE_ID
    state[KEY_PROFILE_EDITOR_MODE] = None
    state[KEY_PROFILE_DRAFT_TASKS] = []
    state[KEY_PROFILE_DRAFT_COMMITMENTS] = []
    clear_results_fn(state)
    state[KEY_PROFILE_FEEDBACK] = (
        "success",
        feedback_message
        or (
            f"Saved {personal.profile.name}'s profile for this session. "
            "Use Download Profile to keep a copy for next time."
        ),
    )


def import_custom_profile_to_state(
    state: MutableMapping[str, Any],
    raw_payload: bytes | str,
    *,
    clear_results_fn: Any,
    selected_profile_key: str,
    active_profile_key: str,
) -> PersonalProfileData:
    """Validate and import JSON profile into session state; preserves current profile on failure."""
    personal = import_profile_json(raw_payload)
    state[KEY_PROFILE_UPLOAD_VERSION] = int(state.get(KEY_PROFILE_UPLOAD_VERSION, 0)) + 1
    save_custom_profile_to_state(
        state,
        personal,
        clear_results_fn=clear_results_fn,
        selected_profile_key=selected_profile_key,
        active_profile_key=active_profile_key,
        feedback_message=(
            f"Loaded {personal.profile.name}'s profile "
            f"({len(personal.tasks)} task(s), {len(personal.fixed_commitments)} commitment(s))."
        ),
    )
    return personal


def open_profile_editor(state: MutableMapping[str, Any], mode: str) -> None:
    """Open 'create', 'edit', or 'load' panel cleanly before form widgets instantiate."""
    init_profile_manager_state(state)
    state[KEY_PROFILE_FEEDBACK] = None
    state[KEY_PROFILE_EDITOR_MODE] = mode
    state[KEY_PROFILE_FORM_VERSION] = int(state.get(KEY_PROFILE_FORM_VERSION, 0)) + 1
    state[KEY_PROFILE_TASK_ADDER_VERSION] = (
        int(state.get(KEY_PROFILE_TASK_ADDER_VERSION, 0)) + 1
    )
    state[KEY_PROFILE_COMM_ADDER_VERSION] = (
        int(state.get(KEY_PROFILE_COMM_ADDER_VERSION, 0)) + 1
    )
    if mode == "edit":
        existing = get_custom_profile(state)
        if existing is not None:
            state[KEY_PROFILE_DRAFT_TASKS] = [
                _task_to_draft(t) for t in existing.tasks
            ]
            state[KEY_PROFILE_DRAFT_COMMITMENTS] = [
                _comm_to_draft(c) for c in existing.fixed_commitments
            ]
        else:
            state[KEY_PROFILE_DRAFT_TASKS] = []
            state[KEY_PROFILE_DRAFT_COMMITMENTS] = []
    elif mode == "create":
        state[KEY_PROFILE_DRAFT_TASKS] = []
        state[KEY_PROFILE_DRAFT_COMMITMENTS] = []


def close_profile_editor(state: MutableMapping[str, Any]) -> None:
    """Close any open profile management panel without modifying the active profile."""
    state[KEY_PROFILE_EDITOR_MODE] = None


def _task_to_draft(task: AcademicTask) -> dict[str, Any]:
    dl_pkt = task.deadline.astimezone(PKT_TZ)
    return {
        "id": task.id,
        "title": task.title,
        "course": task.course,
        "remaining_minutes": task.remaining_minutes,
        "deadline_iso": dl_pkt.isoformat(),
        "priority": task.priority,
        "mandatory": task.mandatory,
        "splittable": task.splittable,
    }


def _comm_to_draft(comm: FixedCommitment) -> dict[str, Any]:
    return {
        "id": comm.id,
        "title": comm.title,
        "category": comm.category.value,
        "start_iso": comm.start_time.astimezone(PKT_TZ).isoformat(),
        "end_iso": comm.end_time.astimezone(PKT_TZ).isoformat(),
    }


def _minute_to_time(minute_of_day: int) -> dt_time:
    m = minute_of_day % 1440
    return dt_time(hour=m // 60, minute=m % 60)


def _time_to_minute(t: dt_time) -> int:
    return t.hour * 60 + t.minute


def _format_duration_compact(minutes: int) -> str:
    if minutes <= 0:
        return "0m"
    h, m = divmod(minutes, 60)
    if h and m:
        return f"{h}h {m}m"
    if h:
        return f"{h}h"
    return f"{m}m"


def _format_pkt_short(iso_str: str) -> str:
    dt = datetime.fromisoformat(iso_str).astimezone(PKT_TZ)
    hour_12 = dt.strftime("%I:%M %p").lstrip("0")
    return f"{dt.strftime('%b %d')}, {hour_12} PKT"


# ---------------------------------------------------------------------------
# Streamlit Profile Actions & Compact Management Panel
# ---------------------------------------------------------------------------


def render_profile_action_bar(
    state: MutableMapping[str, Any],
    *,
    clear_results_fn: Any,
    selected_profile_key: str,
    active_profile_key: str,
) -> None:
    """Render compact Create / Edit / Load / Download controls and active panel."""
    import streamlit as st

    init_profile_manager_state(state)
    custom = get_custom_profile(state)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.button(
            "Create My Profile",
            key="ub_btn_create_profile",
            use_container_width=True,
            on_click=open_profile_editor,
            args=(state, "create"),
            help="Create your own personal student profile with your budget, sleep, and deadlines.",
        )
    with c2:
        st.button(
            "Edit My Profile",
            key="ub_btn_edit_profile",
            use_container_width=True,
            disabled=custom is None,
            on_click=open_profile_editor,
            args=(state, "edit"),
            help=(
                "Edit your saved session profile."
                if custom is not None
                else "Create or load a custom profile first."
            ),
        )
    with c3:
        st.button(
            "Load Profile",
            key="ub_btn_load_profile",
            use_container_width=True,
            on_click=open_profile_editor,
            args=(state, "load"),
            help="Import a previously downloaded unibalance_profile.json file.",
        )
    with c4:
        if custom is not None:
            json_bytes = export_profile_json(custom).encode("utf-8")
            st.download_button(
                "Download Profile",
                data=json_bytes,
                file_name=PROFILE_EXPORT_FILENAME,
                mime="application/json",
                key="ub_btn_download_profile",
                use_container_width=True,
                help="Download unibalance_profile.json to reuse your profile in a future session.",
            )
        else:
            st.button(
                "Download Profile",
                key="ub_btn_download_profile_disabled",
                use_container_width=True,
                disabled=True,
                help="Create or load a custom profile to download a portable JSON copy.",
            )

    feedback = state.get(KEY_PROFILE_FEEDBACK)
    if isinstance(feedback, tuple) and len(feedback) == 2:
        kind, msg = feedback
        if kind == "success":
            st.success(msg)
        else:
            st.error(msg)

    mode = state.get(KEY_PROFILE_EDITOR_MODE)
    if mode in ("create", "edit"):
        _render_profile_editor_panel(
            state,
            mode=mode,
            existing=custom if mode == "edit" else None,
            clear_results_fn=clear_results_fn,
            selected_profile_key=selected_profile_key,
            active_profile_key=active_profile_key,
        )
    elif mode == "load":
        _render_profile_load_panel(
            state,
            clear_results_fn=clear_results_fn,
            selected_profile_key=selected_profile_key,
            active_profile_key=active_profile_key,
        )


def render_custom_profile_summary_html(personal: PersonalProfileData) -> str:
    """Return escaped HTML summary for the active custom profile (with live baseline surplus)."""
    from ui.styles import escape_text

    baseline = evaluate_custom_profile_baseline(personal)
    fc = baseline["financial_forecast"]
    fs = personal.financial_state
    surplus_str = (
        f"+Rs. {fc.surplus_pkr:,} surplus"
        if fc.shortfall_pkr == 0
        else f"-Rs. {fc.shortfall_pkr:,} shortfall"
    )
    surplus_cls = "tone-green" if fc.shortfall_pkr == 0 else "tone-red"
    parts = [
        f"Balance Rs. {fs.current_balance_pkr:,}",
        f"Rs. {fs.essential_daily_expense_pkr:,}/day × {fs.days_until_allowance}d",
    ]
    if fs.reserved_upcoming_payments_pkr > 0:
        parts.append(f"Reserved Rs. {fs.reserved_upcoming_payments_pkr:,}")
    parts.append(f"Sleep {personal.profile.min_sleep_minutes // 60}h")
    parts.append(f"{len(personal.tasks)} task(s)")
    if personal.fixed_commitments:
        parts.append(f"{len(personal.fixed_commitments)} commitment(s)")

    summary_line = " · ".join(parts)
    year_prefix = (
        f"{escape_text(personal.profile.university_year)} · "
        if personal.profile.university_year.strip()
        else ""
    )
    return (
        f'<div class="ub-profile-meta">'
        f"{year_prefix}{escape_text(summary_line)} · "
        f'<strong class="{surplus_cls}">{escape_text(surplus_str)}</strong>'
        f'<div class="ub-profile-hint">'
        f"Your profile is available during this session. Download it to keep a copy and upload it next time."
        f"</div>"
        f"</div>"
    )


def _render_profile_load_panel(
    state: MutableMapping[str, Any],
    *,
    clear_results_fn: Any,
    selected_profile_key: str,
    active_profile_key: str,
) -> None:
    import streamlit as st

    with st.container(border=True):
        st.markdown("#### Load Saved Profile (JSON)")
        st.caption(
            "Your profile is available during this session. Download it to keep a copy "
            "and upload it next time. Exported JSON files contain personal details — keep them private."
        )
        uploader_key = f"ub_profile_file_uploader_{state[KEY_PROFILE_UPLOAD_VERSION]}"
        uploaded = st.file_uploader(
            "Choose your unibalance_profile.json file",
            type=["json"],
            key=uploader_key,
            help="Maximum file size: 256 KB. Malformed or incompatible files are safely rejected.",
        )
        col_imp, col_cancel, _ = st.columns([1.4, 1.0, 2.6])
        with col_imp:
            if st.button(
                "Import Profile",
                type="primary",
                key="ub_btn_confirm_import_profile",
                disabled=uploaded is None,
                use_container_width=True,
            ):
                assert uploaded is not None
                try:
                    import_custom_profile_to_state(
                        state,
                        uploaded.getvalue(),
                        clear_results_fn=clear_results_fn,
                        selected_profile_key=selected_profile_key,
                        active_profile_key=active_profile_key,
                    )
                    st.rerun()
                except ProfileValidationError as exc:
                    st.error(str(exc))
        with col_cancel:
            st.button(
                "Cancel",
                key="ub_btn_cancel_load_profile",
                use_container_width=True,
                on_click=close_profile_editor,
                args=(state,),
            )


def _render_profile_editor_panel(
    state: MutableMapping[str, Any],
    *,
    mode: str,
    existing: Optional[PersonalProfileData],
    clear_results_fn: Any,
    selected_profile_key: str,
    active_profile_key: str,
) -> None:
    import streamlit as st

    fv = int(state.get(KEY_PROFILE_FORM_VERSION, 0))
    now_pkt = datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    tomorrow_date = (now_pkt + timedelta(days=1)).date()

    default_name = existing.profile.name if existing else ""
    default_type = existing.profile.student_type if existing else "hostel_student"
    default_city = existing.profile.city if existing else "Lahore"
    default_year = existing.profile.university_year if existing else ""
    default_bal = existing.financial_state.current_balance_pkr if existing else 5000
    default_daily = existing.financial_state.essential_daily_expense_pkr if existing else 500
    default_days = existing.financial_state.days_until_allowance if existing else 7
    default_res = existing.financial_state.reserved_upcoming_payments_pkr if existing else 0
    default_bed = _minute_to_time(existing.bedtime_minute_of_day if existing else 1410)
    default_wake = _minute_to_time(existing.wake_minute_of_day if existing else 390)
    default_sleep_hrs = round(
        (existing.profile.min_sleep_minutes if existing else 420) / 60.0, 1
    )

    existing_routine_by_id = (
        {
            w.id: w
            for w in existing.profile.protected_windows
            if w.category != "sleep"
        }
        if existing
        else {}
    )

    type_keys = [k for k, _ in STUDENT_TYPE_OPTIONS]
    if default_type not in type_keys:
        default_type = "other_student"

    heading = "Edit My Profile" if mode == "edit" else "Create My Profile"
    with st.container(border=True):
        st.markdown(f"#### {heading}")
        st.caption(
            "Enter your own details — no demo tasks, finances, or schedules are inherited. "
            "Your profile stays in this browser session only; download it as JSON to reuse later."
        )

        # 1. Personal
        st.markdown("**1. Personal Details**")
        p1, p2, p3, p4 = st.columns([1.4, 1.3, 1.1, 1.2])
        with p1:
            name_val = st.text_input(
                "Name or Nickname *",
                value=default_name,
                placeholder="e.g., Abdul",
                key=f"ub_pf_name_{fv}",
            )
        with p2:
            type_val = st.selectbox(
                "Student Type",
                options=type_keys,
                index=type_keys.index(default_type),
                format_func=lambda k: STUDENT_TYPE_LABELS.get(k, k),
                key=f"ub_pf_type_{fv}",
            )
        with p3:
            city_val = st.text_input(
                "City",
                value=default_city,
                placeholder="e.g., Lahore",
                key=f"ub_pf_city_{fv}",
            )
        with p4:
            year_val = st.text_input(
                "Program / Year (optional)",
                value=default_year,
                placeholder="e.g., BSCS 3rd Year",
                key=f"ub_pf_year_{fv}",
            )

        # 2. Financial
        st.markdown("**2. Financial Baseline (PKR)**")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            bal_val = int(
                st.number_input(
                    "Current Balance (PKR)",
                    min_value=0,
                    max_value=10_000_000,
                    value=int(default_bal),
                    step=100,
                    key=f"ub_pf_bal_{fv}",
                )
            )
        with f2:
            daily_val = int(
                st.number_input(
                    "Daily Essentials (PKR)",
                    min_value=0,
                    max_value=500_000,
                    value=int(default_daily),
                    step=50,
                    key=f"ub_pf_daily_{fv}",
                )
            )
        with f3:
            days_val = int(
                st.number_input(
                    "Days Until Allowance",
                    min_value=0,
                    max_value=365,
                    value=int(default_days),
                    step=1,
                    key=f"ub_pf_days_{fv}",
                )
            )
        with f4:
            res_val = int(
                st.number_input(
                    "Reserved Expenses (PKR)",
                    min_value=0,
                    max_value=10_000_000,
                    value=int(default_res),
                    step=100,
                    key=f"ub_pf_res_{fv}",
                    help="Upcoming bills, fees, or dues already committed.",
                )
            )

        preview_surplus = bal_val - (daily_val * days_val) - res_val
        if preview_surplus >= 0:
            st.caption(
                f"Baseline preview: Rs. {bal_val:,} − (Rs. {daily_val:,} × {days_val}d) "
                f"− Rs. {res_val:,} reserved = **+Rs. {preview_surplus:,} discretionary surplus**"
            )
        else:
            st.caption(
                f"Baseline preview: Rs. {bal_val:,} − (Rs. {daily_val:,} × {days_val}d) "
                f"− Rs. {res_val:,} reserved = **-Rs. {abs(preview_surplus):,} shortfall**"
            )

        # 3. Wellbeing & Sleep
        st.markdown("**3. Sleep & Wellbeing**")
        w1, w2, w3 = st.columns(3)
        with w1:
            bed_val = st.time_input(
                "Normal Bedtime (PKT)",
                value=default_bed,
                step=timedelta(minutes=15),
                key=f"ub_pf_bed_{fv}",
            )
        with w2:
            wake_val = st.time_input(
                "Normal Wake-up Time (PKT)",
                value=default_wake,
                step=timedelta(minutes=15),
                key=f"ub_pf_wake_{fv}",
            )
        with w3:
            sleep_hrs_val = float(
                st.number_input(
                    "Protected Sleep (hours)",
                    min_value=4.0,
                    max_value=12.0,
                    value=float(default_sleep_hrs),
                    step=0.5,
                    key=f"ub_pf_sleep_{fv}",
                )
            )

        sleep_span_min = compute_sleep_duration_minutes(
            _time_to_minute(bed_val), _time_to_minute(wake_val)
        )
        st.caption(
            f"Night sleep window: {_format_duration_compact(sleep_span_min)} "
            f"(protected minimum: {_format_duration_compact(int(round(sleep_hrs_val * 60)))})"
        )

        selected_routines: list[DailyWindow] = []
        with st.expander(
            "Optional Routine Meals & Breaks",
            expanded=bool(existing_routine_by_id),
        ):
            st.caption("Leave unchecked if you prefer not to block recurring meal/break times.")
            for rid, rlabel, rcat, rstart, rdur in _OPTIONAL_ROUTINES:
                saved_win = existing_routine_by_id.get(rid)
                rc1, rc2, rc3 = st.columns([1.4, 1.1, 1.0])
                with rc1:
                    enabled = st.checkbox(
                        rlabel,
                        value=saved_win is not None,
                        key=f"ub_pf_r_en_{rid}_{fv}",
                    )
                with rc2:
                    r_time = st.time_input(
                        f"{rlabel} start",
                        value=_minute_to_time(
                            saved_win.start_minute_of_day if saved_win else rstart
                        ),
                        step=timedelta(minutes=15),
                        key=f"ub_pf_r_t_{rid}_{fv}",
                        disabled=not enabled,
                        label_visibility="collapsed",
                    )
                with rc3:
                    r_dur = int(
                        st.number_input(
                            f"{rlabel} min",
                            min_value=15,
                            max_value=180,
                            value=int(saved_win.duration_minutes if saved_win else rdur),
                            step=15,
                            key=f"ub_pf_r_d_{rid}_{fv}",
                            disabled=not enabled,
                            label_visibility="collapsed",
                        )
                    )
                if enabled:
                    selected_routines.append(
                        DailyWindow(
                            id=rid,
                            label=rlabel,
                            category=rcat,  # type: ignore[arg-type]
                            start_minute_of_day=_time_to_minute(r_time),
                            duration_minutes=r_dur,
                        )
                    )

        # 4. Academic Tasks (optional, add/remove)
        st.markdown("**4. Academic Tasks (Optional)**")
        draft_tasks: list[dict[str, Any]] = list(state.get(KEY_PROFILE_DRAFT_TASKS, []))
        if draft_tasks:
            for idx, dt_item in enumerate(draft_tasks):
                tc1, tc2 = st.columns([4.5, 1.0], vertical_alignment="center")
                with tc1:
                    st.markdown(
                        f"- **{dt_item['title']}** — "
                        f"{_format_duration_compact(int(dt_item['remaining_minutes']))} · "
                        f"Due {_format_pkt_short(dt_item['deadline_iso'])} · "
                        f"Priority {dt_item.get('priority', 1)}"
                    )
                with tc2:
                    if st.button(
                        "Remove",
                        key=f"ub_pf_rm_task_{fv}_{idx}_{dt_item['id']}",
                        use_container_width=True,
                    ):
                        updated_tasks = [t for i, t in enumerate(draft_tasks) if i != idx]
                        state[KEY_PROFILE_DRAFT_TASKS] = updated_tasks
                        st.rerun()
        else:
            st.caption("No academic tasks added yet. You can save with zero tasks or add one below.")

        tv = int(state.get(KEY_PROFILE_TASK_ADDER_VERSION, 0))
        at1, at2, at3, at4, at5, at6 = st.columns([1.8, 0.75, 0.75, 1.15, 1.0, 0.85])
        with at1:
            new_t_title = st.text_input(
                "Task Name",
                placeholder="e.g., Programming Assignment",
                key=f"ub_pf_nt_title_{tv}",
            )
        with at2:
            new_t_hrs = int(
                st.number_input(
                    "Hours",
                    min_value=0,
                    max_value=100,
                    value=2,
                    step=1,
                    key=f"ub_pf_nt_hrs_{tv}",
                )
            )
        with at3:
            new_t_mins = int(
                st.number_input(
                    "Minutes",
                    min_value=0,
                    max_value=59,
                    value=0,
                    step=15,
                    key=f"ub_pf_nt_mins_{tv}",
                )
            )
        with at4:
            new_t_date = st.date_input(
                "Deadline Date",
                value=tomorrow_date,
                key=f"ub_pf_nt_date_{tv}",
            )
        with at5:
            new_t_time = st.time_input(
                "Deadline Time",
                value=dt_time(17, 0),
                step=timedelta(minutes=15),
                key=f"ub_pf_nt_time_{tv}",
            )
        with at6:
            new_t_prio = int(
                st.selectbox(
                    "Priority",
                    options=[1, 2, 3, 4, 5],
                    index=0,
                    key=f"ub_pf_nt_prio_{tv}",
                    help="1 = Highest priority, 5 = Lowest.",
                )
            )

        if st.button("+ Add Task", key=f"ub_pf_add_task_{tv}"):
            total_min = new_t_hrs * 60 + new_t_mins
            if not new_t_title.strip():
                st.error("Enter a task name before adding.")
            elif total_min <= 0:
                st.error("Task workload must be greater than 0 minutes.")
            else:
                used_ids = {t["id"] for t in draft_tasks}
                tid = make_stable_slug("task", new_t_title, used_ids)
                dl_dt = datetime.combine(
                    new_t_date if isinstance(new_t_date, date) else tomorrow_date,
                    new_t_time,
                    tzinfo=PKT_TZ,
                )
                draft_tasks.append(
                    {
                        "id": tid,
                        "title": new_t_title.strip(),
                        "course": "",
                        "remaining_minutes": total_min,
                        "deadline_iso": dl_dt.isoformat(),
                        "priority": new_t_prio,
                        "mandatory": True,
                        "splittable": True,
                    }
                )
                state[KEY_PROFILE_DRAFT_TASKS] = draft_tasks
                state[KEY_PROFILE_TASK_ADDER_VERSION] = tv + 1
                st.rerun()

        # 5. Fixed Commitments (collapsible optional)
        draft_comms: list[dict[str, Any]] = list(
            state.get(KEY_PROFILE_DRAFT_COMMITMENTS, [])
        )
        with st.expander(
            f"5. Fixed Commitments (Optional · {len(draft_comms)} added)",
            expanded=bool(draft_comms),
        ):
            if draft_comms:
                for idx, cm in enumerate(draft_comms):
                    cc1, cc2 = st.columns([4.5, 1.0], vertical_alignment="center")
                    with cc1:
                        st.markdown(
                            f"- **{cm['title']}** ({cm['category'].title()}) — "
                            f"{_format_pkt_short(cm['start_iso'])} to {_format_pkt_short(cm['end_iso'])}"
                        )
                    with cc2:
                        if st.button(
                            "Remove",
                            key=f"ub_pf_rm_comm_{fv}_{idx}_{cm['id']}",
                            use_container_width=True,
                        ):
                            state[KEY_PROFILE_DRAFT_COMMITMENTS] = [
                                c for i, c in enumerate(draft_comms) if i != idx
                            ]
                            st.rerun()
            else:
                st.caption("Add classes, meetings, or work shifts that cannot be moved.")

            cv = int(state.get(KEY_PROFILE_COMM_ADDER_VERSION, 0))
            cm1, cm2, cm3, cm4, cm5 = st.columns([1.8, 1.2, 1.15, 0.95, 0.95])
            with cm1:
                new_c_title = st.text_input(
                    "Commitment Name",
                    placeholder="e.g., Data Structures Lecture",
                    key=f"ub_pf_nc_title_{cv}",
                )
            with cm2:
                cat_keys = [k for k, _ in _COMMITMENT_CATEGORIES]
                cat_labels = dict(_COMMITMENT_CATEGORIES)
                new_c_cat = st.selectbox(
                    "Category",
                    options=cat_keys,
                    format_func=lambda k: cat_labels[k],
                    key=f"ub_pf_nc_cat_{cv}",
                )
            with cm3:
                new_c_date = st.date_input(
                    "Date",
                    value=now_pkt.date(),
                    key=f"ub_pf_nc_date_{cv}",
                )
            with cm4:
                new_c_start = st.time_input(
                    "Start Time",
                    value=dt_time(10, 0),
                    step=timedelta(minutes=15),
                    key=f"ub_pf_nc_start_{cv}",
                )
            with cm5:
                new_c_end = st.time_input(
                    "End Time",
                    value=dt_time(11, 30),
                    step=timedelta(minutes=15),
                    key=f"ub_pf_nc_end_{cv}",
                )

            if st.button("+ Add Commitment", key=f"ub_pf_add_comm_{cv}"):
                if not new_c_title.strip():
                    st.error("Enter a commitment name before adding.")
                else:
                    c_date = new_c_date if isinstance(new_c_date, date) else now_pkt.date()
                    c_start = datetime.combine(c_date, new_c_start, tzinfo=PKT_TZ)
                    c_end = datetime.combine(c_date, new_c_end, tzinfo=PKT_TZ)
                    if c_end <= c_start:
                        st.error("Commitment end time must be after start time.")
                    else:
                        used_cids = {c["id"] for c in draft_comms}
                        cid = make_stable_slug("comm", new_c_title, used_cids)
                        draft_comms.append(
                            {
                                "id": cid,
                                "title": new_c_title.strip(),
                                "category": new_c_cat,
                                "start_iso": c_start.isoformat(),
                                "end_iso": c_end.isoformat(),
                            }
                        )
                        state[KEY_PROFILE_DRAFT_COMMITMENTS] = draft_comms
                        state[KEY_PROFILE_COMM_ADDER_VERSION] = cv + 1
                        st.rerun()

        st.markdown('<div style="height:0.35rem;"></div>', unsafe_allow_html=True)
        save_c, cancel_c, _ = st.columns([1.4, 1.0, 2.6])
        with save_c:
            if st.button(
                "Save My Profile",
                type="primary",
                key=f"ub_pf_save_{fv}",
                use_container_width=True,
            ):
                try:
                    final_task_dicts = list(draft_tasks)
                    # Include pending task input if user filled Task Name and clicked Save directly
                    if new_t_title.strip():
                        pending_min = new_t_hrs * 60 + new_t_mins
                        if pending_min <= 0:
                            raise ProfileValidationError(
                                "Pending task workload must be greater than 0 minutes."
                            )
                        used_ids = {t["id"] for t in final_task_dicts}
                        tid = make_stable_slug("task", new_t_title, used_ids)
                        dl_dt = datetime.combine(
                            new_t_date if isinstance(new_t_date, date) else tomorrow_date,
                            new_t_time,
                            tzinfo=PKT_TZ,
                        )
                        final_task_dicts.append(
                            {
                                "id": tid,
                                "title": new_t_title.strip(),
                                "course": "",
                                "remaining_minutes": pending_min,
                                "deadline_iso": dl_dt.isoformat(),
                                "priority": new_t_prio,
                                "mandatory": True,
                                "splittable": True,
                            }
                        )

                    tasks_models = [
                        AcademicTask(
                            id=t["id"],
                            title=t["title"],
                            course=t.get("course", ""),
                            total_duration_minutes=int(t["remaining_minutes"]),
                            completed_minutes=0,
                            deadline=datetime.fromisoformat(t["deadline_iso"]),
                            mandatory=bool(t.get("mandatory", True)),
                            splittable=bool(t.get("splittable", True)),
                            min_chunk_minutes=min(30, int(t["remaining_minutes"])),
                            priority=int(t.get("priority", 1)),
                        )
                        for t in final_task_dicts
                    ]
                    comm_models = [
                        FixedCommitment(
                            id=c["id"],
                            title=c["title"],
                            category=CommitmentCategory(c["category"]),
                            start_time=datetime.fromisoformat(c["start_iso"]),
                            end_time=datetime.fromisoformat(c["end_iso"]),
                            is_protected=True,
                        )
                        for c in draft_comms
                    ]
                    personal = build_custom_profile(
                        name=name_val,
                        student_type=type_val,
                        city=city_val,
                        university_year=year_val,
                        current_balance_pkr=bal_val,
                        essential_daily_expense_pkr=daily_val,
                        days_until_allowance=days_val,
                        reserved_upcoming_payments_pkr=res_val,
                        bedtime_minute_of_day=_time_to_minute(bed_val),
                        wake_minute_of_day=_time_to_minute(wake_val),
                        min_sleep_minutes=int(round(sleep_hrs_val * 60)),
                        routine_windows=selected_routines,
                        tasks=tasks_models,
                        fixed_commitments=comm_models,
                        reference_time=now_pkt,
                        created_at=existing.created_at if existing else now_pkt,
                    )
                    save_custom_profile_to_state(
                        state,
                        personal,
                        clear_results_fn=clear_results_fn,
                        selected_profile_key=selected_profile_key,
                        active_profile_key=active_profile_key,
                    )
                    st.rerun()
                except (ProfileValidationError, ValueError) as exc:
                    st.error(str(exc))
        with cancel_c:
            st.button(
                "Cancel",
                key=f"ub_pf_cancel_{fv}",
                use_container_width=True,
                on_click=close_profile_editor,
                args=(state,),
            )
