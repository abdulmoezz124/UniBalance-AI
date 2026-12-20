"""Compact 'My Spending' tab: quick manual expense preview/confirm and PKT spending analytics.

Reuses Phase 23 `CommandPreview` and `validate_and_commit_preview` with strict channel
isolation (`preview_source='manual_expense'`), zero Gemini calls, and truthful browser
persistence messaging.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import date, datetime
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go

from core.profiles import CUSTOM_PROFILE_ID, PersonalProfileData, ProfileValidationError
from core.schemas import (
    PKT_TZ,
    TRANSACTION_CATEGORY_LABELS,
    TransactionCategory,
)
from core.spending_analytics import (
    SPENDING_PERIOD_LABELS,
    SpendingAnalyticsSummary,
    SpendingPeriod,
    compute_spending_analytics,
)
from core.voice_commands import (
    CommandPreview,
    MANUAL_EXPENSE_CATEGORIES,
    build_manual_expense_preview,
    is_preview_stale,
    manual_expense_input_key,
    validate_and_commit_preview,
)
from services.browser_storage import (
    KEY_REMEMBER_DEVICE,
    KEY_STORAGE_AVAILABLE,
    KEY_STORAGE_WARNING,
)
from ui.profile_manager import persist_custom_profile_update
from ui.styles import (
    COLOR_GREEN,
    COLOR_NAVY,
    COLOR_RED,
    COLOR_TEAL,
    escape_text,
    format_pkr,
    status_badge_html,
)
from ui.voice_commands_ui import KEY_APPLIED_COMMAND_IDS, init_voice_command_state

# Per-session keys strictly isolated from voice preview (`KEY_UPDATE_PREVIEW`)
KEY_MANUAL_EXPENSE_PREVIEW = "ub_manual_expense_preview"
KEY_MANUAL_EXPENSE_FEEDBACK = "ub_manual_expense_feedback"
KEY_MANUAL_EXPENSE_FORM_VERSION = "ub_manual_expense_form_version"

_SPEND_CAT_COLORS: dict[str, str] = {
    "Food": "#0D9488",
    "Transport": "#2563EB",
    "Academics": "#6366F1",
    "Bills & Dues": "#D97706",
    "Entertainment": "#DC2626",
    "Other": "#64748B",
}


# ---------------------------------------------------------------------------
# Pure, Testable State Helpers (Zero Gemini Calls)
# ---------------------------------------------------------------------------


def init_spending_ui_state(state: MutableMapping[str, Any]) -> None:
    """Initialize manual expense preview keys safely without overwriting existing state."""
    init_voice_command_state(state)
    if KEY_MANUAL_EXPENSE_PREVIEW not in state:
        state[KEY_MANUAL_EXPENSE_PREVIEW] = None
    if KEY_MANUAL_EXPENSE_FEEDBACK not in state:
        state[KEY_MANUAL_EXPENSE_FEEDBACK] = None
    if KEY_MANUAL_EXPENSE_FORM_VERSION not in state:
        state[KEY_MANUAL_EXPENSE_FORM_VERSION] = 0


def clear_manual_expense_preview(state: MutableMapping[str, Any]) -> None:
    """Clear any pending manual expense preview."""
    state[KEY_MANUAL_EXPENSE_PREVIEW] = None


def request_manual_expense_preview(
    state: MutableMapping[str, Any],
    *,
    personal: PersonalProfileData,
    amount_pkr: Any,
    category: TransactionCategory | str,
    note: str = "",
    expense_date: Optional[date] = None,
    reference_time: Optional[datetime] = None,
) -> CommandPreview:
    """Validate manual expense form input and store a CommandPreview (0 mutation, 0 AI calls)."""
    init_spending_ui_state(state)
    state[KEY_MANUAL_EXPENSE_FEEDBACK] = None
    preview = build_manual_expense_preview(
        personal,
        amount_pkr=amount_pkr,
        category=category,
        note=note,
        expense_date=expense_date,
        reference_time=reference_time,
    )
    state[KEY_MANUAL_EXPENSE_PREVIEW] = preview
    return preview


def cancel_manual_expense_preview(state: MutableMapping[str, Any]) -> None:
    """Cancel the pending manual expense preview without changing profile data (0 AI calls)."""
    init_spending_ui_state(state)
    state[KEY_MANUAL_EXPENSE_PREVIEW] = None
    state[KEY_MANUAL_EXPENSE_FEEDBACK] = (
        "info",
        "Expense cancelled. No changes were made to your balance or history.",
    )


def confirm_manual_expense_preview(
    state: MutableMapping[str, Any],
    *,
    personal: PersonalProfileData,
    amount_pkr: int,
    category: TransactionCategory | str,
    note: str = "",
    expense_date: date,
) -> tuple[bool, str]:
    """Atomically commit the active manual expense preview once (0 Gemini calls).

    Enforces `expected_source='manual_expense'`, staleness, replay protection, capacity,
    and truthful browser persistence feedback.
    """
    init_spending_ui_state(state)
    preview = state.get(KEY_MANUAL_EXPENSE_PREVIEW)
    if not isinstance(preview, CommandPreview):
        msg = "No pending expense preview to confirm."
        state[KEY_MANUAL_EXPENSE_FEEDBACK] = ("error", msg)
        return (False, msg)

    applied_ids = set(state.get(KEY_APPLIED_COMMAND_IDS) or set())
    current_key = manual_expense_input_key(
        amount_pkr=amount_pkr,
        category=category,
        note=note,
        expense_date=expense_date,
    )
    try:
        committed = validate_and_commit_preview(
            personal,
            preview,
            current_text=current_key,
            applied_command_ids=applied_ids,
            expected_source="manual_expense",
        )
    except ProfileValidationError as exc:
        state[KEY_MANUAL_EXPENSE_PREVIEW] = None
        msg = str(exc)
        state[KEY_MANUAL_EXPENSE_FEEDBACK] = ("error", msg)
        return (False, msg)

    applied_ids.add(preview.command_id)
    state[KEY_APPLIED_COMMAND_IDS] = applied_ids
    state[KEY_MANUAL_EXPENSE_PREVIEW] = None
    state[KEY_MANUAL_EXPENSE_FORM_VERSION] = int(state.get(KEY_MANUAL_EXPENSE_FORM_VERSION, 0)) + 1

    queued_browser_save = persist_custom_profile_update(state, committed)
    if queued_browser_save:
        msg = (
            f"Confirmed: {preview.title}. Saving to this browser — "
            "your balance and spending summary have been updated."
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
        msg = f"Confirmed: {preview.title}. Your balance and spending summary have been updated."

    state[KEY_MANUAL_EXPENSE_FEEDBACK] = ("success", msg)
    return (True, msg)


# ---------------------------------------------------------------------------
# Streamlit UI Rendering
# ---------------------------------------------------------------------------


def _render_category_bar_chart(summary: SpendingAnalyticsSummary) -> None:
    """Render readable labeled horizontal bar chart of recorded spending by category."""
    import streamlit as st

    if not summary.category_breakdown or summary.recorded_spending_pkr <= 0:
        st.info(
            f"No recorded spending for {summary.period_label.lower()}. "
            "Log an expense manually above or via Preview Update to see your category breakdown."
        )
        return

    df = pd.DataFrame(
        [
            {
                "Category": s.category_label,
                "Amount": s.amount_pkr,
                "Label": f"Rs. {s.amount_pkr:,} ({s.percentage:.0f}%)",
            }
            for s in summary.category_breakdown
        ]
    )
    colors = [_SPEND_CAT_COLORS.get(cat, COLOR_TEAL) for cat in df["Category"]]
    max_val = int(df["Amount"].max())
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Amount"],
                y=df["Category"],
                orientation="h",
                marker_color=colors,
                text=df["Label"],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: Rs. %{x:,}<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(
        title="Recorded Spending (PKR)",
        range=[0, max(max_val * 1.52, max_val + 100)],
    )
    fig.update_layout(
        title=dict(
            text=f"Recorded Spending by Category ({summary.period_label})",
            font=dict(size=14, color=COLOR_NAVY),
        ),
        height=max(210, 44 * len(df) + 75),
        margin=dict(l=8, r=36, t=42, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color=COLOR_NAVY, size=12),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_spending_analytics_view(
    *,
    personal: PersonalProfileData,
    reference_time: Optional[datetime] = None,
    key_prefix: str = "ub_spending",
    default_period: SpendingPeriod = SpendingPeriod.TODAY,
) -> None:
    """Render read-only PKT spending analytics (period filter, balance, KPIs, chart, list)."""
    import streamlit as st

    now_pkt = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    options = [
        SpendingPeriod.TODAY,
        SpendingPeriod.LAST_7_DAYS,
        SpendingPeriod.THIS_MONTH,
    ]
    period_choice = st.radio(
        "Spending period (PKT)",
        options=options,
        index=options.index(default_period),
        format_func=lambda p: SPENDING_PERIOD_LABELS[p],
        horizontal=True,
        key=f"{key_prefix}_period_radio",
    )
    summary = compute_spending_analytics(
        personal,
        period=period_choice,
        reference_time=now_pkt,
    )

    surplus_str = (
        f"+Rs. {summary.current_surplus_pkr:,} surplus"
        if summary.current_shortfall_pkr == 0
        else f"-Rs. {summary.current_shortfall_pkr:,} shortfall"
    )
    surplus_tone = "green" if summary.current_shortfall_pkr == 0 else "red"
    st.markdown(
        (
            '<div class="ub-today-greet" style="margin-bottom:0.55rem;">'
            "<div>"
            '<div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;letter-spacing:0.04em;">Current Account State (Separate from Period Totals)</div>'
            f'<div style="font-size:1.05rem;font-weight:700;color:{COLOR_NAVY};">Current Balance: {escape_text(format_pkr(summary.current_balance_pkr))}</div>'
            "</div>"
            f"<div>{status_badge_html(surplus_str, surplus_tone)}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    net_tone = (
        "green"
        if summary.net_cash_flow_pkr > 0
        else ("red" if summary.net_cash_flow_pkr < 0 else "neutral")
    )
    largest_sub = (
        f"Rs. {summary.largest_category_amount_pkr:,} recorded"
        if summary.largest_category_amount_pkr > 0
        else "Log expenses to compare"
    )
    kpi_cards = [
        (
            f"Recorded Spending ({summary.period_label})",
            format_pkr(summary.recorded_spending_pkr),
            f"{summary.expense_count} expense(s)",
            "amber" if summary.recorded_spending_pkr > 0 else "neutral",
        ),
        (
            f"Recorded Income ({summary.period_label})",
            format_pkr(summary.recorded_income_pkr),
            f"{summary.income_count} income entry(ies)",
            "green" if summary.recorded_income_pkr > 0 else "neutral",
        ),
        (
            f"Net Cash Flow ({summary.period_label})",
            format_pkr(summary.net_cash_flow_pkr, signed=True),
            "Income minus recorded spending",
            net_tone,
        ),
        (
            "Largest Expense Category",
            summary.largest_category_label,
            largest_sub,
            "neutral",
        ),
    ]
    k_cols = st.columns(4)
    for col, (lbl, val, sub, tone) in zip(k_cols, kpi_cards):
        tone_cls = f"tone-{tone}" if tone in ("green", "amber", "red") else ""
        with col:
            st.markdown(
                (
                    '<div class="ub-kpi-card" style="margin-bottom:0.55rem;">'
                    f'<div class="ub-kpi-label">{escape_text(lbl)}</div>'
                    f'<div class="ub-kpi-value {tone_cls}" style="font-size:1.1rem;">{escape_text(val)}</div>'
                    f'<div class="ub-kpi-sub">{escape_text(sub)}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

    if summary.correction_count > 0:
        st.caption(
            f"{summary.correction_count} balance correction(s) in this period are listed below "
            "and excluded from recorded spending, income, net cash flow, and category totals."
        )

    _render_category_bar_chart(summary)

    st.markdown(f"**Recorded Transactions ({summary.period_label} · Newest First)**")
    if not summary.transactions:
        st.info(
            f"No recorded transactions for {summary.period_label.lower()} "
            f"({summary.start_date.strftime('%b %d')} – {summary.end_date.strftime('%b %d, %Y')} PKT)."
        )
    else:
        tx_df = pd.DataFrame(
            [
                {
                    "Date (PKT)": row.transaction_date.strftime("%b %d, %Y"),
                    "Description": row.description,
                    "Type": row.type_label,
                    "Category": row.category_label,
                    "Amount": row.amount_display,
                }
                for row in summary.transactions
            ]
        )
        st.dataframe(tx_df, use_container_width=True, hide_index=True)


def render_my_spending_tab(
    *,
    personal: PersonalProfileData,
    state: MutableMapping[str, Any],
    reference_time: Optional[datetime] = None,
) -> None:
    """Render the compact 'My Spending' tab for the active custom profile (0 AI calls)."""
    import streamlit as st

    init_spending_ui_state(state)
    if personal.profile.id != CUSTOM_PROFILE_ID:
        st.info("Demo profiles are read-only. Create or select My Profile to track spending.")
        return

    now_pkt = (
        reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)
        if reference_time is not None
        else datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    )
    today_pkt = now_pkt.date()

    st.caption(
        "Tracks recorded spending, recorded income, and balance corrections from your unified "
        "voice and manual history (0 AI calls). Unlogged purchases are never inferred."
    )

    # Feedback banner
    fb = state.get(KEY_MANUAL_EXPENSE_FEEDBACK)
    if isinstance(fb, tuple) and len(fb) == 2:
        kind, msg = fb
        if kind == "success":
            st.success(msg)
        elif kind == "error":
            st.error(msg)
        else:
            st.info(msg)
        state[KEY_MANUAL_EXPENSE_FEEDBACK] = None

    # 1. Period selector (pure read-only filter)
    period_choice = st.radio(
        "Spending period (PKT)",
        options=[
            SpendingPeriod.TODAY,
            SpendingPeriod.LAST_7_DAYS,
            SpendingPeriod.THIS_MONTH,
        ],
        format_func=lambda p: SPENDING_PERIOD_LABELS[p],
        horizontal=True,
        key="ub_spending_period_radio",
    )
    summary = compute_spending_analytics(
        personal,
        period=period_choice,
        reference_time=now_pkt,
    )

    # 2. Separate Current Account Snapshot (clearly distinct from period totals)
    surplus_str = (
        f"+Rs. {summary.current_surplus_pkr:,} surplus"
        if summary.current_shortfall_pkr == 0
        else f"-Rs. {summary.current_shortfall_pkr:,} shortfall"
    )
    surplus_tone = "green" if summary.current_shortfall_pkr == 0 else "red"
    st.markdown(
        (
            '<div class="ub-today-greet" style="margin-bottom:0.55rem;">'
            "<div>"
            '<div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;letter-spacing:0.04em;">Current Account State (Separate from Period Totals)</div>'
            f'<div style="font-size:1.05rem;font-weight:700;color:{COLOR_NAVY};">Current Balance: {escape_text(format_pkr(summary.current_balance_pkr))}</div>'
            "</div>"
            f"<div>{status_badge_html(surplus_str, surplus_tone)}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    # 3. Quick Manual Expense Entry (structured preview -> confirm/cancel)
    has_active_preview = isinstance(state.get(KEY_MANUAL_EXPENSE_PREVIEW), CommandPreview)
    with st.expander("Log Expense — Quick Manual Entry", expanded=has_active_preview):
        fv = int(state.get(KEY_MANUAL_EXPENSE_FORM_VERSION, 0))
        c1, c2, c3 = st.columns([1.1, 1.3, 1.2])
        with c1:
            amt_val = int(
                st.number_input(
                    "Amount (PKR)",
                    min_value=1,
                    max_value=10_000_000,
                    value=100,
                    step=50,
                    key=f"ub_mexp_amt_{fv}",
                )
            )
        with c2:
            cat_val = st.selectbox(
                "Category",
                options=list(MANUAL_EXPENSE_CATEGORIES),
                format_func=lambda c: TRANSACTION_CATEGORY_LABELS[c],
                key=f"ub_mexp_cat_{fv}",
            )
        with c3:
            exp_date_val = st.date_input(
                "Date (PKT)",
                value=today_pkt,
                max_value=today_pkt,
                key=f"ub_mexp_date_{fv}",
            )
        note_val = st.text_input(
            "Short note (optional)",
            value="",
            max_chars=160,
            placeholder="e.g., Campus shuttle, Lunch at cafe, Printouts",
            key=f"ub_mexp_note_{fv}",
        )
        resolved_date = exp_date_val if isinstance(exp_date_val, date) else today_pkt

        b_prev, b_cap = st.columns([1.4, 2.6], vertical_alignment="center")
        if b_prev.button(
            "Preview Expense",
            type="primary",
            key=f"ub_mexp_preview_btn_{fv}",
            use_container_width=True,
        ):
            request_manual_expense_preview(
                state,
                personal=personal,
                amount_pkr=amt_val,
                category=cat_val,
                note=note_val,
                expense_date=resolved_date,
                reference_time=now_pkt,
            )
            st.rerun()
        b_cap.caption("Preview exact balance & surplus impact before confirming (0 AI calls).")

        # Render inline manual preview if active (check staleness against current form inputs)
        preview = state.get(KEY_MANUAL_EXPENSE_PREVIEW)
        if isinstance(preview, CommandPreview):
            cur_key = manual_expense_input_key(
                amount_pkr=amt_val,
                category=cat_val,
                note=note_val,
                expense_date=resolved_date,
            )
            stale, reason = is_preview_stale(
                preview, personal=personal, current_text=cur_key
            )
            if stale:
                state[KEY_MANUAL_EXPENSE_PREVIEW] = None
                st.info(f"{reason} Click Preview Expense again.")
            elif preview.status == "ready" and preview.candidate_profile is not None:
                st.markdown(
                    (
                        f'<div class="ub-rec-card" style="margin:0.45rem 0;border-left:4px solid {COLOR_GREEN};">'
                        '<div class="ub-rec-top">'
                        '<span class="ub-rec-eyebrow">Manual Expense Preview — Confirm Once</span>'
                        f'{status_badge_html("No Changes Yet", "amber")}'
                        "</div>"
                        f'<div class="ub-rec-title" style="font-size:0.98rem;">{escape_text(preview.title)}</div>'
                        f'<p class="ub-rec-body">{escape_text(preview.summary)}</p>'
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )
                if preview.before_after_rows:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Field": r.field, "Before": r.before, "After": r.after}
                                for r in preview.before_after_rows
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                for w in preview.warnings:
                    st.warning(w)
                c_ok, c_can = st.columns([1.4, 1.0])
                if c_ok.button(
                    "Confirm Expense",
                    type="primary",
                    key=f"ub_mexp_confirm_{preview.command_id}",
                    use_container_width=True,
                ):
                    confirm_manual_expense_preview(
                        state,
                        personal=personal,
                        amount_pkr=amt_val,
                        category=cat_val,
                        note=note_val,
                        expense_date=resolved_date,
                    )
                    st.rerun()
                if c_can.button(
                    "Cancel",
                    key=f"ub_mexp_cancel_{preview.command_id}",
                    use_container_width=True,
                ):
                    cancel_manual_expense_preview(state)
                    st.rerun()
            else:
                st.markdown(
                    (
                        f'<div class="ub-rec-card" style="margin:0.45rem 0;border-left:4px solid {COLOR_RED};">'
                        '<div class="ub-rec-top">'
                        '<span class="ub-rec-eyebrow">Expense Not Applied</span>'
                        f'{status_badge_html("No Changes Made", "neutral")}'
                        "</div>"
                        f'<div class="ub-rec-title" style="font-size:0.96rem;">{escape_text(preview.title)}</div>'
                        f'<p class="ub-rec-body">{escape_text(preview.summary)}</p>'
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )
                if st.button("Dismiss", key=f"ub_mexp_dismiss_{preview.command_id}"):
                    clear_manual_expense_preview(state)
                    st.rerun()

    # 4. Period KPIs (strictly excluding balance corrections)
    net_tone = (
        "green"
        if summary.net_cash_flow_pkr > 0
        else ("red" if summary.net_cash_flow_pkr < 0 else "neutral")
    )
    largest_sub = (
        f"Rs. {summary.largest_category_amount_pkr:,} recorded"
        if summary.largest_category_amount_pkr > 0
        else "Log expenses to compare"
    )
    kpi_cards = [
        (
            f"Recorded Spending ({summary.period_label})",
            format_pkr(summary.recorded_spending_pkr),
            f"{summary.expense_count} expense(s)",
            "amber" if summary.recorded_spending_pkr > 0 else "neutral",
        ),
        (
            f"Recorded Income ({summary.period_label})",
            format_pkr(summary.recorded_income_pkr),
            f"{summary.income_count} income entry(ies)",
            "green" if summary.recorded_income_pkr > 0 else "neutral",
        ),
        (
            f"Net Cash Flow ({summary.period_label})",
            format_pkr(summary.net_cash_flow_pkr, signed=True),
            "Income minus recorded spending",
            net_tone,
        ),
        (
            "Largest Expense Category",
            summary.largest_category_label,
            largest_sub,
            "neutral",
        ),
    ]
    k_cols = st.columns(4)
    for col, (lbl, val, sub, tone) in zip(k_cols, kpi_cards):
        tone_cls = f"tone-{tone}" if tone in ("green", "amber", "red") else ""
        with col:
            st.markdown(
                (
                    '<div class="ub-kpi-card" style="margin-bottom:0.55rem;">'
                    f'<div class="ub-kpi-label">{escape_text(lbl)}</div>'
                    f'<div class="ub-kpi-value {tone_cls}" style="font-size:1.1rem;">{escape_text(val)}</div>'
                    f'<div class="ub-kpi-sub">{escape_text(sub)}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

    if summary.correction_count > 0:
        st.caption(
            f"{summary.correction_count} balance correction(s) in this period are listed below "
            "and excluded from recorded spending, income, net cash flow, and category totals."
        )

    # 5. Horizontal Category Bar Chart
    _render_category_bar_chart(summary)

    # 6. Newest-First Transaction List
    st.markdown(f"**Recorded Transactions ({summary.period_label} · Newest First)**")
    if not summary.transactions:
        st.info(
            f"No recorded transactions for {summary.period_label.lower()} "
            f"({summary.start_date.strftime('%b %d')} – {summary.end_date.strftime('%b %d, %Y')} PKT)."
        )
    else:
        tx_df = pd.DataFrame(
            [
                {
                    "Date (PKT)": row.transaction_date.strftime("%b %d, %Y"),
                    "Description": row.description,
                    "Type": row.type_label,
                    "Category": row.category_label,
                    "Amount": row.amount_display,
                }
                for row in summary.transactions
            ]
        )
        st.dataframe(tx_df, use_container_width=True, hide_index=True)
