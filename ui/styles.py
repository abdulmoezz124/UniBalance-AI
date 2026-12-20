"""Design system, maintainable CSS, safe HTML builders, and human-readable formatters."""

from __future__ import annotations

from datetime import datetime
import html
from typing import Optional

from core.agent import OptionSource
from core.schemas import AssumptionSource, PKT_TZ, VerificationStatus

# Semantic Palette (light SaaS theme)
COLOR_BG = "#F8FAFC"
COLOR_CARD = "#FFFFFF"
COLOR_NAVY = "#0F172A"
COLOR_MUTED = "#475569"
COLOR_BORDER = "#E2E8F0"
COLOR_TEAL = "#0D9488"
COLOR_BLUE = "#2563EB"
COLOR_GREEN = "#059669"
COLOR_GREEN_BG = "#ECFDF5"
COLOR_AMBER = "#D97706"
COLOR_AMBER_BG = "#FFFBEB"
COLOR_RED = "#DC2626"
COLOR_RED_BG = "#FEF2F2"
COLOR_BLUE_BG = "#EFF6FF"
COLOR_SLATE_BG = "#F1F5F9"


# ---------------------------------------------------------------------------
# Pure Human-Readable Formatters
# ---------------------------------------------------------------------------


def escape_text(value: object) -> str:
    """Safely HTML-escape any dynamic user, AI, or domain text."""
    return html.escape(str(value), quote=True)


def format_pkr(amount: Optional[int], *, signed: bool = False) -> str:
    """Format integer PKR cleanly (e.g., 'Rs. 3,000', '+Rs. 500', '-Rs. 300')."""
    if amount is None:
        return "Not provided"
    if amount < 0:
        return f"-Rs. {abs(amount):,}"
    if signed and amount > 0:
        return f"+Rs. {amount:,}"
    return f"Rs. {amount:,}"


def format_minutes(minutes: Optional[int]) -> str:
    """Format integer minutes into human-readable hours/minutes (e.g., '2h 30m')."""
    if minutes is None:
        return "Not provided"
    sign = "-" if minutes < 0 else ""
    total = abs(int(minutes))
    hours, mins = divmod(total, 60)
    if hours > 0 and mins > 0:
        return f"{sign}{hours}h {mins}m"
    if hours > 0:
        return f"{sign}{hours}h"
    return f"{sign}{mins}m"


def format_days(days: Optional[int], *, zero_expense: bool = False) -> str:
    """Format financial runway or allowance horizon cleanly."""
    if days is None:
        return "Unlimited" if zero_expense else "Not available"
    return "1 day" if days == 1 else f"{days} days"


def format_pkt_datetime(dt: Optional[datetime], *, include_date: bool = True) -> str:
    """Format a datetime explicitly in Asia/Karachi (PKT) without browser shift."""
    if dt is None:
        return "Not set"
    pkt = dt.astimezone(PKT_TZ)
    hour_12 = pkt.hour % 12 or 12
    ampm = "AM" if pkt.hour < 12 else "PM"
    time_part = f"{hour_12}:{pkt.minute:02d} {ampm}"
    if include_date:
        return f"{pkt.strftime('%b')} {pkt.day}, {time_part} PKT"
    return f"{time_part}"


def friendly_option_source(source: Optional[OptionSource]) -> str:
    """Human-readable label for option provenance."""
    mapping = {
        OptionSource.USER_REQUEST: "User Provided",
        OptionSource.AI: "AI Proposal",
        OptionSource.AI_REVISION: "AI Revision",
        OptionSource.PYTHON_FALLBACK: "Python Fallback",
        OptionSource.SCENARIO_PRESET: "Demo Preset",
    }
    return mapping.get(source, "Verified Plan") if source is not None else "Verified Plan"


def friendly_assumption_source(source: AssumptionSource) -> str:
    """Human-readable label for assumption origin."""
    mapping = {
        AssumptionSource.USER: "User provided",
        AssumptionSource.PROFILE: "Saved profile",
        AssumptionSource.AI_ESTIMATE: "AI estimated",
        AssumptionSource.CALCULATED: "Calculated",
    }
    return mapping.get(source, source.value)


def status_badge_html(label: str, tone: str = "neutral") -> str:
    """Return a clean pill badge with semantic color coding."""
    tone_class = tone if tone in ("green", "amber", "red", "blue", "neutral") else "neutral"
    return f'<span class="ub-badge ub-badge-{tone_class}">{escape_text(label)}</span>'


def verification_tone(status: VerificationStatus, *, unconfirmed: bool = False) -> tuple[str, str]:
    """Return (display_label, color_tone) for verification status."""
    if status == VerificationStatus.VERIFIED:
        if unconfirmed:
            return ("Verified (Confirm Estimates)", "amber")
        return ("Verified", "green")
    if status == VerificationStatus.NEEDS_INPUT:
        return ("Needs Input", "amber")
    return ("Rejected", "red")


# ---------------------------------------------------------------------------
# Maintainable CSS Injection
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
/* Base layout & typography — clear Streamlit's fixed top toolbar (~56px) cleanly */
[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1180px;
    padding-top: 4.1rem !important;
    padding-bottom: 2.25rem !important;
}

/* Compact vertical rhythm between native Streamlit blocks without crowding labels */
[data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}

h1, h2, h3, h4 {
    color: #0F172A !important;
    letter-spacing: -0.015em;
}

/* Stronger teal brand hierarchy on primary vs secondary buttons */
[data-testid="stBaseButton-primary"] {
    background-color: #0D9488 !important;
    border-color: #0D9488 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 6px rgba(13, 148, 136, 0.22);
    transition: background-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
    background-color: #0F766E !important;
    border-color: #0F766E !important;
    box-shadow: 0 3px 10px rgba(13, 148, 136, 0.28);
}
[data-testid="stBaseButton-primary"]:disabled {
    background-color: #94A3B8 !important;
    border-color: #94A3B8 !important;
    color: #F8FAFC !important;
    box-shadow: none !important;
    opacity: 0.72;
}
[data-testid="stBaseButton-secondary"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    color: #0F172A !important;
    font-weight: 500 !important;
    border-radius: 9px !important;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
    border-color: #0D9488 !important;
    background-color: #F0FDFA !important;
    color: #0F766E !important;
}

/* Brand header */
.ub-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
    padding: 0 0 0.7rem 0;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 0.75rem;
}
.ub-brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}
.ub-logo-mark {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: #0D9488;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 0.95rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 2px 5px rgba(13, 148, 136, 0.22);
}
.ub-brand-name {
    font-size: 1.32rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
    margin: 0;
}
.ub-tagline {
    font-size: 0.86rem;
    color: #475569;
    margin: 0.08rem 0 0 0;
}

/* Inline field header with badge — clear separation below header divider and above widgets */
.ub-field-head {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin: 0.25rem 0 0.55rem 0;
    padding-bottom: 0.1rem;
    line-height: 1.4;
}
.ub-field-label {
    font-size: 0.88rem;
    font-weight: 600;
    color: #0F172A;
}
.ub-profile-meta {
    font-size: 0.84rem;
    color: #475569;
    padding: 0.35rem 0;
    line-height: 1.45;
}
.ub-profile-hint {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.15rem;
}
.ub-readonly-profile {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.65rem 0.95rem;
    margin: 0.2rem 0 0.75rem 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.ub-readonly-profile-main {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.9rem;
    color: #0F172A;
}
.ub-readonly-profile-meta {
    font-size: 0.82rem;
    color: #475569;
}

/* Scoped input widget polish: prevent Streamlit keyboard hints from overlapping entered values */
[data-testid="stTextArea"] textarea {
    padding-bottom: 1.4rem !important;
    line-height: 1.48 !important;
}
[data-testid="stTextArea"] > div:has(> [data-testid="InputInstructions"]) {
    height: auto !important;
    position: static !important;
}
[data-testid="stTextArea"] [data-testid="InputInstructions"] {
    position: static !important;
    display: block;
    text-align: right;
    margin-top: 0.25rem;
    padding: 0 0.15rem;
    font-size: 0.74rem;
    color: #64748B;
    background: transparent !important;
    pointer-events: none;
}
/* Single-line text & number inputs: visually hide redundant "Press Enter to apply" overlay
   while preserving Enter submission, keyboard navigation, and screen-reader accessibility */
[data-testid="stTextInput"] [data-testid="InputInstructions"],
[data-testid="stNumberInput"] [data-testid="InputInstructions"] {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    padding: 0 !important;
    margin: -1px !important;
    overflow: hidden !important;
    clip: rect(0, 0, 0, 0) !important;
    clip-path: inset(50%) !important;
    white-space: nowrap !important;
    border: 0 !important;
    pointer-events: none !important;
}
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    padding-right: 0.65rem !important;
}

/* Tab panel top breathing room */
[data-testid="stTabs"] [role="tabpanel"] {
    padding-top: 0.7rem;
}
.ub-home-heading {
    font-size: 1.24rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.15rem 0;
    line-height: 1.25;
}
.ub-home-sub {
    font-size: 0.87rem;
    color: #475569;
    margin: 0 0 0.35rem 0;
    line-height: 1.4;
}

/* Status pills */
.ub-badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    line-height: 1.3;
    white-space: nowrap;
}
.ub-badge-green { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.ub-badge-amber { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.ub-badge-red { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.ub-badge-blue { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
.ub-badge-neutral { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }

/* White surface cards */
.ub-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.85rem;
}

/* Recommendation hero card */
.ub-rec-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #0D9488;
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    margin-bottom: 1rem;
}
.ub-rec-card.ub-rec-amber { border-left-color: #D97706; }
.ub-rec-card.ub-rec-red { border-left-color: #DC2626; }
.ub-rec-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}
.ub-rec-eyebrow {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #0D9488;
}
.ub-rec-title {
    font-size: 1.32rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0.15rem 0 0.5rem 0;
}
.ub-rec-body {
    font-size: 0.94rem;
    color: #334155;
    line-height: 1.5;
    margin: 0 0 0.85rem 0;
}
.ub-rec-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    padding-top: 0.75rem;
    border-top: 1px solid #F1F5F9;
}
.ub-rec-fact-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 0.2rem;
}
.ub-rec-fact-val {
    font-size: 0.88rem;
    color: #0F172A;
    line-height: 1.4;
}

/* KPI grid */
.ub-kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    padding: 0.95rem 1.05rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    height: 100%;
}
.ub-kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}
.ub-kpi-value {
    font-size: 1.42rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}
.ub-kpi-value.tone-green { color: #047857; }
.ub-kpi-value.tone-amber { color: #B45309; }
.ub-kpi-value.tone-red { color: #B91C1C; }
.ub-kpi-sub {
    font-size: 0.8rem;
    color: #64748B;
    margin-top: 0.25rem;
}

/* Option comparison cards */
.ub-opt-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.1rem 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.65rem;
    display: flex;
    flex-direction: column;
}
.ub-opt-card.ub-opt-recommended {
    border: 2px solid #0D9488;
    box-shadow: 0 3px 10px rgba(13, 148, 136, 0.10);
}
.ub-opt-card.ub-opt-rejected {
    border-color: #FECACA;
    background: #FFFDFD;
}
.ub-opt-header {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    align-items: center;
    min-height: 1.75rem;
    margin-bottom: 0.45rem;
}
.ub-opt-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.65rem 0;
    line-height: 1.3;
    min-height: 2.6rem;
}
.ub-opt-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    padding: 0.32rem 0;
    border-bottom: 1px solid #F1F5F9;
    font-size: 0.86rem;
}
.ub-opt-row:last-of-type { border-bottom: none; }
.ub-opt-k { color: #64748B; }
.ub-opt-v { color: #0F172A; font-weight: 600; text-align: right; }
.ub-opt-v.tone-green { color: #047857; }
.ub-opt-v.tone-red { color: #B91C1C; }
.ub-opt-v.tone-amber { color: #B45309; }
.ub-opt-reason {
    margin-top: 0.65rem;
    padding: 0.55rem 0.7rem;
    border-radius: 8px;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #991B1B;
    font-size: 0.82rem;
    line-height: 1.4;
}
.ub-opt-caveat {
    margin-top: 0.55rem;
    padding: 0.5rem 0.65rem;
    border-radius: 8px;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #92400E;
    font-size: 0.81rem;
    line-height: 1.4;
}
.ub-opt-opp {
    margin-top: 0.55rem;
    font-size: 0.8rem;
    color: #475569;
}

/* Demo scenario cards — crisp ~10px separation above Explore buttons */
.ub-demo-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    padding: 0.8rem 0.95rem;
    margin-bottom: 0.95rem;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.ub-demo-card:hover {
    border-color: #0D9488;
    box-shadow: 0 2px 8px rgba(13, 148, 136, 0.09);
}
.ub-demo-top {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.3rem;
}
.ub-demo-icon {
    width: 28px;
    height: 28px;
    border-radius: 7px;
    background: #F0FDFA;
    border: 1px solid #CCFBF1;
    color: #0D9488;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.ub-demo-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.25;
}
.ub-demo-desc {
    font-size: 0.82rem;
    color: #475569;
    line-height: 1.38;
    margin: 0 0 0.35rem 0;
}
.ub-demo-student {
    font-size: 0.77rem;
    font-weight: 600;
    color: #0F766E;
    margin: 0;
}
.ub-demo-spacer {
    height: 0.35rem;
}

/* Audit log row */
.ub-audit-row {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.65rem;
}
.ub-audit-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.3rem;
}
.ub-audit-stage {
    font-size: 0.88rem;
    font-weight: 700;
    color: #0F172A;
}
.ub-audit-summary {
    font-size: 0.86rem;
    color: #334155;
    line-height: 1.45;
    margin: 0;
}

/* Section heading polish */
.ub-section-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0.85rem 0 0.55rem 0;
}

/* Today Dashboard & Eisenhower Priority Matrix */
.ub-today-greet {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding: 0.45rem 0 0.55rem 0;
    margin-bottom: 0.35rem;
    border-bottom: 1px solid #E2E8F0;
}
.ub-today-sub {
    font-size: 0.84rem;
    color: #475569;
    margin-top: 0.1rem;
}
.ub-next-list {
    margin: 0.45rem 0 0 1.1rem;
    padding: 0;
    font-size: 0.84rem;
    color: #334155;
    line-height: 1.45;
}
.ub-next-list li {
    margin-bottom: 0.2rem;
}
.ub-matrix-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #94A3B8;
    border-radius: 10px;
    padding: 0.75rem 0.85rem;
    margin-bottom: 0.65rem;
    min-height: 120px;
}
.ub-matrix-red { border-top-color: #DC2626; }
.ub-matrix-green { border-top-color: #0D9488; }
.ub-matrix-amber { border-top-color: #D97706; }
.ub-matrix-neutral { border-top-color: #64748B; }
.ub-matrix-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    margin-bottom: 0.5rem;
    flex-wrap: wrap;
}
.ub-matrix-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0F172A;
}
.ub-matrix-item {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.45rem 0.6rem;
    margin-bottom: 0.4rem;
}
.ub-matrix-item-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.4rem;
    font-size: 0.85rem;
    color: #0F172A;
}
.ub-matrix-item-top span {
    font-size: 0.78rem;
    font-weight: 600;
    color: #475569;
    white-space: nowrap;
}
.ub-matrix-item-reason {
    font-size: 0.77rem;
    color: #475569;
    margin-top: 0.15rem;
    line-height: 1.35;
}
.ub-matrix-empty {
    font-size: 0.8rem;
    color: #64748B;
    font-style: italic;
    padding: 0.25rem 0;
}

/* Mobile responsiveness */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        padding-top: 4.25rem !important;
    }
    .ub-rec-grid {
        grid-template-columns: 1fr;
    }
    .ub-kpi-card {
        margin-bottom: 0.5rem;
    }
    .ub-kpi-value {
        font-size: 1.25rem;
    }
}
</style>
"""


def inject_styles() -> None:
    """Inject the UniBalance AI light SaaS CSS into the active Streamlit page."""
    import streamlit as st

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_brand_header(mode_badge: Optional[tuple[str, str]] = None) -> None:
    """Render the compact brand header with tagline and optional status pill."""
    import streamlit as st

    badge_html = (
        status_badge_html(mode_badge[0], mode_badge[1]) if mode_badge is not None else ""
    )
    st.markdown(
        f"""
        <div class="ub-header">
            <div class="ub-brand-wrap">
                <div class="ub-logo-mark">UB</div>
                <div>
                    <div class="ub-brand-name">UniBalance AI</div>
                    <div class="ub-tagline">See the consequences before you make the decision.</div>
                </div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
