"""Phase 14 regression tests: scoped input-instruction CSS across text, number, and textarea widgets."""

from __future__ import annotations

from pathlib import Path

from core.profiles import PersonalProfileData
from ui.profile_manager import KEY_CUSTOM_PROFILE
from ui.styles import CUSTOM_CSS


def test_single_line_text_and_number_input_instructions_are_accessibly_suppressed() -> None:
    """Single-line inputs visually hide overlapping 'Press Enter to apply' while keeping SR access."""
    assert '[data-testid="stTextInput"] [data-testid="InputInstructions"]' in CUSTOM_CSS
    assert '[data-testid="stNumberInput"] [data-testid="InputInstructions"]' in CUSTOM_CSS
    assert "clip-path: inset(50%) !important;" in CUSTOM_CSS
    assert '[data-testid="stTextInput"] input' in CUSTOM_CSS
    assert '[data-testid="stNumberInput"] input' in CUSTOM_CSS
    assert "padding-right: 0.65rem !important;" in CUSTOM_CSS


def test_textarea_input_instructions_remain_positioned_below_box() -> None:
    """Multiline textareas keep Ctrl+Enter instructions cleanly below the textarea."""
    assert '[data-testid="stTextArea"] [data-testid="InputInstructions"]' in CUSTOM_CSS
    assert '[data-testid="stTextArea"] > div:has(> [data-testid="InputInstructions"])' in CUSTOM_CSS
    assert "position: static !important;" in CUSTOM_CSS


def test_apptest_long_populated_profile_fields_save_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Confirm scoped input CSS is injected into the app
    style_blocks = [m.value for m in at.markdown if m.value and "<style>" in m.value]
    assert any(
        '[data-testid="stTextInput"] [data-testid="InputInstructions"]' in s
        for s in style_blocks
    )

    create_btn = next(b for b in at.button if b.label == "Create My Profile")
    create_btn.click().run()
    assert not at.exception

    fv = at.session_state["ub_profile_form_version"]
    tv = at.session_state["ub_profile_task_adder_version"]
    at.text_input(key=f"ub_pf_name_{fv}").set_value("Muhammad Abdullah Khan")
    at.text_input(key=f"ub_pf_city_{fv}").set_value("Lahore Cantt, Punjab")
    at.text_input(key=f"ub_pf_year_{fv}").set_value("BS Computer Science — 3rd Year")
    at.number_input(key=f"ub_pf_bal_{fv}").set_value(125000)
    at.number_input(key=f"ub_pf_daily_{fv}").set_value(1200)
    at.number_input(key=f"ub_pf_days_{fv}").set_value(15)
    at.number_input(key=f"ub_pf_res_{fv}").set_value(15000)
    at.text_input(key=f"ub_pf_nt_title_{tv}").set_value(
        "Operating Systems Concurrency Assignment"
    )
    at.number_input(key=f"ub_pf_nt_hrs_{tv}").set_value(4)

    save_btn = next(b for b in at.button if b.label == "Save My Profile")
    save_btn.click().run()
    assert not at.exception

    saved = at.session_state[KEY_CUSTOM_PROFILE]
    assert isinstance(saved, PersonalProfileData)
    assert saved.profile.name == "Muhammad Abdullah Khan"
    assert saved.profile.city == "Lahore Cantt, Punjab"
    assert saved.profile.university_year == "BS Computer Science — 3rd Year"
    assert saved.tasks[0].title == "Operating Systems Concurrency Assignment"
