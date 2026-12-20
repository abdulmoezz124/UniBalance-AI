"""Tests for Pydantic v2 schemas, validation, timezone handling, and JSON serialization."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import ValidationError
import pytest

from core.schemas import (
    AcademicTask,
    Assumption,
    AssumptionSource,
    BlockType,
    CommitmentCategory,
    DailyWindow,
    DecisionOption,
    DecisionScenario,
    FinancialState,
    FixedCommitment,
    PKT_TZ,
    ScheduleBlock,
    StudentProfile,
)


def _pkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PKT_TZ)


def _sample_profile() -> StudentProfile:
    return StudentProfile(
        id="p1",
        name="Test Student",
        city="Lahore",
        student_type="hostel_student",
        monthly_allowance_pkr=15000,
        default_daily_essential_pkr=500,
        protected_windows=[
            DailyWindow(
                id="sleep",
                label="Sleep",
                category="sleep",
                start_minute_of_day=1380,
                duration_minutes=420,
            )
        ],
    )


def test_timezone_normalization_and_naive_datetime_rejection() -> None:
    utc_dt = datetime(2026, 6, 15, 11, 0, tzinfo=timezone.utc)
    task = AcademicTask(
        id="t1",
        title="Algo HW",
        total_duration_minutes=60,
        deadline=utc_dt,
    )
    assert task.deadline.tzinfo == PKT_TZ
    assert task.deadline.hour == 16  # UTC+5 in Asia/Karachi

    with pytest.raises(ValidationError):
        AcademicTask(
            id="t2",
            title="Naive Deadline",
            total_duration_minutes=60,
            deadline=datetime(2026, 6, 15, 16, 0),  # naive datetime
        )

    with pytest.raises(ValidationError):
        AcademicTask(
            id="t3",
            title="Malformed Date",
            total_duration_minutes=60,
            deadline="not-a-valid-date",  # type: ignore[arg-type]
        )


def test_invalid_durations_and_monetary_inputs_rejected() -> None:
    with pytest.raises(ValidationError):
        AcademicTask(
            id="t_zero",
            title="Zero Effort",
            total_duration_minutes=0,
            deadline=_pkt(2026, 6, 15, 22, 0),
        )

    with pytest.raises(ValidationError):
        AcademicTask(
            id="t_overdone",
            title="Completed > Total",
            total_duration_minutes=60,
            completed_minutes=90,
            deadline=_pkt(2026, 6, 15, 22, 0),
        )

    with pytest.raises(ValidationError):
        FinancialState(
            current_balance_pkr=-100,
            days_until_allowance=5,
            essential_daily_expense_pkr=500,
        )

    with pytest.raises(ValidationError):
        FinancialState(
            current_balance_pkr=1000,
            days_until_allowance=-1,
            essential_daily_expense_pkr=500,
        )

    with pytest.raises(ValidationError):
        DecisionOption(id="opt_neg", title="Negative Cost", cost_pkr=-50)

    with pytest.raises(ValidationError):
        FixedCommitment(
            id="c_bad",
            title="Reversed",
            category=CommitmentCategory.CLASS,
            start_time=_pkt(2026, 6, 15, 14, 0),
            end_time=_pkt(2026, 6, 15, 13, 0),
        )

    with pytest.raises(ValidationError):
        ScheduleBlock(
            id="b_mismatch",
            title="Wrong Duration",
            block_type=BlockType.ACADEMIC_TASK,
            start_time=_pkt(2026, 6, 15, 14, 0),
            end_time=_pkt(2026, 6, 15, 15, 0),
            duration_minutes=45,
        )


def test_overdue_task_is_preserved_in_scenario() -> None:
    ref = _pkt(2026, 6, 15, 18, 0)
    overdue_task = AcademicTask(
        id="t_overdue",
        title="Missed Quiz",
        total_duration_minutes=60,
        deadline=_pkt(2026, 6, 15, 15, 0),
    )
    scenario = DecisionScenario(
        id="sc_overdue",
        title="Overdue Test",
        reference_time=ref,
        profile=_sample_profile(),
        financial_state=FinancialState(
            current_balance_pkr=2000,
            days_until_allowance=2,
            essential_daily_expense_pkr=500,
        ),
        tasks=[overdue_task],
    )
    assert len(scenario.tasks) == 1
    assert scenario.tasks[0].deadline < scenario.reference_time


def test_duplicate_ids_rejected_across_collections() -> None:
    ref = _pkt(2026, 6, 15, 16, 0)
    t = AcademicTask(
        id="dup_task",
        title="Task",
        total_duration_minutes=60,
        deadline=_pkt(2026, 6, 15, 20, 0),
    )
    with pytest.raises(ValidationError):
        DecisionScenario(
            id="sc_dup",
            title="Dup Task IDs",
            reference_time=ref,
            profile=_sample_profile(),
            financial_state=FinancialState(
                current_balance_pkr=1000,
                days_until_allowance=1,
                essential_daily_expense_pkr=500,
            ),
            tasks=[t, t.model_copy()],
        )


def test_assumption_sources_and_json_roundtrip() -> None:
    ref = _pkt(2026, 6, 15, 16, 0)
    assumptions = [
        Assumption(
            id=f"a_{src.value}",
            key=f"meta.{src.value}",
            label=f"Label {src.value}",
            value=100,
            unit="PKR",
            source=src,
            justification="Unit test justification.",
        )
        for src in AssumptionSource
    ]
    scenario = DecisionScenario(
        id="sc_json",
        title="JSON Roundtrip",
        reference_time=ref,
        profile=_sample_profile(),
        financial_state=FinancialState(
            current_balance_pkr=3000,
            days_until_allowance=5,
            essential_daily_expense_pkr=500,
        ),
        options=[
            DecisionOption(
                id="opt1",
                title="Dinner",
                cost_pkr=400,
                duration_minutes=60,
                start_time=_pkt(2026, 6, 15, 19, 0),
            )
        ],
        assumptions=assumptions,
    )
    serialized = scenario.model_dump_json()
    restored = DecisionScenario.model_validate_json(serialized)
    assert restored == scenario
    assert restored.options[0].end_time == _pkt(2026, 6, 15, 20, 0)
