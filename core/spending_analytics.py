"""Deterministic daily spending & cash-flow analytics over unified voice + manual history.

Design guarantees:
- Pure Python, zero Streamlit imports, zero Gemini API calls, zero mutation of profile data.
- Operates on ONE unified `PersonalProfileData.transaction_history` (voice + manual records).
- Period boundaries use strict Asia/Karachi (PKT) calendar dates:
  - Today: [today_pkt, today_pkt]
  - Last 7 Days: [today_pkt - 6 days, today_pkt] (7 inclusive calendar dates)
  - This Month: [first day of today_pkt's month, today_pkt] (month to date)
- Excludes `BALANCE_ADJUSTMENT` records from recorded spending, recorded income, net cash flow,
  and spending category totals, while keeping them distinctly labeled in the transaction list.
- Reports current balance and forecast surplus separately from period totals, never replaying
  historical transactions against `financial_state.current_balance_pkr`.
- Handles empty periods, zero recorded spending, and category ties honestly.
- Never logs financial data or infers unlogged purchases.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from core.engine import forecast_finances
from core.profiles import PersonalProfileData
from core.schemas import (
    PKT_TZ,
    TRANSACTION_CATEGORY_LABELS,
    TransactionCategory,
    TransactionRecord,
    TransactionType,
)


class SpendingPeriod(str, Enum):
    """Supported PKT calendar periods for My Spending analytics."""

    TODAY = "today"
    LAST_7_DAYS = "last_7_days"
    THIS_MONTH = "this_month"


SPENDING_PERIOD_LABELS: dict[SpendingPeriod, str] = {
    SpendingPeriod.TODAY: "Today",
    SpendingPeriod.LAST_7_DAYS: "Last 7 Days",
    SpendingPeriod.THIS_MONTH: "This Month",
}


class CategorySpendSlice(BaseModel):
    """One recorded-spending category total (positive PKR magnitude)."""

    model_config = ConfigDict(extra="forbid")

    category: TransactionCategory
    category_label: str
    amount_pkr: int = Field(gt=0)
    percentage: float = Field(ge=0.0, le=100.0)
    transaction_count: int = Field(ge=1)


class TransactionListRow(BaseModel):
    """One formatted row for the newest-first My Spending transaction list."""

    model_config = ConfigDict(extra="forbid")

    id: str
    transaction_date: date
    description: str
    transaction_type: TransactionType
    type_label: str
    category_label: str
    amount_pkr: int = Field(gt=0)
    balance_delta_pkr: int
    amount_display: str


class SpendingAnalyticsSummary(BaseModel):
    """Complete read-only spending analytics snapshot for one PKT period."""

    model_config = ConfigDict(extra="forbid")

    period: SpendingPeriod
    period_label: str
    start_date: date
    end_date: date
    reference_time: datetime

    # Current account state (strictly separate from period totals)
    current_balance_pkr: int = Field(ge=0)
    current_surplus_pkr: int = Field(ge=0)
    current_shortfall_pkr: int = Field(ge=0)

    # Period totals (strictly excluding BALANCE_ADJUSTMENT)
    recorded_spending_pkr: int = Field(default=0, ge=0)
    recorded_income_pkr: int = Field(default=0, ge=0)
    net_cash_flow_pkr: int = 0
    expense_count: int = Field(default=0, ge=0)
    income_count: int = Field(default=0, ge=0)
    correction_count: int = Field(default=0, ge=0)

    # Largest recorded expense category (tie-aware)
    largest_categories: list[str] = Field(default_factory=list)
    largest_category_amount_pkr: int = Field(default=0, ge=0)
    is_largest_tie: bool = False
    largest_category_label: str = "No recorded spending"

    category_breakdown: list[CategorySpendSlice] = Field(default_factory=list)
    transactions: list[TransactionListRow] = Field(default_factory=list)


def _normalize_pkt(reference_time: Optional[datetime]) -> datetime:
    if reference_time is None:
        return datetime.now(PKT_TZ).replace(second=0, microsecond=0)
    if reference_time.tzinfo is None:
        return reference_time.replace(tzinfo=PKT_TZ).replace(second=0, microsecond=0)
    return reference_time.astimezone(PKT_TZ).replace(second=0, microsecond=0)


def resolve_period_bounds(
    period: SpendingPeriod,
    reference_date: date,
) -> tuple[date, date]:
    """Return inclusive `(start_date, end_date)` in Asia/Karachi for the chosen period."""
    if period == SpendingPeriod.TODAY:
        return (reference_date, reference_date)
    if period == SpendingPeriod.LAST_7_DAYS:
        return (reference_date - timedelta(days=6), reference_date)
    if period == SpendingPeriod.THIS_MONTH:
        return (reference_date.replace(day=1), reference_date)
    raise ValueError(f"Unsupported spending period: {period!r}")


def _format_row(tx: TransactionRecord) -> TransactionListRow:
    if tx.transaction_type == TransactionType.EXPENSE:
        type_label = "Expense"
        amount_display = f"Rs. {tx.amount_pkr:,}"
    elif tx.transaction_type == TransactionType.INCOME:
        type_label = "Income"
        amount_display = f"Rs. {tx.amount_pkr:,}"
    else:
        type_label = "Balance Correction"
        sign = "+" if tx.balance_delta_pkr > 0 else "-"
        amount_display = f"{sign}Rs. {abs(tx.balance_delta_pkr):,}"

    return TransactionListRow(
        id=tx.id,
        transaction_date=tx.transaction_date,
        description=tx.description,
        transaction_type=tx.transaction_type,
        type_label=type_label,
        category_label=TRANSACTION_CATEGORY_LABELS.get(tx.category, tx.category.value),
        amount_pkr=tx.amount_pkr,
        balance_delta_pkr=tx.balance_delta_pkr,
        amount_display=amount_display,
    )


def compute_spending_analytics(
    personal: PersonalProfileData,
    *,
    period: SpendingPeriod = SpendingPeriod.TODAY,
    reference_time: Optional[datetime] = None,
) -> SpendingAnalyticsSummary:
    """Compute read-only recorded spending, income, cash flow, categories, and list (0 AI calls)."""
    ref_pkt = _normalize_pkt(reference_time)
    start_date, end_date = resolve_period_bounds(period, ref_pkt.date())

    # Current balance & forecast surplus come strictly from financial_state (never replaying history)
    current_fc = forecast_finances(
        personal.financial_state, proposed_optional_spending_pkr=0
    )

    in_period = [
        tx
        for tx in personal.transaction_history
        if start_date <= tx.transaction_date <= end_date
    ]
    in_period_sorted = sorted(
        in_period,
        key=lambda tx: (tx.transaction_date, tx.created_at, tx.id),
        reverse=True,
    )

    recorded_spending = 0
    recorded_income = 0
    expense_count = 0
    income_count = 0
    correction_count = 0
    cat_amounts: dict[TransactionCategory, int] = {}
    cat_counts: dict[TransactionCategory, int] = {}

    for tx in in_period_sorted:
        if tx.transaction_type == TransactionType.EXPENSE:
            recorded_spending += tx.amount_pkr
            expense_count += 1
            cat_amounts[tx.category] = cat_amounts.get(tx.category, 0) + tx.amount_pkr
            cat_counts[tx.category] = cat_counts.get(tx.category, 0) + 1
        elif tx.transaction_type == TransactionType.INCOME:
            recorded_income += tx.amount_pkr
            income_count += 1
        elif tx.transaction_type == TransactionType.BALANCE_ADJUSTMENT:
            # Strictly excluded from spending, income, net cash flow, and category totals
            correction_count += 1

    net_cash_flow = recorded_income - recorded_spending

    breakdown: list[CategorySpendSlice] = []
    if recorded_spending > 0:
        for cat, amt in sorted(
            cat_amounts.items(),
            key=lambda kv: (-kv[1], TRANSACTION_CATEGORY_LABELS.get(kv[0], kv[0].value)),
        ):
            breakdown.append(
                CategorySpendSlice(
                    category=cat,
                    category_label=TRANSACTION_CATEGORY_LABELS.get(cat, cat.value),
                    amount_pkr=amt,
                    percentage=round((amt / recorded_spending) * 100.0, 1),
                    transaction_count=cat_counts[cat],
                )
            )

    if not breakdown:
        largest_cats: list[str] = []
        largest_amt = 0
        is_tie = False
        largest_label = "No recorded spending"
    else:
        max_amt = breakdown[0].amount_pkr
        tied = [s.category_label for s in breakdown if s.amount_pkr == max_amt]
        largest_cats = tied
        largest_amt = max_amt
        is_tie = len(tied) > 1
        largest_label = (
            f"Tie: {', '.join(tied)}" if is_tie else tied[0]
        )

    rows = [_format_row(tx) for tx in in_period_sorted]

    return SpendingAnalyticsSummary(
        period=period,
        period_label=SPENDING_PERIOD_LABELS[period],
        start_date=start_date,
        end_date=end_date,
        reference_time=ref_pkt,
        current_balance_pkr=personal.financial_state.current_balance_pkr,
        current_surplus_pkr=current_fc.surplus_pkr,
        current_shortfall_pkr=current_fc.shortfall_pkr,
        recorded_spending_pkr=recorded_spending,
        recorded_income_pkr=recorded_income,
        net_cash_flow_pkr=net_cash_flow,
        expense_count=expense_count,
        income_count=income_count,
        correction_count=correction_count,
        largest_categories=largest_cats,
        largest_category_amount_pkr=largest_amt,
        is_largest_tie=is_tie,
        largest_category_label=largest_label,
        category_breakdown=breakdown,
        transactions=rows,
    )
