"""Isolated one-click synthetic student sample generator for Phase 28 guided demo & tour.

Design guarantees:
- Pure Python, zero Streamlit imports, zero Gemini API calls, zero external files or disk writes.
- Uses `GUIDED_DEMO_PROFILE_ID = "profile_guided_demo"` (NEVER `CUSTOM_PROFILE_ID`), so browser
  persistence (`services/browser_storage.py`) and personal profiles are strictly isolated.
- Anchors to the latest Sunday in `Asia/Karachi` and freezes the simulated clock at Sunday
  8:08 PM PKT (`20:08+05:00`) for the demo session without globally patching `datetime.now`.
- Every card, chart, insight, and preview is computed live from validated `PersonalProfileData`
  via the real deterministic Python engines (never hardcoded result cards).
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from core.profiles import PersonalProfileData

GUIDED_DEMO_PROFILE_ID = "profile_guided_demo"
_PKT = ZoneInfo("Asia/Karachi")


def _build_guided_demo_payload(today: date) -> tuple[dict, datetime]:
    """Build raw synthetic student payload anchored to the latest Sunday on or before `today`."""
    sun = today - timedelta(days=(today.weekday() + 1) % 7)

    def at(offset: int, hour: int, minute: int = 0) -> datetime:
        return datetime.combine(sun + timedelta(days=offset), time(hour, minute), tzinfo=_PKT)

    def window(label: str, kind: str, start: int, duration: int) -> dict:
        return dict(
            id="demo_" + label.lower(),
            label=label,
            category=kind,
            start_minute_of_day=start,
            duration_minutes=duration,
        )

    windows = [
        window("Sleep", "sleep", 1410, 420),       # 23:30–06:30 (7h)
        window("Breakfast", "meal", 420, 20),      # 07:00–07:20
        window("Lunch", "meal", 980, 30),          # 16:20–16:50 (suggested 50m -> 17:10)
        window("Rest", "break", 1070, 20),         # 17:50–18:10
        window("Dinner", "meal", 1230, 40),        # 20:30–21:10
    ]
    profile = dict(
        id=GUIDED_DEMO_PROFILE_ID,
        name="Abdul Demo",
        city="Lahore",
        student_type="hostel_student",
        university_year="BSCS",
        monthly_allowance_pkr=18000,
        default_daily_essential_pkr=600,
        min_sleep_minutes=420,
        min_study_block_minutes=30,
        protected_windows=windows,
    )
    finance = dict(
        current_balance_pkr=5000,
        days_until_allowance=7,
        essential_daily_expense_pkr=600,
        reserved_upcoming_payments_pkr=300,
    )
    rules = [
        dict(
            id=key,
            label=label,
            category=cat,
            weekdays=list(range(5)),
            start_minute_of_day=start,
            end_minute_of_day=end,
        )
        for key, label, cat, start, end in [
            ("demo_class", "University Classes", "class", 510, 930),   # 08:30–15:30 Mon–Fri
            ("demo_bus", "Campus Transport", "commute", 930, 960),     # 15:30–16:00 Mon–Fri
        ]
    ]
    tasks = []
    for title, total, done, day, hour, minute, priority, required in [
        ("Database quiz prep", 120, 30, 1, 17, 30, 1, True),
        ("OOP game debugging", 180, 60, 1, 22, 30, 1, True),
        ("Assembly lab report", 120, 30, 2, 21, 30, 2, True),
        ("Integration practice", 90, 0, 3, 22, 0, 2, True),
        ("SQL joins revision", 60, 0, 4, 19, 30, 3, False),
        ("Portfolio notes", 45, 0, 6, 18, 0, 4, False),
    ]:
        tasks.append(
            dict(
                id=f"demo_task_{len(tasks)}",
                title=title,
                total_duration_minutes=total,
                completed_minutes=done,
                deadline=at(day, hour, minute),
                priority=priority,
                mandatory=required,
                splittable=True,
                min_chunk_minutes=30,
            )
        )
    events = []
    for label, cat, day, h, m, duration in [
        ("Group project call", "personal", 1, 19, 0, 30),
        ("Family call", "family", 2, 19, 30, 30),
        ("University shuttle", "commute", 6, 8, 30, 30),
        ("Saturday coding workshop", "class", 6, 10, 0, 90),
    ]:
        start = at(day, h, m)
        events.append(
            dict(
                id=f"demo_event_{len(events)}",
                title=label,
                category=cat,
                start_time=start,
                end_time=start + timedelta(minutes=duration),
                is_protected=True,
            )
        )

    logs = []
    lunches = [30, 30, 35, 35, 40, 42, 44, 45, 45, 51, 53, 59, 61, 90]
    games = [30, 35, 40, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90]
    commutes = iter([32, 36, 35, 38, 39, 41, 42, 43, 45, 49])

    def log(name: str, category: str, start: datetime, plan: int, actual: int) -> None:
        end = start + timedelta(minutes=actual)
        logs.append(
            dict(
                id=f"demo_act_{len(logs)}",
                activity_name=name,
                category=category,
                activity_date=start.date(),
                start_time=start,
                end_time=end,
                created_at=end,
                planned_duration_minutes=plan,
                actual_duration_minutes=actual,
                input_source="demo",
            )
        )

    for i, d in enumerate(range(-13, 1)):
        log("Breakfast", "meals", at(d, 7), 20, 20)
        if at(d, 8).weekday() < 5:
            log("Campus classes", "university_classes", at(d, 8, 30), 420, 420)
            log("University Commute", "transportation", at(d, 15, 30), 30, next(commutes))
        else:
            log("Cricket with friends", "social_activities", at(d, 10), 60, 75)
            log("Laundry", "other", at(d, 12), 30, 30)
        log("Lunch", "meals", at(d, 16, 20), 30, lunches[i])
        log("Rest", "rest_relaxation", at(d, 17, 50), 20, 20)
        log(
            ["C++ practice", "SQL practice"][i % 2],
            "academic_study",
            at(d, 18, 15),
            60,
            [45, 60, 75, 60, 60, 45, 75][i % 7],
        )
        if d < 0:
            log("Dinner", "meals", at(d, 20, 30), 40, 40)
            log("Gaming", "gaming", at(d, 21, 15), 30, games[i])

    ledger = []
    balance = 0

    def post(
        d: int,
        h: int,
        category: str,
        amount: int,
        description: str,
        kind: str = "expense",
    ) -> None:
        nonlocal balance
        delta = -amount if kind == "expense" else amount
        balance += delta
        when = at(d, h)
        ledger.append(
            dict(
                id=f"demo_tx_{len(ledger)}",
                transaction_date=when.date(),
                transaction_type=kind,
                category=category,
                amount_pkr=amount,
                balance_delta_pkr=delta,
                resulting_balance_pkr=balance,
                description=description,
                created_at=when,
            )
        )

    post(-19, 8, "allowance", 18000, "Monthly allowance", "income")
    for d in range(-19, 1):
        if d == -12:
            post(d, 8, "balance_correction", 100, "Wallet correction", "balance_adjustment")
        if d == -5:
            post(d, 8, "allowance", 1000, "Tutoring", "income")
        post(d, 9, "transport", 100, "Local travel")
        post(d, 13, "food", 350, "Hostel meals")
        if d in (-17, -10, -3):
            post(d, 16, "academics", 300, "Lab printouts")
        if d == -15:
            post(d, 17, "bills_dues", 3200, "Hostel utilities")
        if d in (-8, -1):
            post(d, 18, "entertainment", 400, "Weekend outing")
        if d == -2:
            post(d, 18, "other", 200, "Laundry")

    now = at(0, 20, 8)
    payload = dict(
        profile=profile,
        financial_state=finance,
        tasks=tasks,
        fixed_commitments=events,
        weekly_timetable=rules,
        activity_history=logs,
        transaction_history=ledger,
        bedtime_minute_of_day=1410,
        wake_minute_of_day=390,
        created_at=at(-19, 7),
        updated_at=now,
    )
    return payload, now


def build_guided_demo_profile(
    today: Optional[date] = None,
) -> tuple[PersonalProfileData, datetime]:
    """Return a fresh, validated isolated `PersonalProfileData` and frozen Sunday 8:08 PM PKT clock."""
    pkt_today = today if today is not None else datetime.now(_PKT).date()
    payload, sim_now = _build_guided_demo_payload(pkt_today)
    personal = PersonalProfileData.model_validate(payload)
    return personal, sim_now


def format_demo_clock_label(sim_now: datetime) -> str:
    """Return the exact truthful banner label for the frozen simulated clock."""
    pkt = sim_now.astimezone(_PKT)
    date_part = f"{pkt.strftime('%A')}, {pkt.strftime('%b')} {pkt.day}, {pkt.year}"
    return f"Sample student • {date_part} • 8:08 PM PKT • Simulated"
