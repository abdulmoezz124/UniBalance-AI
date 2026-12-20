"""Recurring weekly class & commute timetable expansion, conflict checking, and presets.

Design guarantees:
- Compact `WeeklyTimetableRule` entries are stored once in `PersonalProfileData.weekly_timetable`.
- Generated dated `FixedCommitment` occurrences are expanded on demand strictly for each
  requested planning window and are NEVER persisted back into the profile or JSON backups.
- Uses stable occurrence IDs (`ttocc_<rule_id>_<YYYYMMDD>`) and exact deduplication against
  one-off commitments so no class/commute is ever double-blocked across reruns, edits,
  scenario rebuilds, or overlapping inputs.
- Includes ongoing occurrences (`occ_end > window_start`) so remaining capacity clips only
  elapsed time while reserving the remaining portion of an active class.
- Pure Python, Asia/Karachi timezone, zero Gemini calls, zero new dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime, time as dt_time, timedelta
from typing import Any, Optional

from core.engine import compute_horizon_end
from core.schemas import (
    AcademicTask,
    CommitmentCategory,
    DailyWindow,
    DecisionOption,
    FixedCommitment,
    PKT_TZ,
    WEEKDAY_NAMES,
    WeeklyTimetableRule,
)

PRESET_WEEKDAY_CLASS_ID = "tt_weekday_classes"
PRESET_WEEKDAY_TRANSPORT_ID = "tt_weekday_transport"

_CATEGORY_TO_COMMITMENT: dict[str, CommitmentCategory] = {
    "class": CommitmentCategory.CLASS,
    "commute": CommitmentCategory.COMMUTE,
}


# ---------------------------------------------------------------------------
# Formatting & Summary Helpers
# ---------------------------------------------------------------------------


def format_minute_of_day_pkt(minute: int) -> str:
    """Format an integer minute-of-day (0..1439) cleanly as 12-hour PKT clock text."""
    h, m = divmod(int(minute) % 1440, 60)
    h12 = h % 12 or 12
    ampm = "AM" if h < 12 else "PM"
    return f"{h12}:{m:02d} {ampm}"


def format_weekdays_compact(weekdays: Iterable[int]) -> str:
    """Format sorted weekday integers (0..6) compactly (e.g., 'Mon–Fri', 'Sat', 'Mon, Wed, Fri')."""
    days = sorted({int(d) for d in weekdays if 0 <= int(d) <= 6})
    if not days:
        return "None"
    if days == [0, 1, 2, 3, 4]:
        return "Mon–Fri"
    if days == [5, 6]:
        return "Sat–Sun"
    if days == [0, 1, 2, 3, 4, 5, 6]:
        return "Every day"
    return ", ".join(WEEKDAY_NAMES[d] for d in days)


def summarize_weekly_timetable_by_day(
    rules: Iterable[WeeklyTimetableRule],
) -> list[tuple[str, list[WeeklyTimetableRule]]]:
    """Return a compact weekly summary ordered Mon→Sun and by start time within each day."""
    rule_list = list(rules)
    summary: list[tuple[str, list[WeeklyTimetableRule]]] = []
    for day_idx, day_name in enumerate(WEEKDAY_NAMES):
        day_rules = sorted(
            [r for r in rule_list if day_idx in r.weekdays],
            key=lambda r: (r.start_minute_of_day, r.end_minute_of_day, r.id),
        )
        if day_rules:
            summary.append((day_name, day_rules))
    return summary


# ---------------------------------------------------------------------------
# Weekday Preset & Conflict Validation
# ---------------------------------------------------------------------------


def get_weekday_timetable_preset_rules() -> list[WeeklyTimetableRule]:
    """Return the explicit Mon–Fri university classes (08:30–15:30) and transport (15:30–16:00) preset."""
    return [
        WeeklyTimetableRule(
            id=PRESET_WEEKDAY_CLASS_ID,
            label="University Classes",
            category="class",
            weekdays=[0, 1, 2, 3, 4],
            start_minute_of_day=8 * 60 + 30,  # 08:30
            end_minute_of_day=15 * 60 + 30,  # 15:30
        ),
        WeeklyTimetableRule(
            id=PRESET_WEEKDAY_TRANSPORT_ID,
            label="Campus Transport",
            category="commute",
            weekdays=[0, 1, 2, 3, 4],
            start_minute_of_day=15 * 60 + 30,  # 15:30
            end_minute_of_day=16 * 60,  # 16:00
        ),
    ]


def _daily_window_day_intervals(win: DailyWindow) -> list[tuple[int, int]]:
    """Split a recurring DailyWindow into same-day [start, end) minute intervals (handles overnight)."""
    start = win.start_minute_of_day
    end = start + win.duration_minutes
    if end <= 1440:
        return [(start, end)]
    return [(start, 1440), (0, end - 1440)]


def _intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Strict positive-minute overlap; adjacent intervals (a_end == b_start) do NOT overlap."""
    return a_start < b_end and b_start < a_end


def validate_weekly_timetable_rules(
    rules: Iterable[WeeklyTimetableRule],
    *,
    protected_windows: Iterable[DailyWindow] = (),
) -> list[str]:
    """Return human-readable conflict messages for invalid weekly timetable rules.

    Checks:
    - Duplicate rule IDs.
    - Overlapping weekly rules on any shared weekday (adjacent intervals allowed).
    - Conflicts with protected sleep or meal windows (including overnight sleep).
    """
    rule_list = list(rules)
    errors: list[str] = []

    seen_ids: set[str] = set()
    for r in rule_list:
        if r.id in seen_ids:
            errors.append(f"Duplicate weekly timetable rule ID '{r.id}'.")
        seen_ids.add(r.id)

    # 1. Pairwise weekly rule overlaps on shared weekdays
    for i, first in enumerate(rule_list):
        first_days = set(first.weekdays)
        for second in rule_list[i + 1 :]:
            shared = sorted(first_days & set(second.weekdays))
            if not shared:
                continue
            if _intervals_overlap(
                first.start_minute_of_day,
                first.end_minute_of_day,
                second.start_minute_of_day,
                second.end_minute_of_day,
            ):
                days_str = format_weekdays_compact(shared)
                errors.append(
                    f"Weekly timetable conflict on {days_str}: '{first.label}' "
                    f"({format_minute_of_day_pkt(first.start_minute_of_day)}–"
                    f"{format_minute_of_day_pkt(first.end_minute_of_day)}) overlaps "
                    f"'{second.label}' ({format_minute_of_day_pkt(second.start_minute_of_day)}–"
                    f"{format_minute_of_day_pkt(second.end_minute_of_day)}). "
                    "Adjust one rule's time or weekdays."
                )

    # 2. Conflicts with protected sleep or meal windows
    for rule in rule_list:
        for win in protected_windows:
            if win.category not in ("sleep", "meal"):
                continue
            win_spans = _daily_window_day_intervals(win)
            if any(
                _intervals_overlap(
                    rule.start_minute_of_day,
                    rule.end_minute_of_day,
                    ws,
                    we,
                )
                for ws, we in win_spans
            ):
                win_start_txt = format_minute_of_day_pkt(win.start_minute_of_day)
                win_end_txt = format_minute_of_day_pkt(
                    (win.start_minute_of_day + win.duration_minutes) % 1440
                )
                kind_lbl = "protected sleep" if win.category == "sleep" else "protected meal"
                errors.append(
                    f"Weekly rule '{rule.label}' ({format_weekdays_compact(rule.weekdays)}, "
                    f"{format_minute_of_day_pkt(rule.start_minute_of_day)}–"
                    f"{format_minute_of_day_pkt(rule.end_minute_of_day)}) conflicts with "
                    f"{kind_lbl} '{win.label}' ({win_start_txt}–{win_end_txt}). "
                    f"Adjust the {rule.category} time or update '{win.label}'."
                )

    return errors


def find_oneoff_timetable_overlaps(
    rules: Iterable[WeeklyTimetableRule],
    fixed_commitments: Iterable[FixedCommitment],
) -> tuple[list[str], list[str]]:
    """Inspect coexistence between weekly rules and existing one-off commitments.

    Returns `(exact_duplicate_notes, partial_conflict_notes)`:
    - Exact duplicates (same weekday, start, end, and category/title) are safely deduplicated
      during scheduling without double blocking and without modifying saved one-offs.
    - Partial overlaps with unrelated one-offs report clear resolution guidance.
    """
    rule_list = list(rules)
    exact_notes: list[str] = []
    partial_notes: list[str] = []

    for comm in fixed_commitments:
        cs = comm.start_time.astimezone(PKT_TZ)
        ce = comm.end_time.astimezone(PKT_TZ)
        if cs.date() != ce.date():
            continue
        c_day = cs.weekday()
        c_start_min = cs.hour * 60 + cs.minute
        c_end_min = ce.hour * 60 + ce.minute

        for rule in rule_list:
            if c_day not in rule.weekdays:
                continue
            if not _intervals_overlap(
                rule.start_minute_of_day, rule.end_minute_of_day, c_start_min, c_end_min
            ):
                continue
            expected_cat = _CATEGORY_TO_COMMITMENT[rule.category]
            same_window = (
                rule.start_minute_of_day == c_start_min
                and rule.end_minute_of_day == c_end_min
            )
            same_kind = (
                comm.category == expected_cat
                or comm.title.strip().lower() == rule.label.strip().lower()
            )
            if same_window and same_kind:
                exact_notes.append(
                    f"One-off '{comm.title}' on {cs.strftime('%a, %b %d')} matches weekly rule "
                    f"'{rule.label}' — kept intact and automatically deduplicated (no double blocking)."
                )
            else:
                partial_notes.append(
                    f"One-off '{comm.title}' ({cs.strftime('%a, %b %d %I:%M %p').lstrip('0')}–"
                    f"{ce.strftime('%I:%M %p').lstrip('0')}) overlaps weekly rule '{rule.label}' "
                    f"({format_minute_of_day_pkt(rule.start_minute_of_day)}–"
                    f"{format_minute_of_day_pkt(rule.end_minute_of_day)}). "
                    "Remove/move the one-off or adjust the weekly rule."
                )

    return (exact_notes, partial_notes)


def apply_weekday_timetable_preset(
    existing_rules: Iterable[WeeklyTimetableRule],
    *,
    protected_windows: Iterable[DailyWindow] = (),
    fixed_commitments: Iterable[FixedCommitment] = (),
) -> tuple[list[WeeklyTimetableRule], str, list[str]]:
    """Idempotently add the Mon–Fri 08:30–15:30 class & 15:30–16:00 transport preset.

    - Never silently converts or deletes existing saved one-off commitments.
    - Repeated clicks never duplicate preset rules.
    - If a conflict with existing rules or protected sleep/meals is detected, leaves
      `existing_rules` unchanged and returns clear resolution messages.
    """
    current = list(existing_rules)
    preset = get_weekday_timetable_preset_rules()

    def _matches_preset(rule: WeeklyTimetableRule, target: WeeklyTimetableRule) -> bool:
        return rule.id == target.id or (
            rule.category == target.category
            and rule.weekdays == target.weekdays
            and rule.start_minute_of_day == target.start_minute_of_day
            and rule.end_minute_of_day == target.end_minute_of_day
        )

    to_add: list[WeeklyTimetableRule] = []
    for p_rule in preset:
        if not any(_matches_preset(cur, p_rule) for cur in current):
            to_add.append(p_rule)

    if not to_add:
        exact_notes, partial_notes = find_oneoff_timetable_overlaps(
            current, fixed_commitments
        )
        return (
            current,
            "Weekday preset (Mon–Fri 8:30 AM–3:30 PM & 3:30–4:00 PM) is already active — no duplicates added.",
            [*partial_notes, *exact_notes],
        )

    candidate = [*current, *to_add]
    conflicts = validate_weekly_timetable_rules(
        candidate, protected_windows=protected_windows
    )
    if conflicts:
        return (
            current,
            "Weekday preset was not applied due to a conflict with your current timetable or protected routine.",
            conflicts,
        )

    exact_notes, partial_notes = find_oneoff_timetable_overlaps(
        candidate, fixed_commitments
    )
    return (
        candidate,
        f"Added {len(to_add)} weekday timetable rule(s) (Mon–Fri 8:30 AM–3:30 PM classes & 3:30–4:00 PM transport). Existing one-offs kept intact.",
        [*partial_notes, *exact_notes],
    )


# ---------------------------------------------------------------------------
# Shared On-Demand Expansion & Deduplication Helper
# ---------------------------------------------------------------------------


def expand_weekly_timetable(
    rules: Iterable[WeeklyTimetableRule],
    window_start: datetime,
    window_end: datetime,
) -> list[FixedCommitment]:
    """Expand compact weekly rules into dated Asia/Karachi FixedCommitments for [window_start, window_end).

    - Uses stable deterministic occurrence IDs (`ttocc_<rule_id>_<YYYYMMDD>`).
    - Includes ongoing occurrences (`occ_end > window_start and occ_start < window_end`) so
      schedulers clip only already-elapsed minutes while blocking the remaining class window.
    - Never mutates inputs or persists generated copies.
    """
    rule_list = list(rules)
    if not rule_list:
        return []

    start_pkt = (
        window_start.astimezone(PKT_TZ)
        if window_start.tzinfo is not None
        else window_start.replace(tzinfo=PKT_TZ)
    )
    end_pkt = (
        window_end.astimezone(PKT_TZ)
        if window_end.tzinfo is not None
        else window_end.replace(tzinfo=PKT_TZ)
    )
    if end_pkt <= start_pkt:
        return []

    occurrences: list[FixedCommitment] = []
    cur_date: date = start_pkt.date()
    last_date: date = end_pkt.date()

    while cur_date <= last_date:
        wd = cur_date.weekday()
        for rule in rule_list:
            if wd not in rule.weekdays:
                continue
            occ_start = datetime.combine(
                cur_date,
                dt_time(rule.start_minute_of_day // 60, rule.start_minute_of_day % 60),
                tzinfo=PKT_TZ,
            )
            occ_end = datetime.combine(
                cur_date,
                dt_time(rule.end_minute_of_day // 60, rule.end_minute_of_day % 60),
                tzinfo=PKT_TZ,
            )
            if occ_end > start_pkt and occ_start < end_pkt:
                occurrences.append(
                    FixedCommitment(
                        id=f"ttocc_{rule.id}_{cur_date.strftime('%Y%m%d')}",
                        title=rule.label,
                        category=_CATEGORY_TO_COMMITMENT[rule.category],
                        start_time=occ_start,
                        end_time=occ_end,
                        is_protected=True,
                    )
                )
        cur_date += timedelta(days=1)

    occurrences.sort(key=lambda c: (c.start_time, c.end_time, c.id))
    return occurrences


def deduplicate_commitments(
    commitments: Iterable[FixedCommitment],
) -> list[FixedCommitment]:
    """Deduplicate identical or exact-matching commitments without double blocking.

    Preserves the first occurrence (e.g., an explicit saved one-off commitment takes precedence
    over an exact duplicate generated from a weekly rule).
    """
    result: list[FixedCommitment] = []
    seen_ids: set[str] = set()
    seen_cat_windows: set[tuple[datetime, datetime, CommitmentCategory]] = set()
    seen_title_windows: set[tuple[datetime, datetime, str]] = set()

    for comm in commitments:
        s_pkt = comm.start_time.astimezone(PKT_TZ)
        e_pkt = comm.end_time.astimezone(PKT_TZ)
        norm_title = " ".join(comm.title.strip().lower().split())
        cat_sig = (s_pkt, e_pkt, comm.category)
        title_sig = (s_pkt, e_pkt, norm_title)

        if comm.id in seen_ids or cat_sig in seen_cat_windows or title_sig in seen_title_windows:
            continue

        seen_ids.add(comm.id)
        seen_cat_windows.add(cat_sig)
        seen_title_windows.add(title_sig)
        result.append(comm)

    result.sort(key=lambda c: (c.start_time, c.end_time, c.id))
    return result


def build_effective_commitments(
    personal: Any,
    *,
    reference_time: datetime,
    horizon_end: Optional[datetime] = None,
    tasks: Optional[list[AcademicTask]] = None,
    extra_commitments: Optional[list[FixedCommitment]] = None,
    option: Optional[DecisionOption] = None,
) -> list[FixedCommitment]:
    """Return deduplicated effective FixedCommitments (one-offs + expanded weekly rules).

    Uses `core.engine.compute_horizon_end` so multi-day deadlines automatically reserve
    classes and commutes on future weekdays before every deadline without persisting copies.
    """
    ref_pkt = (
        reference_time.astimezone(PKT_TZ)
        if reference_time.tzinfo is not None
        else reference_time.replace(tzinfo=PKT_TZ)
    )
    base_oneoffs: list[FixedCommitment] = list(
        getattr(personal, "fixed_commitments", []) or []
    )
    extra: list[FixedCommitment] = list(extra_commitments or [])
    base_combined = [*base_oneoffs, *extra]

    tasks_eff: list[AcademicTask] = (
        list(getattr(personal, "tasks", []) or []) if tasks is None else list(tasks)
    )
    engine_end = compute_horizon_end(ref_pkt, tasks_eff, base_combined, option=option)
    effective_end = engine_end
    if horizon_end is not None:
        h_pkt = (
            horizon_end.astimezone(PKT_TZ)
            if horizon_end.tzinfo is not None
            else horizon_end.replace(tzinfo=PKT_TZ)
        )
        if h_pkt > effective_end:
            effective_end = h_pkt

    rules: list[WeeklyTimetableRule] = list(
        getattr(personal, "weekly_timetable", []) or []
    )
    expanded = expand_weekly_timetable(rules, ref_pkt, effective_end)
    return deduplicate_commitments([*base_combined, *expanded])
