"""Historical sportlov calendar proxies; no population or pupil weights."""

from __future__ import annotations

import csv
from datetime import date
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALENDAR = HERE / "data/calendars/sportlov-proxies.csv"
COVERAGE_START = date(2015, 7, 5)  # First case week in the retained history.
COVERAGE_END = date(2027, 12, 26)
FEATURE_NAMES = ("origin_sportlov_proxy", "target_sportlov_proxy")


@lru_cache(maxsize=1)
def load_calendar():
    with CALENDAR.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    dates = {loc: set() for loc in ("SE", "SE-M", "SE-O")}
    seen = set()
    for row in rows:
        year, week = int(row["year"]), int(row["iso_week"])
        loc = row["location"]
        key = (year, loc, week)
        if loc not in dates or key in seen:
            raise ValueError(f"Invalid or duplicate calendar record: {key}")
        seen.add(key)
        sunday = date.fromisoformat(row["target_end_date"])
        if (sunday != date.fromisocalendar(year, week, 7)
                or row["school_start"] != str(date.fromisocalendar(year, week, 1))
                or row["school_end"] != str(date.fromisocalendar(year, week, 5))
                or not row["source_url"].startswith("https://")):
            raise ValueError(f"Invalid calendar date/provenance: {row}")
        dates[loc].add(sunday)
    expected = {(year, loc, week) for year in range(2016, 2028)
                for loc, weeks in (("SE", (7, 8, 9, 10)), ("SE-M", (8,)), ("SE-O", (7,)))
                for week in weeks}
    if seen != expected:
        raise ValueError("Sportlov proxy coverage differs from the reviewed 2016-2027 specification")
    return {loc: frozenset(weeks) for loc, weeks in dates.items()}


def week_flag(location: str, week_end: date) -> float:
    if week_end.weekday() != 6:
        raise ValueError("Sportlov features require Hub Sunday week labels")
    if not COVERAGE_START <= week_end <= COVERAGE_END:
        raise ValueError(f"Sportlov calendar not reviewed for {week_end}")
    calendar = load_calendar()
    if location not in calendar:
        raise ValueError(f"Unknown location: {location}")
    return float(week_end in calendar[location])


def make_features(location: str, origin: date, target: date) -> tuple[float, float]:
    return week_flag(location, origin), week_flag(location, target)
