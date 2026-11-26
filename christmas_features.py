"""Christmas/New Year break fractions from reviewed, unweighted calendar proxies."""

import csv
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

CALENDAR = Path(__file__).resolve().parent / "data/calendars/christmas-new-year-breaks.csv"
COVERAGE_START = date(2015, 7, 5)
COVERAGE_END = date(2027, 6, 27)
FEATURE_NAMES = ("origin_christmas_new_year_break_fraction", "target_christmas_new_year_break_fraction")


@lru_cache(maxsize=1)
def load_calendar():
    with CALENDAR.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {loc: [] for loc in ("SE", "SE-M", "SE-O")}
    seen = set()
    for row in rows:
        key = (row["winter"], row["location"])
        if row["location"] not in result or key in seen:
            raise ValueError(f"Unknown location or duplicate Christmas record: {key}")
        seen.add(key)
        start, end = (date.fromisoformat(row[key]) for key in ("break_start", "break_end"))
        if (start.month != 12 or end.month != 1 or end.year != start.year + 1
                or row["winter"] != f"{start.year}-{end.year}" or not 7 <= (end - start).days <= 35):
            raise ValueError(f"Invalid Christmas interval: {row}")
        if row["location"] == "SE":
            if (start.month, start.day, end.month, end.day) != (12, 24, 1, 6):
                raise ValueError("National proxy must follow the reviewed fixed-window definition")
        else:
            last, first = (date.fromisoformat(row[k]) for k in ("last_autumn_term_day", "first_spring_term_day"))
            if start != last + timedelta(days=1) or end != first - timedelta(days=1) or not row["source_url"].startswith("https://"):
                raise ValueError(f"Regional term gap disagrees with source boundaries: {row}")
        result[row["location"]].append((start, end))
    expected = {(f"{year-1}-{year}", loc) for year in range(2016, 2028) for loc in result}
    if seen != expected:
        raise ValueError("Incomplete Christmas calendar; unknown dates must not become zero")
    return {loc: tuple(sorted(intervals)) for loc, intervals in result.items()}


@lru_cache(maxsize=None)
def week_fraction(location, week_end):
    if week_end.weekday() != 6:
        raise ValueError("Christmas features require Sunday week labels")
    if not COVERAGE_START <= week_end <= COVERAGE_END:
        raise ValueError(f"Christmas calendar not reviewed for {week_end}")
    intervals = load_calendar()
    if location not in intervals:
        raise ValueError(f"Unknown location: {location}")
    monday = week_end - timedelta(days=6)
    return sum(any(start <= monday + timedelta(days=i) <= end for start, end in intervals[location])
               for i in range(5)) / 5.0


def make_features(location, origin, target):
    return week_fraction(location, origin), week_fraction(location, target)
