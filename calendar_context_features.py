"""Christmas lead/lag and date-based COVID-era proxies for the frozen full22 model."""

from datetime import date, timedelta
from functools import lru_cache

import christmas_features as christmas

DISTANCE_CAP = 8
PANDEMIC_TRANSITION_START = date.fromisocalendar(2020, 11, 7)  # 2020-03-15
LATER_SEASON_START = date.fromisocalendar(2022, 30, 7)  # 2022-07-31
TIMING_NAMES = (
    "origin_weeks_until_christmas_break",
    "origin_weeks_since_christmas_break",
    "target_weeks_until_christmas_break",
    "target_weeks_since_christmas_break",
)
ERA_NAMES = ("target_pandemic_transition_2020_2022", "target_season_2022_23_onward")


def sunday_containing(day):
    return day + timedelta(days=(6 - day.weekday()) % 7)


@lru_cache(maxsize=None)
def proximity(location, week_end):
    # Reuse the validated coverage and location rules. The resulting fraction
    # is not used in the distance computation (replacement is a real ablation).
    christmas.week_fraction(location, week_end)
    intervals = [(sunday_containing(start), sunday_containing(end))
                 for start, end in christmas.load_calendar()[location]]
    if any(start <= week_end <= end for start, end in intervals):
        return 0.0, 0.0
    before = [(start - week_end).days // 7 for start, _ in intervals if start > week_end]
    after = [(week_end - end).days // 7 for _, end in intervals if end < week_end]
    # Eight means eight or more weeks away, including outside the near-event
    # window. No unsupported adjacent-year holiday dates are manufactured.
    return float(min(before + [DISTANCE_CAP])), float(min(after + [DISTANCE_CAP]))


def timing_features(location, origin, target):
    return proximity(location, origin) + proximity(location, target)


def era_label(target):
    if target.weekday() != 6:
        raise ValueError("Era proxies require Hub Sunday labels")
    if target < PANDEMIC_TRANSITION_START:
        return "pre_2020_march"
    if target < LATER_SEASON_START:
        return "transition_2020_2022"
    return "season_2022_23_onward"


def era_features(target):
    label = era_label(target)
    return float(label == "transition_2020_2022"), float(label == "season_2022_23_onward")
