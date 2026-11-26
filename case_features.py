"""Case features and Poisson parameters for the sole frozen full22 model."""

from __future__ import annotations

import calendar
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, timedelta

LOCATIONS = ("SE", "SE-M", "SE-O")
HORIZONS = (0, 1, 2, 3)
WEEK = timedelta(days=7)
FEATURE_NAMES = (
    "log1p_cases_lag0",
    "log1p_cases_lag1",
    "log1p_cases_lag2",
    "log1p_cases_lag3",
    "log1p_mean3",
    "log_growth_latest",
    "log_growth_previous",
    "target_season_sin",
    "target_season_cos",
    "region_SE",
    "region_SE_M",
    "region_SE_O",
)
Series = dict[str, dict[date, float]]


@dataclass(frozen=True)
class Config:
    num_boost_round: int = 200
    learning_rate: float = 0.05
    max_depth: int = 3
    reg_lambda: float = 20.0
    min_child_weight: float = 1.0
    seed: int = 123
    min_training_rows_per_region: int = 52
    subsample: float = 0.8
    colsample_bytree: float = 0.8

    def parameters(self) -> dict:
        return {
            "objective": "count:poisson",
            "eval_metric": "poisson-nloglik",
            "eta": self.learning_rate,
            "max_depth": self.max_depth,
            "lambda": self.reg_lambda,
            "min_child_weight": self.min_child_weight,
            "tree_method": "hist",
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "base_score": 1.0,
            "seed": self.seed,
            "nthread": 1,
        }


@dataclass(frozen=True)
class Sample:
    location: str
    horizon: int
    origin_end_date: date
    target_end_date: date
    features: tuple[float, ...]
    baseline: float
    label: float


def load_series(rows: list[dict[str, str]], cutoff: date) -> Series:
    """Use available values up to cutoff; preserve missing calendar weeks."""
    result: Series = {location: {} for location in LOCATIONS}
    seen: set[tuple[str, date]] = set()
    for row in rows:
        location = row["location"]
        if location not in result:
            continue
        observed_date = date.fromisoformat(row["target_end_date"])
        if observed_date > cutoff:
            continue
        if observed_date.weekday() != 6:
            raise ValueError(f"Observation date must be a Sunday: {observed_date}")
        key = (location, observed_date)
        if key in seen:
            raise ValueError(f"Duplicate observation: {key}")
        seen.add(key)
        if row["status"] != "available" or not row["value"].strip():
            continue
        value = float(row["value"])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid observed count for {key}: {value}")
        result[location][observed_date] = value
    return result


def recent_values(series: Series, location: str, origin: date) -> list[float] | None:
    """Require four consecutive calendar weeks, never four nonmissing rows."""
    values = [series[location].get(origin - lag * WEEK) for lag in range(4)]
    if any(value is None for value in values):
        return None
    return [float(value) for value in values]


def make_features(
    values: list[float], location: str, target: date
) -> tuple[float, ...]:
    logs = [math.log1p(value) for value in values]
    year_length = 366 if calendar.isleap(target.year) else 365
    phase = 2 * math.pi * (target.timetuple().tm_yday - 1) / year_length
    return tuple(
        logs
        + [
            math.log1p(sum(values[:3]) / 3),
            logs[0] - logs[1],
            logs[1] - logs[2],
            math.sin(phase),
            math.cos(phase),
        ]
        + [float(location == candidate) for candidate in LOCATIONS]
    )


def training_samples(series: Series, cutoff: date, horizon: int) -> list[Sample]:
    if horizon not in HORIZONS:
        raise ValueError("horizon must be 0, 1, 2 or 3")
    samples = []
    for location in LOCATIONS:
        for origin in sorted(series[location]):
            # Hub horizon 0 is ONE step after the latest observed week.
            target = origin + (horizon + 1) * WEEK
            if target > cutoff:
                continue
            label = series[location].get(target)
            values = recent_values(series, location, origin)
            if label is None or values is None:
                continue
            samples.append(
                Sample(
                    location, horizon, origin, target,
                    make_features(values, location, target),
                    max(values[0], 1.0), label,
                )
            )
    return sorted(samples, key=lambda sample: (sample.origin_end_date, sample.location))



EXCLUSION_START = date.fromisocalendar(2020, 30, 7)
EXCLUSION_END = date.fromisocalendar(2021, 29, 7)


def exclude_covid_rows(rows):
    return [{**row, "status": "excluded_covid"}
            if EXCLUSION_START <= date.fromisoformat(row["target_end_date"]) <= EXCLUSION_END
            else dict(row) for row in rows]
