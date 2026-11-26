"""The sole frozen zhang-xgb model: 22 features and 200 Poisson trees."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import asdict
from datetime import date
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import xgboost as xgb
import case_features as cases
import sportlov_features as sportlov
import christmas_features as christmas
import calendar_context_features as context

HERE = Path(__file__).resolve().parent
ROOT = HERE
MODEL_ID = "zhang-xgb"
FROZEN_PATH = HERE / "config/frozen-model.json"
FEATURE_NAMES = cases.FEATURE_NAMES + sportlov.FEATURE_NAMES + christmas.FEATURE_NAMES + context.TIMING_NAMES + context.ERA_NAMES
EXPECTED_CONFIG = dict(num_boost_round=200, learning_rate=.05, max_depth=3,
                       reg_lambda=20., min_child_weight=1., seed=123,
                       min_training_rows_per_region=52, subsample=.8, colsample_bytree=.8)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature_contract():
    return dict(
        names=list(FEATURE_NAMES), christmas_distance_cap=context.DISTANCE_CAP,
        christmas_coverage=[str(christmas.COVERAGE_START), str(christmas.COVERAGE_END)],
        era_transition_start=str(context.PANDEMIC_TRANSITION_START),
        era_later_start=str(context.LATER_SEASON_START),
        excluded_case_weeks=[str(cases.EXCLUSION_START), str(cases.EXCLUSION_END)],
        sportlov="Two origin/target binary proxies; national ISO weeks 7-10, Malmö for SE-M, Göteborg for SE-O; no pupil/population weights",
        christmas="Origin/target weekday fractions plus four origin/target weeks-until/since features; national Dec24-Jan6; reviewed city term gaps",
        training="Four direct horizon models pooling three locations; expanding history, raw-count Poisson labels; latest-count log offset in train and prediction; four consecutive recent case weeks",
    )


def source_paths():
    return [HERE / name for name in (
        "model.py", "case_features.py", "sportlov_features.py", "christmas_features.py", "calendar_context_features.py",
        "data/calendars/sportlov-proxies.csv", "data/calendars/christmas-new-year-breaks.csv")]


def read_frozen(path=FROZEN_PATH):
    path = Path(path)
    record = json.loads(path.read_text())
    if (record.get("schema") != "zhang-xgb-full22-portable-v1"
            or record.get("feature_contract") != feature_contract()
            or record.get("config") != EXPECTED_CONFIG
            or record.get("first_prospective_reference") != "2026-11-08"
            or record.get("last_prospective_reference") != "2027-05-23"):
        raise ValueError("Frozen model configuration, features, or evaluation dates changed")
    manifest_path = (HERE / record["manifest_path"]).resolve()
    if not manifest_path.is_relative_to(HERE):
        raise ValueError("Model manifest must be inside the model folder")
    manifest = json.loads(manifest_path.read_text())
    if sha256(path) != manifest["frozen_model_sha256"]:
        raise ValueError("Frozen model artifact hash changed")
    required = {p.relative_to(HERE).as_posix() for p in source_paths()}
    if required != set(manifest["source_sha256"]):
        raise ValueError("Frozen source inventory differs")
    for name, digest in manifest["source_sha256"].items():
        source = (HERE / name).resolve()
        if not source.is_relative_to(HERE) or sha256(source) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    if manifest["software"] != dict(numpy=np.__version__, xgboost=xgb.__version__):
        raise ValueError("Frozen NumPy/XGBoost versions changed")
    return record, manifest, cases.Config(**record["config"])


def extra_features(location, origin, target):
    return (sportlov.make_features(location, origin, target)
            + christmas.make_features(location, origin, target)
            + context.timing_features(location, origin, target)
            + context.era_features(target))


def forecast_with_audit(rows, reference_date):
    if reference_date.weekday() != 6:
        raise ValueError("reference_date must be a Sunday")
    _, _, config = read_frozen()
    cutoff = reference_date - cases.WEEK
    series = cases.load_series(cases.exclude_covid_rows(rows), cutoff)
    forecasts, audit = [], []
    for h in cases.HORIZONS:
        samples = cases.training_samples(series, cutoff, h)
        counts = Counter(s.location for s in samples)
        if any(counts[loc] < config.min_training_rows_per_region for loc in cases.LOCATIONS):
            raise ValueError("Insufficient training examples")
        train_x = np.asarray([s.features + extra_features(s.location, s.origin_end_date, s.target_end_date)
                              for s in samples], dtype=np.float32)
        train = xgb.DMatrix(train_x, label=np.asarray([s.label for s in samples], dtype=np.float32),
                            base_margin=np.log([s.baseline for s in samples]),
                            feature_names=list(FEATURE_NAMES), nthread=1)
        target = reference_date + h * cases.WEEK
        recent = [cases.recent_values(series, loc, cutoff) for loc in cases.LOCATIONS]
        if any(v is None for v in recent):
            raise ValueError("Need four consecutive observed case weeks")
        prediction_x = np.asarray([cases.make_features(v, loc, target) + extra_features(loc, cutoff, target)
                                   for loc, v in zip(cases.LOCATIONS, recent)], dtype=np.float32)
        prediction = xgb.DMatrix(prediction_x, base_margin=np.log([max(v[0], 1.) for v in recent]),
                                 feature_names=list(FEATURE_NAMES), nthread=1)
        booster = xgb.train(config.parameters(), train, num_boost_round=config.num_boost_round)
        values = [float(v) for v in booster.predict(prediction)]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Invalid forecast")
        forecasts.extend(dict(model=MODEL_ID, reference_date=str(reference_date), data_cutoff=str(cutoff),
                              target_end_date=str(target), location=loc, horizon=h, value=value)
                         for loc, value in zip(cases.LOCATIONS, values))
        identity = [(s.location, str(s.origin_end_date), str(s.target_end_date), s.label) for s in samples]
        audit.append(dict(reference_date=str(reference_date), horizon=h, training_rows=len(samples),
                          sample_identity_sha256=hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
                          latest_training_label=str(max(s.target_end_date for s in samples)),
                          extra_feature_names=list(FEATURE_NAMES[12:]),
                          training_nonzero_by_extra_feature=np.count_nonzero(train_x[:, 12:], axis=0).tolist(),
                          prediction_extra_features=prediction_x[:, 12:].tolist(),
                          training_target_era_counts=dict(Counter(context.era_label(s.target_end_date) for s in samples))))
    return forecasts, audit


def forecast_model(rows, reference_date):
    """Hub participant interface, fixed to the sole frozen feature set/settings."""
    forecasts, _ = forecast_with_audit(rows, reference_date)
    return sorted([dict(location=r["location"], horizon=r["horizon"], value=r["value"]) for r in forecasts],
                  key=lambda r: (r["location"], r["horizon"]))
