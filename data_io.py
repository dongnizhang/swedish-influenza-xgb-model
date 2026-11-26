"""Self-contained historical/live case loading, with optional external Hub data."""

from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import case_features as a
from io_utils import read_csv

DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data/hub"
STOCKHOLM = ZoneInfo("Europe/Stockholm")


def published_by(row, reference):
    stamp = row.get("official_release_time") or row.get("data_version")
    if not stamp:
        raise ValueError("A publication/data-version timestamp is required")
    released = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if released.tzinfo is None:
        raise ValueError("Publication timestamp must include a timezone")
    return released <= datetime.combine(reference, time.max, STOCKHOLM)


def merge_cases(sources):
    merged = {}
    for source, rows in sources:
        seen = set()
        for row in rows:
            key = row["location"], row["target_end_date"]
            if key in seen:
                raise ValueError(f"Duplicate observation in {source}: {key}")
            seen.add(key)
            if key in merged:
                if any(merged[key][name] != row[name] for name in ("status", "value")):
                    raise ValueError(f"Conflicting case history: {key}")
            else:
                merged[key] = dict(row)
    return sorted(merged.values(), key=lambda r: (r["target_end_date"], r["location"]))


def validate_recent(rows, reference):
    cutoff = reference - a.WEEK
    series = a.load_series(rows, cutoff)
    missing = [(loc, str(cutoff - lag * a.WEEK)) for loc in a.LOCATIONS for lag in range(4)
               if cutoff - lag * a.WEEK not in series[loc]]
    if missing:
        raise ValueError(f"Need four consecutive available case weeks ending {cutoff}; missing={missing}")


def historical_manifest(data_root=DEFAULT_DATA_ROOT):
    history = Path(data_root) / "retrospective-data/2025-2026"
    manifest = read_csv(history / "manifest.csv")
    references = [r["reference_date"] for r in manifest]
    if len(manifest) != 33 or references != sorted(set(references)):
        raise ValueError("Expected the 33 official ordered retrospective rounds")
    return history, manifest


def round_input(reference, *, input_path=None, data_root=DEFAULT_DATA_ROOT):
    if reference.weekday() != 6:
        raise ValueError("reference_date must be a Sunday")
    root = Path(data_root)
    history = root / "retrospective-data/2025-2026"
    historical = history / "rounds" / f"{reference}.csv"
    if input_path is not None:
        paths = [Path(input_path)]
    elif historical.is_file():
        paths = [historical]
    else:
        paths = [history / "rounds/2026-05-17.csv", history / "final-outcomes.csv", root / "target-data/time-series.csv"]
    rows = merge_cases([(str(p), read_csv(p)) for p in paths])
    cutoff = reference - a.WEEK
    rows = [r for r in rows if r["target_end_date"] <= str(cutoff)
            and (historical.is_file() or published_by(r, reference))]
    validate_recent(rows, reference)
    return rows, paths
