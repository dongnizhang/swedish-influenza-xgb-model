"""Small file and Hub-export utilities for the frozen model."""

import csv
import json
from pathlib import Path

from case_features import LOCATIONS, HORIZONS


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def export(reference, forecasts):
    expected = {(loc, h) for loc in LOCATIONS for h in HORIZONS}
    if len(forecasts) != 12 or {(r["location"], int(r["horizon"])) for r in forecasts} != expected:
        raise ValueError("Expected exactly twelve unique forecast tasks")
    return [dict(reference_date=str(reference), target="weekly incident influenza cases", horizon=int(r["horizon"]),
                 location=r["location"], output_type="mean", output_type_id="", value=float(r["value"]))
            for r in forecasts]
