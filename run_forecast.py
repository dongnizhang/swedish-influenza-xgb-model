"""Run the frozen weekly model from a hub checkout and export its issued forecast."""

from __future__ import annotations

import argparse
import math
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import data_io
import model
import prospective
from case_features import LOCATIONS, WEEK
from io_utils import read_csv


def resolve_reference(hub_root, requested=None, *, as_of=None):
    """Use the latest published case week, requiring all three locations."""
    if requested is not None:
        if requested.weekday() != 6:
            raise ValueError("reference_date must be a Sunday")
        return requested
    as_of = as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        raise ValueError("The data availability time must include a timezone")
    available = []
    for row in read_csv(Path(hub_root) / "target-data/time-series.csv"):
        if (row["location"] not in LOCATIONS or row["status"] != "available"
                or not row["value"].strip() or prospective.stamp(row) > as_of):
            continue
        value = float(row["value"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("Available case counts must be finite and nonnegative")
        available.append((row["location"], date.fromisoformat(row["target_end_date"])))
    if not available:
        raise ValueError("No published case observations are available")
    latest = max(week for _, week in available)
    present = {location for location, week in available if week == latest}
    if present != set(LOCATIONS):
        raise ValueError(f"Latest case week {latest} is incomplete; missing {sorted(set(LOCATIONS) - present)}")
    reference = latest + WEEK
    if reference.weekday() != 6:
        raise ValueError("Published case weeks must end on Sunday")
    return reference


def run_forecast(reference, hub_root, output, archive_root=None):
    """Write a forecast CSV; retain an issuance archive only when requested."""
    if archive_root is None:
        with TemporaryDirectory(prefix="zhang-xgb-") as temporary:
            return run_forecast(reference, hub_root, output, Path(temporary))
    output, archive_root = Path(output), Path(archive_root)
    expected_name = f"{reference}-{model.MODEL_ID}.csv"
    if output.name != expected_name or output.parent.name != model.MODEL_ID:
        raise ValueError(f"Output must end with {model.MODEL_ID}/{expected_name}")
    frozen, manifest, _ = model.read_frozen()
    archive = archive_root / str(reference)
    if not archive.exists():
        if output.exists():
            raise FileExistsError("An output already exists without its issuance archive; refusing to replace it")
        prospective.prepare(reference, archive_root=archive_root, data_root=hub_root)
    prospective.load_archived(archive, frozen, manifest)
    saved = (archive / "forecast.csv").read_bytes()
    if output.exists():
        if output.read_bytes() != saved:
            raise FileExistsError("Output differs from the issued forecast; refusing to overwrite it")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as handle:
            handle.write(saved)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_date", nargs="?", type=date.fromisoformat,
                        help="Sunday reference date; default is latest published case week plus seven days")
    parser.add_argument("--hub-root", type=Path, default=Path("."), help="Root of a fresh hub checkout")
    parser.add_argument("--output", type=Path, help="Default: <hub-root>/model-output/zhang-xgb/<date>-zhang-xgb.csv")
    parser.add_argument("--archive-root", type=Path,
                        help="Optional local issuance archive; by default only the forecast CSV is kept")
    parser.add_argument("--print-reference-date", action="store_true", help="Determine the round without fitting or writing files")
    args = parser.parse_args()
    try:
        reference = resolve_reference(args.hub_root, args.reference_date)
        if args.print_reference_date:
            print(reference)
            return
        output = args.output or args.hub_root / "model-output" / model.MODEL_ID / f"{reference}-{model.MODEL_ID}.csv"
        print(run_forecast(reference, args.hub_root, output, args.archive_root))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Forecast failed: {exc}\n")


if __name__ == "__main__":
    main()
