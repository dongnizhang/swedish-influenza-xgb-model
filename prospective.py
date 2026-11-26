"""Archive timely forecasts from the frozen full22 model; score saved values later."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import model
import data_io as data
from model import HERE
import case_features as a
from io_utils import export, read_csv, write_csv, write_json

STOCKHOLM = ZoneInfo("Europe/Stockholm")
ARCHIVES = HERE / "archives"


def stamp(row):
    value = row.get("official_release_time") or row.get("data_version")
    if not value:
        raise ValueError("Outcome/input release timestamp required")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Release timestamp must include a timezone")
    return result


def validate_issue(reference, created, frozen_record):
    if created.tzinfo is None or reference.weekday() != 6:
        raise ValueError("A Sunday reference and timezone-aware issuance time are required")
    first, last = [date.fromisoformat(frozen_record[k]) for k in (
        "first_prospective_reference", "last_prospective_reference")]
    if not first <= reference <= last:
        raise ValueError("Reference date is outside the frozen prospective evaluation window")
    if created > datetime.combine(reference, time.max, STOCKHOLM):
        raise ValueError("Cannot create or score a forecast issued after its reference-Sunday deadline")
    if created < datetime.fromisoformat(frozen_record["frozen_at_utc"]):
        raise ValueError("Forecast issuance precedes the model freeze")


def prepare(reference, archive_root=ARCHIVES, data_root=data.DEFAULT_DATA_ROOT):
    frozen_record, manifest, _ = model.read_frozen()
    created = datetime.now(timezone.utc)
    validate_issue(reference, created, frozen_record)
    destination = Path(archive_root) / str(reference)
    if destination.exists():
        raise FileExistsError("This round is already archived; forecasts are never overwritten")
    rows, paths = data.round_input(reference, data_root=data_root)
    rows = [r for r in rows if stamp(r) <= created]
    data.validate_recent(rows, reference)
    if any(date.fromisoformat(r["target_end_date"]) >= reference for r in rows):
        raise ValueError("Input snapshot contains future case weeks")
    source_hashes = {str(p.resolve()): model.sha256(p) for p in paths}
    forecasts, audit = model.forecast_with_audit(rows, reference)
    if any(date.fromisoformat(r["latest_training_label"]) >= reference for r in audit):
        raise ValueError("Training label after the permitted cutoff")
    # Record completion time as issuance, not the time before model fitting.
    completed = datetime.now(timezone.utc)
    validate_issue(reference, completed, frozen_record)
    if any(model.sha256(Path(p)) != digest for p, digest in source_hashes.items()):
        raise ValueError("Input source changed during fitting")
    model.read_frozen()
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / "forecast.csv", export(reference, forecasts))
    write_csv(destination / "input-snapshot.csv", rows)
    write_json(destination / "training-audit.json", audit)
    record = dict(schema="full22-issued-forecast-v1", reference_date=str(reference),
                  data_cutoff=str(reference - a.WEEK), created_at_utc=completed.isoformat(),
                  model_frozen_sha256=manifest["frozen_model_sha256"],
                  freeze_manifest_sha256=model.sha256(HERE / frozen_record["manifest_path"]),
                  workflow_sha256=model.sha256(Path(__file__)), input_source_sha256=source_hashes,
                  archive_file_sha256={name: model.sha256(destination / name) for name in (
                      "forecast.csv", "input-snapshot.csv", "training-audit.json")},
                  model_config=frozen_record["config"], future_targets_not_evaluated=True)
    write_json(destination / "record.json", record)
    return destination


def load_archived(folder, frozen_record, manifest):
    record = json.loads((folder / "record.json").read_text())
    if record.get("schema") != "full22-issued-forecast-v1":
        raise ValueError("Unknown archive schema")
    reference = date.fromisoformat(record["reference_date"])
    created = datetime.fromisoformat(record["created_at_utc"])
    validate_issue(reference, created, frozen_record)
    if (record["model_frozen_sha256"] != manifest["frozen_model_sha256"]
            or record["model_config"] != frozen_record["config"]
            or record["data_cutoff"] != str(reference - a.WEEK)
            or folder.name != str(reference)):
        raise ValueError("Archive does not match frozen model/reference")
    required = {"forecast.csv", "input-snapshot.csv", "training-audit.json"}
    if set(record["archive_file_sha256"]) != required:
        raise ValueError("Incomplete forecast archive")
    for name, digest in record["archive_file_sha256"].items():
        if model.sha256(folder / name) != digest:
            raise ValueError(f"Archived file changed: {folder / name}")
    for r in read_csv(folder / "input-snapshot.csv"):
        if date.fromisoformat(r["target_end_date"]) >= reference or stamp(r) > created:
            raise ValueError("Archived input was unavailable at issuance")
    audits = json.loads((folder / "training-audit.json").read_text())
    if (len(audits) != 4 or {int(r["horizon"]) for r in audits} != set(a.HORIZONS)
            or any(date.fromisoformat(r["latest_training_label"]) >= reference for r in audits)):
        raise ValueError("Archived training audit violates horizon coverage/cutoff")
    forecasts = read_csv(folder / "forecast.csv")
    expected = {(loc, h) for loc in a.LOCATIONS for h in a.HORIZONS}
    seen = set()
    for r in forecasts:
        k = (r["location"], int(r["horizon"]))
        value = float(r["value"])
        if (k in seen or r["reference_date"] != str(reference)
                or r["target"] != "weekly incident influenza cases"
                or r["output_type"] != "mean" or r["output_type_id"]
                or not math.isfinite(value) or value < 0):
            raise ValueError("Invalid archived forecast")
        seen.add(k)
    if seen != expected or len(forecasts) != 12:
        raise ValueError("Archived forecasts must contain exactly twelve tasks")
    return record, forecasts


def score_saved_forecasts(record, forecasts, truth, as_of):
    if as_of.tzinfo is None:
        raise ValueError("Scoring time must include a timezone")
    reference = date.fromisoformat(record["reference_date"])
    created = datetime.fromisoformat(record["created_at_utc"])
    if created > as_of:
        raise ValueError("Archive claims an issuance time later than scoring time")
    result = []
    for r in forecasts:
        h = int(r["horizon"])
        target = reference + h * a.WEEK
        row = dict(reference_date=str(reference), location=r["location"], horizon=h,
                   target_end_date=str(target), value=float(r["value"]), observed="", error="",
                   outcome_status="pending", outcome_release_time="")
        observed = truth.get((r["location"], str(target)))
        if observed is not None and observed["status"] == "available" and observed["value"].strip():
            released = stamp(observed)
            if released <= created:
                raise ValueError("Outcome was already released when forecast was issued; not a prospective task")
            if released <= as_of:
                value = float(observed["value"])
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid observed case count")
                row.update(observed=value, error=row["value"] - value, outcome_status="available",
                           outcome_release_time=released.isoformat())
        result.append(row)
    return result


def metrics(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["outcome_status"] == "available":
            groups[(r["location"], int(r["horizon"]))].append(float(r["error"]))
    result = []
    for (loc, h), errors in sorted(groups.items()):
        mse = math.fsum(e * e for e in errors) / len(errors)
        result.append(dict(location=loc, horizon=h, n=len(errors),
                           mae=math.fsum(abs(e) for e in errors) / len(errors),
                           mse=mse, rmse=math.sqrt(mse), bias=math.fsum(errors) / len(errors)))
    return result


def evaluate(archive_root, truth_path, output):
    frozen_record, manifest, _ = model.read_frozen()
    if Path(output).exists():
        raise FileExistsError("Use a fresh evaluation output folder")
    packs = sorted(Path(archive_root).glob("*/record.json"))
    if not packs:
        raise ValueError("No issued forecasts exist; evaluation never generates retrospective forecasts")
    as_of = datetime.now(timezone.utc)
    truth, scored, sources = {}, [], {str(Path(truth_path)): model.sha256(truth_path)}
    for row in read_csv(truth_path):
        k = row["location"], row["target_end_date"]
        if k in truth:
            raise ValueError(f"Duplicate outcome: {k}")
        truth[k] = row
    for path in packs:
        record, forecasts = load_archived(path.parent, frozen_record, manifest)
        scored.extend(score_saved_forecasts(record, forecasts, truth, as_of))
        sources[str(path)] = model.sha256(path)
    if any(model.sha256(Path(path)) != digest for path, digest in sources.items()):
        raise ValueError("Evaluation input changed during scoring")
    output = Path(output)
    write_csv(output / "scored-and-pending.csv", scored)
    errors = metrics(scored)
    if errors:
        write_csv(output / "metrics.csv", errors)
    write_json(output / "summary.json", dict(as_of_utc=as_of.isoformat(), issued_rounds=len(packs),
        available=sum(r["outcome_status"] == "available" for r in scored),
        pending=sum(r["outcome_status"] != "available" for r in scored),
        frozen_model_sha256=manifest["frozen_model_sha256"], input_sha256=sources,
        forecasts_generated_during_evaluation=False, model_refitted_during_evaluation=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--reference-date", type=date.fromisoformat, required=True)
    p.add_argument("--archive-root", type=Path, default=ARCHIVES)
    p.add_argument("--hub-root", type=Path, default=data.DEFAULT_DATA_ROOT)
    e = sub.add_parser("evaluate")
    e.add_argument("--archive-root", type=Path, default=ARCHIVES)
    e.add_argument("--outcomes", type=Path, default=data.DEFAULT_DATA_ROOT / "target-data/time-series.csv")
    e.add_argument("--output-dir", type=Path, required=True)
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.reference_date, args.archive_root, args.hub_root))
    elif args.command == "evaluate":
        print(evaluate(args.archive_root, args.outcomes, args.output_dir))
    else:
        record, manifest, _ = model.read_frozen()
        print(json.dumps(dict(config=record["config"], features=len(record["feature_contract"]["names"]),
                              first_reference=record["first_prospective_reference"],
                              last_reference=record["last_prospective_reference"],
                              archived_rounds=len(list(ARCHIVES.glob("*/record.json"))),
                              frozen_model_sha256=manifest["frozen_model_sha256"],
                              future_outcomes_evaluated=False), indent=2))


if __name__ == "__main__":
    main()
