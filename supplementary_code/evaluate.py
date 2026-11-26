"""Evaluate the sole model's saved 2025/26 forecasts; never refit or tune."""

import argparse
import math
import os
from collections import defaultdict
from datetime import date
from pathlib import Path

import data_io
import model
from case_features import LOCATIONS, HORIZONS, WEEK
from io_utils import read_csv, write_csv, write_json


def evaluate(submission, output, data_root=data_io.DEFAULT_DATA_ROOT, make_plots=True):
    model.read_frozen()
    submission, output = Path(submission), Path(output)
    forecast_dir = submission / "model-output" / model.MODEL_ID
    if not forecast_dir.is_dir():
        forecast_dir = submission
    history, manifest = data_io.historical_manifest(data_root)
    truth = {(r["location"], r["target_end_date"]): float(r["value"]) for r in read_csv(history / "final-outcomes.csv")
             if r["status"] == "available" and r["value"].strip()}
    predictions = []
    for item in manifest:
        ref = date.fromisoformat(item["reference_date"])
        path = forecast_dir / f"{ref}-{model.MODEL_ID}.csv"
        seen = set()
        for r in read_csv(path):
            loc, h, value = r["location"], int(r["horizon"]), float(r["value"])
            if ((loc, h) in seen or r["reference_date"] != str(ref)
                    or r["target"] != "weekly incident influenza cases" or r["output_type"] != "mean"
                    or r["output_type_id"] or not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid saved forecast in {path}")
            seen.add((loc, h))
            target = str(ref + h * WEEK)
            observed = truth[(loc, target)]
            predictions.append(dict(model=model.MODEL_ID, reference_date=str(ref), data_cutoff=str(ref - WEEK),
                                    target_end_date=target, location=loc, horizon=h, value=value,
                                    observed=observed, error=value - observed))
        if seen != {(loc, h) for loc in LOCATIONS for h in HORIZONS}:
            raise ValueError("Every round requires exactly twelve unique tasks")
    groups = defaultdict(list)
    for row in predictions:
        groups[(row["location"], row["horizon"])].append(row["error"])
    metrics = []
    for (loc, h), errors in sorted(groups.items()):
        if len(errors) != 33:
            raise ValueError("Expected 33 scores per location/horizon")
        mse = math.fsum(e * e for e in errors) / 33
        metrics.append(dict(location=loc, horizon=h, n=33, mae=math.fsum(abs(e) for e in errors) / 33,
                            mse=mse, rmse=math.sqrt(mse), bias=math.fsum(errors) / 33))
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "metrics.csv", metrics)
    write_json(output / "summary.json", dict(forecasts=396, rounds=33, model=model.MODEL_ID,
        model_refitted_during_evaluation=False, interpretation="Already-examined retrospective development season, not prospective evidence",
        outcomes_sha256=model.sha256(history / "final-outcomes.csv")))
    if make_plots:
        plot(predictions, truth, output)
    return metrics


def plot(predictions, truth, output):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/zhang-xgb-matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/zhang-xgb-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    for loc, name in (("SE", "Sweden"), ("SE-M", "Skåne"), ("SE-O", "Västra Götaland")):
        observed = sorted((date.fromisoformat(d), value) for (l, d), value in truth.items() if l == loc)
        maximum = max([v for _, v in observed] + [r["value"] for r in predictions if r["location"] == loc] + [1.])
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
        for h, ax in enumerate(axes.flat):
            selected = sorted([r for r in predictions if r["location"] == loc and r["horizon"] == h],
                              key=lambda r: r["target_end_date"])
            mae = math.fsum(abs(r["error"]) for r in selected) / 33
            ax.plot([d for d, _ in observed], [v for _, v in observed], color="#20262c", lw=2, label="Observed")
            ax.plot([date.fromisoformat(r["target_end_date"]) for r in selected], [r["value"] for r in selected],
                    color="#d55e00", lw=1.7, label="zhang-xgb model")
            ax.set_title(f"H{h}: {h+1} week{'s' if h else ''} after last input | MAE {mae:.1f}", fontsize=10)
            ax.set_ylim(0, maximum * 1.08)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            ax.set_ylabel("Cases / week")
        fig.suptitle(f"{name}: zhang-xgb model, retrospective 2025/26", fontsize=15, y=.98)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .946), ncol=2, frameon=False)
        fig.text(.5, .025, "Same 33 official rounds; forecasts aligned to target weeks.\n"
                 "zhang-xgb model; 200 trees, learning rate 0.05, seed 123. Retrospective development evaluation.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .075, 1, .90))
        for ext in ("png", "svg"):
            fig.savefig(Path(output) / f"curves-{loc}.{ext}", dpi=145, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, default=model.HERE / "submission",
                        help="Forecast CSV directory or Hub submission root")
    parser.add_argument("--output-dir", type=Path, default=model.HERE / "results/retrospective-2025-2026")
    parser.add_argument("--hub-root", type=Path, default=data_io.DEFAULT_DATA_ROOT)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    evaluate(args.submission, args.output_dir, args.hub_root, not args.no_plots)
    print(f"Scored 396 saved forecasts; wrote {args.output_dir}")


if __name__ == "__main__":
    main()
