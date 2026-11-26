"""Plot the model's annual sine/cosine features with calendar-season shading.

Run from the repository root:
    python scripts/plot_seasonal_features.py --year 2026

Season labels use fixed calendar months: winter December-February, spring
March-May, summer June-August, and autumn September-November.
"""

from __future__ import annotations

import argparse
import calendar
import os
from datetime import date, timedelta
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/zhang-xgb-seasonal-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/zhang-xgb-seasonal-font-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def seasonal_features(year):
    """Use the same day-of-year phase as case_features.make_features."""
    days_in_year = 366 if calendar.isleap(year) else 365
    dates = [date(year, 1, 1) + timedelta(days=i) for i in range(days_in_year)]
    day_of_year = np.arange(1, days_in_year + 1)
    phase = 2 * np.pi * (day_of_year - 1) / days_in_year
    return dates, np.sin(phase), np.cos(phase)


def plot_year(year, output_dir):
    dates, sine, cosine = seasonal_features(year)
    seasons = [
        (date(year, 1, 1), date(year, 3, 1), "Winter", "#DCEAF7"),
        (date(year, 3, 1), date(year, 6, 1), "Spring", "#E3F0DD"),
        (date(year, 6, 1), date(year, 9, 1), "Summer", "#FFF0C7"),
        (date(year, 9, 1), date(year, 12, 1), "Autumn", "#F6E2D5"),
        (date(year, 12, 1), date(year + 1, 1, 1), "Winter", "#DCEAF7"),
    ]
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(13, 5.6), layout="constrained")
        for start, end, label, color in seasons:
            ax.axvspan(start, end, facecolor=color, alpha=0.65, zorder=0)
            ax.text(start + (end - start) / 2, 1.13, label,
                    ha="center", va="center", color="#444444")

        ax.plot(dates, sine, color="#2166AC", linewidth=2.2, label="Annual sine")
        ax.plot(dates, cosine, color="#B54A2C", linewidth=2.2,
                linestyle="--", label="Annual cosine")
        sundays = [i for i, day in enumerate(dates) if day.weekday() == 6]
        ax.scatter([dates[i] for i in sundays], sine[sundays], color="#2166AC", s=13, zorder=3)
        ax.scatter([dates[i] for i in sundays], cosine[sundays], color="#B54A2C", s=13, zorder=3)

        ax.axhline(0, color="#777777", linewidth=0.8, zorder=1)
        ax.set_xlim(dates[0], dates[-1])
        ax.set_ylim(-1.12, 1.28)
        ax.set_xticks([date(year, month, 1) for month in range(1, 13)],
                      [calendar.month_abbr[month] for month in range(1, 13)])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xlabel("Target date")
        ax.set_ylabel("Feature value")
        ax.grid(axis="y", color="#FFFFFF", linewidth=0.8)
        ax.set_axisbelow(True)
        fig.suptitle(f"Annual seasonal sine and cosine: {year}", fontsize=16)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                  frameon=False, borderaxespad=0)
        fig.supxlabel("Lines show daily values; dots mark Sundays. Seasons use fixed calendar months.", fontsize=10)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = [output_dir / f"annual-seasonal-features-{year}.{suffix}" for suffix in ("png", "svg")]
        for path in paths:
            fig.savefig(path, dpi=180)
        plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results/seasonal-features")
    args = parser.parse_args()
    if not 1 <= args.year <= 9998:
        parser.error("--year must be between 1 and 9998")
    for path in plot_year(args.year, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
