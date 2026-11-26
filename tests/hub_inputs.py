"""Locate external case inputs without requiring datasets in the model repository."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def hub_root():
    configured = os.environ.get("ZHANG_XGB_HUB_ROOT")
    candidates = [Path(configured).expanduser()] if configured else [ROOT / ".hub", ROOT / "data/hub"]
    for candidate in candidates:
        if ((candidate / "retrospective-data/2025-2026/rounds/2026-05-17.csv").is_file()
                and (candidate / "target-data/time-series.csv").is_file()):
            return candidate.resolve()
    raise FileNotFoundError(
        "Tests need a hub checkout. Set ZHANG_XGB_HUB_ROOT to its root, "
        "or clone philipgerlee/swedish_forecasting_hub into .hub."
    )
