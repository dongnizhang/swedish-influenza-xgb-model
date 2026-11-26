import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import case_features as cases
import christmas_features as christmas
import calendar_context_features as context
import data_io
import model
import prospective
from io_utils import export, read_csv
from hub_inputs import hub_root


class FrozenModelTests(unittest.TestCase):
    def test_only_full22_settings_and_feature_contract(self):
        record, _, config = model.read_frozen()
        self.assertEqual(config.num_boost_round, 200)
        self.assertEqual(config.learning_rate, .05)
        self.assertEqual(config.seed, 123)
        self.assertEqual(len(model.FEATURE_NAMES), 22)
        self.assertEqual(record["feature_contract"], model.feature_contract())

    def test_tampering_with_config_or_source_is_rejected(self):
        record = json.loads(model.FROZEN_PATH.read_text())
        record["config"]["learning_rate"] = .1
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary) / "frozen.json"
            p.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                model.read_frozen(p)
        actual_sha = model.sha256
        with patch.object(model, "sha256", side_effect=lambda p: "modified" if Path(p).name == "case_features.py" else actual_sha(p)):
            with self.assertRaisesRegex(ValueError, "source changed"):
                model.read_frozen()

    def test_future_counts_do_not_change_forecasts(self):
        reference = date(2025, 10, 5)
        source = hub_root()
        rows, _ = data_io.round_input(reference, data_root=source)
        truth = read_csv(source / "retrospective-data/2025-2026/final-outcomes.csv")
        poisoned = rows + [dict(r, value="999999") for r in truth]
        before, audit = model.forecast_with_audit(rows, reference)
        after, second_audit = model.forecast_with_audit(poisoned, reference)
        self.assertEqual((before, audit), (after, second_audit))
        self.assertTrue(all(date.fromisoformat(r["latest_training_label"]) < reference for r in audit))

    def test_excluded_season_never_compresses_calendar_gaps(self):
        first = date(2019, 1, 6)
        rows = [dict(location=loc, target_end_date=str(first + i * cases.WEEK), status="available", value="10")
                for i in range(180) for loc in cases.LOCATIONS]
        series = cases.load_series(cases.exclude_covid_rows(rows), date(2022, 6, 12))
        self.assertIsNone(cases.recent_values(series, "SE", date(2021, 8, 1)))
        samples = cases.training_samples(series, date(2022, 6, 12), 3)
        self.assertTrue(samples)
        self.assertTrue(all(not(s.origin_end_date - 3 * cases.WEEK <= cases.EXCLUSION_END
                                and s.target_end_date >= cases.EXCLUSION_START) for s in samples))

    def test_calendar_timing_era_and_partial_week(self):
        self.assertEqual(context.proximity("SE", date(2025, 12, 14)), (2., 8.))
        self.assertEqual(context.proximity("SE", date(2025, 12, 28)), (0., 0.))
        self.assertEqual(christmas.week_fraction("SE", date(2025, 12, 28)), .6)
        self.assertEqual(context.era_features(date(2020, 3, 8)), (0., 0.))
        self.assertEqual(context.era_features(date(2020, 3, 15)), (1., 0.))
        self.assertEqual(context.era_features(date(2022, 7, 31)), (0., 1.))
        with self.assertRaises(ValueError):
            context.proximity("SE", date(2027, 12, 26))

    def test_exports_twelve_unique_hub_mean_tasks(self):
        values = [dict(location=loc, horizon=h, value=1.5) for loc in cases.LOCATIONS for h in cases.HORIZONS]
        exported = export(date(2025, 10, 5), values)
        self.assertEqual(len(exported), 12)
        self.assertTrue(all(r["output_type"] == "mean" and r["output_type_id"] == "" for r in exported))
        with self.assertRaises(ValueError):
            export(date(2025, 10, 5), values[:-1])

    def test_prospective_deadline_and_pending_outcomes(self):
        frozen, _, _ = model.read_frozen()
        prospective.validate_issue(date(2026, 11, 8), datetime(2026, 11, 6, tzinfo=timezone.utc), frozen)
        with self.assertRaises(ValueError):
            prospective.validate_issue(date(2026, 11, 8), datetime(2026, 11, 9, tzinfo=timezone.utc), frozen)
        record = dict(reference_date="2026-11-08", created_at_utc="2026-11-06T12:00:00+00:00")
        forecasts = [dict(location="SE", horizon="0", value="12")]
        truth = {("SE", "2026-11-08"): dict(status="available", value="10", official_release_time="2026-11-12T12:00:00Z")}
        before = prospective.score_saved_forecasts(record, forecasts, truth, datetime(2026, 11, 11, tzinfo=timezone.utc))
        self.assertEqual(prospective.metrics(before), [])
        after = prospective.score_saved_forecasts(record, forecasts, truth, datetime(2026, 11, 13, tzinfo=timezone.utc))
        self.assertEqual(prospective.metrics(after)[0]["mae"], 2.)

    def test_minimal_model_checkout_runs_with_external_hub_inputs(self):
        source = hub_root()
        rows, _ = data_io.round_input(date(2025, 10, 5), data_root=source)
        expected = model.forecast_model(rows, date(2025, 10, 5))
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "standalone"
            # Copy only runtime files: no bundled case data, archives, saved forecasts, or analysis outputs.
            paths = model.source_paths() + [model.HERE / name for name in (
                "config/frozen-model.json", "config/freeze-manifest.json", "data_io.py", "io_utils.py",
                "prospective.py", "run_forecast.py")]
            for path in paths:
                destination = copied / path.relative_to(model.HERE)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
            code = """from datetime import date
from pathlib import Path
import json, sys
import model, data_io
ref=date(2025,10,5)
rows,_=data_io.round_input(ref, data_root=Path(sys.argv[1]))
values=model.forecast_model(rows,ref)
assert len(values)==12 and values==json.loads(sys.argv[2])
print('Minimal checkout predictions match')
"""
            result = subprocess.run([sys.executable, "-B", "-c", code, str(source), json.dumps(expected)],
                                    cwd=copied, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
