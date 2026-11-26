import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_io
import model
import prospective
import run_forecast
from case_features import HORIZONS, LOCATIONS
from hub_inputs import hub_root
from io_utils import export, read_csv, write_csv


class AutomationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.hub = self.root / "hub"
        self.archive_root = self.root / "archives"
        self.now = datetime(2026, 11, 26, 12, tzinfo=timezone.utc)

    def cases(self, week="2026-11-22", release="2026-11-26T10:00:00Z"):
        return [dict(location=loc, target_end_date=week, value=str(value), status="available",
                     official_release_time=release)
                for loc, value in zip(LOCATIONS, (110, 8, 15))]

    def write_live(self, rows):
        write_csv(self.hub / "target-data/time-series.csv", rows)

    def archived_round(self):
        reference = date(2026, 11, 29)
        self.prepare_live_hub()
        with self.fixed_clock():
            prospective.prepare(reference, archive_root=self.archive_root, data_root=self.hub)
        return reference, self.root / "model-output/zhang-xgb" / f"{reference}-zhang-xgb.csv"

    def test_latest_round_waits_for_all_locations_and_ignores_unreleased_cases(self):
        self.write_live(self.cases() + self.cases("2026-11-29", "2026-12-03T10:00:00Z"))
        self.assertEqual(run_forecast.resolve_reference(self.hub, as_of=self.now), date(2026, 11, 29))
        self.write_live(self.cases("2026-11-15") + self.cases()[:2])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            run_forecast.resolve_reference(self.hub, as_of=self.now)

    def test_empty_invalid_and_non_sunday_inputs_fail(self):
        rows = self.cases()
        rows[0]["value"] = "nan"
        self.write_live(rows)
        with self.assertRaisesRegex(ValueError, "finite"):
            run_forecast.resolve_reference(self.hub, as_of=self.now)
        self.write_live([dict(r, status="pending") for r in self.cases()])
        with self.assertRaisesRegex(ValueError, "No published"):
            run_forecast.resolve_reference(self.hub, as_of=self.now)
        with self.assertRaisesRegex(ValueError, "Sunday"):
            run_forecast.resolve_reference(self.hub, date(2026, 11, 26))

    def test_retries_export_exact_archived_bytes_without_fitting_or_overwriting(self):
        reference, output = self.archived_round()
        archive = self.archive_root / str(reference)
        record_before = (archive / "record.json").read_bytes()
        with patch.object(prospective, "prepare", side_effect=AssertionError("Must not refit")):
            run_forecast.run_forecast(reference, self.hub, output, self.archive_root)
            modified = output.stat().st_mtime_ns
            run_forecast.run_forecast(reference, self.hub, output, self.archive_root)
        self.assertEqual(output.read_bytes(), (archive / "forecast.csv").read_bytes())
        self.assertEqual(output.stat().st_mtime_ns, modified)
        self.assertEqual((archive / "record.json").read_bytes(), record_before)

    def test_modified_archive_or_existing_conflicting_output_is_rejected(self):
        reference, output = self.archived_round()
        output.parent.mkdir(parents=True)
        output.write_text("existing forecast\n")
        with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
            run_forecast.run_forecast(reference, self.hub, output, self.archive_root)
        self.assertEqual(output.read_text(), "existing forecast\n")
        saved = self.archive_root / str(reference) / "forecast.csv"
        saved.write_text(saved.read_text() + "tampered\n")
        with self.assertRaisesRegex(ValueError, "Archived file changed"):
            run_forecast.run_forecast(reference, self.hub, output, self.archive_root)

    def prepare_live_hub(self):
        source = hub_root()
        history = Path("retrospective-data/2025-2026")
        for relative in (history / "rounds/2026-05-17.csv", history / "final-outcomes.csv"):
            destination = self.hub / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, destination)
        # Synthetic live observations keep the test independent of the hub's current release week.
        self.write_live([row for week in ("2026-11-01", "2026-11-08", "2026-11-15", "2026-11-22")
                         for row in self.cases(week=week)])

    def fixed_clock(self):
        class TestClock(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 11, 26, 12, tzinfo=timezone.utc).astimezone(tz)
        return patch.object(prospective, "datetime", TestClock)

    def test_new_round_uses_external_hub_inputs_and_archives_them_when_requested(self):
        self.prepare_live_hub()
        reference = date(2026, 11, 29)
        output = self.root / "model-output/zhang-xgb" / f"{reference}-zhang-xgb.csv"
        # A fixed test clock keeps this synthetic issuance test reproducible after the season.
        with self.fixed_clock():
            run_forecast.run_forecast(reference, self.hub, output, self.archive_root)
        archive = self.archive_root / str(reference)
        snapshot = read_csv(archive / "input-snapshot.csv")
        self.assertEqual({r["location"] for r in snapshot if r["target_end_date"] == "2026-11-22"}, set(LOCATIONS))
        self.assertEqual(len(read_csv(output)), 12)
        record = json.loads((archive / "record.json").read_text())
        self.assertEqual(record["data_cutoff"], "2026-11-22")
        self.assertEqual(record["created_at_utc"], self.now.isoformat())
        self.assertTrue(all(Path(p).is_relative_to(self.hub.resolve()) for p in record["input_source_sha256"]))
        frozen, manifest, _ = model.read_frozen()
        prospective.load_archived(archive, frozen, manifest)

    def test_default_generation_retains_only_the_forecast_csv(self):
        self.prepare_live_hub()
        before = {p.relative_to(self.hub) for p in self.hub.rglob("*") if p.is_file()}
        reference = date(2026, 11, 29)
        output = self.hub / "model-output/zhang-xgb" / f"{reference}-zhang-xgb.csv"
        # Place temporary generation records inside the test root so cleanup is observable.
        with self.fixed_clock(), patch.object(
                run_forecast, "TemporaryDirectory",
                side_effect=lambda **kwargs: tempfile.TemporaryDirectory(dir=self.root, **kwargs)):
            run_forecast.run_forecast(reference, self.hub, output)
        after = {p.relative_to(self.hub) for p in self.hub.rglob("*") if p.is_file()}
        self.assertEqual(after - before, {output.relative_to(self.hub)})
        self.assertEqual(len(read_csv(output)), 12)
        self.assertEqual(list(self.root.iterdir()), [self.hub])
        self.assertFalse(self.archive_root.exists())
        with self.fixed_clock(), self.assertRaises(FileExistsError):
            run_forecast.run_forecast(reference, self.hub, output)

    def test_late_new_forecast_is_rejected_without_creating_output(self):
        reference = date(2026, 11, 22)
        output = self.root / "model-output/zhang-xgb" / f"{reference}-zhang-xgb.csv"
        with patch.object(prospective, "datetime") as clock:
            clock.now.return_value = self.now
            clock.combine.side_effect = datetime.combine
            clock.fromisoformat.side_effect = datetime.fromisoformat
            with self.assertRaisesRegex(ValueError, "deadline"):
                run_forecast.run_forecast(reference, self.hub, output, self.archive_root)
        self.assertFalse(output.exists())
        self.assertFalse(self.archive_root.exists())

    def test_output_without_archive_is_never_replaced(self):
        reference = date(2026, 11, 29)
        output = self.root / "model-output/zhang-xgb" / f"{reference}-zhang-xgb.csv"
        output.parent.mkdir(parents=True)
        output.write_text("existing forecast\n")
        with self.assertRaisesRegex(FileExistsError, "without its issuance archive"):
            run_forecast.run_forecast(reference, self.hub, output, self.archive_root)
        self.assertFalse(self.archive_root.exists())

    def test_cli_runs_from_outside_model_repository_without_writing(self):
        result = subprocess.run(
            [sys.executable, "-B", str(model.HERE / "run_forecast.py"), "2026-11-29",
             "--hub-root", str(self.hub), "--print-reference-date"],
            cwd=self.root, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "2026-11-29")
        self.assertEqual(list(self.root.iterdir()), [])


class HubWorkflowRetryTests(unittest.TestCase):
    """Exercise the template's actual retry shell against a local Git remote."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.hub = self.root / "hub"
        self.hub.mkdir()
        self.repository = "dongnizhang/swedish_forecasting_hub"
        self.branch = "automation/zhang-xgb-2026-11-22"
        self.output = Path("model-output/zhang-xgb/2026-11-22-zhang-xgb.csv")
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Workflow Test")
        self.git("config", "user.email", "workflow@example.invalid")
        (self.hub / "README.md").write_text("Test hub\n")
        self.git("add", "README.md")
        self.git("commit", "-m", "Initial test hub")
        subprocess.run(["git", "init", "--bare", str(self.root / "origin.git")],
                       check=True, capture_output=True, text=True)
        self.git("remote", "add", "origin", str(self.root / "origin.git"))
        self.git("push", "origin", "main")
        workflow = yaml.load((model.HERE / "automation/run-zhang-xgb.yml").read_text(), Loader=yaml.BaseLoader)
        steps = workflow["jobs"]["forecast"]["steps"]
        self.script = next(step["run"] for step in steps if step.get("id") == "state")
        self.generate_script = next(step["run"] for step in steps if step.get("name") == "Generate and validate forecast")
        self.commits_script = next(step["run"] for step in steps if step.get("id") == "provenance")
        self.submit_script = next(step["run"] for step in steps if step.get("name") == "Commit forecast CSV and open pull request")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.hub, check=True, capture_output=True, text=True)

    def write_forecast(self):
        values = [dict(location=location, horizon=horizon, value=1.5)
                  for location in LOCATIONS for horizon in HORIZONS]
        write_csv(self.hub / self.output, export(date(2026, 11, 22), values))

    def run_state(self, pr_state=""):
        env = dict(os.environ, OUTPUT=str(self.output), BRANCH=self.branch,
                   GITHUB_OUTPUT=str(self.root / "outputs"), GITHUB_ENV=str(self.root / "env"),
                   GITHUB_REPOSITORY=self.repository, MOCK_PR_STATE=pr_state,
                   GH_ARGS=str(self.root / "gh-list-args"))
        # Stub only the GitHub API call. All fetch, switch, and branch checks use real Git.
        script = 'gh() { printf "%s\\n" "$@" > "$GH_ARGS"; printf "%s\\n" "$MOCK_PR_STATE"; }\n' + self.script
        return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", script],
                              cwd=self.hub, env=env, capture_output=True, text=True)

    def run_submission(self, hub_commit="3" * 40):
        env = dict(os.environ, OUTPUT=str(self.output), REFERENCE_DATE="2026-11-22", BRANCH=self.branch,
                   HUB_DATA_COMMIT=hub_commit, RUNNER_TEMP=str(self.root),
                   GITHUB_OUTPUT=str(self.root / "commits"), TEST_PYTHON=sys.executable,
                   GITHUB_REPOSITORY=self.repository, GITHUB_SERVER_URL="https://github.com",
                   GH_ARGS=str(self.root / "gh-create-args"))
        python = 'python() { "$TEST_PYTHON" "$@"; }\n'
        result = subprocess.run(["bash", "-e", "-o", "pipefail", "-c", python + self.commits_script],
                                cwd=self.hub, env=env, capture_output=True, text=True)
        if result.returncode:
            return result
        # Pass step outputs to the submission step as GitHub Actions does.
        commits = dict(line.split("=", 1) for line in (self.root / "commits").read_text().splitlines())
        env.update(MODEL_COMMIT=commits["model_commit"], HUB_DATA_COMMIT=commits["hub_commit"])
        # Stub PR creation; commit, version lookup, and push use the actual template and local Git.
        gh = 'gh() { printf "%s\\n" "$@" > "$GH_ARGS"; }\n'
        return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", python + gh + self.submit_script],
                              cwd=self.hub, env=env, capture_output=True, text=True)

    def test_existing_main_output_or_open_pr_stops_without_branch_creation(self):
        result = self.run_state("OPEN")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exists=true", (self.root / "outputs").read_text())
        args = (self.root / "gh-list-args").read_text().splitlines()
        self.assertEqual(args[:4], ["pr", "list", "--repo", self.repository])
        self.assertEqual(self.git("branch", "--show-current").stdout.strip(), "main")
        (self.hub / self.output).parent.mkdir(parents=True)
        (self.hub / self.output).write_text("Already submitted\n")
        result = self.run_state()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already on main", result.stdout)

    def test_pushed_branch_without_pr_reuses_original_csv_and_commit_details(self):
        self.git("switch", "-c", self.branch)
        self.write_forecast()
        self.git("add", str(self.output))
        self.git("commit", "-m", "Save forecast before interrupted PR creation", "-m",
                 f"Model-commit: {'1' * 40}\nHub-data-commit: {'2' * 40}")
        self.git("push", "origin", self.branch)
        original = self.git("rev-parse", "HEAD").stdout.strip()
        self.git("switch", "main")
        # A fresh Actions checkout has only main as a local branch.
        self.git("branch", "-D", self.branch)
        result = self.run_state()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exists=false", (self.root / "outputs").read_text())
        self.assertEqual(self.git("rev-parse", "HEAD").stdout.strip(), original)
        saved = (self.hub / self.output).read_bytes()
        env = dict(os.environ, OUTPUT=str(self.output), REFERENCE_DATE="2026-11-22")
        # Existing CSVs must bypass model execution on recovery; validators are checked separately.
        stubs = 'python() { return 99; }\nvalidate-model-metadata() { :; }\nvalidate-forecast-submission() { :; }\n'
        result = subprocess.run(["bash", "-e", "-o", "pipefail", "-c", stubs + self.generate_script],
                                cwd=self.hub, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_submission()
        self.assertEqual(result.returncode, 0, result.stderr)
        body = (self.root / "zhang-xgb-pr.md").read_text()
        self.assertIn(f"swedish-influenza-xgb-model/commit/{'1' * 40}", body)
        self.assertIn(f"https://github.com/{self.repository}/commit/{'2' * 40}", body)
        self.assertNotIn("philipgerlee/", body)
        self.assertNotIn("3" * 40, body)
        self.assertEqual(self.git("rev-parse", "HEAD").stdout.strip(), original)
        self.assertEqual((self.hub / self.output).read_bytes(), saved)
        self.assertEqual(self.git("status", "--porcelain").stdout, "")

    def test_weekly_commit_contains_only_the_forecast_csv(self):
        self.git("switch", "-c", self.branch)
        self.write_forecast()
        external = self.hub / "external-model/zhang-xgb"
        external.mkdir(parents=True)
        self.git("-C", str(external), "init", "-b", "main")
        self.git("-C", str(external), "-c", "user.name=Workflow Test", "-c", "user.email=workflow@example.invalid",
                 "commit", "--allow-empty", "-m", "Frozen model")
        model_commit = self.git("-C", str(external), "rev-parse", "HEAD").stdout.strip()
        result = self.run_submission(hub_commit="2" * 40)
        self.assertEqual(result.returncode, 0, result.stderr)
        changed = self.git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").stdout.splitlines()
        self.assertEqual(changed, [str(self.output)])
        self.assertEqual(self.git("log", "-1", "--format=%(trailers:key=Model-commit,valueonly)").stdout.strip(), model_commit)
        self.assertEqual(self.git("log", "-1", "--format=%(trailers:key=Hub-data-commit,valueonly)").stdout.strip(), "2" * 40)
        self.assertIn(model_commit, (self.root / "zhang-xgb-pr.md").read_text())
        args = (self.root / "gh-create-args").read_text().splitlines()
        self.assertEqual(args[:4], ["pr", "create", "--repo", self.repository])

    def test_recovered_csv_without_original_commit_details_is_rejected(self):
        self.git("switch", "-c", self.branch)
        self.write_forecast()
        self.git("add", str(self.output))
        self.git("commit", "-m", "Forecast missing model and data versions")
        original = self.git("rev-parse", "HEAD").stdout.strip()
        result = self.run_submission()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing or invalid original model/input commit", result.stdout + result.stderr)
        self.assertEqual(self.git("rev-parse", "HEAD").stdout.strip(), original)
        self.assertFalse((self.root / "zhang-xgb-pr.md").exists())

    def test_closed_pr_stops_for_operator_review(self):
        result = self.run_state("CLOSED")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("inspect it before retrying", result.stdout)
        self.assertEqual(self.git("branch", "--show-current").stdout.strip(), "main")


if __name__ == "__main__":
    unittest.main()
