"""Unit tests for MLOps tracking, drift monitoring, and pipeline artifacts."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.mlops.mlflow_tracker import MLflowTracker
from app.mlops.monitoring import DriftMonitor


class TestMLOpsInfrastructure(unittest.TestCase):
    def test_mlflow_tracker_logs_or_skips_gracefully(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tracker = MLflowTracker(
                experiment_name="test-exp",
                tracking_uri=f"sqlite:///{(Path(tmp) / 'mlflow.db').as_posix()}",
            )
            res = tracker.log_training_run(
                run_name="unit-test-run",
                params={"n_estimators": 10},
                metrics={"accuracy": 0.75},
            )
            self.assertIn(res["status"], {"logged", "skipped_mlflow_not_installed"})

    def test_drift_monitor_detects_shift(self) -> None:
        rng = np.random.default_rng(0)
        ref = pd.DataFrame({"odds_home": rng.normal(2.0, 0.2, 100)})
        cur = pd.DataFrame({"odds_home": rng.normal(5.0, 0.2, 100)})

        with tempfile.TemporaryDirectory() as tmp:
            monitor = DriftMonitor(reports_dir=tmp)
            result = monitor.run_drift_report(ref, cur, report_name="test_drift")
            self.assertEqual(result["status"], "completed")
            self.assertTrue(result["dataset_drift"])
            self.assertIn("odds_home", result["drifted_columns"])
            self.assertIsNotNone(monitor.get_latest_report("test_drift"))

    def test_infra_files_exist(self) -> None:
        expected = [
            REPO_ROOT / "dvc.yaml",
            REPO_ROOT / ".dvc" / "config",
            REPO_ROOT / "docker-compose.yml",
            REPO_ROOT / "backend" / "Dockerfile",
            REPO_ROOT / ".github" / "workflows" / "mlops-ci-cd.yml",
        ]
        for path in expected:
            self.assertTrue(path.exists(), f"Missing expected MLOps file: {path}")


if __name__ == "__main__":
    unittest.main()
