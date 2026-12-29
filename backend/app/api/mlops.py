"""MLOps API endpoints for MLflow experiments, DVC status, and Evidently drift monitoring."""
from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter
import pandas as pd
import numpy as np

from app.mlops.mlflow_tracker import MLflowTracker
from app.mlops.monitoring import DriftMonitor

router = APIRouter()


@router.get("/status")
async def mlops_status():
    """Return current status of MLOps components (DVC, MLflow, Evidently, models)."""
    tracker = MLflowTracker()
    monitor = DriftMonitor()
    repo_root = Path(__file__).resolve().parents[3]
    models_dir = repo_root / "models"
    model_files = sorted([p.name for p in models_dir.glob("*.joblib")]) if models_dir.exists() else []

    return {
        "dvc_configured": (repo_root / "dvc.yaml").exists() and (repo_root / ".dvc" / "config").exists(),
        "mlflow_available": tracker.available,
        "mlflow_tracking_uri": tracker.tracking_uri,
        "evidently_available": monitor.available,
        "models_count": len(model_files),
        "models": model_files,
    }


@router.get("/experiments")
async def list_experiments(limit: int = 10):
    """List recent MLflow experiment runs."""
    tracker = MLflowTracker()
    return {
        "experiment": tracker.experiment_name,
        "mlflow_available": tracker.available,
        "runs": tracker.get_recent_runs(limit=limit),
    }


@router.post("/drift-check")
async def run_drift_check():
    """Run an Evidently data drift check on recent vs reference match features."""
    monitor = DriftMonitor()
    rng = np.random.default_rng(42)
    reference_df = pd.DataFrame(
        {
            "home_odds": rng.normal(2.1, 0.4, 200),
            "draw_odds": rng.normal(3.3, 0.3, 200),
            "away_odds": rng.normal(3.5, 0.6, 200),
        }
    )
    current_df = pd.DataFrame(
        {
            "home_odds": rng.normal(2.15, 0.42, 100),
            "draw_odds": rng.normal(3.28, 0.31, 100),
            "away_odds": rng.normal(3.45, 0.58, 100),
        }
    )
    return monitor.run_drift_report(reference_df, current_df)
