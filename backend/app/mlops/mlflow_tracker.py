"""MLflow experiment tracking and model registry wrapper."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from loguru import logger

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None  # type: ignore
    MLFLOW_AVAILABLE = False


class MLflowTracker:
    """Tracks training runs, parameters, metrics, and models with MLflow."""

    def __init__(
        self,
        experiment_name: str = "PredictionEngine",
        tracking_uri: Optional[str] = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri or os.getenv(
            "MLFLOW_TRACKING_URI",
            f"sqlite:///{Path('mlflow.db').resolve().as_posix()}",
        )
        self.available = MLFLOW_AVAILABLE

        if self.available:
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)

    def log_training_run(
        self,
        run_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        model: Any = None,
        artifact_paths: Optional[List[str]] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Log a training run to MLflow and return run metadata."""
        if not self.available:
            logger.warning("MLflow not installed; returning dry-run metadata")
            return {
                "status": "skipped_mlflow_not_installed",
                "run_name": run_name,
                "params": params,
                "metrics": metrics,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        with mlflow.start_run(run_name=run_name) as run:
            if tags:
                mlflow.set_tags(tags)
            if params:
                mlflow.log_params(params)
            if metrics:
                mlflow.log_metrics(metrics)
            if model is not None:
                try:
                    mlflow.sklearn.log_model(model, artifact_path="model")
                except Exception as exc:
                    logger.warning(f"Could not log sklearn model to MLflow: {exc}")
            for path in artifact_paths or []:
                if Path(path).exists():
                    mlflow.log_artifact(path)

            return {
                "status": "logged",
                "run_id": run.info.run_id,
                "experiment_id": run.info.experiment_id,
                "run_name": run_name,
                "tracking_uri": self.tracking_uri,
            }

    def get_recent_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Fetch recent MLflow runs for the configured experiment."""
        if not self.available:
            return []

        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            return []

        runs_df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            max_results=limit,
            order_by=["start_time DESC"],
        )
        if runs_df.empty:
            return []

        records: List[Dict[str, Any]] = []
        for _, row in runs_df.iterrows():
            metrics = {
                k.replace("metrics.", ""): float(v)
                for k, v in row.items()
                if k.startswith("metrics.") and v == v
            }
            params = {
                k.replace("params.", ""): v
                for k, v in row.items()
                if k.startswith("params.") and v is not None
            }
            records.append(
                {
                    "run_id": row.get("run_id"),
                    "status": row.get("status"),
                    "start_time": str(row.get("start_time")),
                    "metrics": metrics,
                    "params": params,
                }
            )
        return records
