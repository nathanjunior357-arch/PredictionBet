"""MLOps training pipeline script (scikit-learn + MLflow + Evidently)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.mlops.mlflow_tracker import MLflowTracker
from app.mlops.monitoring import DriftMonitor


def load_training_dataframe() -> pd.DataFrame:
    """Load dataset from local SQLite if available, else generate synthetic baseline."""
    db_candidates = [
        BACKEND_DIR / "data" / "bet261_prediction.db",
        BACKEND_DIR / "data" / "bet261.db",
    ]
    for db_path in db_candidates:
        if db_path.exists():
            import sqlite3
            try:
                conn = sqlite3.connect(db_path)
                df = pd.read_sql_query(
                    "SELECT odds_home, odds_draw, odds_away, result FROM matches WHERE is_completed = 1 AND result IS NOT NULL",
                    conn,
                )
                conn.close()
                df = df.dropna()
                if len(df) >= 50:
                    return df
            except Exception:
                pass

    rng = np.random.default_rng(42)
    n = 300
    odds_home = rng.uniform(1.4, 4.0, n)
    odds_draw = rng.uniform(2.8, 4.2, n)
    odds_away = rng.uniform(1.5, 5.0, n)
    result = np.where(odds_home < odds_away, "H", np.where(odds_away < odds_home, "A", "D"))
    return pd.DataFrame(
        {
            "odds_home": odds_home,
            "odds_draw": odds_draw,
            "odds_away": odds_away,
            "result": result,
        }
    )


def main() -> None:
    df = load_training_dataframe()
    features = ["odds_home", "odds_draw", "odds_away"]
    X = df[features]
    y = df["result"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    params = {"n_estimators": 100, "max_depth": 6, "random_state": 42}
    clf = RandomForestClassifier(**params)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1_weighted": float(f1_score(y_test, preds, average="weighted")),
        "train_rows": float(len(X_train)),
        "test_rows": float(len(X_test)),
    }

    artifacts_dir = BACKEND_DIR / "models" / "mlops"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "model.pkl"
    joblib.dump(clf, model_path)

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    tracker = MLflowTracker()
    run_info = tracker.log_training_run(
        run_name="rf-baseline",
        params=params,
        metrics=metrics,
        model=clf,
        artifact_paths=[str(metrics_path)],
        tags={"framework": "scikit-learn", "pipeline": "dvc"},
    )

    monitor = DriftMonitor(reports_dir=BACKEND_DIR / "reports")
    drift_summary = monitor.run_drift_report(X_train, X_test)

    print("Training complete:", json.dumps({"metrics": metrics, "mlflow": run_info, "drift": drift_summary}, indent=2))


if __name__ == "__main__":
    main()
