"""Data and model drift monitoring powered by Evidently AI."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    EVIDENTLY_AVAILABLE = True
except Exception:
    Report = None  # type: ignore
    DataDriftPreset = None  # type: ignore
    EVIDENTLY_AVAILABLE = False


class DriftMonitor:
    """Computes data drift reports using Evidently AI (with statistical fallback)."""

    def __init__(self, reports_dir: str | Path = "reports") -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.available = EVIDENTLY_AVAILABLE

    def run_drift_report(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        report_name: str = "evidently_drift_report",
    ) -> Dict[str, Any]:
        """Run drift detection between reference and current datasets."""
        if reference_df.empty or current_df.empty:
            return {
                "status": "skipped",
                "reason": "Reference or current dataframe is empty",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        common_cols = [c for c in reference_df.columns if c in current_df.columns]
        ref = reference_df[common_cols].copy()
        cur = current_df[common_cols].copy()

        if self.available:
            return self._run_evidently(ref, cur, report_name)
        return self._run_fallback(ref, cur, report_name)

    def _run_evidently(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        report_name: str,
    ) -> Dict[str, Any]:
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df, current_data=current_df)

        html_path = self.reports_dir / f"{report_name}.html"
        json_path = self.reports_dir / f"{report_name}.json"
        report.save_html(str(html_path))

        raw = report.as_dict()
        drift_result = self._extract_evidently_summary(raw)
        drift_result["engine"] = "evidently"
        drift_result["html_report"] = str(html_path)
        drift_result["timestamp"] = datetime.now(timezone.utc).isoformat()

        json_path.write_text(json.dumps(drift_result, indent=2), encoding="utf-8")
        return drift_result

    @staticmethod
    def _extract_evidently_summary(raw: Dict[str, Any]) -> Dict[str, Any]:
        metrics = raw.get("metrics", [])
        for m in metrics:
            result = m.get("result", {})
            if "dataset_drift" in result:
                drift_by_cols = result.get("drift_by_columns", {})
                drifted = [
                    col
                    for col, info in drift_by_cols.items()
                    if isinstance(info, dict) and info.get("drift_detected")
                ]
                return {
                    "status": "completed",
                    "dataset_drift": bool(result.get("dataset_drift", False)),
                    "share_of_drifted_columns": float(
                        result.get("share_of_drifted_columns", 0.0)
                    ),
                    "number_of_columns": int(result.get("number_of_columns", 0)),
                    "drifted_columns": drifted,
                }
        return {
            "status": "completed",
            "dataset_drift": False,
            "share_of_drifted_columns": 0.0,
            "number_of_columns": 0,
            "drifted_columns": [],
        }

    def _run_fallback(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        report_name: str,
    ) -> Dict[str, Any]:
        logger.warning("Evidently not installed; using statistical drift fallback")
        numeric_cols: List[str] = list(
            reference_df.select_dtypes(include=[np.number]).columns
        )
        drifted_columns: List[str] = []
        for col in numeric_cols:
            ref_vals = reference_df[col].dropna()
            cur_vals = current_df[col].dropna()
            if len(ref_vals) < 2 or len(cur_vals) < 2:
                continue
            ref_std = float(ref_vals.std()) or 1e-6
            z_shift = abs(float(cur_vals.mean()) - float(ref_vals.mean())) / ref_std
            if z_shift > 2.0:
                drifted_columns.append(col)

        n_cols = len(numeric_cols)
        share = (len(drifted_columns) / n_cols) if n_cols else 0.0
        summary = {
            "status": "completed",
            "engine": "statistical_fallback",
            "dataset_drift": share >= 0.5 and len(drifted_columns) > 0,
            "share_of_drifted_columns": round(share, 4),
            "number_of_columns": n_cols,
            "drifted_columns": drifted_columns,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        json_path = self.reports_dir / f"{report_name}.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def get_latest_report(self, report_name: str = "evidently_drift_report") -> Optional[Dict[str, Any]]:
        json_path = self.reports_dir / f"{report_name}.json"
        if not json_path.exists():
            return None
        return json.loads(json_path.read_text(encoding="utf-8"))
