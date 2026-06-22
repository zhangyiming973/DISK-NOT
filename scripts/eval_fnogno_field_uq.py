#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.eval.ood import ConditionOODScorer
from disk_not.eval.uq import (
    active_learning_rows,
    conformal_upper_quantile,
    ensemble_field_statistics,
    field_scalar_uq,
    interval_coverage,
    uq_safety_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate lightweight UQ gates for FNOGNO field predictions")
    parser.add_argument("--toy-fixture", action="store_true", help="Run a deterministic toy UQ fixture and export CSV/JSON")
    parser.add_argument("--output-json", default="runs/fnogno_field_uq/metrics_uq.json")
    parser.add_argument("--output-csv", default="runs/fnogno_field_uq/active_learning.csv")
    parser.add_argument("--coverage", type=float, default=0.90)
    return parser.parse_args()


def _write_rows_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output.write_text("", encoding="utf-8")
        return
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _toy_fixture(coverage: float) -> tuple[dict[str, object], list[dict[str, object]]]:
    predictions = [
        {
            "u_r": np.zeros((2, 3, 1), dtype=np.float64),
            "u_z": np.zeros((2, 3, 1), dtype=np.float64),
            "sigma_vm": np.array([[[42.0], [45.0], [40.0]], [[45.0], [46.0], [44.0]]]),
        },
        {
            "u_r": np.zeros((2, 3, 1), dtype=np.float64),
            "u_z": np.zeros((2, 3, 1), dtype=np.float64),
            "sigma_vm": np.array([[[48.0], [50.0], [41.0]], [[54.0], [56.0], [43.0]]]),
        },
    ]
    query_mask = np.ones((2, 3), dtype=np.float64)
    stats = ensemble_field_statistics(predictions, query_mask=query_mask)
    sigma_allow = np.array([100.0, 100.0])
    safety_factor = np.array([2.0, 2.0])
    scalar = field_scalar_uq(stats, sigma_allow=sigma_allow, safety_factor=safety_factor, query_mask=query_mask)
    true_max = np.array([60.0, 40.0])
    calibration_true = np.array([55.0, 61.0, 46.0])
    calibration_pred = np.array([50.0, 55.0, 45.0])
    q_hat_upper = conformal_upper_quantile(y_true=calibration_true, y_pred=calibration_pred, coverage=coverage)
    upper = scalar["max_sigma_vm_mean"] + q_hat_upper
    safety = uq_safety_metrics(
        true_max_sigma_vm=true_max,
        pred_max_sigma_vm_mean=scalar["max_sigma_vm_mean"],
        pred_max_sigma_vm_upper=upper,
        allowable_eff=scalar["allowable_eff"],
    )
    intervals = {}
    for level in (0.80, 0.90, 0.95):
        q_level = conformal_upper_quantile(y_true=calibration_true, y_pred=calibration_pred, coverage=level)
        intervals[level] = interval_coverage(
            y_true=true_max,
            lower=scalar["max_sigma_vm_mean"] - q_level,
            upper=scalar["max_sigma_vm_mean"] + q_level,
        )
    ood = ConditionOODScorer.fit(np.array([[100.0, 200.0], [110.0, 210.0], [90.0, 190.0]]))
    condition_scores = ood.score(np.array([[105.0, 205.0], [160.0, 260.0]]))
    ood_flags = ood.flag(np.array([[105.0, 205.0], [160.0, 260.0]]))
    rows = active_learning_rows(
        sample_ids=["toy_unsafe", "toy_safe"],
        geometry_ids=["toy_geom", "toy_geom"],
        condition_ids=["toy_cond_0", "toy_cond_1"],
        max_sigma_vm_mean=scalar["max_sigma_vm_mean"],
        max_sigma_vm_std=scalar["max_sigma_vm_std"],
        max_sigma_vm_upper=upper,
        allowable_eff=scalar["allowable_eff"],
        condition_ood_score=condition_scores,
        ood_flag=ood_flags,
    )
    metrics: dict[str, object] = {
        "mode": "toy_fixture",
        "coverage_target": float(coverage),
        "q_hat_upper": float(q_hat_upper),
        "coverage": float(intervals[0.90]["coverage"]),
        "coverage_80": float(intervals[0.80]["coverage"]),
        "coverage_90": float(intervals[0.90]["coverage"]),
        "coverage_95": float(intervals[0.95]["coverage"]),
        "mean_interval_width": float(intervals[0.90]["mean_interval_width"]),
        "normalized_interval_width": float(intervals[0.90]["normalized_interval_width"]),
        **safety,
        "row_count": float(len(rows)),
    }
    return metrics, rows


def main() -> None:
    args = parse_args()
    if not args.toy_fixture:
        raise ValueError("Only --toy-fixture is implemented in this lightweight CLI; use eval modules for custom pipelines")
    metrics, rows = _toy_fixture(args.coverage)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    _write_rows_csv(args.output_csv, rows)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
