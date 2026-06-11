#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


SUMMARY_FIELDS: list[str] = [
    "run_dir",
    "backend",
    "field_scaling",
    "sampling_policy",
    "train_nq",
    "eval_nq",
    "loss_weight_ur",
    "loss_weight_uz",
    "loss_weight_sigma_vm",
    "loss_weight_hotspot",
    "best_epoch",
    "train_loss_first",
    "train_loss_last",
    "val_loss_first",
    "val_loss_last",
    "weighted_rel_l2_u_r",
    "weighted_rel_l2_u_z",
    "weighted_rel_l2_sigma_vm",
    "max_vm_relative_error",
    "max_u_relative_error",
    "hotspot_topk_recall_sigma_vm",
    "hotspot_location_error",
    "false_safe_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize FNOGNO field ablation runs")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_history(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return float(value)
    return float(default)


def _best_history_row(history: list[dict[str, str]]) -> dict[str, str]:
    if not history:
        return {}
    return min(history, key=lambda row: _float(row, "val_loss_total", "val_loss", default=float("inf")))


def _summarize_run(run_dir: Path) -> dict[str, Any]:
    config = _read_json(run_dir / "config.json")
    normalizer = _read_json(run_dir / "field_normalizer.json")
    metrics = _read_json(run_dir / "metrics_eval.json") or _read_json(run_dir / "metrics_val.json")
    history = _read_history(run_dir / "train_history.csv")
    first = history[0] if history else {}
    last = history[-1] if history else {}
    best = _best_history_row(history)
    loss_weights = config.get("loss_weights", {})

    return {
        "run_dir": str(run_dir),
        "backend": config.get("resolved_backend", metrics.get("backend", config.get("backend", ""))),
        "field_scaling": config.get("field_scaling", normalizer.get("field_scaling", "standard")),
        "sampling_policy": config.get("sampling_policy", "random"),
        "train_nq": config.get("train_nq", ""),
        "eval_nq": config.get("eval_nq", metrics.get("eval_nq", "")),
        "loss_weight_ur": config.get("loss_weight_ur", loss_weights.get("u_r", "")),
        "loss_weight_uz": config.get("loss_weight_uz", loss_weights.get("u_z", "")),
        "loss_weight_sigma_vm": config.get("loss_weight_sigma_vm", loss_weights.get("sigma_vm", "")),
        "loss_weight_hotspot": config.get("loss_weight_hotspot", loss_weights.get("hotspot", "")),
        "best_epoch": _float(best, "epoch", default=0.0),
        "train_loss_first": _float(first, "train_loss_total", "train_loss", default=0.0),
        "train_loss_last": _float(last, "train_loss_total", "train_loss", default=0.0),
        "val_loss_first": _float(first, "val_loss_total", "val_loss", default=0.0),
        "val_loss_last": _float(last, "val_loss_total", "val_loss", default=0.0),
        "weighted_rel_l2_u_r": metrics.get("weighted_rel_l2_u_r", ""),
        "weighted_rel_l2_u_z": metrics.get("weighted_rel_l2_u_z", ""),
        "weighted_rel_l2_sigma_vm": metrics.get("weighted_rel_l2_sigma_vm", ""),
        "max_vm_relative_error": metrics.get("max_vm_relative_error", ""),
        "max_u_relative_error": metrics.get("max_u_relative_error", ""),
        "hotspot_topk_recall_sigma_vm": metrics.get("hotspot_topk_recall_sigma_vm", ""),
        "hotspot_location_error": metrics.get("hotspot_location_error", ""),
        "false_safe_rate": metrics.get("false_safe_rate", ""),
    }


def main() -> None:
    args = parse_args()
    rows = [_summarize_run(Path(run_dir)) for run_dir in args.run_dirs]
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=SUMMARY_FIELDS)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
