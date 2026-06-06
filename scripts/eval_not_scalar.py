#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.data.normalizer import load_scalar_normalizer
from disk_not.data.scalar_dataset import ScalarDiskDataset
from disk_not.train.train_scalar_not import evaluate_scalar_model, load_model_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate scalar disk NOT baseline")
    parser.add_argument("--geometry-dir", default="GE90HPTSTG1_1000/data/processed/meridian_samples")
    parser.add_argument("--labels-csv", default="GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv")
    parser.add_argument("--condition-specs", default="GE90HPTSTG1_1000/data/processed/condition_specs.jsonl")
    parser.add_argument("--checkpoint", default="runs/not_scalar_smoke/best_model.pt")
    parser.add_argument("--normalizer", default="runs/not_scalar_smoke/normalizer.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-json", default="runs/not_scalar_smoke/metrics_eval.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    normalizer = load_scalar_normalizer(args.normalizer)
    dataset = ScalarDiskDataset(
        geometry_dir=args.geometry_dir,
        labels_csv=args.labels_csv,
        condition_specs_path=args.condition_specs,
        normalizer=normalizer,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = load_model_checkpoint(args.checkpoint, device=args.device)
    metrics = evaluate_scalar_model(model, loader, device=torch.device(args.device))
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

