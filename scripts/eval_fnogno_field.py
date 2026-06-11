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

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import load_field_normalizer
from disk_not.train.train_field_fnogno import evaluate_field_model, load_field_model_checkpoint

DEFAULT_FEM_ROOT = "GE90HPTSTG1_1000/data/not_fem/ge90_pdf_axisym_boremean_all_geometry_jobs20"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FNOGNO/FNOGNO-style disk field NOT baseline")
    parser.add_argument("--geometry-dir", default=f"{DEFAULT_FEM_ROOT}/geometry_npz")
    parser.add_argument("--field-dir", default=f"{DEFAULT_FEM_ROOT}/fe_field")
    parser.add_argument("--manifest-csv", default=f"{DEFAULT_FEM_ROOT}/manifest.csv")
    parser.add_argument("--condition-specs", default=f"{DEFAULT_FEM_ROOT}/conditions/conditions.csv")
    parser.add_argument("--checkpoint", default="runs/fnogno_field_smoke/best_model.pt")
    parser.add_argument("--normalizer", default="runs/fnogno_field_smoke/field_normalizer.json")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-nq", type=int, default=4096)
    parser.add_argument("--full-query", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-json", default="runs/fnogno_field_smoke/metrics_eval.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    normalizer = load_field_normalizer(args.normalizer)
    dataset = FieldDiskDataset(
        geometry_dir=args.geometry_dir,
        field_dir=args.field_dir,
        manifest_csv=args.manifest_csv,
        condition_specs_path=args.condition_specs,
        normalizer=normalizer,
        query_count=None if args.full_query else args.eval_nq,
        random_query_sampling=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = load_field_model_checkpoint(args.checkpoint, device=args.device)
    metrics = evaluate_field_model(model, loader, normalizer=normalizer, device=torch.device(args.device))
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
