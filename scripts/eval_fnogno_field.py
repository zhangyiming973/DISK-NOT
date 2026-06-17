#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import load_field_normalizer
from disk_not.train.train_field_fnogno import FIELD_MODEL_CHOICES, evaluate_field_model, load_field_model_checkpoint

DEFAULT_FEM_ROOT = "GE90HPTSTG1_1000/data/not_fem/ge90_pdf_axisym_boremean_all_geometry_jobs20"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate disk field NOT baseline")
    parser.add_argument("--geometry-dir", default=f"{DEFAULT_FEM_ROOT}/geometry_npz")
    parser.add_argument("--field-dir", default=f"{DEFAULT_FEM_ROOT}/fe_field")
    parser.add_argument("--manifest-csv", default=f"{DEFAULT_FEM_ROOT}/manifest.csv")
    parser.add_argument("--condition-specs", default=f"{DEFAULT_FEM_ROOT}/conditions/conditions.csv")
    parser.add_argument("--checkpoint", default="runs/fnogno_field_smoke/best_model.pt")
    parser.add_argument("--normalizer", default="runs/fnogno_field_smoke/field_normalizer.json")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-nq", type=int, default=4096)
    parser.add_argument("--full-query", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--query-chunk-size", type=int, default=None)
    parser.add_argument("--model", choices=FIELD_MODEL_CHOICES, default=None)
    parser.add_argument("--backend", choices=["auto", "neuralop", "fallback"], default="auto")
    parser.add_argument("--loss-weight-ur", type=float, default=1.0)
    parser.add_argument("--loss-weight-uz", type=float, default=0.5)
    parser.add_argument("--loss-weight-sigma-vm", type=float, default=2.0)
    parser.add_argument("--loss-weight-hotspot", type=float, default=0.0)
    parser.add_argument("--hotspot-top-fraction", type=float, default=0.10)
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
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError("--max-samples must be positive when provided")
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = load_field_model_checkpoint(args.checkpoint, device=args.device, backend=args.backend, model=args.model)
    if args.backend == "neuralop" and getattr(model, "backend", None) != "neuralop":
        raise RuntimeError("Requested backend='neuralop', but loaded model did not resolve to neuralop")
    metrics = evaluate_field_model(
        model,
        loader,
        normalizer=normalizer,
        device=torch.device(args.device),
        max_samples=args.max_samples,
        query_chunk_size=args.query_chunk_size,
        loss_weights={
            "u_r": args.loss_weight_ur,
            "u_z": args.loss_weight_uz,
            "sigma_vm": args.loss_weight_sigma_vm,
            "hotspot": args.loss_weight_hotspot,
        },
        hotspot_top_fraction=args.hotspot_top_fraction,
    )
    metrics["backend"] = getattr(model, "backend", args.backend)
    metrics["model"] = args.model or "checkpoint"
    metrics["field_scaling"] = normalizer.field_scaling
    metrics["full_query"] = bool(args.full_query)
    metrics["eval_nq"] = float(args.eval_nq)
    metrics["query_chunk_size"] = float(args.query_chunk_size) if args.query_chunk_size is not None else 0.0
    metrics["peak_gpu_memory"] = float(torch.cuda.max_memory_allocated(torch.device(args.device)) / (1024.0 * 1024.0)) if torch.device(args.device).type == "cuda" else 0.0
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
