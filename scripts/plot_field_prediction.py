#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import load_field_normalizer
from disk_not.train.train_field_fnogno import load_field_model_checkpoint, predict_field_model

DEFAULT_FEM_ROOT = "GE90HPTSTG1_1000/data/not_fem/ge90_pdf_axisym_boremean_all_geometry_jobs20"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot FEM field prediction maps for a trained field NOT checkpoint")
    parser.add_argument("--geometry-dir", default=f"{DEFAULT_FEM_ROOT}/geometry_npz")
    parser.add_argument("--field-dir", default=f"{DEFAULT_FEM_ROOT}/fe_field")
    parser.add_argument("--manifest-csv", default=f"{DEFAULT_FEM_ROOT}/manifest.csv")
    parser.add_argument("--condition-specs", default=f"{DEFAULT_FEM_ROOT}/conditions/conditions.csv")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--normalizer", required=True)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output-dir", default="runs/fnogno_field_smoke/figures")
    parser.add_argument("--backend", choices=["auto", "neuralop", "fallback"], default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--query-chunk-size", type=int, default=4096)
    return parser.parse_args()


def _move_value(value: object, device: torch.device) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    return value


def _move_batch(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {key: _move_value(value, device) for key, value in batch.items()}


def _to_numpy(value: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _plot_points(points: np.ndarray, values: np.ndarray, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=160)
    scatter = ax.scatter(points[:, 0], points[:, 1], c=values, s=5.0, cmap="viridis", linewidths=0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("r (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(title)
    fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    normalizer = load_field_normalizer(args.normalizer)

    sample_ids = [args.sample_id] if args.sample_id else None
    dataset = FieldDiskDataset(
        geometry_dir=args.geometry_dir,
        field_dir=args.field_dir,
        manifest_csv=args.manifest_csv,
        condition_specs_path=args.condition_specs,
        normalizer=normalizer,
        sample_ids=sample_ids,
        query_count=None,
        random_query_sampling=False,
    )
    index = 0 if args.sample_id else args.sample_index
    if index < 0 or index >= len(dataset):
        raise IndexError(f"sample index {index} is outside dataset length {len(dataset)}")

    item = dataset[index]
    sample_id = str(item["sample_id"])
    loader = DataLoader([item], batch_size=1, shuffle=False)
    batch = _move_batch(next(iter(loader)), device)

    model = load_field_model_checkpoint(args.checkpoint, device=device, backend=args.backend)
    if args.backend == "neuralop" and getattr(model, "backend", None) != "neuralop":
        raise RuntimeError("Requested backend='neuralop', but loaded model did not resolve to neuralop")

    with torch.no_grad():
        pred_norm = predict_field_model(model, batch, query_chunk_size=args.query_chunk_size)
    pred = normalizer.denormalize_field_prediction(
        {key: value.detach().cpu() for key, value in pred_norm.items()},
        condition=batch["condition_raw"].detach().cpu(),
    )
    true = {key: value.detach().cpu() for key, value in batch["field_target_raw"].items()}

    mask = _to_numpy(batch["query_mask"])[0] > 0
    points = _to_numpy(batch["query_points_raw"])[0][mask]
    sigma_true = _to_numpy(true["sigma_vm"])[0, mask, 0]
    sigma_pred = _to_numpy(pred["sigma_vm"])[0, mask, 0]
    u_true = np.sqrt(_to_numpy(true["u_r"])[0, mask, 0] ** 2 + _to_numpy(true["u_z"])[0, mask, 0] ** 2)
    u_pred = np.sqrt(_to_numpy(pred["u_r"])[0, mask, 0] ** 2 + _to_numpy(pred["u_z"])[0, mask, 0] ** 2)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = {
        "sigma_vm_true": sigma_true,
        "sigma_vm_pred": sigma_pred,
        "sigma_vm_error": np.abs(sigma_pred - sigma_true),
        "u_norm_true": u_true,
        "u_norm_pred": u_pred,
        "u_norm_error": np.abs(u_pred - u_true),
    }
    for name, values in plots.items():
        _plot_points(points, values, f"{sample_id} {name}", output_dir / f"{sample_id}_{name}.png")

    print(f"wrote {len(plots)} plots to {output_dir}")


if __name__ == "__main__":
    main()
