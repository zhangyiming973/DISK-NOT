#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.train.train_field_fnogno import FIELD_MODEL_CHOICES, FieldTrainConfig, train_field_fnogno


DEFAULT_FEM_ROOT = "GE90HPTSTG1_1000/data/not_fem/ge90_pdf_axisym_boremean_all_geometry_jobs20"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train disk field NOT smoke baseline")
    parser.add_argument("--geometry-dir", default=f"{DEFAULT_FEM_ROOT}/geometry_npz")
    parser.add_argument("--field-dir", default=f"{DEFAULT_FEM_ROOT}/fe_field")
    parser.add_argument("--manifest-csv", default=f"{DEFAULT_FEM_ROOT}/manifest.csv")
    parser.add_argument("--condition-specs", default=f"{DEFAULT_FEM_ROOT}/conditions/conditions.csv")
    parser.add_argument("--split-dir", default="GE90HPTSTG1_1000/data/splits/fnogno_field_smoke")
    parser.add_argument("--run-dir", default="runs/fnogno_field_smoke")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260606)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-nq", type=int, default=2048)
    parser.add_argument("--eval-nq", type=int, default=4096)
    parser.add_argument("--train-hotspot-nq", type=int, default=0)
    parser.add_argument("--field-scaling", choices=["standard", "physics_norm"], default="standard")
    parser.add_argument("--sampling-policy", choices=["random", "hotspot_mixed"], default="random")
    parser.add_argument("--hotspot-fraction", type=float, default=0.25)
    parser.add_argument("--hotspot-top-fraction", type=float, default=0.10)
    parser.add_argument("--loss-weight-ur", type=float, default=1.0)
    parser.add_argument("--loss-weight-uz", type=float, default=0.5)
    parser.add_argument("--loss-weight-sigma-vm", type=float, default=2.0)
    parser.add_argument("--loss-weight-hotspot", type=float, default=0.0)
    parser.add_argument("--model", choices=FIELD_MODEL_CHOICES, default="fnogno")
    parser.add_argument("--backend", choices=["auto", "neuralop", "fallback"], default="auto")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--encoder-layers", type=int, default=4)
    parser.add_argument("--decoder-hidden-dim", type=int, default=128)
    parser.add_argument("--decoder-layers", type=int, default=3)
    parser.add_argument("--fno-hidden-channels", type=int, default=32)
    parser.add_argument("--fno-n-layers", type=int, default=3)
    parser.add_argument("--gno-radius", type=float, default=0.075)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--gino-latent-grid-size", type=int, default=32)
    parser.add_argument("--gino-in-radius", type=float, default=0.03)
    parser.add_argument("--gino-out-radius", type=float, default=0.03)
    parser.add_argument("--gino-hidden-channels", type=int, default=32)
    parser.add_argument("--gino-n-layers", type=int, default=4)
    parser.add_argument("--gino-n-modes", type=int, default=16)
    parser.add_argument("--gino-use-open3d", action="store_true")
    parser.add_argument("--gino-use-torch-scatter", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FieldTrainConfig(
        geometry_dir=args.geometry_dir,
        field_dir=args.field_dir,
        manifest_csv=args.manifest_csv,
        condition_specs_path=args.condition_specs,
        split_dir=args.split_dir,
        run_dir=args.run_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_fraction=args.val_fraction,
        seed=args.seed,
        device=args.device,
        train_nq=args.train_nq,
        eval_nq=args.eval_nq,
        train_hotspot_nq=args.train_hotspot_nq,
        field_scaling=args.field_scaling,
        sampling_policy=args.sampling_policy,
        hotspot_fraction=args.hotspot_fraction,
        hotspot_top_fraction=args.hotspot_top_fraction,
        loss_weight_ur=args.loss_weight_ur,
        loss_weight_uz=args.loss_weight_uz,
        loss_weight_sigma_vm=args.loss_weight_sigma_vm,
        loss_weight_hotspot=args.loss_weight_hotspot,
        model=args.model,
        backend=args.backend,
        hidden_channels=args.hidden_channels,
        encoder_layers=args.encoder_layers,
        decoder_hidden_dim=args.decoder_hidden_dim,
        decoder_layers=args.decoder_layers,
        fno_hidden_channels=args.fno_hidden_channels,
        fno_n_layers=args.fno_n_layers,
        gno_radius=args.gno_radius,
        dropout=args.dropout,
        gino_latent_grid_size=args.gino_latent_grid_size,
        gino_in_radius=args.gino_in_radius,
        gino_out_radius=args.gino_out_radius,
        gino_hidden_channels=args.gino_hidden_channels,
        gino_n_layers=args.gino_n_layers,
        gino_n_modes=args.gino_n_modes,
        gino_use_open3d=args.gino_use_open3d,
        gino_use_torch_scatter=args.gino_use_torch_scatter,
    )
    result = train_field_fnogno(config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
