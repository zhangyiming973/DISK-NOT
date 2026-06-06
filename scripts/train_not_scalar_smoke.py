#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.train.train_scalar_not import ScalarTrainConfig, train_scalar_not


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train scalar disk NOT smoke baseline")
    parser.add_argument("--geometry-dir", default="GE90HPTSTG1_1000/data/processed/meridian_samples")
    parser.add_argument("--labels-csv", default="GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv")
    parser.add_argument("--condition-specs", default="GE90HPTSTG1_1000/data/processed/condition_specs.jsonl")
    parser.add_argument("--split-dir", default="GE90HPTSTG1_1000/data/splits/not_scalar_smoke")
    parser.add_argument("--run-dir", default="runs/not_scalar_smoke")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260606)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--mlp-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ScalarTrainConfig(
        geometry_dir=args.geometry_dir,
        labels_csv=args.labels_csv,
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
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        mlp_hidden_dim=args.mlp_hidden_dim,
        dropout=args.dropout,
    )
    result = train_scalar_not(config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

