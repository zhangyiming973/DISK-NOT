from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.gnot.gnot_adapter import DiskGNOTAdapter
from disk_not.gnot.gnot_config import DiskGNOTConfig
from disk_not.gnot.gnot_dataset import DiskGNOTNPZDataset, collate_gnot_mio_batch
from disk_not.train.train_gnot import run_gnot_smoke_epochs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a one-step official GNOT smoke train on exported disk MIO data")
    parser.add_argument("--gnot-data-dir", default="runs/gnot_mio_smoke")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--external-gnot-dir", default="external/GNOT")
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--n-hidden", type=int, default=16)
    parser.add_argument("--n-layers", type=int, default=1)
    parser.add_argument("--n-experts", type=int, default=1)
    parser.add_argument("--mlp-layers", type=int, default=1)
    return parser.parse_args()


def _resolve_device(device: str) -> torch.device:
    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return requested


def main() -> None:
    args = parse_args()
    device = _resolve_device(args.device)
    dataset = DiskGNOTNPZDataset(args.gnot_data_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_gnot_mio_batch)
    batch = next(iter(loader))
    branch_sizes = tuple(int(branch.shape[-1]) for branch in batch["input_funcs"])
    model = DiskGNOTAdapter(
        DiskGNOTConfig(
            external_repo_path=args.external_gnot_dir,
            use_official=True,
            x_dim=int(batch["x"].shape[-1]),
            theta_dim=int(batch["theta"].shape[-1]),
            branch_sizes=branch_sizes,
            output_dim=int(batch["y"].shape[-1]),
            n_hidden=args.n_hidden,
            n_layers=args.n_layers,
            n_experts=args.n_experts,
            mlp_layers=args.mlp_layers,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    result = run_gnot_smoke_epochs(model, loader, optimizer, epochs=args.epochs, device=device)
    result.update(
        {
            "requested_device": args.device,
            "resolved_device": str(device),
            "backend": model.backend,
            "batch_size": int(args.batch_size),
            "num_samples_available": len(dataset),
            "metrics_fields": sorted(result["metrics"].keys()),
        }
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
