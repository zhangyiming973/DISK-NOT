from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from disk_not.data.normalizer import ScalarNormalizer, fit_scalar_normalizer
from disk_not.data.scalar_dataset import ScalarDiskDataset
from disk_not.data.split_builder import build_or_load_random_split
from disk_not.eval.scalar_metrics import scalar_metrics
from disk_not.losses.scalar_loss import scalar_mse_loss, scalar_prediction_tensor
from disk_not.models.scalar_cnn import ScalarCnnConfig, build_scalar_not


@dataclass(frozen=True)
class ScalarTrainConfig:
    geometry_dir: str
    labels_csv: str
    condition_specs_path: str | None
    split_dir: str
    run_dir: str
    epochs: int = 20
    batch_size: int = 16
    lr: float = 1.0e-3
    weight_decay: float = 0.0
    val_fraction: float = 0.2
    seed: int = 20260606
    device: str = "cpu"
    hidden_channels: int = 32
    num_blocks: int = 4
    mlp_hidden_dim: int = 128
    dropout: float = 0.0


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def train_one_step(
    model: torch.nn.Module,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    dev = torch.device(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch = _move_batch(batch, dev)
    pred = model(
        geometry_grid=batch["geometry_grid"],
        condition=batch["condition"],
        query_points=None,
    )
    loss = scalar_mse_loss(pred, batch["scalar_target"])
    loss.backward()
    optimizer.step()
    return loss.detach()


def evaluate_scalar_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    dev = torch.device(device)
    model.eval()
    losses: list[float] = []
    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, dev)
            pred = model(
                geometry_grid=batch["geometry_grid"],
                condition=batch["condition"],
                query_points=None,
            )
            loss = scalar_mse_loss(pred, batch["scalar_target"])
            losses.append(float(loss.detach().cpu()))
            preds.append(scalar_prediction_tensor(pred).detach().cpu())
            targets.append(batch["scalar_target"].detach().cpu())
    if not preds:
        raise ValueError("Cannot evaluate on an empty loader")
    metrics = scalar_metrics(torch.cat(preds, dim=0), torch.cat(targets, dim=0))
    metrics["loss"] = float(sum(losses) / max(len(losses), 1))
    return metrics


def _write_history(path: Path, history: list[dict[str, float]]) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train_scalar_not(config: ScalarTrainConfig) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    base_dataset = ScalarDiskDataset(
        geometry_dir=config.geometry_dir,
        labels_csv=config.labels_csv,
        condition_specs_path=config.condition_specs_path,
        normalizer=None,
    )
    sample_ids = [label.sample_id for label in base_dataset.labels]
    train_ids, val_ids = build_or_load_random_split(
        sample_ids,
        split_dir=config.split_dir,
        val_fraction=config.val_fraction,
        seed=config.seed,
    )
    train_indices = [idx for idx, label in enumerate(base_dataset.labels) if label.sample_id in set(train_ids)]
    normalizer = fit_scalar_normalizer(base_dataset, train_indices)
    normalizer_path = run_dir / "normalizer.json"
    normalizer.save(normalizer_path)

    train_dataset = ScalarDiskDataset(
        geometry_dir=config.geometry_dir,
        labels_csv=config.labels_csv,
        condition_specs_path=config.condition_specs_path,
        normalizer=normalizer,
        sample_ids=train_ids,
    )
    val_dataset = ScalarDiskDataset(
        geometry_dir=config.geometry_dir,
        labels_csv=config.labels_csv,
        condition_specs_path=config.condition_specs_path,
        normalizer=normalizer,
        sample_ids=val_ids,
    )
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    first_item = train_dataset[0]
    model_config = ScalarCnnConfig(
        in_channels=int(first_item["geometry_grid"].shape[0]),
        condition_dim=int(first_item["condition"].shape[0]),
        hidden_channels=config.hidden_channels,
        num_blocks=config.num_blocks,
        mlp_hidden_dim=config.mlp_hidden_dim,
        dropout=config.dropout,
    )
    model = build_scalar_not(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    config_payload = asdict(config)
    config_payload["model_config"] = model_config.to_dict()
    config_payload["normalizer_path"] = str(normalizer_path)
    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_path = run_dir / "best_model.pt"
    for epoch in range(1, config.epochs + 1):
        train_losses: list[float] = []
        for batch in train_loader:
            loss = train_one_step(model, batch, optimizer, device=device)
            train_losses.append(float(loss.cpu()))
        val_metrics = evaluate_scalar_model(model, val_loader, device=device)
        row = {
            "epoch": float(epoch),
            "train_loss": float(sum(train_losses) / max(len(train_losses), 1)),
            "val_loss": float(val_metrics["loss"]),
            "val_mass_relative_mae": float(val_metrics["mass_relative_mae"]),
            "val_max_vm_relative_mae": float(val_metrics["max_vm_relative_mae"]),
            "val_max_u_relative_mae": float(val_metrics["max_u_relative_mae"]),
            "val_false_safe_rate": float(val_metrics["false_safe_rate"]),
        }
        history.append(row)
        if val_metrics["loss"] < best_val:
            best_val = float(val_metrics["loss"])
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config.to_dict(),
                    "normalizer_path": str(normalizer_path),
                    "target_keys": ["log_mass", "max_vm_norm", "max_u_norm"],
                },
                best_path,
            )

    _write_history(run_dir / "train_history.csv", history)
    final_metrics = evaluate_scalar_model(model, val_loader, device=device)
    (run_dir / "metrics_val.json").write_text(json.dumps(final_metrics, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "normalizer_path": str(normalizer_path),
        "best_model_path": str(best_path),
        "metrics_val": final_metrics,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
    }


def load_model_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> torch.nn.Module:
    checkpoint = torch.load(Path(path), map_location=torch.device(device), weights_only=True)
    model = build_scalar_not(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(torch.device(device))
    model.eval()
    return model
