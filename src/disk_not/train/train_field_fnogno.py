from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import FieldNormalizer, fit_field_normalizer
from disk_not.data.split_builder import build_or_load_random_split
from disk_not.eval.field_metrics import field_metrics
from disk_not.losses.field_loss import field_mse_loss
from disk_not.models.field_fnogno import FieldFNOGNOConfig, build_field_fnogno


@dataclass(frozen=True)
class FieldTrainConfig:
    geometry_dir: str | None
    field_dir: str | None
    manifest_csv: str | None
    condition_specs_path: str | None
    split_dir: str
    run_dir: str
    epochs: int = 1
    batch_size: int = 2
    lr: float = 1.0e-3
    weight_decay: float = 0.0
    val_fraction: float = 0.2
    seed: int = 20260606
    device: str = "cpu"
    train_nq: int = 2048
    eval_nq: int = 4096
    backend: str = "auto"
    hidden_channels: int = 32
    encoder_layers: int = 4
    decoder_hidden_dim: int = 128
    decoder_layers: int = 3
    fno_hidden_channels: int = 32
    fno_n_layers: int = 3
    gno_radius: float = 0.075
    dropout: float = 0.0


def _move_value(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    return value


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: _move_value(value, device) for key, value in batch.items()}


def train_field_one_step(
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
        query_points=batch["query_points"],
        query_mask=batch["query_mask"],
    )
    loss = field_mse_loss(pred, batch["field_target"], query_mask=batch["query_mask"], point_weight=batch["point_weight"])
    loss.backward()
    optimizer.step()
    return loss.detach()


def evaluate_field_model(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: FieldNormalizer,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    dev = torch.device(device)
    model.eval()
    losses: list[float] = []
    metric_rows: list[dict[str, float]] = []
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, dev)
            pred_norm = model(
                geometry_grid=batch["geometry_grid"],
                condition=batch["condition"],
                query_points=batch["query_points"],
                query_mask=batch["query_mask"],
            )
            loss = field_mse_loss(
                pred_norm,
                batch["field_target"],
                query_mask=batch["query_mask"],
                point_weight=batch["point_weight"],
            )
            losses.append(float(loss.detach().cpu()))
            pred_raw = normalizer.denormalize_field_prediction({key: value.detach().cpu() for key, value in pred_norm.items()})
            target_raw = {key: value.detach().cpu() for key, value in batch["field_target_raw"].items()}
            metric_rows.append(
                field_metrics(
                    pred_raw,
                    target_raw,
                    query_mask=batch["query_mask"].detach().cpu(),
                    point_weight=batch["point_weight"].detach().cpu(),
                    condition_raw=batch["condition_raw"].detach().cpu(),
                    query_points=batch["query_points_raw"].detach().cpu(),
                )
            )
    if not metric_rows:
        raise ValueError("Cannot evaluate on an empty loader")
    count_keys = {"false_safe_count", "unsafe_count"}
    keys = metric_rows[0].keys()
    metrics = {}
    for key in keys:
        if key in count_keys:
            metrics[key] = float(sum(row[key] for row in metric_rows))
        elif key == "false_safe_rate":
            continue
        else:
            metrics[key] = float(sum(row[key] for row in metric_rows) / len(metric_rows))
    unsafe_count = metrics.get("unsafe_count", 0.0)
    false_safe_count = metrics.get("false_safe_count", 0.0)
    metrics["false_safe_rate"] = float(false_safe_count / unsafe_count if unsafe_count > 0 else 0.0)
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


def _make_dataset(config: FieldTrainConfig, normalizer: FieldNormalizer | None, sample_ids: list[str] | None, query_count: int, random_sampling: bool) -> FieldDiskDataset:
    return FieldDiskDataset(
        geometry_dir=config.geometry_dir,
        field_dir=config.field_dir,
        manifest_csv=config.manifest_csv,
        condition_specs_path=config.condition_specs_path,
        normalizer=normalizer,
        sample_ids=sample_ids,
        query_count=query_count,
        random_query_sampling=random_sampling,
        seed=config.seed,
    )


def train_field_fnogno(config: FieldTrainConfig) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    base_dataset = _make_dataset(config, normalizer=None, sample_ids=None, query_count=config.train_nq, random_sampling=False)
    sample_ids = [record.sample_id for record in base_dataset.records]
    train_ids, val_ids = build_or_load_random_split(
        sample_ids,
        split_dir=config.split_dir,
        val_fraction=config.val_fraction,
        seed=config.seed,
    )
    train_indices = [idx for idx, record in enumerate(base_dataset.records) if record.sample_id in set(train_ids)]
    normalizer = fit_field_normalizer(base_dataset, train_indices)
    normalizer_path = run_dir / "field_normalizer.json"
    normalizer.save(normalizer_path)

    train_dataset = _make_dataset(config, normalizer=normalizer, sample_ids=train_ids, query_count=config.train_nq, random_sampling=True)
    val_dataset = _make_dataset(config, normalizer=normalizer, sample_ids=val_ids, query_count=config.eval_nq, random_sampling=False)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    first_item = train_dataset[0]
    model_config = FieldFNOGNOConfig(
        in_channels=int(first_item["geometry_grid"].shape[0]),
        condition_dim=int(first_item["condition"].shape[0]),
        backend=config.backend,
        fno_hidden_channels=config.fno_hidden_channels,
        fno_n_layers=config.fno_n_layers,
        gno_radius=config.gno_radius,
        fallback_hidden_channels=config.hidden_channels,
        fallback_encoder_layers=config.encoder_layers,
        fallback_decoder_hidden_dim=config.decoder_hidden_dim,
        fallback_decoder_layers=config.decoder_layers,
        dropout=config.dropout,
    )
    model = build_field_fnogno(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    config_payload = asdict(config)
    config_payload["model_config"] = model_config.to_dict()
    config_payload["resolved_backend"] = getattr(model, "backend", config.backend)
    config_payload["normalizer_path"] = str(normalizer_path)
    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_path = run_dir / "best_model.pt"
    for epoch in range(1, config.epochs + 1):
        train_losses: list[float] = []
        for batch in train_loader:
            loss = train_field_one_step(model, batch, optimizer, device=device)
            train_losses.append(float(loss.cpu()))
        val_metrics = evaluate_field_model(model, val_loader, normalizer=normalizer, device=device)
        row = {
            "epoch": float(epoch),
            "train_loss": float(sum(train_losses) / max(len(train_losses), 1)),
            "val_loss": float(val_metrics["loss"]),
            "val_weighted_rel_l2_u_r": float(val_metrics["weighted_rel_l2_u_r"]),
            "val_weighted_rel_l2_u_z": float(val_metrics["weighted_rel_l2_u_z"]),
            "val_weighted_rel_l2_sigma_vm": float(val_metrics["weighted_rel_l2_sigma_vm"]),
            "val_false_safe_rate": float(val_metrics["false_safe_rate"]),
        }
        history.append(row)
        if val_metrics["loss"] < best_val:
            best_val = float(val_metrics["loss"])
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config.to_dict(),
                    "resolved_backend": getattr(model, "backend", config.backend),
                    "normalizer_path": str(normalizer_path),
                    "target_keys": ["u_r", "u_z", "sigma_vm"],
                },
                best_path,
            )

    _write_history(run_dir / "train_history.csv", history)
    final_metrics = evaluate_field_model(model, val_loader, normalizer=normalizer, device=device)
    (run_dir / "metrics_val.json").write_text(json.dumps(final_metrics, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "normalizer_path": str(normalizer_path),
        "best_model_path": str(best_path),
        "resolved_backend": getattr(model, "backend", config.backend),
        "metrics_val": final_metrics,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
    }


def load_field_model_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> torch.nn.Module:
    checkpoint = torch.load(Path(path), map_location=torch.device(device), weights_only=True)
    model = build_field_fnogno(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(torch.device(device))
    model.eval()
    return model
