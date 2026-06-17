from __future__ import annotations

import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from disk_not.eval.field_metrics import field_metrics
from disk_not.losses.field_loss import FieldLossWeights, field_loss_components

FIELD_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")


def _move_value(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_value(item, device) for item in value)
    if isinstance(value, list):
        return [_move_value(item, device) for item in value]
    return value


def move_gnot_batch(batch: dict[str, Any], device: torch.device | str) -> dict[str, Any]:
    dev = torch.device(device)
    return {key: _move_value(value, dev) for key, value in batch.items()}


def split_gnot_target(y: torch.Tensor) -> dict[str, torch.Tensor]:
    if y.shape[-1] != len(FIELD_KEYS):
        raise ValueError(f"GNOT target must have {len(FIELD_KEYS)} channels, got {tuple(y.shape)}")
    return {key: y[..., i : i + 1] for i, key in enumerate(FIELD_KEYS)}


def train_gnot_one_step(
    model: torch.nn.Module,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device | str = "cpu",
    loss_weights: FieldLossWeights | dict[str, float] | None = None,
    hotspot_top_fraction: float = 0.05,
) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch = move_gnot_batch(batch, dev)
    pred = model.forward_mio_batch(batch)
    target = split_gnot_target(batch["y"])
    components = field_loss_components(
        pred,
        target,
        query_mask=batch.get("query_mask"),
        point_weight=batch.get("query_mask"),
        loss_weights=loss_weights,
        hotspot_top_fraction=hotspot_top_fraction,
    )
    components["loss_total"].backward()
    optimizer.step()
    return {key: value.detach() for key, value in components.items()}


def evaluate_gnot_smoke_batch(
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    dev = torch.device(device)
    model.eval()
    with torch.no_grad():
        batch = move_gnot_batch(batch, dev)
        pred = model.forward_mio_batch(batch)
        target = split_gnot_target(batch["y"])
        metrics = field_metrics(
            pred,
            target,
            query_mask=batch.get("query_mask"),
            point_weight=batch.get("query_mask"),
            condition_raw=None,
            query_points=batch.get("x"),
        )
    metrics["metrics_space"] = "normalized_gnot_mio"
    metrics["false_safe_rate_note"] = "condition_raw unavailable in exported normalized MIO batch; value is not a physical safety metric"
    return metrics


def peak_gpu_memory_mb(device: torch.device | str) -> float:
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))


def reset_peak_gpu_memory(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def timed_one_step_smoke(
    model: torch.nn.Module,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    reset_peak_gpu_memory(device)
    start = time.perf_counter()
    loss_row = train_gnot_one_step(model, batch, optimizer, device=device)
    elapsed = time.perf_counter() - start
    metrics = evaluate_gnot_smoke_batch(model, batch, device=device)
    return {
        "loss": {key: float(value.detach().cpu()) for key, value in loss_row.items()},
        "metrics": metrics,
        "epoch_time_sec": float(elapsed),
        "peak_gpu_memory": peak_gpu_memory_mb(device),
    }


def run_gnot_smoke_epochs(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int = 1,
    device: torch.device | str = "cpu",
    loss_weights: FieldLossWeights | dict[str, float] | None = None,
) -> dict[str, Any]:
    if int(epochs) <= 0:
        raise ValueError("epochs must be positive")
    reset_peak_gpu_memory(device)
    history: list[dict[str, float]] = []
    last_batch: dict[str, Any] | None = None
    for epoch in range(1, int(epochs) + 1):
        start = time.perf_counter()
        rows: list[dict[str, float]] = []
        for batch in loader:
            last_batch = batch
            loss_row = train_gnot_one_step(model, batch, optimizer, device=device, loss_weights=loss_weights)
            rows.append({key: float(value.detach().cpu()) for key, value in loss_row.items()})
        if not rows:
            raise ValueError("GNOT smoke loader produced no batches")
        row = {
            "epoch": float(epoch),
            "epoch_time_sec": float(time.perf_counter() - start),
            "peak_gpu_memory": peak_gpu_memory_mb(device),
        }
        for key in rows[0]:
            row[key] = float(sum(item[key] for item in rows) / len(rows))
        history.append(row)
    if last_batch is None:
        raise ValueError("GNOT smoke loader produced no final batch")
    metrics = evaluate_gnot_smoke_batch(model, last_batch, device=device)
    return {
        "history": history,
        "metrics": metrics,
        "epoch_time_sec": float(sum(row["epoch_time_sec"] for row in history)),
        "peak_gpu_memory": peak_gpu_memory_mb(device),
    }
