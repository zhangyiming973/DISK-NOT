from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import FIELD_SCALING_STANDARD, FieldNormalizer, fit_field_normalizer
from disk_not.data.split_builder import build_or_load_random_split
from disk_not.eval.field_metrics import field_metrics
from disk_not.losses.field_loss import FieldLossWeights, field_loss_components, field_mse_loss
from disk_not.models.field_fnogno import FieldFNOGNOConfig, build_field_fnogno
from disk_not.models.field_gino import FieldGINOConfig, build_gino_not

FIELD_MODEL_FNOGNO = "fnogno"
FIELD_MODEL_GINO = "gino"
FIELD_MODEL_CHOICES: tuple[str, ...] = (FIELD_MODEL_FNOGNO, FIELD_MODEL_GINO)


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
    train_hotspot_nq: int = 0
    field_scaling: str = FIELD_SCALING_STANDARD
    sampling_policy: str = "random"
    hotspot_fraction: float = 0.25
    hotspot_top_fraction: float = 0.10
    loss_weight_ur: float = 1.0
    loss_weight_uz: float = 0.5
    loss_weight_sigma_vm: float = 2.0
    loss_weight_hotspot: float = 0.0
    model: str = FIELD_MODEL_FNOGNO
    backend: str = "auto"
    hidden_channels: int = 32
    encoder_layers: int = 4
    decoder_hidden_dim: int = 128
    decoder_layers: int = 3
    fno_hidden_channels: int = 32
    fno_n_layers: int = 3
    gno_radius: float = 0.075
    dropout: float = 0.0
    gino_latent_grid_size: int = 32
    gino_in_radius: float = 0.03
    gino_out_radius: float = 0.03
    gino_hidden_channels: int = 32
    gino_n_layers: int = 4
    gino_n_modes: int = 16
    gino_use_open3d: bool = False
    gino_use_torch_scatter: bool = False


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
    loss_weights: FieldLossWeights | dict[str, float] | None = None,
    hotspot_top_fraction: float = 0.05,
    return_components: bool = False,
) -> torch.Tensor | dict[str, torch.Tensor]:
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
    components = field_loss_components(
        pred,
        batch["field_target"],
        query_mask=batch["query_mask"],
        point_weight=batch["point_weight"],
        loss_weights=loss_weights,
        hotspot_top_fraction=hotspot_top_fraction,
    )
    components["loss_total"].backward()
    optimizer.step()
    detached = {key: value.detach() for key, value in components.items()}
    return detached if return_components else detached["loss_total"]


def predict_field_model(
    model: torch.nn.Module,
    batch: dict[str, Any],
    query_chunk_size: int | None = None,
) -> dict[str, torch.Tensor]:
    query_points = batch["query_points"]
    query_mask = batch.get("query_mask")
    if query_chunk_size is None or query_chunk_size <= 0 or query_points.shape[1] <= query_chunk_size:
        return model(
            geometry_grid=batch["geometry_grid"],
            condition=batch["condition"],
            query_points=query_points,
            query_mask=query_mask,
        )

    chunks: dict[str, list[torch.Tensor]] = {"u_r": [], "u_z": [], "sigma_vm": []}
    for start in range(0, query_points.shape[1], int(query_chunk_size)):
        end = min(start + int(query_chunk_size), query_points.shape[1])
        chunk_pred = model(
            geometry_grid=batch["geometry_grid"],
            condition=batch["condition"],
            query_points=query_points[:, start:end],
            query_mask=None if query_mask is None else query_mask[:, start:end],
        )
        for key, value in chunk_pred.items():
            chunks[key].append(value)
    return {key: torch.cat(values, dim=1) for key, values in chunks.items()}


def _slice_batch(batch: dict[str, Any], stop: int) -> dict[str, Any]:
    def _slice_value(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value[:stop]
        if isinstance(value, dict):
            return {key: _slice_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return value[:stop]
        if isinstance(value, tuple):
            return value[:stop]
        return value

    return {key: _slice_value(value) for key, value in batch.items()}


def evaluate_field_model(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: FieldNormalizer,
    device: torch.device | str = "cpu",
    max_samples: int | None = None,
    query_chunk_size: int | None = None,
    loss_weights: FieldLossWeights | dict[str, float] | None = None,
    hotspot_top_fraction: float = 0.05,
) -> dict[str, float]:
    dev = torch.device(device)
    model.eval()
    losses: list[dict[str, float]] = []
    metric_rows: list[dict[str, float]] = []
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            batch_size = int(batch["query_mask"].shape[0])
            if max_samples is not None:
                remaining = int(max_samples) - sample_count
                if remaining <= 0:
                    break
                if batch_size > remaining:
                    batch = _slice_batch(batch, remaining)
                    batch_size = remaining
            batch = _move_batch(batch, dev)
            pred_norm = predict_field_model(model, batch, query_chunk_size=query_chunk_size)
            loss = field_loss_components(
                pred_norm,
                batch["field_target"],
                query_mask=batch["query_mask"],
                point_weight=batch["point_weight"],
                loss_weights=loss_weights,
                hotspot_top_fraction=hotspot_top_fraction,
            )
            losses.append({key: float(value.detach().cpu()) for key, value in loss.items()})
            pred_raw = normalizer.denormalize_field_prediction(
                {key: value.detach().cpu() for key, value in pred_norm.items()},
                condition=batch["condition_raw"].detach().cpu(),
            )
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
            sample_count += batch_size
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
    loss_keys = losses[0].keys()
    for key in loss_keys:
        metrics[key] = float(sum(row[key] for row in losses) / max(len(losses), 1))
    metrics["loss"] = float(metrics["loss_total"])
    metrics["sample_count"] = float(sample_count)
    metrics["max_samples"] = float(max_samples) if max_samples is not None else 0.0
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


def _make_dataset(
    config: FieldTrainConfig,
    normalizer: FieldNormalizer | None,
    sample_ids: list[str] | None,
    query_count: int,
    random_sampling: bool,
    hotspot_query_count: int = 0,
) -> FieldDiskDataset:
    return FieldDiskDataset(
        geometry_dir=config.geometry_dir,
        field_dir=config.field_dir,
        manifest_csv=config.manifest_csv,
        condition_specs_path=config.condition_specs_path,
        normalizer=normalizer,
        sample_ids=sample_ids,
        query_count=query_count,
        random_query_sampling=random_sampling,
        sampling_policy=config.sampling_policy if random_sampling else "random",
        hotspot_fraction=config.hotspot_fraction,
        hotspot_top_fraction=config.hotspot_top_fraction,
        hotspot_query_count=hotspot_query_count,
        seed=config.seed,
    )


def _loss_weights_from_config(config: FieldTrainConfig) -> FieldLossWeights:
    return FieldLossWeights(
        u_r=config.loss_weight_ur,
        u_z=config.loss_weight_uz,
        sigma_vm=config.loss_weight_sigma_vm,
        hotspot=config.loss_weight_hotspot,
    )


def _mean_loss_components(rows: list[dict[str, torch.Tensor]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in ("loss_total", "loss_u_r", "loss_u_z", "loss_sigma_vm", "loss_hotspot")}
    return {
        key: float(sum(float(row[key].detach().cpu()) for row in rows) / len(rows))
        for key in rows[0].keys()
    }


def _build_field_model_from_config(
    config: FieldTrainConfig,
    in_channels: int,
    condition_dim: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    model_name = config.model.lower()
    if model_name not in FIELD_MODEL_CHOICES:
        raise ValueError(f"model must be one of {FIELD_MODEL_CHOICES}, got {config.model!r}")
    if model_name == FIELD_MODEL_GINO:
        model_config = FieldGINOConfig(
            in_channels=in_channels,
            condition_dim=condition_dim,
            latent_grid_size=config.gino_latent_grid_size,
            in_gno_radius=config.gino_in_radius,
            out_gno_radius=config.gino_out_radius,
            fno_hidden_channels=config.gino_hidden_channels,
            fno_n_layers=config.gino_n_layers,
            fno_n_modes=(config.gino_n_modes, config.gino_n_modes),
            gno_use_open3d=config.gino_use_open3d,
            gno_use_torch_scatter=config.gino_use_torch_scatter,
        )
        return build_gino_not(model_config), model_config.to_dict()

    model_config = FieldFNOGNOConfig(
        in_channels=in_channels,
        condition_dim=condition_dim,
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
    return build_field_fnogno(model_config), model_config.to_dict()


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))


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
    normalizer = fit_field_normalizer(base_dataset, train_indices, field_scaling=config.field_scaling)
    normalizer_path = run_dir / "field_normalizer.json"
    normalizer.save(normalizer_path)

    train_dataset = _make_dataset(
        config,
        normalizer=normalizer,
        sample_ids=train_ids,
        query_count=config.train_nq,
        random_sampling=True,
        hotspot_query_count=config.train_hotspot_nq,
    )
    val_dataset = _make_dataset(config, normalizer=normalizer, sample_ids=val_ids, query_count=config.eval_nq, random_sampling=False)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    first_item = train_dataset[0]
    model, model_config_payload = _build_field_model_from_config(
        config,
        in_channels=int(first_item["geometry_grid"].shape[0]),
        condition_dim=int(first_item["condition"].shape[0]),
    )
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_weights = _loss_weights_from_config(config)

    config_payload = asdict(config)
    config_payload["model"] = config.model.lower()
    config_payload["model_config"] = model_config_payload
    config_payload["resolved_backend"] = getattr(model, "backend", config.backend)
    config_payload["normalizer_path"] = str(normalizer_path)
    config_payload["loss_weights"] = loss_weights.to_dict()
    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_path = run_dir / "best_model.pt"
    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        _reset_peak_memory(device)
        train_loss_rows: list[dict[str, torch.Tensor]] = []
        for batch in train_loader:
            loss_row = train_field_one_step(
                model,
                batch,
                optimizer,
                device=device,
                loss_weights=loss_weights,
                hotspot_top_fraction=config.hotspot_top_fraction,
                return_components=True,
            )
            train_loss_rows.append(loss_row)
        train_losses = _mean_loss_components(train_loss_rows)
        val_metrics = evaluate_field_model(
            model,
            val_loader,
            normalizer=normalizer,
            device=device,
            loss_weights=loss_weights,
            hotspot_top_fraction=config.hotspot_top_fraction,
        )
        epoch_time_sec = time.perf_counter() - epoch_start
        row = {
            "epoch": float(epoch),
            "train_loss": float(train_losses["loss_total"]),
            "val_loss": float(val_metrics["loss_total"]),
            "train_loss_total": float(train_losses["loss_total"]),
            "train_loss_u_r": float(train_losses["loss_u_r"]),
            "train_loss_u_z": float(train_losses["loss_u_z"]),
            "train_loss_sigma_vm": float(train_losses["loss_sigma_vm"]),
            "train_loss_hotspot": float(train_losses["loss_hotspot"]),
            "val_loss_total": float(val_metrics["loss_total"]),
            "val_loss_u_r": float(val_metrics["loss_u_r"]),
            "val_loss_u_z": float(val_metrics["loss_u_z"]),
            "val_loss_sigma_vm": float(val_metrics["loss_sigma_vm"]),
            "val_loss_hotspot": float(val_metrics["loss_hotspot"]),
            "weighted_rel_l2_u_r": float(val_metrics["weighted_rel_l2_u_r"]),
            "weighted_rel_l2_u_z": float(val_metrics["weighted_rel_l2_u_z"]),
            "weighted_rel_l2_sigma_vm": float(val_metrics["weighted_rel_l2_sigma_vm"]),
            "max_vm_relative_error": float(val_metrics["max_vm_relative_error"]),
            "max_u_relative_error": float(val_metrics["max_u_relative_error"]),
            "false_safe_rate": float(val_metrics["false_safe_rate"]),
            "hotspot_topk_recall_sigma_vm": float(val_metrics["hotspot_topk_recall_sigma_vm"]),
            "hotspot_location_error": float(val_metrics["hotspot_location_error"]),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": float(epoch_time_sec),
            "peak_gpu_memory": _peak_memory_mb(device),
        }
        history.append(row)
        _write_history(run_dir / "train_history.csv", history)
        print(json.dumps(row, sort_keys=True), flush=True)
        if val_metrics["loss_total"] < best_val:
            best_val = float(val_metrics["loss_total"])
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model": config.model.lower(),
                    "model_config": model_config_payload,
                    "resolved_backend": getattr(model, "backend", config.backend),
                    "normalizer_path": str(normalizer_path),
                    "target_keys": ["u_r", "u_z", "sigma_vm"],
                    "field_scaling": config.field_scaling,
                    "sampling_policy": config.sampling_policy,
                    "loss_weights": loss_weights.to_dict(),
                },
                best_path,
            )

    final_metrics = evaluate_field_model(
        model,
        val_loader,
        normalizer=normalizer,
        device=device,
        loss_weights=loss_weights,
        hotspot_top_fraction=config.hotspot_top_fraction,
    )
    final_metrics["peak_gpu_memory"] = _peak_memory_mb(device)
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


def load_field_model_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    backend: str | None = None,
    model: str | None = None,
) -> torch.nn.Module:
    checkpoint = torch.load(Path(path), map_location=torch.device(device), weights_only=False)
    model_config = dict(checkpoint["model_config"])
    model_name = (model or checkpoint.get("model") or FIELD_MODEL_FNOGNO).lower()
    if model_name == FIELD_MODEL_GINO:
        if "fno_n_modes" in model_config:
            model_config["fno_n_modes"] = tuple(model_config["fno_n_modes"])
        loaded_model = build_gino_not(model_config)
    else:
        if backend is not None and backend != "auto":
            model_config["backend"] = backend
        loaded_model = build_field_fnogno(model_config)
    if backend == "neuralop" and getattr(loaded_model, "backend", None) != "neuralop":
        raise RuntimeError("Requested backend='neuralop', but checkpoint model resolved to a different backend")
    state_dict = dict(checkpoint["model_state_dict"])
    state_dict.pop("_metadata", None)
    loaded_model.load_state_dict(state_dict)
    loaded_model.to(torch.device(device))
    loaded_model.eval()
    return loaded_model
