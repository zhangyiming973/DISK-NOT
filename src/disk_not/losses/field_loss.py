from __future__ import annotations

from dataclasses import dataclass

import torch

FIELD_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")


@dataclass(frozen=True)
class FieldLossWeights:
    u_r: float = 1.0
    u_z: float = 0.5
    sigma_vm: float = 2.0
    hotspot: float = 0.0

    @classmethod
    def from_mapping(cls, value: "FieldLossWeights | dict[str, float] | None") -> "FieldLossWeights":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        return cls(
            u_r=float(value.get("u_r", value.get("loss_weight_ur", cls.u_r))),
            u_z=float(value.get("u_z", value.get("loss_weight_uz", cls.u_z))),
            sigma_vm=float(value.get("sigma_vm", value.get("loss_weight_sigma_vm", cls.sigma_vm))),
            hotspot=float(value.get("hotspot", value.get("loss_weight_hotspot", cls.hotspot))),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "u_r": float(self.u_r),
            "u_z": float(self.u_z),
            "sigma_vm": float(self.sigma_vm),
            "hotspot": float(self.hotspot),
        }


def _check_field_dict(name: str, value: dict[str, torch.Tensor]) -> None:
    missing = [key for key in FIELD_KEYS if key not in value]
    if missing:
        raise ValueError(f"Missing {name} field keys: {missing}")


def masked_weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    query_mask: torch.Tensor | None = None,
    point_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"prediction shape {tuple(pred.shape)} does not match target shape {tuple(target.shape)}")
    weight = torch.ones_like(pred)
    if query_mask is not None:
        mask = query_mask.to(dtype=pred.dtype, device=pred.device)
        if mask.ndim == pred.ndim - 1:
            mask = mask.unsqueeze(-1)
        weight = weight * mask
    if point_weight is not None:
        point_w = point_weight.to(dtype=pred.dtype, device=pred.device)
        if point_w.ndim == pred.ndim - 1:
            point_w = point_w.unsqueeze(-1)
        weight = weight * point_w
    sq = (pred - target.to(device=pred.device, dtype=pred.dtype)) ** 2
    denom = torch.clamp(weight.sum(), min=1.0)
    return (sq * weight).sum() / denom


def masked_hotspot_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    query_mask: torch.Tensor | None = None,
    point_weight: torch.Tensor | None = None,
    top_fraction: float = 0.05,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"prediction shape {tuple(pred.shape)} does not match target shape {tuple(target.shape)}")
    if pred.ndim < 2:
        raise ValueError("hotspot loss expects at least [B,N] field tensors")
    target_dev = target.to(device=pred.device, dtype=pred.dtype)
    base_weight = torch.ones_like(pred)
    if query_mask is not None:
        mask = query_mask.to(dtype=pred.dtype, device=pred.device)
        if mask.ndim == pred.ndim - 1:
            mask = mask.unsqueeze(-1)
        base_weight = base_weight * mask
    if point_weight is not None:
        point_w = point_weight.to(dtype=pred.dtype, device=pred.device)
        if point_w.ndim == pred.ndim - 1:
            point_w = point_w.unsqueeze(-1)
        base_weight = base_weight * point_w

    fraction = min(max(float(top_fraction), 0.0), 1.0)
    if fraction <= 0.0:
        return pred.new_tensor(0.0)

    flat_target = target_dev.reshape(target_dev.shape[0], -1)
    flat_weight = base_weight.reshape(base_weight.shape[0], -1)
    valid_counts = torch.clamp((flat_weight > 0).sum(dim=1), min=1)
    k = torch.clamp(torch.ceil(valid_counts.to(dtype=pred.dtype) * fraction).to(dtype=torch.long), min=1)
    hotspot_weight = torch.zeros_like(flat_weight)
    masked_target = flat_target.masked_fill(flat_weight <= 0, -torch.inf)
    for row in range(flat_target.shape[0]):
        row_k = int(min(k[row].item(), flat_target.shape[1]))
        top_idx = torch.topk(masked_target[row], k=row_k).indices
        hotspot_weight[row, top_idx] = flat_weight[row, top_idx]
    hotspot_weight = hotspot_weight.reshape_as(base_weight)
    sq = (pred - target_dev) ** 2
    denom = torch.clamp(hotspot_weight.sum(), min=1.0)
    return (sq * hotspot_weight).sum() / denom


def field_loss_components(
    prediction: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    query_mask: torch.Tensor | None = None,
    point_weight: torch.Tensor | None = None,
    loss_weights: FieldLossWeights | dict[str, float] | None = None,
    hotspot_top_fraction: float = 0.05,
) -> dict[str, torch.Tensor]:
    _check_field_dict("prediction", prediction)
    _check_field_dict("target", target)
    weights = FieldLossWeights.from_mapping(loss_weights)
    loss_u_r = masked_weighted_mse(prediction["u_r"], target["u_r"], query_mask=query_mask, point_weight=point_weight)
    loss_u_z = masked_weighted_mse(prediction["u_z"], target["u_z"], query_mask=query_mask, point_weight=point_weight)
    loss_sigma_vm = masked_weighted_mse(prediction["sigma_vm"], target["sigma_vm"], query_mask=query_mask, point_weight=point_weight)
    loss_hotspot = masked_hotspot_mse(
        prediction["sigma_vm"],
        target["sigma_vm"],
        query_mask=query_mask,
        point_weight=point_weight,
        top_fraction=hotspot_top_fraction,
    )
    loss_total = (
        float(weights.u_r) * loss_u_r
        + float(weights.u_z) * loss_u_z
        + float(weights.sigma_vm) * loss_sigma_vm
        + float(weights.hotspot) * loss_hotspot
    )
    return {
        "loss_total": loss_total,
        "loss_u_r": loss_u_r,
        "loss_u_z": loss_u_z,
        "loss_sigma_vm": loss_sigma_vm,
        "loss_hotspot": loss_hotspot,
    }


def field_mse_loss(
    prediction: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    query_mask: torch.Tensor | None = None,
    point_weight: torch.Tensor | None = None,
    loss_weights: FieldLossWeights | dict[str, float] | None = None,
    hotspot_top_fraction: float = 0.05,
) -> torch.Tensor:
    return field_loss_components(
        prediction,
        target,
        query_mask=query_mask,
        point_weight=point_weight,
        loss_weights=loss_weights,
        hotspot_top_fraction=hotspot_top_fraction,
    )["loss_total"]
