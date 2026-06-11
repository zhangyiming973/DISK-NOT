from __future__ import annotations

import torch

FIELD_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")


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


def field_mse_loss(
    prediction: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    query_mask: torch.Tensor | None = None,
    point_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    _check_field_dict("prediction", prediction)
    _check_field_dict("target", target)
    loss = prediction["u_r"].new_tensor(0.0)
    for key in FIELD_KEYS:
        loss = loss + masked_weighted_mse(prediction[key], target[key], query_mask=query_mask, point_weight=point_weight)
    return loss
