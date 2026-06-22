from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch

from disk_not.data.conditions import CONDITION_KEYS

FIELD_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")
EPS = 1.0e-12
SIGMA_ALLOW_INDEX = CONDITION_KEYS.index("sigma_allow")
SAFETY_FACTOR_INDEX = CONDITION_KEYS.index("safety_factor") if "safety_factor" in CONDITION_KEYS else None


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _field_to_numpy(field: Mapping[str, Any]) -> dict[str, np.ndarray]:
    missing = [key for key in FIELD_KEYS if key not in field]
    if missing:
        raise ValueError(f"Missing field keys: {missing}")
    return {key: _to_numpy(field[key]).astype(np.float64) for key in FIELD_KEYS}


def _mask_array(query_mask: Any | None, shape: tuple[int, ...]) -> np.ndarray:
    if query_mask is None:
        return np.ones(shape[:-1] + (1,), dtype=np.float64)
    mask = _to_numpy(query_mask).astype(np.float64)
    if mask.ndim == len(shape) - 1:
        mask = mask[..., None]
    if mask.shape != shape:
        try:
            mask = np.broadcast_to(mask, shape).astype(np.float64)
        except ValueError as exc:
            raise ValueError(f"query_mask shape {mask.shape} cannot broadcast to field shape {shape}") from exc
    return mask


def _weighted_rel_l2(pred: np.ndarray, true: np.ndarray, weight: np.ndarray) -> float:
    numerator = float(np.sum(weight * (pred - true) ** 2))
    denominator = float(np.sum(weight * true**2))
    return float(np.sqrt(numerator / max(denominator, EPS)))


def _topk_recall(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, k_fraction: float = 0.05) -> float:
    pred_flat = pred.reshape(-1)
    true_flat = true.reshape(-1)
    mask_flat = mask.reshape(-1) > 0
    valid = np.flatnonzero(mask_flat)
    if valid.size == 0:
        return 0.0
    k = max(1, int(round(valid.size * k_fraction)))
    true_top = set(valid[np.argsort(true_flat[valid])[-k:]].tolist())
    pred_top = set(valid[np.argsort(pred_flat[valid])[-k:]].tolist())
    return float(len(true_top & pred_top) / max(len(true_top), 1))


def _hotspot_location_error(
    pred_sigma: np.ndarray,
    true_sigma: np.ndarray,
    query_points: Any | None,
    mask: np.ndarray,
) -> float:
    if query_points is None:
        return float("nan")
    pts = _to_numpy(query_points).reshape(-1, 2).astype(np.float64)
    pred_flat = pred_sigma.reshape(-1)
    true_flat = true_sigma.reshape(-1)
    valid = np.flatnonzero(mask.reshape(-1) > 0)
    if valid.size == 0:
        return float("nan")
    pred_idx = valid[int(np.argmax(pred_flat[valid]))]
    true_idx = valid[int(np.argmax(true_flat[valid]))]
    return float(np.linalg.norm(pts[pred_idx] - pts[true_idx]))


def _max_per_sample(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    masked = np.where(mask > 0, values, -np.inf)
    axes = tuple(range(1, masked.ndim))
    return np.max(masked, axis=axes).reshape(-1)


def _condition_allowable_eff(condition_raw: Any, sample_count: int) -> np.ndarray:
    cond = _to_numpy(condition_raw).astype(np.float64)
    if cond.ndim == 1:
        cond = cond.reshape(1, -1)
    if cond.shape[-1] <= SIGMA_ALLOW_INDEX:
        raise ValueError("condition_raw does not include sigma_allow")
    sigma_allow = cond[..., SIGMA_ALLOW_INDEX].reshape(-1)
    if SAFETY_FACTOR_INDEX is not None and cond.shape[-1] > SAFETY_FACTOR_INDEX:
        safety_factor = cond[..., SAFETY_FACTOR_INDEX].reshape(-1)
    elif cond.shape[-1] > len(CONDITION_KEYS):
        safety_factor = cond[..., len(CONDITION_KEYS)].reshape(-1)
    else:
        safety_factor = np.ones_like(sigma_allow)
    safety_factor = np.maximum(safety_factor, EPS)
    allowable_eff = sigma_allow / safety_factor
    return allowable_eff[:sample_count]


def field_metrics(
    prediction: Mapping[str, Any],
    target: Mapping[str, Any],
    query_mask: Any | None = None,
    point_weight: Any | None = None,
    condition_raw: Any | None = None,
    query_points: Any | None = None,
) -> dict[str, float]:
    pred = _field_to_numpy(prediction)
    true = _field_to_numpy(target)
    mask = _mask_array(query_mask, true["u_r"].shape)
    if not np.any(mask > 0):
        raise ValueError("query_mask has no valid points")
    weight = mask
    if point_weight is not None:
        point_w = _to_numpy(point_weight).astype(np.float64)
        if point_w.ndim == mask.ndim - 1:
            point_w = point_w[..., None]
        weight = weight * point_w

    pred_u = np.sqrt(pred["u_r"] ** 2 + pred["u_z"] ** 2)
    true_u = np.sqrt(true["u_r"] ** 2 + true["u_z"] ** 2)
    max_true_vm = float(np.max(np.where(mask > 0, true["sigma_vm"], -np.inf)))
    max_pred_vm = float(np.max(np.where(mask > 0, pred["sigma_vm"], -np.inf)))
    max_true_u = float(np.max(np.where(mask > 0, true_u, -np.inf)))
    max_pred_u = float(np.max(np.where(mask > 0, pred_u, -np.inf)))

    metrics = {
        "weighted_rel_l2_u_r": _weighted_rel_l2(pred["u_r"], true["u_r"], weight),
        "weighted_rel_l2_u_z": _weighted_rel_l2(pred["u_z"], true["u_z"], weight),
        "weighted_rel_l2_sigma_vm": _weighted_rel_l2(pred["sigma_vm"], true["sigma_vm"], weight),
        "max_vm_relative_error": float(abs(max_pred_vm - max_true_vm) / max(abs(max_true_vm), EPS)),
        "max_u_relative_error": float(abs(max_pred_u - max_true_u) / max(abs(max_true_u), EPS)),
        "hotspot_topk_recall_sigma_vm": _topk_recall(pred["sigma_vm"], true["sigma_vm"], mask),
        "hotspot_location_error": _hotspot_location_error(pred["sigma_vm"], true["sigma_vm"], query_points, mask),
    }

    if condition_raw is not None:
        true_vm_sample = _max_per_sample(true["sigma_vm"], mask)
        pred_vm_sample = _max_per_sample(pred["sigma_vm"], mask)
        allowable_eff = _condition_allowable_eff(condition_raw, true_vm_sample.shape[0])
        unsafe = true_vm_sample > allowable_eff
        safe = ~unsafe
        pred_unsafe = pred_vm_sample > allowable_eff
        false_safe = unsafe & ~pred_unsafe
        false_reject = safe & pred_unsafe
        unsafe_count = int(np.sum(unsafe))
        safe_count = int(np.sum(safe))
        false_safe_count = int(np.sum(false_safe))
        false_reject_count = int(np.sum(false_reject))
        margin_true = allowable_eff - true_vm_sample
        margin_pred = allowable_eff - pred_vm_sample
    else:
        unsafe_count = 0
        safe_count = 0
        false_safe_count = 0
        false_reject_count = 0
        margin_true = np.asarray([float("nan")])
        margin_pred = np.asarray([float("nan")])
    metrics.update(
        {
            "false_safe_count": float(false_safe_count),
            "unsafe_count": float(unsafe_count),
            "false_safe_rate": float(false_safe_count / unsafe_count if unsafe_count > 0 else 0.0),
            "false_reject_count": float(false_reject_count),
            "safe_count": float(safe_count),
            "false_reject_rate": float(false_reject_count / safe_count if safe_count > 0 else 0.0),
            "max_vm_margin_true": float(np.min(margin_true)),
            "max_vm_margin_pred": float(np.min(margin_pred)),
        }
    )
    return metrics
