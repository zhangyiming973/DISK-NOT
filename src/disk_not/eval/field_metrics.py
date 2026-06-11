from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch

FIELD_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")
EPS = 1.0e-12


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
        cond = _to_numpy(condition_raw).astype(np.float64)
        sigma_allow = cond[..., 4].reshape(-1)
        true_vm_sample = np.max(np.where(mask > 0, true["sigma_vm"], -np.inf), axis=1).reshape(-1)
        pred_vm_sample = np.max(np.where(mask > 0, pred["sigma_vm"], -np.inf), axis=1).reshape(-1)
        unsafe = true_vm_sample > sigma_allow[: true_vm_sample.shape[0]]
        false_safe = unsafe & (pred_vm_sample <= sigma_allow[: pred_vm_sample.shape[0]])
        unsafe_count = int(np.sum(unsafe))
        false_safe_count = int(np.sum(false_safe))
    else:
        unsafe_count = 0
        false_safe_count = 0
    metrics.update(
        {
            "false_safe_count": float(false_safe_count),
            "unsafe_count": float(unsafe_count),
            "false_safe_rate": float(false_safe_count / unsafe_count if unsafe_count > 0 else 0.0),
        }
    )
    return metrics
