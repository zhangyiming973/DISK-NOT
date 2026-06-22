from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

FIELD_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")
EPS = 1.0e-12


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _field_arrays(field: Mapping[str, Any]) -> dict[str, np.ndarray]:
    missing = [key for key in FIELD_KEYS if key not in field]
    if missing:
        raise ValueError(f"Missing field keys: {missing}")
    return {key: _to_numpy(field[key]).astype(np.float64) for key in FIELD_KEYS}


def _mask_like(query_mask: Any | None, shape: tuple[int, ...]) -> np.ndarray:
    if query_mask is None:
        return np.ones(shape, dtype=bool)
    mask = _to_numpy(query_mask).astype(bool)
    if mask.ndim == len(shape) - 1:
        mask = mask[..., None]
    return np.broadcast_to(mask, shape)


def ensemble_field_statistics(
    predictions: Sequence[Mapping[str, Any]],
    query_mask: Any | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    if not predictions:
        raise ValueError("predictions must contain at least one ensemble member")
    arrays = [_field_arrays(prediction) for prediction in predictions]
    result_mean: dict[str, np.ndarray] = {}
    result_std: dict[str, np.ndarray] = {}
    for key in FIELD_KEYS:
        stack = np.stack([item[key] for item in arrays], axis=0)
        mask = _mask_like(query_mask, stack.shape[1:])
        mean = stack.mean(axis=0)
        std = stack.std(axis=0)
        result_mean[key] = np.where(mask, mean, np.nan)
        result_std[key] = np.where(mask, std, np.nan)
    return {"field_mean": result_mean, "field_std": result_std}


def _max_per_sample(values: np.ndarray, query_mask: Any | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    mask = _mask_like(query_mask, arr.shape)
    masked = np.where(mask, arr, -np.inf)
    axes = tuple(range(1, masked.ndim))
    return np.max(masked, axis=axes).reshape(-1)


def _hotspot_locations(values: np.ndarray, query_points: Any | None, query_mask: Any | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    mask = _mask_like(query_mask, arr.shape).reshape(arr.shape[0], -1)
    flat = arr.reshape(arr.shape[0], -1)
    if query_points is None:
        return np.full((arr.shape[0], 2), np.nan, dtype=np.float64)
    pts = _to_numpy(query_points).reshape(arr.shape[0], -1, 2).astype(np.float64)
    locations = []
    for row in range(arr.shape[0]):
        valid = np.flatnonzero(mask[row])
        if valid.size == 0:
            locations.append(np.array([np.nan, np.nan], dtype=np.float64))
            continue
        idx = valid[int(np.argmax(flat[row, valid]))]
        locations.append(pts[row, idx])
    return np.stack(locations, axis=0)


def field_scalar_uq(
    ensemble_stats: Mapping[str, Mapping[str, Any]],
    sigma_allow: Any,
    safety_factor: Any | None = None,
    query_points: Any | None = None,
    query_mask: Any | None = None,
) -> dict[str, np.ndarray]:
    field_mean = _field_arrays(ensemble_stats["field_mean"])
    field_std = _field_arrays(ensemble_stats["field_std"])
    max_sigma_mean = _max_per_sample(field_mean["sigma_vm"], query_mask=query_mask)
    max_sigma_std = _max_per_sample(field_std["sigma_vm"], query_mask=query_mask)
    sigma = _to_numpy(sigma_allow).astype(np.float64).reshape(-1)
    sf = np.ones_like(sigma) if safety_factor is None else _to_numpy(safety_factor).astype(np.float64).reshape(-1)
    allowable_eff = sigma / np.maximum(sf, EPS)
    utilization_mean = max_sigma_mean / np.maximum(allowable_eff[: max_sigma_mean.shape[0]], EPS)
    utilization_std = max_sigma_std / np.maximum(allowable_eff[: max_sigma_std.shape[0]], EPS)
    hotspot_mean = _hotspot_locations(field_mean["sigma_vm"], query_points=query_points, query_mask=query_mask)
    hotspot_std = _hotspot_locations(field_std["sigma_vm"], query_points=query_points, query_mask=query_mask)
    return {
        "max_sigma_vm_mean": max_sigma_mean,
        "max_sigma_vm_std": max_sigma_std,
        "utilization_mean": utilization_mean,
        "utilization_std": utilization_std,
        "safety_margin_mean": allowable_eff[: max_sigma_mean.shape[0]] - max_sigma_mean,
        "hotspot_location_mean": hotspot_mean,
        "hotspot_location_std": hotspot_std,
        "allowable_eff": allowable_eff[: max_sigma_mean.shape[0]],
    }


def conformal_upper_quantile(y_true: Any, y_pred: Any, coverage: float) -> float:
    true = _to_numpy(y_true).astype(np.float64).reshape(-1)
    pred = _to_numpy(y_pred).astype(np.float64).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size == 0:
        raise ValueError("calibration residuals cannot be empty")
    residual = true - pred
    rank = min(max(float(coverage), 0.0), 1.0)
    return float(np.quantile(residual, rank, method="higher"))


def conformal_two_sided_quantile(y_true: Any, y_pred: Any, coverage: float) -> float:
    residual = np.abs(_to_numpy(y_true).astype(np.float64).reshape(-1) - _to_numpy(y_pred).astype(np.float64).reshape(-1))
    if residual.size == 0:
        raise ValueError("calibration residuals cannot be empty")
    return float(np.quantile(residual, min(max(float(coverage), 0.0), 1.0), method="higher"))


def interval_coverage(y_true: Any, lower: Any, upper: Any) -> dict[str, float]:
    true = _to_numpy(y_true).astype(np.float64)
    lo = _to_numpy(lower).astype(np.float64)
    hi = _to_numpy(upper).astype(np.float64)
    covered = (true >= lo) & (true <= hi)
    width = hi - lo
    return {
        "coverage": float(np.mean(covered)),
        "mean_interval_width": float(np.mean(width)),
        "normalized_interval_width": float(np.mean(width) / max(float(np.mean(np.abs(true))), EPS)),
    }


def uq_safety_metrics(
    true_max_sigma_vm: Any,
    pred_max_sigma_vm_mean: Any,
    pred_max_sigma_vm_upper: Any,
    allowable_eff: Any,
) -> dict[str, float]:
    true = _to_numpy(true_max_sigma_vm).astype(np.float64).reshape(-1)
    mean = _to_numpy(pred_max_sigma_vm_mean).astype(np.float64).reshape(-1)
    upper = _to_numpy(pred_max_sigma_vm_upper).astype(np.float64).reshape(-1)
    allowable = _to_numpy(allowable_eff).astype(np.float64).reshape(-1)
    unsafe = true > allowable
    safe = ~unsafe
    safe_by_mean = mean <= allowable
    safe_by_uq = upper <= allowable
    false_safe_mean = unsafe & safe_by_mean
    false_safe_uq = unsafe & safe_by_uq
    false_reject_uq = safe & ~safe_by_uq
    unsafe_count = int(np.sum(unsafe))
    safe_count = int(np.sum(safe))
    return {
        "unsafe_count": float(unsafe_count),
        "safe_count": float(safe_count),
        "false_safe_count_mean_gate": float(np.sum(false_safe_mean)),
        "false_safe_count_uq_gate": float(np.sum(false_safe_uq)),
        "false_reject_count_uq_gate": float(np.sum(false_reject_uq)),
        "false_safe_rate_mean_gate": float(np.sum(false_safe_mean) / unsafe_count if unsafe_count else 0.0),
        "false_safe_rate_uq_gate": float(np.sum(false_safe_uq) / unsafe_count if unsafe_count else 0.0),
        "false_reject_rate_uq_gate": float(np.sum(false_reject_uq) / safe_count if safe_count else 0.0),
    }


def _zscore(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    std = float(np.std(arr))
    if std < EPS:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def active_learning_rows(
    sample_ids: Sequence[str],
    geometry_ids: Sequence[str],
    condition_ids: Sequence[str],
    max_sigma_vm_mean: Any,
    max_sigma_vm_std: Any,
    max_sigma_vm_upper: Any,
    allowable_eff: Any,
    condition_ood_score: Any,
    ood_flag: Any,
) -> list[dict[str, Any]]:
    mean = _to_numpy(max_sigma_vm_mean).astype(np.float64).reshape(-1)
    std = _to_numpy(max_sigma_vm_std).astype(np.float64).reshape(-1)
    upper = _to_numpy(max_sigma_vm_upper).astype(np.float64).reshape(-1)
    allowable = _to_numpy(allowable_eff).astype(np.float64).reshape(-1)
    ood_score = _to_numpy(condition_ood_score).astype(np.float64).reshape(-1)
    flags = _to_numpy(ood_flag).astype(bool).reshape(-1)
    uncertainty = _zscore(std)
    ood_z = _zscore(ood_score)
    utilization = mean / np.maximum(allowable, EPS)
    utilization_upper = upper / np.maximum(allowable, EPS)
    near_boundary = np.maximum(0.0, 1.0 - np.abs(utilization - 1.0))
    false_safe_risk = ((mean <= allowable) & (upper > allowable)).astype(np.float64)
    rows: list[dict[str, Any]] = []
    for idx, sample_id in enumerate(sample_ids):
        score = float(uncertainty[idx] + ood_z[idx] + near_boundary[idx] + false_safe_risk[idx] + float(flags[idx]))
        reasons: list[str] = []
        if std[idx] > float(np.mean(std)):
            reasons.append("high_disagreement")
        if flags[idx]:
            reasons.append("ood")
        if false_safe_risk[idx] > 0:
            reasons.append("mean_safe_uq_unsafe")
        if near_boundary[idx] > 0.8:
            reasons.append("near_boundary")
        rows.append(
            {
                "sample_id": str(sample_id),
                "geometry_id": str(geometry_ids[idx]),
                "condition_id": str(condition_ids[idx]),
                "max_sigma_vm_mean": float(mean[idx]),
                "max_sigma_vm_std": float(std[idx]),
                "max_sigma_vm_upper": float(upper[idx]),
                "allowable_eff": float(allowable[idx]),
                "utilization_mean": float(utilization[idx]),
                "utilization_upper": float(utilization_upper[idx]),
                "safe_by_mean": bool(mean[idx] <= allowable[idx]),
                "safe_by_uq": bool(upper[idx] <= allowable[idx]),
                "condition_ood_score": float(ood_score[idx]),
                "geometry_ood_score": float("nan"),
                "ood_flag": bool(flags[idx]),
                "active_learning_score": score,
                "active_learning_reason": ",".join(reasons) if reasons else "none",
            }
        )
    return rows
