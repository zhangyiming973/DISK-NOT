from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from disk_not.losses.scalar_loss import scalar_prediction_tensor


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _rankdata(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    sorted_arr = arr[order]
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_corr(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.size < 2:
        return float("nan")
    rp = _rankdata(pred)
    rt = _rankdata(target)
    rp = rp - rp.mean()
    rt = rt - rt.mean()
    denom = math.sqrt(float(np.sum(rp * rp) * np.sum(rt * rt)))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(rp * rt) / denom)


def false_safe_counts(pred_max_vm_norm: np.ndarray, true_max_vm_norm: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred_max_vm_norm, dtype=np.float64).reshape(-1)
    true = np.asarray(true_max_vm_norm, dtype=np.float64).reshape(-1)
    if pred.shape != true.shape:
        raise ValueError(f"pred and true shapes must match, got {pred.shape} and {true.shape}")
    unsafe = true > 1.0
    false_safe = unsafe & (pred <= 1.0)
    unsafe_count = int(np.sum(unsafe))
    false_safe_count = int(np.sum(false_safe))
    rate = false_safe_count / unsafe_count if unsafe_count > 0 else 0.0
    return {
        "false_safe_count": float(false_safe_count),
        "unsafe_count": float(unsafe_count),
        "false_safe_rate": float(rate),
    }


def scalar_metrics(prediction: dict[str, torch.Tensor] | np.ndarray, target: torch.Tensor | np.ndarray) -> dict[str, float]:
    if isinstance(prediction, dict):
        pred = _to_numpy(scalar_prediction_tensor(prediction))
    else:
        pred = _to_numpy(prediction)
    true = _to_numpy(target)
    if pred.shape != true.shape:
        raise ValueError(f"prediction shape {pred.shape} does not match target shape {true.shape}")
    if pred.ndim != 2 or pred.shape[1] != 3:
        raise ValueError(f"prediction/target must be [N,3], got {pred.shape}")

    pred_mass = np.exp(pred[:, 0])
    true_mass = np.exp(true[:, 0])
    pred_vm = pred[:, 1]
    true_vm = true[:, 1]
    pred_u = pred[:, 2]
    true_u = true[:, 2]

    eps = 1.0e-12
    metrics = {
        "mass_relative_mae": float(np.mean(np.abs(pred_mass - true_mass) / np.maximum(np.abs(true_mass), eps))),
        "max_vm_relative_mae": float(np.mean(np.abs(pred_vm - true_vm) / np.maximum(np.abs(true_vm), eps))),
        "max_u_relative_mae": float(np.mean(np.abs(pred_u - true_u) / np.maximum(np.abs(true_u), eps))),
        "mass_spearman": spearman_corr(pred_mass, true_mass),
        "max_vm_spearman": spearman_corr(pred_vm, true_vm),
        "max_u_spearman": spearman_corr(pred_u, true_u),
    }
    metrics.update(false_safe_counts(pred_vm, true_vm))
    return metrics

