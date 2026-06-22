from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

EPS = 1.0e-8


@dataclass(frozen=True)
class ConditionOODScorer:
    mean: np.ndarray
    inv_cov: np.ndarray
    threshold: float

    @classmethod
    def fit(
        cls,
        conditions: np.ndarray,
        threshold_quantile: float = 0.95,
        ridge: float = 1.0e-6,
    ) -> "ConditionOODScorer":
        arr = np.asarray(conditions, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"conditions must be [N,D], got {arr.shape}")
        if arr.shape[0] < 2:
            raise ValueError("Need at least two condition rows to fit OOD scorer")
        mean = arr.mean(axis=0)
        centered = arr - mean
        cov = np.cov(centered, rowvar=False)
        cov = np.atleast_2d(cov).astype(np.float64)
        scale = max(float(np.mean(np.diag(cov))), EPS)
        cov = cov + np.eye(cov.shape[0], dtype=np.float64) * max(float(ridge), 0.05 * scale)
        inv_cov = np.linalg.pinv(cov)
        scorer = cls(mean=mean, inv_cov=inv_cov, threshold=0.0)
        train_scores = scorer.score(arr)
        quantile = min(max(float(threshold_quantile), 0.0), 1.0)
        return cls(mean=mean, inv_cov=inv_cov, threshold=float(np.quantile(train_scores, quantile)))

    def score(self, conditions: np.ndarray) -> np.ndarray:
        arr = np.asarray(conditions, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[-1] != self.mean.shape[-1]:
            raise ValueError(f"condition dimension {arr.shape[-1]} does not match scorer dimension {self.mean.shape[-1]}")
        centered = arr - self.mean
        dist_sq = np.einsum("bi,ij,bj->b", centered, self.inv_cov, centered)
        return np.sqrt(np.maximum(dist_sq, 0.0))

    def flag(self, conditions: np.ndarray) -> np.ndarray:
        return self.score(conditions) > float(self.threshold)


def assert_disjoint_splits(
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    calibration_ids: Sequence[str],
    test_ids: Sequence[str] | None = None,
) -> None:
    train = set(train_ids)
    val = set(val_ids)
    calibration = set(calibration_ids)
    test = set(test_ids or [])
    if train & calibration:
        raise ValueError("calibration split overlaps train split")
    if val & calibration:
        raise ValueError("calibration split overlaps val split")
    if test & calibration:
        raise ValueError("calibration split overlaps test split")
    if train & val:
        raise ValueError("train split overlaps val split")
    if test and (train & test or val & test):
        raise ValueError("test split overlaps train or val split")
