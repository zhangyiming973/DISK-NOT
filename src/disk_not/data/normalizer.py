from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from disk_not.data.conditions import CONDITION_KEYS, DEFAULT_CONDITION, canonicalize_condition
from disk_not.data.geometry_dataset import build_base_geometry_grid

EPS = 1.0e-8


@dataclass
class ScalarNormalizer:
    sdf_mean: float = 0.0
    sdf_std: float = 1.0
    condition_mean: list[float] = field(default_factory=lambda: [0.0] * len(CONDITION_KEYS))
    condition_std: list[float] = field(default_factory=lambda: [1.0] * len(CONDITION_KEYS))
    condition_keys: list[str] = field(default_factory=lambda: list(CONDITION_KEYS))
    condition_defaults: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CONDITION))

    def normalize_base_geometry(self, base_grid: np.ndarray) -> np.ndarray:
        arr = np.asarray(base_grid, dtype=np.float32).copy()
        if arr.ndim != 3:
            raise ValueError(f"base geometry grid must be [C,H,W], got {arr.shape}")
        arr[0] = (arr[0] - float(self.sdf_mean)) / max(float(self.sdf_std), EPS)
        return arr

    def normalize_condition(self, condition: Mapping[str, Any] | np.ndarray) -> np.ndarray:
        if isinstance(condition, np.ndarray):
            vec = condition.astype(np.float32)
        else:
            canonical = canonicalize_condition(condition, defaults=self.condition_defaults)
            vec = np.asarray([canonical[key] for key in self.condition_keys], dtype=np.float32)
        mean = np.asarray(self.condition_mean, dtype=np.float32)
        std = np.maximum(np.asarray(self.condition_std, dtype=np.float32), EPS)
        if vec.shape != mean.shape:
            raise ValueError(f"condition vector shape {vec.shape} does not match normalizer shape {mean.shape}")
        return ((vec - mean) / std).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sdf_mean": self.sdf_mean,
            "sdf_std": self.sdf_std,
            "condition_mean": self.condition_mean,
            "condition_std": self.condition_std,
            "condition_keys": self.condition_keys,
            "condition_defaults": self.condition_defaults,
            "version": "scalar_normalizer_v1",
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScalarNormalizer":
        return cls(
            sdf_mean=float(data["sdf_mean"]),
            sdf_std=float(data["sdf_std"]),
            condition_mean=[float(x) for x in data["condition_mean"]],
            condition_std=[float(x) for x in data["condition_std"]],
            condition_keys=[str(x) for x in data.get("condition_keys", CONDITION_KEYS)],
            condition_defaults={k: float(v) for k, v in data.get("condition_defaults", DEFAULT_CONDITION).items()},
        )

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ScalarNormalizer":
        normalizer_path = Path(path)
        return cls.from_dict(json.loads(normalizer_path.read_text(encoding="utf-8")))


def load_scalar_normalizer(path: str | Path) -> ScalarNormalizer:
    return ScalarNormalizer.load(path)


def fit_scalar_normalizer(dataset: Any, indices: Iterable[int] | None = None) -> ScalarNormalizer:
    selected = list(range(len(dataset))) if indices is None else list(indices)
    if not selected:
        raise ValueError("Cannot fit normalizer on an empty dataset")

    sdf_sum = 0.0
    sdf_sq_sum = 0.0
    sdf_count = 0
    condition_vectors: list[np.ndarray] = []

    for idx in selected:
        raw = dataset.get_raw_item(idx)
        base = build_base_geometry_grid(raw.geometry)
        sdf = base[0].astype(np.float64)
        sdf_sum += float(np.sum(sdf))
        sdf_sq_sum += float(np.sum(sdf * sdf))
        sdf_count += int(sdf.size)
        condition_vectors.append(raw.condition_vector.astype(np.float64))

    sdf_mean = sdf_sum / max(sdf_count, 1)
    sdf_var = max(sdf_sq_sum / max(sdf_count, 1) - sdf_mean * sdf_mean, 0.0)
    condition_array = np.stack(condition_vectors, axis=0)
    condition_mean = condition_array.mean(axis=0)
    condition_std = condition_array.std(axis=0)
    condition_std = np.where(condition_std < EPS, 1.0, condition_std)

    return ScalarNormalizer(
        sdf_mean=float(sdf_mean),
        sdf_std=float(max(np.sqrt(sdf_var), EPS)),
        condition_mean=condition_mean.astype(float).tolist(),
        condition_std=condition_std.astype(float).tolist(),
        condition_defaults=dict(dataset.condition_table.defaults),
    )

