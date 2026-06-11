from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from disk_not.data.conditions import CONDITION_KEYS, DEFAULT_CONDITION, canonicalize_condition
from disk_not.data.geometry_dataset import build_base_geometry_grid

EPS = 1.0e-8
FIELD_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")
FIELD_SCALING_STANDARD = "standard"
FIELD_SCALING_PHYSICS_NORM = "physics_norm"
FIELD_SCALING_CHOICES: tuple[str, ...] = (FIELD_SCALING_STANDARD, FIELD_SCALING_PHYSICS_NORM)
_SIGMA_ALLOW_INDEX = CONDITION_KEYS.index("sigma_allow")
_U_ALLOW_INDEX = CONDITION_KEYS.index("u_allow")


@dataclass
class FieldNormalizer:
    sdf_mean: float = 0.0
    sdf_std: float = 1.0
    condition_mean: list[float] = field(default_factory=lambda: [0.0] * len(CONDITION_KEYS))
    condition_std: list[float] = field(default_factory=lambda: [1.0] * len(CONDITION_KEYS))
    query_min: list[float] = field(default_factory=lambda: [0.0, 0.0])
    query_max: list[float] = field(default_factory=lambda: [1.0, 1.0])
    field_mean: dict[str, float] = field(default_factory=lambda: {key: 0.0 for key in FIELD_KEYS})
    field_std: dict[str, float] = field(default_factory=lambda: {key: 1.0 for key in FIELD_KEYS})
    condition_keys: list[str] = field(default_factory=lambda: list(CONDITION_KEYS))
    condition_defaults: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CONDITION))
    field_scaling: str = FIELD_SCALING_STANDARD
    field_strategy: str = "standard_mean_std_si_v1"
    query_strategy: str = "global_minmax_to_0_1_v1"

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

    def normalize_query_points(self, query_points: np.ndarray) -> np.ndarray:
        pts = np.asarray(query_points, dtype=np.float32)
        lo = np.asarray(self.query_min, dtype=np.float32)
        hi = np.asarray(self.query_max, dtype=np.float32)
        denom = np.maximum(hi - lo, EPS)
        return ((pts - lo) / denom).astype(np.float32)

    def denormalize_query_points(self, query_points: np.ndarray) -> np.ndarray:
        pts = np.asarray(query_points, dtype=np.float32)
        lo = np.asarray(self.query_min, dtype=np.float32)
        hi = np.asarray(self.query_max, dtype=np.float32)
        return (pts * np.maximum(hi - lo, EPS) + lo).astype(np.float32)

    def _condition_allow_numpy(self, condition: Mapping[str, Any] | np.ndarray | None, key: str) -> np.ndarray | float:
        if condition is None:
            raise ValueError(f"field_scaling={self.field_scaling!r} requires raw condition values")
        if isinstance(condition, Mapping):
            canonical = canonicalize_condition(condition, defaults=self.condition_defaults)
            return float(canonical["u_allow"] if key in ("u_r", "u_z") else canonical["sigma_allow"])
        vec = np.asarray(condition, dtype=np.float32)
        index = _U_ALLOW_INDEX if key in ("u_r", "u_z") else _SIGMA_ALLOW_INDEX
        scale = vec[..., index]
        return np.maximum(scale, EPS)

    def _condition_allow_like(self, condition: Any, key: str, value: Any) -> Any:
        if condition is None:
            raise ValueError(f"field_scaling={self.field_scaling!r} requires raw condition values")
        if isinstance(condition, Mapping):
            canonical = canonicalize_condition(condition, defaults=self.condition_defaults)
            return float(canonical["u_allow"] if key in ("u_r", "u_z") else canonical["sigma_allow"])
        index = _U_ALLOW_INDEX if key in ("u_r", "u_z") else _SIGMA_ALLOW_INDEX
        if hasattr(value, "detach"):
            import torch

            cond = condition if isinstance(condition, torch.Tensor) else torch.as_tensor(condition)
            scale = cond.to(device=value.device, dtype=value.dtype)[..., index].clamp_min(EPS)
            while scale.ndim < value.ndim:
                scale = scale.unsqueeze(-1)
            return scale
        scale_np = np.asarray(condition, dtype=np.float32)[..., index]
        while scale_np.ndim < np.asarray(value).ndim:
            scale_np = np.expand_dims(scale_np, axis=-1)
        return np.maximum(scale_np, EPS)

    def normalize_field_target(
        self,
        target: Mapping[str, np.ndarray],
        condition: Mapping[str, Any] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        if self.field_scaling == FIELD_SCALING_STANDARD:
            return {
                key: ((np.asarray(target[key], dtype=np.float32) - float(self.field_mean[key])) / max(float(self.field_std[key]), EPS)).astype(np.float32)
                for key in FIELD_KEYS
            }
        if self.field_scaling == FIELD_SCALING_PHYSICS_NORM:
            return {
                key: (np.asarray(target[key], dtype=np.float32) / self._condition_allow_numpy(condition, key)).astype(np.float32)
                for key in FIELD_KEYS
            }
        raise ValueError(f"Unsupported field_scaling: {self.field_scaling}")

    def denormalize_field_prediction(
        self,
        prediction: Mapping[str, Any],
        condition: Mapping[str, Any] | np.ndarray | Any | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.field_scaling == FIELD_SCALING_STANDARD:
            for key in FIELD_KEYS:
                value = prediction[key]
                out[key] = value * float(self.field_std[key]) + float(self.field_mean[key])
            return out
        if self.field_scaling == FIELD_SCALING_PHYSICS_NORM:
            for key in FIELD_KEYS:
                value = prediction[key]
                out[key] = value * self._condition_allow_like(condition, key, value)
            return out
        raise ValueError(f"Unsupported field_scaling: {self.field_scaling}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sdf_mean": self.sdf_mean,
            "sdf_std": self.sdf_std,
            "condition_mean": self.condition_mean,
            "condition_std": self.condition_std,
            "condition_keys": self.condition_keys,
            "condition_defaults": self.condition_defaults,
            "query_min": self.query_min,
            "query_max": self.query_max,
            "field_mean": self.field_mean,
            "field_std": self.field_std,
            "field_scaling": self.field_scaling,
            "field_strategy": self.field_strategy,
            "query_strategy": self.query_strategy,
            "version": "field_normalizer_v1",
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FieldNormalizer":
        field_scaling = str(data.get("field_scaling", ""))
        field_strategy = str(data.get("field_strategy", "standard_mean_std_si_v1"))
        if not field_scaling:
            field_scaling = FIELD_SCALING_PHYSICS_NORM if field_strategy == "physics_norm_v1" else FIELD_SCALING_STANDARD
        return cls(
            sdf_mean=float(data["sdf_mean"]),
            sdf_std=float(data["sdf_std"]),
            condition_mean=[float(x) for x in data["condition_mean"]],
            condition_std=[float(x) for x in data["condition_std"]],
            condition_keys=[str(x) for x in data.get("condition_keys", CONDITION_KEYS)],
            condition_defaults={k: float(v) for k, v in data.get("condition_defaults", DEFAULT_CONDITION).items()},
            query_min=[float(x) for x in data["query_min"]],
            query_max=[float(x) for x in data["query_max"]],
            field_mean={key: float(data["field_mean"][key]) for key in FIELD_KEYS},
            field_std={key: float(data["field_std"][key]) for key in FIELD_KEYS},
            field_scaling=field_scaling,
            field_strategy=field_strategy,
            query_strategy=str(data.get("query_strategy", "global_minmax_to_0_1_v1")),
        )

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FieldNormalizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_field_normalizer(path: str | Path) -> FieldNormalizer:
    return FieldNormalizer.load(path)


class _RunningStats:
    def __init__(self) -> None:
        self.sum = 0.0
        self.sq_sum = 0.0
        self.count = 0

    def update(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64)
        self.sum += float(np.sum(arr))
        self.sq_sum += float(np.sum(arr * arr))
        self.count += int(arr.size)

    @property
    def mean(self) -> float:
        return self.sum / max(self.count, 1)

    @property
    def std(self) -> float:
        mean = self.mean
        var = max(self.sq_sum / max(self.count, 1) - mean * mean, 0.0)
        return float(max(np.sqrt(var), EPS))


def fit_field_normalizer(
    dataset: Any,
    indices: Iterable[int] | None = None,
    max_points_per_sample: int | None = 8192,
    field_scaling: str = FIELD_SCALING_STANDARD,
) -> FieldNormalizer:
    if field_scaling not in FIELD_SCALING_CHOICES:
        raise ValueError(f"field_scaling must be one of {FIELD_SCALING_CHOICES}, got {field_scaling!r}")
    selected = list(range(len(dataset))) if indices is None else list(indices)
    if not selected:
        raise ValueError("Cannot fit field normalizer on an empty dataset")

    sdf_stats = _RunningStats()
    field_stats = {key: _RunningStats() for key in FIELD_KEYS}
    condition_vectors: list[np.ndarray] = []
    query_min = np.full(2, np.inf, dtype=np.float64)
    query_max = np.full(2, -np.inf, dtype=np.float64)

    for idx in selected:
        raw = dataset.get_raw_item(idx)
        base = build_base_geometry_grid(raw.geometry)
        sdf_stats.update(base[0])
        condition_vectors.append(raw.condition_vector.astype(np.float64))

        valid = np.flatnonzero(raw.query_mask > 0)
        if valid.size == 0:
            continue
        if max_points_per_sample is not None and valid.size > max_points_per_sample:
            rng = np.random.default_rng(20260611 + idx)
            valid = rng.choice(valid, size=int(max_points_per_sample), replace=False)
        pts = raw.query_points[valid].astype(np.float64)
        query_min = np.minimum(query_min, np.min(pts, axis=0))
        query_max = np.maximum(query_max, np.max(pts, axis=0))
        for key in FIELD_KEYS:
            field_stats[key].update(raw.field_target[key][valid])

    condition_array = np.stack(condition_vectors, axis=0)
    condition_mean = condition_array.mean(axis=0)
    condition_std = condition_array.std(axis=0)
    condition_std = np.where(condition_std < EPS, 1.0, condition_std)
    query_min = np.where(np.isfinite(query_min), query_min, 0.0)
    query_max = np.where(np.isfinite(query_max), query_max, 1.0)
    query_max = np.where(np.abs(query_max - query_min) < EPS, query_min + 1.0, query_max)

    return FieldNormalizer(
        sdf_mean=sdf_stats.mean,
        sdf_std=sdf_stats.std,
        condition_mean=condition_mean.astype(float).tolist(),
        condition_std=condition_std.astype(float).tolist(),
        condition_defaults=dict(dataset.condition_table.defaults),
        query_min=query_min.astype(float).tolist(),
        query_max=query_max.astype(float).tolist(),
        field_mean={key: field_stats[key].mean for key in FIELD_KEYS},
        field_std={key: field_stats[key].std for key in FIELD_KEYS},
        field_scaling=field_scaling,
        field_strategy="physics_norm_v1" if field_scaling == FIELD_SCALING_PHYSICS_NORM else "standard_mean_std_si_v1",
    )
