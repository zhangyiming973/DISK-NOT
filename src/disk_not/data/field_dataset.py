from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from disk_not.data.conditions import CONDITION_KEYS, ConditionTable, load_condition_table
from disk_not.data.field_normalizer import FieldNormalizer
from disk_not.data.geometry_dataset import append_condition_channels, build_base_geometry_grid, load_geometry_npz

FIELD_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")
SAMPLING_POLICY_RANDOM = "random"
SAMPLING_POLICY_HOTSPOT_MIXED = "hotspot_mixed"
SAMPLING_POLICY_CHOICES: tuple[str, ...] = (SAMPLING_POLICY_RANDOM, SAMPLING_POLICY_HOTSPOT_MIXED)


@dataclass(frozen=True)
class FieldRecord:
    sample_id: str
    geometry_path: Path
    field_path: Path
    condition_override: dict[str, float]


@dataclass(frozen=True)
class RawFieldItem:
    sample_id: str
    geometry: Any
    condition: dict[str, float]
    condition_vector: np.ndarray
    query_points: np.ndarray
    query_mask: np.ndarray
    field_target: dict[str, np.ndarray]
    cells: np.ndarray | None


def _optional_float(row: Mapping[str, str], key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    return float(value)


def _read_manifest_records(
    manifest_csv: str | Path,
    geometry_dir: str | Path | None = None,
    field_dir: str | Path | None = None,
) -> list[FieldRecord]:
    path = Path(manifest_csv)
    root = path.parent
    if not path.exists():
        raise FileNotFoundError(f"Field manifest CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"sample_id", "geometry_npz", "field_npz"}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path}: missing required manifest fields: {missing}")
        records: list[FieldRecord] = []
        for row in reader:
            if row.get("fem_success") not in (None, "", "True", "true", "1", "yes"):
                continue
            sample_id = str(row["sample_id"])
            geom_rel = Path(row["geometry_npz"])
            field_rel = Path(row["field_npz"])
            geom_path = (Path(geometry_dir) / geom_rel.name) if geometry_dir else (root / geom_rel)
            field_path = (Path(field_dir) / field_rel.name) if field_dir else (root / field_rel)
            overrides = {
                key: float(value)
                for key in CONDITION_KEYS
                if (value := row.get(key)) not in (None, "")
            }
            records.append(FieldRecord(sample_id, geom_path, field_path, overrides))
    if not records:
        raise ValueError(f"{path}: no usable FEM field records")
    return records


def _glob_field_records(geometry_dir: str | Path, field_dir: str | Path) -> list[FieldRecord]:
    geom_dir = Path(geometry_dir)
    fld_dir = Path(field_dir)
    if not geom_dir.exists():
        raise FileNotFoundError(f"Geometry directory not found: {geom_dir}")
    if not fld_dir.exists():
        raise FileNotFoundError(f"Field directory not found: {fld_dir}")
    records: list[FieldRecord] = []
    for field_path in sorted(fld_dir.glob("*.npz")):
        sample_id = field_path.stem
        geometry_path = geom_dir / f"{sample_id}.npz"
        if geometry_path.exists():
            records.append(FieldRecord(sample_id, geometry_path, field_path, {}))
    if not records:
        raise ValueError(f"No matching geometry/field NPZ pairs found in {geom_dir} and {fld_dir}")
    return records


def _load_field_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray | None]:
    npz_path = Path(path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Field NPZ not found: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    if "query_points" not in data:
        raise ValueError(f"{npz_path}: missing query_points")
    query_points = np.asarray(data["query_points"], dtype=np.float32)
    if query_points.ndim != 2 or query_points.shape[1] != 2:
        raise ValueError(f"{npz_path}: query_points must be [N,2], got {query_points.shape}")

    query_mask = np.asarray(data["query_mask"], dtype=np.uint8) if "query_mask" in data else np.ones(query_points.shape[0], dtype=np.uint8)
    if query_mask.shape != (query_points.shape[0],):
        raise ValueError(f"{npz_path}: query_mask must be [N], got {query_mask.shape}")

    field_target: dict[str, np.ndarray] = {}
    for key in FIELD_KEYS:
        if key not in data:
            raise ValueError(f"{npz_path}: missing field target {key}")
        arr = np.asarray(data[key], dtype=np.float32).reshape(-1, 1)
        if arr.shape[0] != query_points.shape[0]:
            raise ValueError(f"{npz_path}: {key} length {arr.shape[0]} does not match query_points {query_points.shape[0]}")
        field_target[key] = arr

    cells = np.asarray(data["cells"], dtype=np.int64) if "cells" in data else None
    return query_points, query_mask, field_target, cells


class FieldDiskDataset(Dataset):
    """Field NOT dataset over FEM mesh nodes.

    Each item returns a fixed-size sampled point cloud unless ``query_count`` is
    None, in which case all valid FEM nodes are returned. Variable-size full
    evaluation is intended for batch_size=1.
    """

    def __init__(
        self,
        geometry_dir: str | Path | None = None,
        field_dir: str | Path | None = None,
        manifest_csv: str | Path | None = None,
        condition_specs_path: str | Path | None = None,
        normalizer: FieldNormalizer | None = None,
        sample_ids: Sequence[str] | None = None,
        query_count: int | None = 2048,
        random_query_sampling: bool = True,
        sampling_policy: str = SAMPLING_POLICY_RANDOM,
        hotspot_fraction: float = 0.25,
        hotspot_top_fraction: float = 0.10,
        hotspot_query_count: int = 0,
        hotspot_field_key: str = "sigma_vm",
        seed: int = 20260606,
    ) -> None:
        if manifest_csv is None:
            if geometry_dir is None or field_dir is None:
                raise ValueError("geometry_dir and field_dir are required when manifest_csv is not provided")
            self.records = _glob_field_records(geometry_dir, field_dir)
        else:
            self.records = _read_manifest_records(manifest_csv, geometry_dir=geometry_dir, field_dir=field_dir)
        if sample_ids is not None:
            keep = set(sample_ids)
            self.records = [record for record in self.records if record.sample_id in keep]
            if not self.records:
                raise ValueError("No field records remain after sample_ids filtering")
        self.condition_table: ConditionTable = load_condition_table(condition_specs_path)
        self.normalizer = normalizer
        self.query_count = query_count
        self.random_query_sampling = random_query_sampling
        if sampling_policy not in SAMPLING_POLICY_CHOICES:
            raise ValueError(f"sampling_policy must be one of {SAMPLING_POLICY_CHOICES}, got {sampling_policy!r}")
        self.sampling_policy = sampling_policy
        self.hotspot_fraction = float(hotspot_fraction)
        self.hotspot_top_fraction = float(hotspot_top_fraction)
        self.hotspot_query_count = int(hotspot_query_count)
        self.hotspot_field_key = str(hotspot_field_key)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.records)

    def get_raw_item(self, index: int) -> RawFieldItem:
        record = self.records[index]
        geometry = load_geometry_npz(record.geometry_path)
        condition = self.condition_table.get(record.sample_id, override=record.condition_override)
        condition_vec = np.asarray([condition[key] for key in CONDITION_KEYS], dtype=np.float32)
        query_points, query_mask, field_target, cells = _load_field_npz(record.field_path)
        return RawFieldItem(
            sample_id=record.sample_id,
            geometry=geometry,
            condition=condition,
            condition_vector=condition_vec,
            query_points=query_points,
            query_mask=query_mask,
            field_target=field_target,
            cells=cells,
        )

    def _sample_indices(
        self,
        index: int,
        valid_indices: np.ndarray,
        field_target: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.query_count is None:
            mask = np.ones(valid_indices.shape[0], dtype=np.float32)
            return valid_indices, mask
        nq = int(self.query_count)
        if nq <= 0:
            raise ValueError("query_count must be positive or None")
        if self.random_query_sampling:
            rng = np.random.default_rng(self.seed + index)
        else:
            rng = np.random.default_rng(self.seed + index)

        legacy_hotspot_nq = min(max(self.hotspot_query_count, 0), nq)
        hotspot_nq = legacy_hotspot_nq
        if hotspot_nq <= 0 and self.sampling_policy == SAMPLING_POLICY_HOTSPOT_MIXED:
            hotspot_nq = int(round(nq * min(max(self.hotspot_fraction, 0.0), 1.0)))
        hotspot_nq = min(max(hotspot_nq, 0), nq)
        use_hotspot = self.sampling_policy == SAMPLING_POLICY_HOTSPOT_MIXED or legacy_hotspot_nq > 0
        if self.random_query_sampling and use_hotspot and hotspot_nq > 0:
            if field_target is None or self.hotspot_field_key not in field_target:
                raise ValueError(f"hotspot field key not found: {self.hotspot_field_key}")
            values = field_target[self.hotspot_field_key].reshape(-1)
            valid_values = values[valid_indices]
            top_fraction = min(max(self.hotspot_top_fraction, 0.0), 1.0)
            top_count = min(max(1, int(np.ceil(valid_indices.shape[0] * top_fraction))), valid_indices.shape[0])
            top_local = np.argpartition(valid_values, -top_count)[-top_count:]
            top_indices = valid_indices[top_local]
            replace_hot = top_indices.shape[0] < hotspot_nq
            hotspot = rng.choice(top_indices, size=hotspot_nq, replace=replace_hot)
            random_nq = nq - hotspot_nq
            replace_random = valid_indices.shape[0] < random_nq
            random_part = rng.choice(valid_indices, size=random_nq, replace=replace_random) if random_nq > 0 else np.empty(0, dtype=valid_indices.dtype)
            sampled = np.concatenate([random_part, hotspot], axis=0)
            rng.shuffle(sampled)
        elif self.random_query_sampling:
            replace = valid_indices.shape[0] < nq
            sampled = rng.choice(valid_indices, size=min(nq, valid_indices.shape[0]) if not replace else nq, replace=replace)
        else:
            if valid_indices.shape[0] >= nq:
                sampled = np.sort(rng.choice(valid_indices, size=nq, replace=False))
            else:
                sampled = valid_indices
        query_mask = np.ones(sampled.shape[0], dtype=np.float32)
        if sampled.shape[0] < nq:
            pad = nq - sampled.shape[0]
            sampled = np.concatenate([sampled, np.zeros(pad, dtype=sampled.dtype)], axis=0)
            query_mask = np.concatenate([query_mask, np.zeros(pad, dtype=np.float32)], axis=0)
        return sampled.astype(np.int64), query_mask.astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        raw = self.get_raw_item(index)
        valid_indices = np.flatnonzero(raw.query_mask > 0)
        if valid_indices.size == 0:
            raise ValueError(f"{raw.sample_id}: no valid query points")
        point_indices, sampled_mask = self._sample_indices(index, valid_indices, raw.field_target)
        query_points = raw.query_points[point_indices]
        field_target = {key: value[point_indices] for key, value in raw.field_target.items()}

        base_grid = build_base_geometry_grid(raw.geometry)
        if self.normalizer is None:
            base_grid_norm = base_grid
            condition_norm = raw.condition_vector
            query_points_norm = query_points
            field_target_norm = field_target
        else:
            base_grid_norm = self.normalizer.normalize_base_geometry(base_grid)
            condition_norm = self.normalizer.normalize_condition(raw.condition_vector)
            query_points_norm = self.normalizer.normalize_query_points(query_points)
            field_target_norm = self.normalizer.normalize_field_target(field_target, condition=raw.condition_vector)
        geometry_grid = append_condition_channels(base_grid_norm, condition_norm)
        return {
            "sample_id": raw.sample_id,
            "geometry_grid": torch.from_numpy(geometry_grid.astype(np.float32)),
            "condition": torch.from_numpy(condition_norm.astype(np.float32)),
            "condition_raw": torch.from_numpy(raw.condition_vector.astype(np.float32)),
            "query_points": torch.from_numpy(query_points_norm.astype(np.float32)),
            "query_points_raw": torch.from_numpy(query_points.astype(np.float32)),
            "query_mask": torch.from_numpy(sampled_mask.astype(np.float32)),
            "field_target": {key: torch.from_numpy(value.astype(np.float32)) for key, value in field_target_norm.items()},
            "field_target_raw": {key: torch.from_numpy(value.astype(np.float32)) for key, value in field_target.items()},
            "point_weight": torch.from_numpy(sampled_mask.astype(np.float32)),
        }
