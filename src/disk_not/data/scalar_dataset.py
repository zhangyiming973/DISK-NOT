from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from disk_not.data.conditions import CONDITION_KEYS, ConditionTable, load_condition_table
from disk_not.data.geometry_dataset import (
    GeometrySample,
    append_condition_channels,
    build_base_geometry_grid,
    load_geometry_npz,
)
from disk_not.data.normalizer import ScalarNormalizer

REQUIRED_LABEL_FIELDS: tuple[str, ...] = ("sample_id", "status", "mass", "max_vm", "max_u")
TARGET_KEYS: tuple[str, ...] = ("log_mass", "max_vm_norm", "max_u_norm")


@dataclass(frozen=True)
class ScalarLabel:
    sample_id: str
    template_id: str | None
    generator_type: str | None
    status: str
    mass: float
    max_vm: float
    max_u: float
    min_safety_margin: float | None
    mesh_nodes: int | None
    mesh_elements: int | None
    solve_time_sec: float | None


@dataclass(frozen=True)
class RawScalarItem:
    geometry: GeometrySample
    label: ScalarLabel
    condition: dict[str, float]
    condition_vector: np.ndarray
    target: np.ndarray


def _optional_float(row: Mapping[str, str], key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    return float(value)


def _optional_int(row: Mapping[str, str], key: str) -> int | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    return int(float(value))


def read_scalar_labels(labels_csv: str | Path, require_ok: bool = True) -> list[ScalarLabel]:
    path = Path(labels_csv)
    if not path.exists():
        raise FileNotFoundError(f"Scalar labels CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [field for field in REQUIRED_LABEL_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing required scalar label fields: {missing}")
        labels: list[ScalarLabel] = []
        for row_no, row in enumerate(reader, start=2):
            status = str(row.get("status", "")).strip()
            if require_ok and status != "ok":
                continue
            try:
                mass = float(row["mass"])
                max_vm = float(row["max_vm"])
                max_u = float(row["max_u"])
            except ValueError as exc:
                raise ValueError(f"{path}:{row_no}: mass, max_vm, and max_u must be numeric") from exc
            if mass <= 0.0 or max_vm < 0.0 or max_u < 0.0:
                raise ValueError(f"{path}:{row_no}: mass must be positive; max_vm/max_u must be non-negative")
            labels.append(
                ScalarLabel(
                    sample_id=str(row["sample_id"]),
                    template_id=row.get("template_id") or None,
                    generator_type=row.get("generator_type") or None,
                    status=status,
                    mass=mass,
                    max_vm=max_vm,
                    max_u=max_u,
                    min_safety_margin=_optional_float(row, "min_safety_margin"),
                    mesh_nodes=_optional_int(row, "mesh_nodes"),
                    mesh_elements=_optional_int(row, "mesh_elements"),
                    solve_time_sec=_optional_float(row, "solve_time_sec"),
                )
            )
    if not labels:
        raise ValueError(f"{path}: no usable status == ok scalar labels")
    return labels


class ScalarDiskDataset(Dataset):
    """Dataset for scalar disk NOT training.

    Each item returns tensors:
    ``geometry_grid`` [13,H,W], ``condition`` [6], ``scalar_target`` [3].
    The first seven grid channels are geometry; the last six are broadcast,
    normalized condition channels.
    """

    def __init__(
        self,
        geometry_dir: str | Path,
        labels_csv: str | Path,
        condition_specs_path: str | Path | None = None,
        normalizer: ScalarNormalizer | None = None,
        condition_defaults: Mapping[str, Any] | None = None,
        sample_ids: Sequence[str] | None = None,
    ) -> None:
        self.geometry_dir = Path(geometry_dir)
        if not self.geometry_dir.exists():
            raise FileNotFoundError(f"Geometry directory not found: {self.geometry_dir}")
        self.labels = read_scalar_labels(labels_csv, require_ok=True)
        if sample_ids is not None:
            keep = set(sample_ids)
            self.labels = [label for label in self.labels if label.sample_id in keep]
            if not self.labels:
                raise ValueError("No scalar labels remain after sample_ids filtering")
        self.condition_table: ConditionTable = load_condition_table(condition_specs_path, defaults=condition_defaults)
        self.normalizer = normalizer

    def __len__(self) -> int:
        return len(self.labels)

    def geometry_path_for(self, sample_id: str) -> Path:
        direct = self.geometry_dir / f"{sample_id}.npz"
        if direct.exists():
            return direct
        candidates = sorted(self.geometry_dir.glob(f"{sample_id}*.npz"))
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise FileNotFoundError(f"No geometry NPZ found for sample_id={sample_id!r} in {self.geometry_dir}")
        raise ValueError(f"Multiple geometry NPZ files found for sample_id={sample_id!r}: {candidates}")

    def get_raw_item(self, index: int) -> RawScalarItem:
        label = self.labels[index]
        geometry = load_geometry_npz(self.geometry_path_for(label.sample_id))
        condition = self.condition_table.get(label.sample_id)
        condition_vec = np.asarray([condition[key] for key in CONDITION_KEYS], dtype=np.float32)
        target = np.asarray(
            [
                math.log(label.mass),
                label.max_vm / condition["sigma_allow"],
                label.max_u / condition["u_allow"],
            ],
            dtype=np.float32,
        )
        return RawScalarItem(
            geometry=geometry,
            label=label,
            condition=condition,
            condition_vector=condition_vec,
            target=target,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        raw = self.get_raw_item(index)
        base_grid = build_base_geometry_grid(raw.geometry)
        if self.normalizer is None:
            base_grid_norm = base_grid
            condition_norm = raw.condition_vector
        else:
            base_grid_norm = self.normalizer.normalize_base_geometry(base_grid)
            condition_norm = self.normalizer.normalize_condition(raw.condition_vector)
        geometry_grid = append_condition_channels(base_grid_norm, condition_norm)
        return {
            "sample_id": raw.label.sample_id,
            "geometry_grid": torch.from_numpy(geometry_grid.astype(np.float32)),
            "condition": torch.from_numpy(condition_norm.astype(np.float32)),
            "condition_raw": torch.from_numpy(raw.condition_vector.astype(np.float32)),
            "scalar_target": torch.from_numpy(raw.target.astype(np.float32)),
        }

