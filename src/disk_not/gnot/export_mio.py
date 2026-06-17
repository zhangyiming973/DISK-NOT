from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from disk_not.data.conditions import CONDITION_KEYS
from disk_not.data.field_dataset import FIELD_KEYS, FieldDiskDataset, RawFieldItem
from disk_not.data.geometry_dataset import BASE_GEOMETRY_CHANNELS, build_base_geometry_grid

GNOT_OFFICIAL_COMMIT = "5ee2e6925a43f9a340a6016bad4da2c82a452cbe"
GNOT_MIO_SCHEMA_VERSION = "disk_gnot_mio_v1"
GEOMETRY_INPUT_KEYS: tuple[str, ...] = ("r", "z", *BASE_GEOMETRY_CHANNELS)


@dataclass(frozen=True)
class GNOTMIOConfig:
    geometry_tokens: int = 1024
    query_tokens: int = 512
    seed: int = 2026
    geometry_sampling: str = "solid_boundary_mixed"
    query_sampling: str = "random"
    normalize: bool = True
    file_format: str = "npz"

    def __post_init__(self) -> None:
        if self.geometry_tokens <= 0:
            raise ValueError("geometry_tokens must be positive")
        if self.query_tokens <= 0:
            raise ValueError("query_tokens must be positive")
        if self.geometry_sampling != "solid_boundary_mixed":
            raise ValueError("Only geometry_sampling='solid_boundary_mixed' is supported")
        if self.query_sampling != "random":
            raise ValueError("Only query_sampling='random' is supported")
        if self.file_format != "npz":
            raise ValueError("Only file_format='npz' is supported")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema_version"] = GNOT_MIO_SCHEMA_VERSION
        payload["official_gnot_commit"] = GNOT_OFFICIAL_COMMIT
        payload["condition_keys"] = list(CONDITION_KEYS)
        payload["target_keys"] = list(FIELD_KEYS)
        payload["input_func_keys"] = [list(GEOMETRY_INPUT_KEYS)]
        return payload


@dataclass(frozen=True)
class GNOTMIOSample:
    sample_id: str
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    input_funcs: tuple[np.ndarray, ...]
    target_keys: tuple[str, ...] = FIELD_KEYS
    theta_keys: tuple[str, ...] = CONDITION_KEYS
    input_func_keys: tuple[tuple[str, ...], ...] = (GEOMETRY_INPUT_KEYS,)

    def as_official_item(self) -> list[Any]:
        return [self.x, self.y, self.theta, self.input_funcs]


def _normalize_base_grid(dataset: FieldDiskDataset, raw: RawFieldItem) -> np.ndarray:
    base_grid = build_base_geometry_grid(raw.geometry)
    if dataset.normalizer is None:
        return base_grid
    return dataset.normalizer.normalize_base_geometry(base_grid)


def _normalize_condition(dataset: FieldDiskDataset, raw: RawFieldItem) -> np.ndarray:
    if dataset.normalizer is None:
        return raw.condition_vector.astype(np.float32)
    return dataset.normalizer.normalize_condition(raw.condition_vector)


def _normalize_query_points(dataset: FieldDiskDataset, points: np.ndarray) -> np.ndarray:
    if dataset.normalizer is None:
        return points.astype(np.float32)
    return dataset.normalizer.normalize_query_points(points)


def _normalize_field_target(dataset: FieldDiskDataset, raw: RawFieldItem, indices: np.ndarray) -> dict[str, np.ndarray]:
    target = {key: raw.field_target[key][indices] for key in FIELD_KEYS}
    if dataset.normalizer is None:
        return target
    return dataset.normalizer.normalize_field_target(target, condition=raw.condition_vector)


def _sample_with_replacement_guard(indices: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    if indices.size == 0:
        raise ValueError("Cannot sample from an empty index set")
    replace = indices.size < count
    return rng.choice(indices, size=count, replace=replace).astype(np.int64)


def _sample_query_indices(raw: RawFieldItem, count: int, rng: np.random.Generator) -> np.ndarray:
    valid = np.flatnonzero(raw.query_mask > 0)
    return _sample_with_replacement_guard(valid, count, rng)


def _near_boundary_mask(solid_mask: np.ndarray) -> np.ndarray:
    solid = solid_mask.astype(bool)
    padded = np.pad(solid, 1, mode="constant", constant_values=False)
    neighbors = (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
        | padded[:-2, :-2]
        | padded[:-2, 2:]
        | padded[2:, :-2]
        | padded[2:, 2:]
    )
    return solid & ~neighbors


def _sample_geometry_indices(raw: RawFieldItem, count: int, rng: np.random.Generator) -> np.ndarray:
    solid = raw.geometry.solid_mask.astype(bool).reshape(-1)
    boundary = _near_boundary_mask(raw.geometry.solid_mask).reshape(-1)
    solid_indices = np.flatnonzero(solid)
    boundary_indices = np.flatnonzero(boundary)
    all_indices = np.arange(solid.shape[0], dtype=np.int64)
    primary = solid_indices if solid_indices.size else all_indices

    boundary_count = min(count // 2, boundary_indices.size)
    solid_count = count - boundary_count
    parts: list[np.ndarray] = []
    if boundary_count > 0:
        parts.append(_sample_with_replacement_guard(boundary_indices, boundary_count, rng))
    parts.append(_sample_with_replacement_guard(primary, solid_count, rng))
    sampled = np.concatenate(parts, axis=0)
    rng.shuffle(sampled)
    return sampled.astype(np.int64)


def _geometry_branch(dataset: FieldDiskDataset, raw: RawFieldItem, count: int, rng: np.random.Generator) -> np.ndarray:
    base_grid = _normalize_base_grid(dataset, raw)
    height, width = base_grid.shape[1], base_grid.shape[2]
    grid_rz = raw.geometry.grid_rz.reshape(height * width, 2).astype(np.float32)
    if dataset.normalizer is not None:
        points = dataset.normalizer.normalize_query_points(grid_rz)
    else:
        points = grid_rz
    features = base_grid.reshape(base_grid.shape[0], height * width).T.astype(np.float32)
    branch = np.concatenate([points.astype(np.float32), features], axis=1)
    indices = _sample_geometry_indices(raw, count, rng)
    return branch[indices].astype(np.float32)


def export_gnot_mio_sample(dataset: FieldDiskDataset, index: int, config: GNOTMIOConfig) -> GNOTMIOSample:
    raw = dataset.get_raw_item(index)
    rng = np.random.default_rng(int(config.seed) + int(index))
    query_indices = _sample_query_indices(raw, config.query_tokens, rng)
    x = _normalize_query_points(dataset, raw.query_points[query_indices])
    target = _normalize_field_target(dataset, raw, query_indices)
    y = np.concatenate([target[key] for key in FIELD_KEYS], axis=1).astype(np.float32)
    theta = _normalize_condition(dataset, raw).astype(np.float32)
    geometry_func = _geometry_branch(dataset, raw, config.geometry_tokens, rng)
    return GNOTMIOSample(
        sample_id=raw.sample_id,
        x=x.astype(np.float32),
        y=y,
        theta=theta,
        input_funcs=(geometry_func,),
    )


def save_gnot_mio_npz(sample: GNOTMIOSample, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        sample_id=np.asarray(sample.sample_id),
        x=sample.x.astype(np.float32),
        y=sample.y.astype(np.float32),
        theta=sample.theta.astype(np.float32),
        input_func_0=sample.input_funcs[0].astype(np.float32),
        target_keys=np.asarray(sample.target_keys),
        theta_keys=np.asarray(sample.theta_keys),
        input_func_0_keys=np.asarray(sample.input_func_keys[0]),
        schema_version=np.asarray(GNOT_MIO_SCHEMA_VERSION),
    )


def _scalar_string(value: Any) -> str:
    arr = np.asarray(value)
    return str(arr.item()) if arr.shape == () else str(value)


def load_gnot_mio_npz(path: str | Path) -> GNOTMIOSample:
    data = np.load(Path(path), allow_pickle=False)
    return GNOTMIOSample(
        sample_id=_scalar_string(data["sample_id"]),
        x=np.asarray(data["x"], dtype=np.float32),
        y=np.asarray(data["y"], dtype=np.float32),
        theta=np.asarray(data["theta"], dtype=np.float32),
        input_funcs=(np.asarray(data["input_func_0"], dtype=np.float32),),
        target_keys=tuple(str(x) for x in data["target_keys"].tolist()),
        theta_keys=tuple(str(x) for x in data["theta_keys"].tolist()),
        input_func_keys=(tuple(str(x) for x in data["input_func_0_keys"].tolist()),),
    )


def _schema_for_sample(sample: GNOTMIOSample) -> dict[str, Any]:
    return {
        "schema_version": GNOT_MIO_SCHEMA_VERSION,
        "x_shape": list(sample.x.shape),
        "y_shape": list(sample.y.shape),
        "theta_shape": list(sample.theta.shape),
        "input_func_shapes": [list(arr.shape) for arr in sample.input_funcs],
        "target_keys": list(sample.target_keys),
        "theta_keys": list(sample.theta_keys),
        "input_func_keys": [list(keys) for keys in sample.input_func_keys],
        "official_gnot_commit": GNOT_OFFICIAL_COMMIT,
    }


def _assert_schema_consistent(reference: dict[str, Any], sample: GNOTMIOSample) -> None:
    current = _schema_for_sample(sample)
    for key in ("x_shape", "y_shape", "theta_shape", "input_func_shapes", "target_keys", "theta_keys", "input_func_keys"):
        if current[key] != reference[key]:
            raise ValueError(f"Inconsistent GNOT MIO schema for {sample.sample_id}: {key} {current[key]} != {reference[key]}")


def export_gnot_mio_dataset(
    dataset: FieldDiskDataset,
    output_dir: str | Path,
    config: GNOTMIOConfig,
    max_samples: int | None = None,
    indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    out = Path(output_dir)
    samples_dir = out / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    selected = list(range(len(dataset))) if indices is None else [int(i) for i in indices]
    if max_samples is not None:
        selected = selected[: int(max_samples)]
    if not selected:
        raise ValueError("No samples selected for GNOT MIO export")

    out.joinpath("config.json").write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    rows: list[dict[str, Any]] = []
    schema: dict[str, Any] | None = None
    for export_index, dataset_index in enumerate(selected):
        sample = export_gnot_mio_sample(dataset, dataset_index, config)
        if schema is None:
            schema = _schema_for_sample(sample)
        else:
            _assert_schema_consistent(schema, sample)
        file_name = f"{sample.sample_id}.npz"
        save_gnot_mio_npz(sample, samples_dir / file_name)
        rows.append(
            {
                "sample_id": sample.sample_id,
                "dataset_index": dataset_index,
                "export_index": export_index,
                "sample_path": f"samples/{file_name}",
                "x_tokens": sample.x.shape[0],
                "geometry_tokens": sample.input_funcs[0].shape[0],
            }
        )

    manifest_path = out / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "num_samples": len(rows),
        "schema": schema,
        "config": config.to_dict(),
        "sample_ids": [row["sample_id"] for row in rows],
    }
    out.joinpath("schema_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
