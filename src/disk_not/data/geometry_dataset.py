from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BASE_GEOMETRY_CHANNELS: tuple[str, ...] = (
    "sdf",
    "solid_mask",
    "fixed_mask",
    "forbidden_mask",
    "design_mask",
    "r_norm",
    "z_norm",
)


@dataclass(frozen=True)
class GeometrySample:
    sample_id: str
    template_id: str | None
    generator_type: str | None
    sdf: np.ndarray
    solid_mask: np.ndarray
    fixed_mask: np.ndarray
    forbidden_mask: np.ndarray
    design_mask: np.ndarray
    grid_rz: np.ndarray
    params_vec: np.ndarray | None
    source_path: Path


def _scalar_string(value: Any) -> str | None:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    return str(value)


def _require_2d(name: str, value: np.ndarray, path: Path) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 2:
        raise ValueError(f"{path}: {name} must be 2D [H,W], got shape {arr.shape}")
    return arr


def _optional_mask(data: Any, key: str, shape: tuple[int, int], path: Path) -> np.ndarray:
    if key not in data:
        return np.zeros(shape, dtype=np.uint8)
    arr = _require_2d(key, data[key], path)
    if arr.shape != shape:
        raise ValueError(f"{path}: {key} shape {arr.shape} does not match sdf shape {shape}")
    return (arr > 0).astype(np.uint8)


def _normalized_grid_channel(values: np.ndarray, solid_mask: np.ndarray) -> np.ndarray:
    arr = values.astype(np.float32, copy=False)
    mask = solid_mask.astype(bool)
    if np.any(mask):
        lo = float(np.min(arr[mask]))
        hi = float(np.max(arr[mask]))
    else:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
    denom = hi - lo
    if denom <= 1.0e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / denom).astype(np.float32)


def _load_json_scalar(data: Any, key: str) -> dict[str, Any]:
    if key not in data:
        return {}
    raw = _scalar_string(data[key])
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def load_geometry_npz(path: str | Path) -> GeometrySample:
    """Load either the standard geometry contract or the existing GE90 NPZ layout.

    Standard NPZ files are assumed to store SI units. The GE90 files in this
    project store ``r_grid`` and ``z_grid`` in mm, so they are converted to m.
    Missing fixed/forbidden masks are kept empty. Missing design_mask defaults
    to the resolved solid geometry mask.
    """

    npz_path = Path(path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Geometry NPZ not found: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    sample_id = _scalar_string(data["sample_id"]) if "sample_id" in data else npz_path.stem
    template_id = _scalar_string(data["template_id"]) if "template_id" in data else None
    generator_type = _scalar_string(data["generator_type"]) if "generator_type" in data else None

    if "sdf" in data:
        sdf = _require_2d("sdf", data["sdf"], npz_path).astype(np.float32)
    elif "sdf2d_norm" in data:
        sdf = _require_2d("sdf2d_norm", data["sdf2d_norm"], npz_path).astype(np.float32)
    elif "sdf2d_mm" in data:
        sdf = (_require_2d("sdf2d_mm", data["sdf2d_mm"], npz_path) * 1.0e-3).astype(np.float32)
    else:
        raise ValueError(f"{npz_path}: missing required sdf or legacy sdf2d_norm/sdf2d_mm")

    shape = sdf.shape
    if "solid_mask" in data:
        solid_mask = _optional_mask(data, "solid_mask", shape, npz_path)
    elif "semantic_mask" in data:
        semantic_mask = _require_2d("semantic_mask", data["semantic_mask"], npz_path)
        if semantic_mask.shape != shape:
            raise ValueError(f"{npz_path}: semantic_mask shape {semantic_mask.shape} does not match sdf shape {shape}")
        solid_mask = (semantic_mask > 0).astype(np.uint8)
    else:
        solid_mask = (sdf <= 0.0).astype(np.uint8)

    fixed_mask = _optional_mask(data, "fixed_mask", shape, npz_path)
    forbidden_mask = _optional_mask(data, "forbidden_mask", shape, npz_path)
    if "design_mask" in data:
        design_mask = _optional_mask(data, "design_mask", shape, npz_path)
    else:
        design_mask = solid_mask.copy()

    if "grid_rz" in data:
        grid_rz = np.asarray(data["grid_rz"], dtype=np.float32)
        if grid_rz.shape != (shape[0], shape[1], 2):
            raise ValueError(f"{npz_path}: grid_rz must have shape [H,W,2], got {grid_rz.shape}")
    elif "r_grid" in data and "z_grid" in data:
        r_grid = _require_2d("r_grid", data["r_grid"], npz_path)
        z_grid = _require_2d("z_grid", data["z_grid"], npz_path)
        if r_grid.shape != shape or z_grid.shape != shape:
            raise ValueError(f"{npz_path}: r_grid/z_grid shapes must match sdf shape {shape}")
        grid_rz = np.stack([r_grid * 1.0e-3, z_grid * 1.0e-3], axis=-1).astype(np.float32)
    else:
        raise ValueError(f"{npz_path}: missing required grid_rz or legacy r_grid/z_grid")

    params_vec = np.asarray(data["params_vec"], dtype=np.float32) if "params_vec" in data else None

    provenance = _load_json_scalar(data, "provenance_json")
    if template_id is None:
        template_id = provenance.get("template_id")
    if generator_type is None:
        generator_type = provenance.get("contour_source")

    return GeometrySample(
        sample_id=str(sample_id),
        template_id=template_id,
        generator_type=generator_type,
        sdf=sdf,
        solid_mask=solid_mask,
        fixed_mask=fixed_mask,
        forbidden_mask=forbidden_mask,
        design_mask=design_mask,
        grid_rz=grid_rz,
        params_vec=params_vec,
        source_path=npz_path,
    )


def build_base_geometry_grid(sample: GeometrySample) -> np.ndarray:
    """Return [7,H,W] geometry channels before condition broadcasting."""

    r_norm = _normalized_grid_channel(sample.grid_rz[..., 0], sample.solid_mask)
    z_norm = _normalized_grid_channel(sample.grid_rz[..., 1], sample.solid_mask)
    channels = [
        sample.sdf.astype(np.float32),
        sample.solid_mask.astype(np.float32),
        sample.fixed_mask.astype(np.float32),
        sample.forbidden_mask.astype(np.float32),
        sample.design_mask.astype(np.float32),
        r_norm,
        z_norm,
    ]
    return np.stack(channels, axis=0).astype(np.float32)


def append_condition_channels(base_grid: np.ndarray, condition: np.ndarray) -> np.ndarray:
    if base_grid.ndim != 3:
        raise ValueError(f"base_grid must be [C,H,W], got {base_grid.shape}")
    cond = np.asarray(condition, dtype=np.float32)
    if cond.ndim != 1:
        raise ValueError(f"condition must be [C_cond], got {cond.shape}")
    _, height, width = base_grid.shape
    cond_grid = np.broadcast_to(cond[:, None, None], (cond.shape[0], height, width))
    return np.concatenate([base_grid, cond_grid.astype(np.float32)], axis=0)
