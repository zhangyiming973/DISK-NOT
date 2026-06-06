from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from disk_not.data.conditions import canonicalize_condition
from disk_not.data.geometry_dataset import append_condition_channels, build_base_geometry_grid, load_geometry_npz
from disk_not.data.normalizer import ScalarNormalizer, load_scalar_normalizer
from disk_not.models.scalar_cnn import build_scalar_not
from disk_not.train.train_scalar_not import load_model_checkpoint


class ScalarNotPredictor:
    def __init__(
        self,
        model: torch.nn.Module,
        normalizer: ScalarNormalizer,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model.to(torch.device(device))
        self.normalizer = normalizer
        self.device = torch.device(device)
        self.model.eval()

    def predict(
        self,
        geometry_npz_path: str | Path,
        condition: Mapping[str, Any],
    ) -> dict[str, float]:
        canonical = canonicalize_condition(condition, defaults=self.normalizer.condition_defaults)
        sample = load_geometry_npz(geometry_npz_path)
        base = build_base_geometry_grid(sample)
        base_norm = self.normalizer.normalize_base_geometry(base)
        condition_norm = self.normalizer.normalize_condition(canonical)
        geometry_grid = append_condition_channels(base_norm, condition_norm)
        with torch.no_grad():
            pred = self.model(
                geometry_grid=torch.from_numpy(geometry_grid[None]).to(self.device),
                condition=torch.from_numpy(condition_norm[None]).to(self.device),
                query_points=None,
            )
        log_mass = float(pred["log_mass"].detach().cpu().numpy()[0, 0])
        max_vm_norm = float(pred["max_vm_norm"].detach().cpu().numpy()[0, 0])
        max_u_norm = float(pred["max_u_norm"].detach().cpu().numpy()[0, 0])
        return {
            "sample_id": sample.sample_id,
            "log_mass": log_mass,
            "mass": float(np.exp(log_mass)),
            "max_vm_norm": max_vm_norm,
            "max_vm": max_vm_norm * canonical["sigma_allow"],
            "max_u_norm": max_u_norm,
            "max_u": max_u_norm * canonical["u_allow"],
        }


def predict_scalar_not(
    geometry_grid: np.ndarray | torch.Tensor,
    condition: Mapping[str, Any] | np.ndarray | torch.Tensor,
    model: torch.nn.Module,
    normalizer: ScalarNormalizer | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    if isinstance(geometry_grid, np.ndarray):
        grid_tensor = torch.from_numpy(geometry_grid.astype(np.float32))
    else:
        grid_tensor = geometry_grid.float()
    if grid_tensor.ndim == 3:
        grid_tensor = grid_tensor.unsqueeze(0)

    if isinstance(condition, torch.Tensor):
        cond_tensor = condition.float()
    elif isinstance(condition, np.ndarray):
        cond_tensor = torch.from_numpy(condition.astype(np.float32))
    else:
        if normalizer is None:
            raise ValueError("normalizer is required when condition is provided as a mapping")
        cond_tensor = torch.from_numpy(normalizer.normalize_condition(condition))
    if cond_tensor.ndim == 1:
        cond_tensor = cond_tensor.unsqueeze(0)

    model = model.to(dev)
    model.eval()
    with torch.no_grad():
        return model(grid_tensor.to(dev), cond_tensor.to(dev), query_points=None)


def load_scalar_predictor(
    checkpoint_path: str | Path,
    normalizer_path: str | Path,
    device: torch.device | str = "cpu",
) -> ScalarNotPredictor:
    model = load_model_checkpoint(checkpoint_path, device=device)
    normalizer = load_scalar_normalizer(normalizer_path)
    return ScalarNotPredictor(model=model, normalizer=normalizer, device=device)

