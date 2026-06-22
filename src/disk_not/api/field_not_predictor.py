from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from disk_not.data.conditions import canonicalize_condition
from disk_not.data.field_normalizer import FieldNormalizer, load_field_normalizer
from disk_not.data.geometry_dataset import append_condition_channels, build_base_geometry_grid, load_geometry_npz
from disk_not.train.train_field_fnogno import load_field_model_checkpoint


class FieldNotPredictor:
    def __init__(
        self,
        model: torch.nn.Module,
        normalizer: FieldNormalizer,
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
        query_points: np.ndarray,
        query_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | str]:
        canonical = canonicalize_condition(condition, defaults=self.normalizer.condition_defaults)
        sample = load_geometry_npz(geometry_npz_path)
        base = build_base_geometry_grid(sample)
        base_norm = self.normalizer.normalize_base_geometry(base)
        condition_norm = self.normalizer.normalize_condition(canonical)
        geometry_grid = append_condition_channels(base_norm, condition_norm)
        query_norm = self.normalizer.normalize_query_points(np.asarray(query_points, dtype=np.float32))
        if query_mask is None:
            query_mask_arr = np.ones(query_norm.shape[0], dtype=np.float32)
        else:
            query_mask_arr = np.asarray(query_mask, dtype=np.float32)
        with torch.no_grad():
            pred_norm = self.model(
                geometry_grid=torch.from_numpy(geometry_grid[None]).to(self.device),
                condition=torch.from_numpy(condition_norm[None]).to(self.device),
                query_points=torch.from_numpy(query_norm[None]).to(self.device),
                query_mask=torch.from_numpy(query_mask_arr[None]).to(self.device),
            )
        pred_raw = self.normalizer.denormalize_field_prediction(
            {key: value.detach().cpu().numpy()[0] for key, value in pred_norm.items()},
            condition=canonical,
        )
        return {"sample_id": sample.sample_id, **pred_raw}


def load_field_predictor(
    checkpoint_path: str | Path,
    normalizer_path: str | Path,
    backend: str | None = None,
    device: torch.device | str = "cpu",
) -> FieldNotPredictor:
    model = load_field_model_checkpoint(checkpoint_path, device=device, backend=backend)
    normalizer = load_field_normalizer(normalizer_path)
    return FieldNotPredictor(model=model, normalizer=normalizer, device=device)
