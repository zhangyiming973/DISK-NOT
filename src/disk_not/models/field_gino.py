from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class FieldGINOConfig:
    in_channels: int = 13
    condition_dim: int = 6
    latent_grid_size: int = 32
    in_gno_radius: float = 0.03
    out_gno_radius: float = 0.03
    fno_hidden_channels: int = 32
    fno_n_layers: int = 4
    fno_n_modes: tuple[int, int] = (16, 16)
    gno_coord_dim: int = 2
    gno_use_open3d: bool = False
    gno_use_torch_scatter: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["fno_n_modes"] = list(self.fno_n_modes)
        return payload


class NeuralOperatorGINOAdapter(nn.Module):
    """Adapter from the disk field model API to official neuralop.models.GINO."""

    def __init__(self, config: FieldGINOConfig) -> None:
        super().__init__()
        if config.gno_coord_dim != 2:
            raise ValueError("The current DiskGINO adapter supports only 2D query coordinates")
        try:
            from neuralop.models import GINO
        except Exception as exc:  # pragma: no cover - depends on optional external package
            raise ImportError("neuraloperator is required for DiskGINO") from exc

        self.config = config
        self.model = GINO(
            in_channels=config.in_channels,
            out_channels=3,
            fno_in_channels=config.in_channels,
            fno_n_modes=tuple(config.fno_n_modes),
            fno_hidden_channels=config.fno_hidden_channels,
            fno_n_layers=config.fno_n_layers,
            gno_coord_dim=config.gno_coord_dim,
            in_gno_radius=config.in_gno_radius,
            out_gno_radius=config.out_gno_radius,
            gno_use_open3d=config.gno_use_open3d,
            gno_use_torch_scatter=config.gno_use_torch_scatter,
        )

    def _input_geometry(self, geometry_grid: torch.Tensor) -> torch.Tensor:
        if geometry_grid.shape[1] >= 7:
            coords = geometry_grid[:, 5:7].permute(0, 2, 3, 1).contiguous()
        else:
            batch, _, height, width = geometry_grid.shape
            r = torch.linspace(0.0, 1.0, width, device=geometry_grid.device, dtype=geometry_grid.dtype)
            z = torch.linspace(0.0, 1.0, height, device=geometry_grid.device, dtype=geometry_grid.dtype)
            zz, rr = torch.meshgrid(z, r, indexing="ij")
            coords = torch.stack([rr, zz], dim=-1).expand(batch, height, width, 2).contiguous()
        return coords.clamp(0.0, 1.0).flatten(start_dim=1, end_dim=2)

    def _latent_queries(self, like: torch.Tensor) -> torch.Tensor:
        size = int(self.config.latent_grid_size)
        if size <= 1:
            raise ValueError("latent_grid_size must be greater than 1")
        r = torch.linspace(0.0, 1.0, size, device=like.device, dtype=like.dtype)
        z = torch.linspace(0.0, 1.0, size, device=like.device, dtype=like.dtype)
        zz, rr = torch.meshgrid(z, r, indexing="ij")
        return torch.stack([rr, zz], dim=-1).unsqueeze(0).contiguous()

    def _flatten_input_features(self, geometry_grid: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        features = geometry_grid.clone()
        if features.shape[1] >= 5:
            design = features[:, 4]
            solid = features[:, 1] if features.shape[1] > 1 else torch.ones_like(design)
            missing_design = design.abs().flatten(start_dim=1).sum(dim=1) <= 0.0
            if torch.any(missing_design):
                features[missing_design, 4] = solid[missing_design]
        if features.shape[1] >= 7:
            features[:, 5:7] = features[:, 5:7].clamp(0.0, 1.0)
        if features.shape[1] < self.config.in_channels:
            batch, _, height, width = features.shape
            missing = self.config.in_channels - features.shape[1]
            pad = features.new_zeros((batch, missing, height, width))
            features = torch.cat([features, pad], dim=1)
        elif features.shape[1] > self.config.in_channels:
            features = features[:, : self.config.in_channels]
        return features.permute(0, 2, 3, 1).flatten(start_dim=1, end_dim=2).contiguous()

    def forward(
        self,
        geometry_grid: torch.Tensor,
        condition: torch.Tensor,
        query_points: torch.Tensor,
        query_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if geometry_grid.ndim != 4:
            raise ValueError(f"geometry_grid must be [B,C,H,W], got {tuple(geometry_grid.shape)}")
        if condition.ndim != 2:
            raise ValueError(f"condition must be [B,C_cond], got {tuple(condition.shape)}")
        if query_points.ndim != 3 or query_points.shape[-1] != 2:
            raise ValueError(f"query_points must be [B,Nq,2], got {tuple(query_points.shape)}")
        if geometry_grid.shape[0] != query_points.shape[0] or condition.shape[0] != query_points.shape[0]:
            raise ValueError("Batch dimensions of geometry_grid, condition, and query_points must match")

        input_geom = self._input_geometry(geometry_grid)
        features = self._flatten_input_features(geometry_grid, condition)
        latent_queries = self._latent_queries(geometry_grid)

        outputs: list[torch.Tensor] = []
        for b in range(geometry_grid.shape[0]):
            decoded = self.model(
                input_geom=input_geom[b : b + 1],
                latent_queries=latent_queries,
                output_queries=query_points[b : b + 1],
                x=features[b : b + 1],
            )
            outputs.append(decoded)
        y = torch.cat(outputs, dim=0)
        if query_mask is not None:
            y = y * query_mask.to(dtype=y.dtype, device=y.device).unsqueeze(-1)
        return {
            "u_r": y[..., 0:1],
            "u_z": y[..., 1:2],
            "sigma_vm": y[..., 2:3],
        }


class DiskGINOStyle(nn.Module):
    """Unified field model wrapper for the official neuralop GINO backend."""

    def __init__(self, config: FieldGINOConfig) -> None:
        super().__init__()
        self.config = config
        self.impl = NeuralOperatorGINOAdapter(config)
        self.backend = "neuralop"

    def forward(
        self,
        geometry_grid: torch.Tensor,
        condition: torch.Tensor,
        query_points: torch.Tensor,
        query_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.impl(geometry_grid=geometry_grid, condition=condition, query_points=query_points, query_mask=query_mask)


def build_gino_not(config: FieldGINOConfig | dict | None = None) -> DiskGINOStyle:
    if config is None:
        cfg = FieldGINOConfig()
    elif isinstance(config, dict):
        data = dict(config)
        if "fno_n_modes" in data:
            data["fno_n_modes"] = tuple(data["fno_n_modes"])
        cfg = FieldGINOConfig(**data)
    else:
        cfg = config
    return DiskGINOStyle(cfg)
