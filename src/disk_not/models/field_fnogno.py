from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from disk_not.models.field_query_decoder import DiskQueryDecoderConfig, DiskQueryDecoderBaseline


@dataclass(frozen=True)
class FieldFNOGNOConfig:
    in_channels: int = 13
    condition_dim: int = 6
    backend: str = "auto"
    fno_n_modes: tuple[int, int] = (12, 12)
    fno_hidden_channels: int = 32
    fno_n_layers: int = 3
    gno_radius: float = 0.075
    gno_use_open3d: bool = False
    gno_use_torch_scatter: bool = False
    fallback_hidden_channels: int = 32
    fallback_encoder_layers: int = 4
    fallback_decoder_hidden_dim: int = 128
    fallback_decoder_layers: int = 3
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["fno_n_modes"] = list(self.fno_n_modes)
        return payload


def _vectorized_segment_csr(
    src: torch.Tensor,
    indptr: torch.Tensor,
    reduction: str,
    use_scatter: bool = True,
) -> torch.Tensor:
    if reduction not in {"sum", "mean"}:
        raise ValueError("reduce must be one of 'mean', 'sum'")
    if indptr.ndim == 2:
        indptr = indptr[0]
    lengths = (indptr[1:] - indptr[:-1]).to(dtype=torch.long)
    n_out = int(lengths.numel())
    segment_ids = torch.repeat_interleave(torch.arange(n_out, device=src.device), lengths.to(src.device))
    if src.ndim == 3:
        out = src.new_zeros((src.shape[0], n_out, src.shape[-1]))
        if segment_ids.numel() > 0:
            out.index_add_(1, segment_ids, src)
        if reduction == "mean":
            denom = lengths.to(device=src.device, dtype=src.dtype).clamp_min(1).view(1, n_out, 1)
            out = out / denom
        return out
    out = src.new_zeros((n_out, src.shape[-1]))
    if segment_ids.numel() > 0:
        out.index_add_(0, segment_ids, src)
    if reduction == "mean":
        denom = lengths.to(device=src.device, dtype=src.dtype).clamp_min(1).view(n_out, 1)
        out = out / denom
    return out


def _patch_neuralop_segment_csr() -> None:
    try:
        import neuralop.layers.integral_transform as integral_transform
    except Exception:
        return
    if getattr(integral_transform.segment_csr, "__name__", "") != "_vectorized_segment_csr":
        integral_transform.segment_csr = _vectorized_segment_csr


class NeuralOperatorFNOGNOAdapter(nn.Module):
    """Adapter from the disk field model API to neuralop.models.FNOGNO."""

    def __init__(self, config: FieldFNOGNOConfig) -> None:
        super().__init__()
        try:
            from neuralop.models import FNOGNO
        except Exception as exc:  # pragma: no cover - depends on optional external package
            raise ImportError("neuraloperator is required for backend='neuralop'") from exc
        _patch_neuralop_segment_csr()
        self.config = config
        self.model = FNOGNO(
            in_channels=config.in_channels,
            out_channels=3,
            fno_n_modes=tuple(config.fno_n_modes),
            fno_hidden_channels=config.fno_hidden_channels,
            fno_n_layers=config.fno_n_layers,
            gno_coord_dim=2,
            gno_radius=config.gno_radius,
            gno_use_open3d=config.gno_use_open3d,
            gno_use_torch_scatter=config.gno_use_torch_scatter,
        )

    def _regular_input_points(self, geometry_grid: torch.Tensor) -> torch.Tensor:
        # Channels 5 and 6 are normalized r,z from build_base_geometry_grid.
        if geometry_grid.shape[1] >= 7:
            return geometry_grid[0, 5:7].permute(1, 2, 0).contiguous()
        h, w = geometry_grid.shape[-2:]
        r = torch.linspace(0.0, 1.0, w, device=geometry_grid.device, dtype=geometry_grid.dtype)
        z = torch.linspace(0.0, 1.0, h, device=geometry_grid.device, dtype=geometry_grid.dtype)
        zz, rr = torch.meshgrid(z, r, indexing="ij")
        return torch.stack([rr, zz], dim=-1)

    def forward(
        self,
        geometry_grid: torch.Tensor,
        condition: torch.Tensor,
        query_points: torch.Tensor,
        query_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if geometry_grid.ndim != 4:
            raise ValueError(f"geometry_grid must be [B,C,H,W], got {tuple(geometry_grid.shape)}")
        if query_points.ndim != 3 or query_points.shape[-1] != 2:
            raise ValueError(f"query_points must be [B,Nq,2], got {tuple(query_points.shape)}")
        outputs: list[torch.Tensor] = []
        for b in range(geometry_grid.shape[0]):
            in_p = self._regular_input_points(geometry_grid[b : b + 1])
            f = geometry_grid[b].permute(1, 2, 0).contiguous()
            out = self.model(in_p=in_p, out_p=query_points[b], f=f)
            outputs.append(out)
        decoded = torch.stack(outputs, dim=0)
        if query_mask is not None:
            decoded = decoded * query_mask.to(dtype=decoded.dtype, device=decoded.device).unsqueeze(-1)
        return {
            "u_r": decoded[..., 0:1],
            "u_z": decoded[..., 1:2],
            "sigma_vm": decoded[..., 2:3],
        }


class DiskFNOGNOStyle(nn.Module):
    """Unified field model wrapper with neuralop FNOGNO preferred and fallback available."""

    def __init__(self, config: FieldFNOGNOConfig) -> None:
        super().__init__()
        self.config = config
        backend = config.backend.lower()
        if backend not in {"auto", "neuralop", "fallback"}:
            raise ValueError("backend must be one of: auto, neuralop, fallback")
        if backend in {"auto", "neuralop"}:
            try:
                self.impl: nn.Module = NeuralOperatorFNOGNOAdapter(config)
                self.backend = "neuralop"
                return
            except ImportError:
                if backend == "neuralop":
                    raise
        self.impl = DiskQueryDecoderBaseline(
            DiskQueryDecoderConfig(
                in_channels=config.in_channels,
                condition_dim=config.condition_dim,
                hidden_channels=config.fallback_hidden_channels,
                encoder_layers=config.fallback_encoder_layers,
                decoder_hidden_dim=config.fallback_decoder_hidden_dim,
                decoder_layers=config.fallback_decoder_layers,
                dropout=config.dropout,
            )
        )
        self.backend = "fallback"

    def forward(
        self,
        geometry_grid: torch.Tensor,
        condition: torch.Tensor,
        query_points: torch.Tensor,
        query_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.impl(geometry_grid=geometry_grid, condition=condition, query_points=query_points, query_mask=query_mask)


def build_field_fnogno(config: FieldFNOGNOConfig | dict | None = None) -> DiskFNOGNOStyle:
    if config is None:
        cfg = FieldFNOGNOConfig()
    elif isinstance(config, dict):
        data = dict(config)
        if "fno_n_modes" in data:
            data["fno_n_modes"] = tuple(data["fno_n_modes"])
        cfg = FieldFNOGNOConfig(**data)
    else:
        cfg = config
    return DiskFNOGNOStyle(cfg)
