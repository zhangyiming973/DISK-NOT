from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class DiskQueryDecoderConfig:
    in_channels: int = 13
    condition_dim: int = 6
    hidden_channels: int = 32
    encoder_layers: int = 4
    decoder_hidden_dim: int = 128
    decoder_layers: int = 3
    dropout: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int, dropout: float) -> nn.Sequential:
    if n_layers < 2:
        raise ValueError("decoder_layers must be >= 2")
    layers: list[nn.Module] = []
    dim = in_dim
    for _ in range(n_layers - 1):
        layers.extend([nn.Linear(dim, hidden_dim), nn.SiLU()])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        dim = hidden_dim
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class DiskQueryDecoderBaseline(nn.Module):
    """FNOGNO-style fallback: grid encoder, bilinear query sampling, MLP decoder."""

    def __init__(self, config: DiskQueryDecoderConfig) -> None:
        super().__init__()
        self.config = config
        blocks: list[nn.Module] = []
        in_ch = config.in_channels
        out_ch = config.hidden_channels
        for _ in range(config.encoder_layers):
            blocks.append(_ConvBlock(in_ch, out_ch))
            in_ch = out_ch
            out_ch = min(out_ch * 2, 256)
        self.encoder = nn.Sequential(*blocks)
        decoder_in = in_ch + config.condition_dim + 2
        self.decoder = _make_mlp(decoder_in, config.decoder_hidden_dim, 3, config.decoder_layers, config.dropout)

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

        latent = self.encoder(geometry_grid)
        # query_points are normalized r,z in [0,1]. grid_sample expects x,y in [-1,1].
        sample_grid = query_points.mul(2.0).sub(1.0).unsqueeze(2)
        local = F.grid_sample(latent, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
        local = local.squeeze(-1).transpose(1, 2)
        cond = condition[:, None, :].expand(-1, query_points.shape[1], -1)
        decoded = self.decoder(torch.cat([local, query_points, cond], dim=-1))
        if query_mask is not None:
            decoded = decoded * query_mask.to(dtype=decoded.dtype, device=decoded.device).unsqueeze(-1)
        return {
            "u_r": decoded[..., 0:1],
            "u_z": decoded[..., 1:2],
            "sigma_vm": decoded[..., 2:3],
        }


def build_disk_query_decoder(config: DiskQueryDecoderConfig | dict | None = None) -> DiskQueryDecoderBaseline:
    if config is None:
        cfg = DiskQueryDecoderConfig()
    elif isinstance(config, dict):
        cfg = DiskQueryDecoderConfig(**config)
    else:
        cfg = config
    return DiskQueryDecoderBaseline(cfg)
