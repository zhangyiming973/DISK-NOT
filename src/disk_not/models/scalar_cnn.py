from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ScalarCnnConfig:
    in_channels: int = 13
    condition_dim: int = 6
    hidden_channels: int = 32
    num_blocks: int = 4
    mlp_hidden_dim: int = 128
    dropout: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScalarCnnNot(nn.Module):
    """CNN scalar NOT baseline with the unified operator-model call signature."""

    def __init__(self, config: ScalarCnnConfig) -> None:
        super().__init__()
        self.config = config
        blocks: list[nn.Module] = []
        in_ch = config.in_channels
        out_ch = config.hidden_channels
        for block_idx in range(config.num_blocks):
            blocks.append(ConvBlock(in_ch, out_ch, stride=1 if block_idx == 0 else 2))
            in_ch = out_ch
            out_ch = min(out_ch * 2, 256)
        self.encoder = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        encoded_dim = in_ch + config.condition_dim
        self.head = nn.Sequential(
            nn.Linear(encoded_dim, config.mlp_hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.mlp_hidden_dim, config.mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.mlp_hidden_dim, 3),
        )

    def forward(
        self,
        geometry_grid: torch.Tensor,
        condition: torch.Tensor,
        query_points: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if query_points is not None:
            raise ValueError("ScalarCnnNot is the scalar branch; query_points must be None")
        if geometry_grid.ndim != 4:
            raise ValueError(f"geometry_grid must be [B,C,H,W], got {tuple(geometry_grid.shape)}")
        if condition.ndim != 2:
            raise ValueError(f"condition must be [B,C_cond], got {tuple(condition.shape)}")
        x = self.encoder(geometry_grid)
        pooled = self.pool(x).flatten(1)
        features = torch.cat([pooled, condition], dim=1)
        out = self.head(features)
        return {
            "log_mass": out[:, 0:1],
            "max_vm_norm": out[:, 1:2],
            "max_u_norm": out[:, 2:3],
        }


def build_scalar_not(config: ScalarCnnConfig | dict | None = None) -> ScalarCnnNot:
    if config is None:
        cfg = ScalarCnnConfig()
    elif isinstance(config, dict):
        cfg = ScalarCnnConfig(**config)
    else:
        cfg = config
    return ScalarCnnNot(cfg)

