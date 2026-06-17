from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DiskGNOTConfig:
    external_repo_path: str | Path = "external/GNOT"
    use_official: bool = True
    x_dim: int = 2
    theta_dim: int = 6
    branch_sizes: tuple[int, ...] = (9,)
    output_dim: int = 3
    geometry_tokens: int = 1024
    n_hidden: int = 64
    n_layers: int = 2
    n_head: int = 1
    n_experts: int = 1
    n_inner: int = 4
    mlp_layers: int = 2
    attn_type: str = "linear"
    act: str = "gelu"
    ffn_dropout: float = 0.0
    attn_dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.__dict__)
        payload["external_repo_path"] = str(self.external_repo_path)
        payload["branch_sizes"] = list(self.branch_sizes)
        return payload
