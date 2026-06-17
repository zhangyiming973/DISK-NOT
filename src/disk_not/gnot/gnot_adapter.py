from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from disk_not.gnot.gnot_config import DiskGNOTConfig

TARGET_KEYS: tuple[str, ...] = ("u_r", "u_z", "sigma_vm")


def official_gnot_available(external_repo_path: str | Path = "external/GNOT") -> tuple[bool, str]:
    repo = Path(external_repo_path)
    if not repo.exists():
        return False, f"official GNOT repo not found: {repo}"
    with contextlib.suppress(Exception):
        repo_str = str(repo.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        from models.mmgpt import GNOT  # noqa: F401

        return True, "official GNOT import succeeded"
    try:
        repo_str = str(repo.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        from models.mmgpt import GNOT  # noqa: F401
    except Exception as exc:
        return False, f"official GNOT import failed: {exc}"
    return True, "official GNOT import succeeded"


def _import_official_gnot(external_repo_path: str | Path) -> type[nn.Module]:
    repo = Path(external_repo_path).resolve()
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from models.mmgpt import GNOT

    return GNOT


class _MockGNOT(nn.Module):
    def __init__(self, condition_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + condition_dim, 32),
            nn.GELU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, query_points: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        cond = condition.unsqueeze(1).expand(-1, query_points.shape[1], -1)
        return self.net(torch.cat([query_points, cond], dim=-1))


class DiskGNOTAdapter(nn.Module):
    def __init__(self, config: DiskGNOTConfig | None = None) -> None:
        super().__init__()
        self.config = config or DiskGNOTConfig()
        if self.config.use_official:
            GNOT = _import_official_gnot(self.config.external_repo_path)
            self.impl = GNOT(
                trunk_size=self.config.x_dim + self.config.theta_dim,
                branch_sizes=list(self.config.branch_sizes),
                space_dim=self.config.x_dim,
                output_size=self.config.output_dim,
                n_layers=self.config.n_layers,
                n_hidden=self.config.n_hidden,
                n_head=self.config.n_head,
                n_experts=self.config.n_experts,
                n_inner=self.config.n_inner,
                mlp_layers=self.config.mlp_layers,
                attn_type=self.config.attn_type,
                act=self.config.act,
                ffn_dropout=self.config.ffn_dropout,
                attn_dropout=self.config.attn_dropout,
            )
        else:
            self.impl = _MockGNOT(condition_dim=self.config.theta_dim, output_dim=self.config.output_dim)

    @property
    def backend(self) -> str:
        return "official_gnot" if self.config.use_official else "mock"

    def forward(
        self,
        geometry_grid: torch.Tensor,
        condition: torch.Tensor,
        query_points: torch.Tensor,
        query_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.config.use_official:
            batch = self._mio_batch_from_unified_inputs(geometry_grid, condition, query_points, query_mask)
            return self.forward_mio_batch(batch)
        out = self.impl(query_points, condition)
        if query_mask is not None:
            out = out * query_mask.to(dtype=out.dtype, device=out.device).unsqueeze(-1)
        return _split_output(out)

    def forward_mio_batch(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        if not self.config.use_official:
            out = self.impl(batch["x"], batch["theta"])
            return _split_output(out)
        graph, theta, inputs, mask = self._official_inputs_from_mio_batch(batch)
        flat = self.impl(graph, theta, inputs)
        out = _unflatten_by_mask(flat, mask)
        return _split_output(out)

    def _mio_batch_from_unified_inputs(
        self,
        geometry_grid: torch.Tensor,
        condition: torch.Tensor,
        query_points: torch.Tensor,
        query_mask: torch.Tensor | None,
    ) -> dict[str, Any]:
        branch = self._geometry_branch_from_grid(geometry_grid)
        if query_mask is None:
            query_mask = torch.ones(query_points.shape[:2], dtype=query_points.dtype, device=query_points.device)
        return {
            "x": query_points,
            "theta": condition,
            "query_mask": query_mask,
            "input_funcs": (branch,),
        }

    def _geometry_branch_from_grid(self, geometry_grid: torch.Tensor) -> torch.Tensor:
        if geometry_grid.ndim != 4:
            raise ValueError(f"geometry_grid must be [B,C,H,W], got {tuple(geometry_grid.shape)}")
        if geometry_grid.shape[1] < 7:
            raise ValueError("geometry_grid must include at least 7 base geometry channels")
        base = geometry_grid[:, :7]
        coords = base[:, 5:7]
        features = torch.cat([coords, base], dim=1)
        flat = features.flatten(start_dim=2).transpose(1, 2)
        tokens = min(int(self.config.geometry_tokens), flat.shape[1])
        return flat[:, :tokens, :]

    def _official_inputs_from_mio_batch(self, batch: dict[str, Any]) -> tuple[Any, torch.Tensor, Any, torch.Tensor]:
        import dgl

        from utils import MultipleTensors

        x = batch["x"]
        theta = batch["theta"]
        mask = batch.get("query_mask")
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
        graphs = []
        for i in range(x.shape[0]):
            valid = mask[i] > 0
            xi = x[i, valid]
            g = dgl.graph(([], []), num_nodes=int(xi.shape[0]), device=xi.device)
            g.ndata["x"] = xi
            graphs.append(g)
        graph = dgl.batch(graphs)
        inputs = MultipleTensors([branch.to(device=x.device, dtype=x.dtype) for branch in batch["input_funcs"]])
        return graph, theta.to(device=x.device, dtype=x.dtype), inputs, mask


def _unflatten_by_mask(flat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    batch_size, max_nodes = mask.shape
    output_dim = flat.shape[-1]
    out = flat.new_zeros((batch_size, max_nodes, output_dim))
    cursor = 0
    for i in range(batch_size):
        count = int((mask[i] > 0).sum().item())
        out[i, :count] = flat[cursor : cursor + count]
        cursor += count
    return out


def _split_output(output: torch.Tensor) -> dict[str, torch.Tensor]:
    return {key: output[..., i : i + 1] for i, key in enumerate(TARGET_KEYS)}
