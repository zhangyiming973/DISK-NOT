from __future__ import annotations

from typing import Protocol

import torch


class NotModel(Protocol):
    def __call__(
        self,
        geometry_grid: torch.Tensor,
        condition: torch.Tensor,
        query_points: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        ...

