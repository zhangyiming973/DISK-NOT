from __future__ import annotations

import torch
from torch.nn import functional as F

PRED_KEYS: tuple[str, ...] = ("log_mass", "max_vm_norm", "max_u_norm")


def scalar_prediction_tensor(prediction: dict[str, torch.Tensor]) -> torch.Tensor:
    missing = [key for key in PRED_KEYS if key not in prediction]
    if missing:
        raise ValueError(f"Missing scalar prediction keys: {missing}")
    return torch.cat([prediction[key] for key in PRED_KEYS], dim=-1)


def scalar_mse_loss(prediction: dict[str, torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    pred = scalar_prediction_tensor(prediction)
    if target.shape != pred.shape:
        raise ValueError(f"target shape {tuple(target.shape)} does not match prediction shape {tuple(pred.shape)}")
    return F.mse_loss(pred, target)

