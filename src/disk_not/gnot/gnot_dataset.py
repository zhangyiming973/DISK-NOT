from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from disk_not.gnot.export_mio import GNOTMIOSample, load_gnot_mio_npz


class DiskGNOTNPZDataset(Dataset):
    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        manifest = self.data_dir / "manifest.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"GNOT MIO manifest not found: {manifest}")
        with manifest.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f"{manifest}: no samples")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> GNOTMIOSample:
        row = self.rows[index]
        return load_gnot_mio_npz(self.data_dir / str(row["sample_path"]))


def _tensor(value: Any) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32)


def collate_gnot_mio_batch(samples: list[GNOTMIOSample]) -> dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty GNOT MIO batch")
    x_list = [_tensor(sample.x) for sample in samples]
    y_list = [_tensor(sample.y) for sample in samples]
    theta = torch.stack([_tensor(sample.theta) for sample in samples], dim=0)
    query_mask = pad_sequence([torch.ones(x.shape[0], dtype=torch.float32) for x in x_list], batch_first=True)
    input_funcs = []
    for branch_index in range(len(samples[0].input_funcs)):
        input_funcs.append(pad_sequence([_tensor(sample.input_funcs[branch_index]) for sample in samples], batch_first=True))
    return {
        "sample_id": [sample.sample_id for sample in samples],
        "x": pad_sequence(x_list, batch_first=True),
        "y": pad_sequence(y_list, batch_first=True),
        "theta": theta,
        "query_mask": query_mask,
        "input_funcs": tuple(input_funcs),
        "target_keys": samples[0].target_keys,
    }
