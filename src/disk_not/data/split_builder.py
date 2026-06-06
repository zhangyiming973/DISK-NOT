from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable


def read_split_ids(path: str | Path) -> list[str]:
    split_path = Path(path)
    return [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_split_ids(path: str | Path, sample_ids: Iterable[str]) -> None:
    split_path = Path(path)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text("\n".join(sample_ids) + "\n", encoding="utf-8")


def build_or_load_random_split(
    sample_ids: list[str],
    split_dir: str | Path,
    val_fraction: float = 0.2,
    seed: int = 20260606,
) -> tuple[list[str], list[str]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0,1)")
    out_dir = Path(split_dir)
    train_path = out_dir / "train_ids.txt"
    val_path = out_dir / "val_ids.txt"
    if train_path.exists() and val_path.exists():
        return read_split_ids(train_path), read_split_ids(val_path)

    ids = list(sample_ids)
    if len(ids) < 2:
        raise ValueError("Need at least two samples to create train/val split")
    rng = random.Random(seed)
    rng.shuffle(ids)
    val_count = max(1, int(round(len(ids) * val_fraction)))
    val_count = min(val_count, len(ids) - 1)
    val_ids = sorted(ids[:val_count])
    train_ids = sorted(ids[val_count:])
    write_split_ids(train_path, train_ids)
    write_split_ids(val_path, val_ids)
    return train_ids, val_ids

