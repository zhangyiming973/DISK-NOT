from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.api.scalar_not_predictor import ScalarNotPredictor
from disk_not.data.normalizer import fit_scalar_normalizer
from disk_not.data.scalar_dataset import ScalarDiskDataset
from disk_not.eval.scalar_metrics import false_safe_counts, scalar_metrics
from disk_not.losses.scalar_loss import scalar_mse_loss
from disk_not.models.scalar_cnn import ScalarCnnConfig, build_scalar_not
from disk_not.train.train_scalar_not import train_one_step


def _write_fixture(root: Path, n: int = 4) -> tuple[Path, Path, Path]:
    geometry_dir = root / "geometry_npz"
    geometry_dir.mkdir()
    labels_csv = root / "scalar_labels.csv"
    condition_jsonl = root / "condition_specs.jsonl"

    with labels_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "template_id",
                "generator_type",
                "status",
                "mass",
                "max_vm",
                "max_u",
                "min_safety_margin",
                "mesh_nodes",
                "mesh_elements",
                "solve_time_sec",
            ],
        )
        writer.writeheader()
        for i in range(n):
            writer.writerow(
                {
                    "sample_id": f"sample_{i:03d}",
                    "template_id": "template",
                    "generator_type": "mock",
                    "status": "ok",
                    "mass": 10.0 + i,
                    "max_vm": 400.0e6 + i * 10.0e6,
                    "max_u": 0.0005 + i * 0.0001,
                    "min_safety_margin": 2.0,
                    "mesh_nodes": 10,
                    "mesh_elements": 8,
                    "solve_time_sec": 0.1,
                }
            )

    with condition_jsonl.open("w", encoding="utf-8") as f:
        for i in range(n):
            row = {
                "sample_id": f"sample_{i:03d}",
                "rpm": 1000.0,
                "E": 200.0e9,
                "nu": 0.29,
                "rho": 7800.0,
                "sigma_allow": 500.0e6,
                "u_allow": 0.001,
            }
            f.write(json.dumps(row) + "\n")

    for i in range(n):
        h, w = 12, 10
        rr = np.linspace(0.1, 0.2, w, dtype=np.float32)[None, :].repeat(h, axis=0)
        zz = np.linspace(-0.05, 0.05, h, dtype=np.float32)[:, None].repeat(w, axis=1)
        sdf = ((rr - 0.15) ** 2 + zz**2 - (0.04 + i * 0.001) ** 2).astype(np.float32)
        solid = (sdf <= 0).astype(np.uint8)
        np.savez(
            geometry_dir / f"sample_{i:03d}.npz",
            sample_id=f"sample_{i:03d}",
            sdf=sdf,
            solid_mask=solid,
            grid_rz=np.stack([rr, zz], axis=-1).astype(np.float32),
        )
    return geometry_dir, labels_csv, condition_jsonl


class ScalarPipelineTest(unittest.TestCase):
    def test_scalar_dataset_loads_one_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geometry_dir, labels_csv, condition_jsonl = _write_fixture(Path(tmp))
            dataset = ScalarDiskDataset(geometry_dir, labels_csv, condition_jsonl)
            normalizer = fit_scalar_normalizer(dataset)
            dataset = ScalarDiskDataset(geometry_dir, labels_csv, condition_jsonl, normalizer=normalizer)
            batch = next(iter(DataLoader(dataset, batch_size=2)))
            self.assertEqual(batch["geometry_grid"].ndim, 4)
            self.assertEqual(batch["scalar_target"].shape[-1], 3)
            self.assertEqual(batch["geometry_grid"].shape[1], 13)

    def test_scalar_model_forward_shape_and_train_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geometry_dir, labels_csv, condition_jsonl = _write_fixture(Path(tmp))
            dataset = ScalarDiskDataset(geometry_dir, labels_csv, condition_jsonl)
            normalizer = fit_scalar_normalizer(dataset)
            dataset = ScalarDiskDataset(geometry_dir, labels_csv, condition_jsonl, normalizer=normalizer)
            batch = next(iter(DataLoader(dataset, batch_size=2)))
            model = build_scalar_not(
                ScalarCnnConfig(
                    in_channels=batch["geometry_grid"].shape[1],
                    condition_dim=batch["condition"].shape[1],
                    hidden_channels=8,
                    num_blocks=2,
                    mlp_hidden_dim=16,
                )
            )
            pred = model(batch["geometry_grid"], batch["condition"], query_points=None)
            self.assertEqual(pred["log_mass"].shape[-1], 1)
            self.assertEqual(pred["max_vm_norm"].shape[-1], 1)
            self.assertEqual(pred["max_u_norm"].shape[-1], 1)
            loss = scalar_mse_loss(pred, batch["scalar_target"])
            self.assertTrue(torch.isfinite(loss))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            step_loss = train_one_step(model, batch, opt)
            self.assertTrue(torch.isfinite(step_loss))

    def test_scalar_metrics_and_false_safe(self) -> None:
        pred = np.array([[math.log(10.0), 0.8, 0.5], [math.log(11.0), 0.9, 0.6]], dtype=np.float32)
        true = np.array([[math.log(10.0), 1.2, 0.5], [math.log(12.0), 0.7, 0.4]], dtype=np.float32)
        counts = false_safe_counts(pred[:, 1], true[:, 1])
        self.assertEqual(counts["false_safe_count"], 1.0)
        self.assertEqual(counts["unsafe_count"], 1.0)
        metrics = scalar_metrics(pred, true)
        self.assertIn("mass_relative_mae", metrics)
        self.assertIn("false_safe_rate", metrics)

    def test_scalar_predictor_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geometry_dir, labels_csv, condition_jsonl = _write_fixture(Path(tmp))
            dataset = ScalarDiskDataset(geometry_dir, labels_csv, condition_jsonl)
            normalizer = fit_scalar_normalizer(dataset)
            item = ScalarDiskDataset(geometry_dir, labels_csv, condition_jsonl, normalizer=normalizer)[0]
            model = build_scalar_not(
                ScalarCnnConfig(
                    in_channels=item["geometry_grid"].shape[0],
                    condition_dim=item["condition"].shape[0],
                    hidden_channels=8,
                    num_blocks=2,
                    mlp_hidden_dim=16,
                )
            )
            predictor = ScalarNotPredictor(model=model, normalizer=normalizer)
            pred = predictor.predict(
                geometry_npz_path=geometry_dir / "sample_000.npz",
                condition={
                    "rpm": 1000.0,
                    "E": 200.0e9,
                    "nu": 0.29,
                    "rho": 7800.0,
                    "sigma_allow": 500.0e6,
                    "u_allow": 0.001,
                },
            )
            self.assertIn("log_mass", pred)
            self.assertIn("max_vm", pred)


if __name__ == "__main__":
    unittest.main()

