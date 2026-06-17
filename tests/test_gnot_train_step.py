from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = PROJECT_ROOT / "tests"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(TESTS_ROOT))

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import fit_field_normalizer
from disk_not.gnot.export_mio import GNOTMIOConfig, export_gnot_mio_dataset
from disk_not.gnot.gnot_adapter import DiskGNOTAdapter, official_gnot_available
from disk_not.gnot.gnot_config import DiskGNOTConfig
from disk_not.gnot.gnot_dataset import DiskGNOTNPZDataset, collate_gnot_mio_batch
from disk_not.train.train_gnot import evaluate_gnot_smoke_batch, train_gnot_one_step
from test_field_pipeline import _write_field_fixture


class GNOTTrainStepTest(unittest.TestCase):
    def _loader_batch(self, root: Path) -> dict[str, object]:
        data_root = root / "data"
        data_root.mkdir()
        geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(data_root, n=2)
        base = FieldDiskDataset(geometry_dir, field_dir, manifest_csv, condition_csv, query_count=None, random_query_sampling=False)
        normalizer = fit_field_normalizer(base, max_points_per_sample=None)
        dataset = FieldDiskDataset(
            geometry_dir,
            field_dir,
            manifest_csv,
            condition_csv,
            normalizer=normalizer,
            query_count=None,
            random_query_sampling=False,
        )
        export_dir = root / "gnot"
        export_gnot_mio_dataset(dataset, export_dir, GNOTMIOConfig(geometry_tokens=12, query_tokens=8, seed=2026), max_samples=2)
        loader = DataLoader(DiskGNOTNPZDataset(export_dir), batch_size=2, collate_fn=collate_gnot_mio_batch)
        return next(iter(loader))

    def test_gnot_one_train_step(self) -> None:
        available, reason = official_gnot_available(PROJECT_ROOT / "external" / "GNOT")
        if not available:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            batch = self._loader_batch(Path(tmp))
            model = DiskGNOTAdapter(
                DiskGNOTConfig(
                    external_repo_path=PROJECT_ROOT / "external" / "GNOT",
                    use_official=True,
                    x_dim=2,
                    theta_dim=6,
                    branch_sizes=(9,),
                    output_dim=3,
                    n_hidden=16,
                    n_layers=1,
                    n_experts=1,
                    mlp_layers=1,
                )
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
            row = train_gnot_one_step(model, batch, optimizer, device="cpu")
            self.assertTrue(torch.isfinite(row["loss_total"]))
            self.assertGreaterEqual(float(row["loss_total"]), 0.0)

    def test_gnot_metrics_smoke(self) -> None:
        available, reason = official_gnot_available(PROJECT_ROOT / "external" / "GNOT")
        if not available:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            batch = self._loader_batch(Path(tmp))
            model = DiskGNOTAdapter(
                DiskGNOTConfig(
                    external_repo_path=PROJECT_ROOT / "external" / "GNOT",
                    use_official=True,
                    x_dim=2,
                    theta_dim=6,
                    branch_sizes=(9,),
                    output_dim=3,
                    n_hidden=16,
                    n_layers=1,
                    n_experts=1,
                    mlp_layers=1,
                )
            )
            metrics = evaluate_gnot_smoke_batch(model, batch, device="cpu")
            expected = {
                "weighted_rel_l2_u_r",
                "weighted_rel_l2_u_z",
                "weighted_rel_l2_sigma_vm",
                "max_vm_relative_error",
                "max_u_relative_error",
                "hotspot_topk_recall_sigma_vm",
                "hotspot_location_error",
                "false_safe_rate",
            }
            self.assertTrue(expected.issubset(metrics))
            for key in expected - {"hotspot_location_error"}:
                self.assertTrue(torch.isfinite(torch.tensor(metrics[key])), key)


if __name__ == "__main__":
    unittest.main()
