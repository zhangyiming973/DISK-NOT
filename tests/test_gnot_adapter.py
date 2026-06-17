from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = PROJECT_ROOT / "tests"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(TESTS_ROOT))

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import fit_field_normalizer
from disk_not.gnot.export_mio import GNOTMIOConfig, export_gnot_mio_dataset
from disk_not.gnot.gnot_adapter import DiskGNOTConfig, DiskGNOTAdapter, official_gnot_available
from disk_not.gnot.gnot_dataset import DiskGNOTNPZDataset, collate_gnot_mio_batch
from test_field_pipeline import _write_field_fixture


class GNOTAdapterTest(unittest.TestCase):
    def _mock_batch(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        h, w, nq = 8, 7, 5
        r = torch.linspace(0.0, 1.0, w)
        z = torch.linspace(0.0, 1.0, h)
        zz, rr = torch.meshgrid(z, r, indexing="ij")
        sdf = ((rr - 0.5) ** 2 + (zz - 0.5) ** 2 - 0.16).float()
        solid = (sdf <= 0.0).float()
        fixed = torch.zeros_like(solid)
        forbidden = torch.zeros_like(solid)
        design = solid.clone()
        base = torch.stack([sdf, solid, fixed, forbidden, design, rr, zz], dim=0)
        condition = torch.randn(batch_size, 6) * 0.1
        cond_grid = condition[:, :, None, None].expand(batch_size, 6, h, w)
        geometry_grid = torch.cat([base.unsqueeze(0).expand(batch_size, -1, -1, -1), cond_grid], dim=1)
        query_points = torch.rand(batch_size, nq, 2)
        query_mask = torch.ones(batch_size, nq)
        return {
            "geometry_grid": geometry_grid,
            "condition": condition,
            "query_points": query_points,
            "query_mask": query_mask,
        }

    def test_gnot_adapter_imports_official_repo(self) -> None:
        available, reason = official_gnot_available(PROJECT_ROOT / "external" / "GNOT")
        if not available:
            self.skipTest(reason)
        self.assertTrue(available)

    def test_gnot_forward_shape_mock(self) -> None:
        batch = self._mock_batch()
        model = DiskGNOTAdapter(
            DiskGNOTConfig(
                external_repo_path=PROJECT_ROOT / "external" / "GNOT",
                use_official=False,
                geometry_tokens=12,
                n_hidden=16,
                n_layers=1,
                mlp_layers=1,
            )
        )
        pred = model(batch["geometry_grid"], batch["condition"], batch["query_points"], batch["query_mask"])
        for key in ("u_r", "u_z", "sigma_vm"):
            self.assertEqual(pred[key].shape, (1, 5, 1))

    def test_gnot_forward_shape_real_batch(self) -> None:
        available, reason = official_gnot_available(PROJECT_ROOT / "external" / "GNOT")
        if not available:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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
            loader_dataset = DiskGNOTNPZDataset(export_dir)
            batch = collate_gnot_mio_batch([loader_dataset[0], loader_dataset[1]])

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
            pred = model.forward_mio_batch(batch)
            for key in ("u_r", "u_z", "sigma_vm"):
                self.assertEqual(pred[key].shape, (2, 8, 1))


if __name__ == "__main__":
    unittest.main()
