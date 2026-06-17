from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import fit_field_normalizer
from disk_not.losses.field_loss import field_mse_loss
from disk_not.models.field_gino import FieldGINOConfig, build_gino_not
from disk_not.train.train_field_fnogno import train_field_one_step
from test_field_pipeline import _write_field_fixture


def _neuralop_gino_available() -> bool:
    try:
        from neuralop.models import GINO  # noqa: F401
    except Exception:
        return False
    return True


def _small_gino_config(batch: dict[str, object]) -> FieldGINOConfig:
    return FieldGINOConfig(
        in_channels=int(batch["geometry_grid"].shape[1]),
        condition_dim=int(batch["condition"].shape[1]),
        latent_grid_size=4,
        fno_hidden_channels=8,
        fno_n_layers=1,
        fno_n_modes=(4, 4),
        in_gno_radius=1.0,
        out_gno_radius=1.0,
    )


@unittest.skipUnless(_neuralop_gino_available(), "neuraloperator is not installed")
class GINOFieldPipelineTest(unittest.TestCase):
    def _dataset_and_batch(self, tmp: str, batch_size: int = 2) -> tuple[FieldDiskDataset, dict[str, object]]:
        geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(Path(tmp))
        base = FieldDiskDataset(geometry_dir, field_dir, manifest_csv, condition_csv, query_count=6, random_query_sampling=False)
        normalizer = fit_field_normalizer(base, max_points_per_sample=None)
        dataset = FieldDiskDataset(
            geometry_dir,
            field_dir,
            manifest_csv,
            condition_csv,
            normalizer=normalizer,
            query_count=6,
            random_query_sampling=False,
        )
        return dataset, next(iter(DataLoader(dataset, batch_size=batch_size)))

    def test_gino_forward_shape_on_field_dataset_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, batch = self._dataset_and_batch(tmp)
            model = build_gino_not(_small_gino_config(batch))
            pred = model(batch["geometry_grid"], batch["condition"], batch["query_points"], batch["query_mask"])
            self.assertEqual(pred["u_r"].shape, batch["field_target"]["u_r"].shape)
            self.assertEqual(pred["u_z"].shape, batch["field_target"]["u_z"].shape)
            self.assertEqual(pred["sigma_vm"].shape, batch["field_target"]["sigma_vm"].shape)

    def test_gino_loss_finite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, batch = self._dataset_and_batch(tmp)
            model = build_gino_not(_small_gino_config(batch))
            pred = model(batch["geometry_grid"], batch["condition"], batch["query_points"], batch["query_mask"])
            loss = field_mse_loss(pred, batch["field_target"], query_mask=batch["query_mask"], point_weight=batch["point_weight"])
            self.assertTrue(torch.isfinite(loss))

    def test_gino_one_train_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, batch = self._dataset_and_batch(tmp)
            model = build_gino_not(_small_gino_config(batch))
            optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
            loss = train_field_one_step(model, batch, optimizer, device="cpu")
            self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
