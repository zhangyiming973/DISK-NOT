from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.models.field_gino import FieldGINOConfig, build_gino_not


def _neuralop_gino_available() -> bool:
    try:
        from neuralop.models import GINO  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(_neuralop_gino_available(), "neuraloperator is not installed")
class GINOAdapterTest(unittest.TestCase):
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

    def test_build_gino_not_imports_official_neuralop(self) -> None:
        model = build_gino_not(
            FieldGINOConfig(
                in_channels=13,
                condition_dim=6,
                latent_grid_size=4,
                fno_hidden_channels=8,
                fno_n_layers=1,
                fno_n_modes=(4, 4),
            )
        )
        self.assertEqual(model.backend, "neuralop")
        self.assertEqual(model.config.gno_coord_dim, 2)

    def test_gino_forward_shape_on_mock_batch(self) -> None:
        batch = self._mock_batch()
        model = build_gino_not(
            FieldGINOConfig(
                in_channels=batch["geometry_grid"].shape[1],
                condition_dim=batch["condition"].shape[1],
                latent_grid_size=4,
                fno_hidden_channels=8,
                fno_n_layers=1,
                fno_n_modes=(4, 4),
                in_gno_radius=1.0,
                out_gno_radius=1.0,
            )
        )
        pred = model(batch["geometry_grid"], batch["condition"], batch["query_points"], batch["query_mask"])
        for key in ("u_r", "u_z", "sigma_vm"):
            self.assertEqual(pred[key].shape, (1, 5, 1))

    def test_gino_uses_design_mask_default_solid_mask(self) -> None:
        batch = self._mock_batch()
        batch["geometry_grid"][:, 4] = 0.0
        model = build_gino_not(
            FieldGINOConfig(
                in_channels=batch["geometry_grid"].shape[1],
                condition_dim=batch["condition"].shape[1],
                latent_grid_size=4,
                fno_hidden_channels=8,
                fno_n_layers=1,
                fno_n_modes=(4, 4),
                in_gno_radius=1.0,
                out_gno_radius=1.0,
            )
        )
        features = model.impl._flatten_input_features(batch["geometry_grid"], batch["condition"])
        solid_flat = batch["geometry_grid"][:, 1].flatten(start_dim=1)
        design_flat = features[..., 4]
        self.assertTrue(torch.equal(design_flat, solid_flat))

    def test_gino_input_coordinates_are_clamped_to_unit_square(self) -> None:
        batch = self._mock_batch()
        batch["geometry_grid"][:, 5] = batch["geometry_grid"][:, 5] * 1.2 - 0.1
        batch["geometry_grid"][:, 6] = batch["geometry_grid"][:, 6] * 1.2 - 0.1
        model = build_gino_not(
            FieldGINOConfig(
                in_channels=batch["geometry_grid"].shape[1],
                condition_dim=batch["condition"].shape[1],
                latent_grid_size=4,
                fno_hidden_channels=8,
                fno_n_layers=1,
                fno_n_modes=(4, 4),
                in_gno_radius=1.0,
                out_gno_radius=1.0,
            )
        )
        coords = model.impl._input_geometry(batch["geometry_grid"])
        features = model.impl._flatten_input_features(batch["geometry_grid"], batch["condition"])
        self.assertGreaterEqual(float(coords.min()), 0.0)
        self.assertLessEqual(float(coords.max()), 1.0)
        self.assertGreaterEqual(float(features[..., 5:7].min()), 0.0)
        self.assertLessEqual(float(features[..., 5:7].max()), 1.0)


if __name__ == "__main__":
    unittest.main()
