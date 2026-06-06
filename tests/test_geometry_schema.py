from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.data.geometry_dataset import build_base_geometry_grid, load_geometry_npz


class GeometrySchemaTest(unittest.TestCase):
    def test_standard_geometry_missing_masks_are_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample_a.npz"
            sdf = np.array([[-1.0, 1.0], [-0.5, 0.5]], dtype=np.float32)
            solid = (sdf <= 0.0).astype(np.uint8)
            r = np.array([[0.1, 0.2], [0.1, 0.2]], dtype=np.float32)
            z = np.array([[-0.1, -0.1], [0.1, 0.1]], dtype=np.float32)
            np.savez(path, sample_id="sample_a", sdf=sdf, solid_mask=solid, grid_rz=np.stack([r, z], axis=-1))

            sample = load_geometry_npz(path)
            self.assertEqual(sample.sample_id, "sample_a")
            self.assertEqual(sample.fixed_mask.sum(), 0)
            self.assertEqual(sample.forbidden_mask.sum(), 0)
            self.assertEqual(sample.design_mask.sum(), 0)
            grid = build_base_geometry_grid(sample)
            self.assertEqual(grid.shape, (7, 2, 2))

    def test_legacy_ge90_geometry_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample_001.npz"
            sdf = np.array([[-1.0, 1.0], [-0.5, 0.5]], dtype=np.float32)
            semantic = np.array([[1, 0], [3, 0]], dtype=np.uint8)
            r_mm = np.array([[100.0, 200.0], [100.0, 200.0]], dtype=np.float32)
            z_mm = np.array([[-50.0, -50.0], [50.0, 50.0]], dtype=np.float32)
            np.savez(
                path,
                sample_id="sample_001",
                sdf2d_norm=sdf,
                semantic_mask=semantic,
                r_grid=r_mm,
                z_grid=z_mm,
            )

            sample = load_geometry_npz(path)
            self.assertEqual(sample.solid_mask.sum(), 2)
            self.assertAlmostEqual(float(sample.grid_rz[..., 0].max()), 0.2, places=6)
            self.assertEqual(sample.fixed_mask.sum(), 0)


if __name__ == "__main__":
    unittest.main()

