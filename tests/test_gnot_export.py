from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = PROJECT_ROOT / "tests"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(TESTS_ROOT))

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import fit_field_normalizer
from disk_not.data.conditions import CONDITION_KEYS
from disk_not.gnot.export_mio import (
    GNOTMIOConfig,
    export_gnot_mio_dataset,
    export_gnot_mio_sample,
    load_gnot_mio_npz,
)
from test_field_pipeline import _write_field_fixture


class GNOTExportTest(unittest.TestCase):
    def _dataset(self, root: Path, n: int = 4) -> FieldDiskDataset:
        geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(root, n=n)
        base = FieldDiskDataset(
            geometry_dir,
            field_dir,
            manifest_csv,
            condition_csv,
            query_count=None,
            random_query_sampling=False,
        )
        normalizer = fit_field_normalizer(base, max_points_per_sample=None)
        return FieldDiskDataset(
            geometry_dir,
            field_dir,
            manifest_csv,
            condition_csv,
            normalizer=normalizer,
            query_count=None,
            random_query_sampling=False,
        )

    def test_gnot_export_one_sample_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._dataset(Path(tmp), n=1)
            config = GNOTMIOConfig(geometry_tokens=12, query_tokens=8, seed=2026)
            sample = export_gnot_mio_sample(dataset, 0, config)

            self.assertEqual(sample.sample_id, "sample_000")
            self.assertEqual(sample.x.shape, (8, 2))
            self.assertEqual(sample.y.shape, (8, 3))
            self.assertEqual(sample.theta.shape, (len(CONDITION_KEYS),))
            self.assertEqual(len(sample.input_funcs), 1)
            self.assertEqual(sample.input_funcs[0].shape, (12, 9))
            self.assertEqual(sample.target_keys, ("u_r", "u_z", "sigma_vm"))
            self.assertEqual(sample.input_func_keys[0], ("r", "z", "sdf", "solid_mask", "fixed_mask", "forbidden_mask", "design_mask", "r_norm", "z_norm"))
            self.assertTrue(np.all(np.isfinite(sample.x)))
            self.assertTrue(np.all(np.isfinite(sample.y)))
            self.assertTrue(np.all(np.isfinite(sample.theta)))
            self.assertTrue(np.all(np.isfinite(sample.input_funcs[0])))

    def test_gnot_export_ten_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            data_root.mkdir()
            dataset = self._dataset(data_root, n=10)
            output_dir = root / "gnot_export"
            config = GNOTMIOConfig(geometry_tokens=12, query_tokens=8, seed=2026)
            report = export_gnot_mio_dataset(dataset, output_dir, config, max_samples=10)

            self.assertEqual(report["num_samples"], 10)
            self.assertEqual(report["schema"]["x_shape"], [8, 2])
            self.assertEqual(report["schema"]["y_shape"], [8, 3])
            self.assertEqual(report["schema"]["theta_shape"], [len(CONDITION_KEYS)])
            self.assertEqual(report["schema"]["input_func_shapes"], [[12, 9]])
            self.assertEqual(report["schema"]["target_keys"], ["u_r", "u_z", "sigma_vm"])
            self.assertTrue((output_dir / "config.json").exists())
            self.assertTrue((output_dir / "manifest.csv").exists())
            self.assertTrue((output_dir / "schema_report.json").exists())

            loaded_report = json.loads((output_dir / "schema_report.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded_report["num_samples"], 10)
            rows = (output_dir / "manifest.csv").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(rows), 11)

            first = load_gnot_mio_npz(output_dir / "samples" / "sample_000.npz")
            self.assertEqual(first.x.shape, (8, 2))
            self.assertEqual(first.y.shape, (8, 3))
            self.assertEqual(first.theta.shape, (len(CONDITION_KEYS),))
            self.assertEqual(first.input_funcs[0].shape, (12, 9))


if __name__ == "__main__":
    unittest.main()
