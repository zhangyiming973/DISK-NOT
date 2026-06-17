from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from test_field_pipeline import _write_field_fixture


class GINOCliSmokeTest(unittest.TestCase):
    def test_train_and_eval_cli_support_gino(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(tmp_path, n=4)
            run_dir = tmp_path / "run"
            split_dir = tmp_path / "split"
            train_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "train_fnogno_field_smoke.py"),
                "--model",
                "gino",
                "--geometry-dir",
                str(geometry_dir),
                "--field-dir",
                str(field_dir),
                "--manifest-csv",
                str(manifest_csv),
                "--condition-specs",
                str(condition_csv),
                "--split-dir",
                str(split_dir),
                "--run-dir",
                str(run_dir),
                "--epochs",
                "1",
                "--batch-size",
                "1",
                "--train-nq",
                "4",
                "--eval-nq",
                "4",
                "--device",
                "cpu",
                "--gino-latent-grid-size",
                "4",
                "--gino-hidden-channels",
                "8",
                "--gino-n-layers",
                "1",
                "--gino-n-modes",
                "4",
                "--gino-in-radius",
                "1.0",
                "--gino-out-radius",
                "1.0",
            ]
            subprocess.run(train_cmd, cwd=PROJECT_ROOT, check=True, text=True, capture_output=True)
            self.assertTrue((run_dir / "best_model.pt").exists())
            self.assertTrue((run_dir / "field_normalizer.json").exists())
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["model"], "gino")
            self.assertEqual(config["model_config"]["latent_grid_size"], 4)

            output_json = run_dir / "metrics_eval.json"
            eval_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "eval_fnogno_field.py"),
                "--model",
                "gino",
                "--geometry-dir",
                str(geometry_dir),
                "--field-dir",
                str(field_dir),
                "--manifest-csv",
                str(manifest_csv),
                "--condition-specs",
                str(condition_csv),
                "--checkpoint",
                str(run_dir / "best_model.pt"),
                "--normalizer",
                str(run_dir / "field_normalizer.json"),
                "--output-json",
                str(output_json),
                "--batch-size",
                "1",
                "--eval-nq",
                "4",
                "--max-samples",
                "1",
                "--device",
                "cpu",
            ]
            subprocess.run(eval_cmd, cwd=PROJECT_ROOT, check=True, text=True, capture_output=True)
            metrics = json.loads(output_json.read_text(encoding="utf-8"))
            self.assertEqual(metrics["model"], "gino")
            self.assertIn("weighted_rel_l2_sigma_vm", metrics)
            self.assertIn("loss_total", metrics)


if __name__ == "__main__":
    unittest.main()
