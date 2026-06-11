from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.api.field_not_predictor import FieldNotPredictor
from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import fit_field_normalizer
from disk_not.losses.field_loss import field_loss_components, field_mse_loss
from disk_not.models.field_fnogno import FieldFNOGNOConfig, build_field_fnogno
from disk_not.train.train_field_fnogno import evaluate_field_model, predict_field_model, train_field_one_step


def _write_field_fixture(root: Path, n: int = 4) -> tuple[Path, Path, Path, Path]:
    geometry_dir = root / "geometry_npz"
    field_dir = root / "fe_field"
    condition_dir = root / "conditions"
    geometry_dir.mkdir()
    field_dir.mkdir()
    condition_dir.mkdir()
    manifest_csv = root / "manifest.csv"
    condition_csv = condition_dir / "conditions.csv"

    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "template_id",
                "generator_type",
                "fem_success",
                "geometry_npz",
                "field_npz",
                "omega",
                "rpm",
                "E",
                "nu",
                "rho",
                "sigma_allow",
                "u_allow",
            ],
        )
        writer.writeheader()
        for i in range(n):
            writer.writerow(
                {
                    "sample_id": f"sample_{i:03d}",
                    "template_id": "template",
                    "generator_type": "mock",
                    "fem_success": "True",
                    "geometry_npz": f"geometry_npz/sample_{i:03d}.npz",
                    "field_npz": f"fe_field/sample_{i:03d}.npz",
                    "omega": "100.0",
                    "rpm": "954.929658551",
                    "E": "200000000000.0",
                    "nu": "0.29",
                    "rho": "7800.0",
                    "sigma_allow": "500000000.0",
                    "u_allow": "0.001",
                }
            )

    with condition_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "omega", "rpm", "E", "nu", "rho", "sigma_allow", "u_allow"],
        )
        writer.writeheader()
        for i in range(n):
            writer.writerow(
                {
                    "sample_id": f"sample_{i:03d}",
                    "omega": "100.0",
                    "rpm": "954.929658551",
                    "E": "200000000000.0",
                    "nu": "0.29",
                    "rho": "7800.0",
                    "sigma_allow": "500000000.0",
                    "u_allow": "0.001",
                }
            )

    for i in range(n):
        h, w = 10, 8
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

        q_r = np.linspace(0.105, 0.195, 18, dtype=np.float32)
        q_z = np.linspace(-0.045, 0.045, 18, dtype=np.float32)
        query_points = np.stack([q_r, q_z], axis=-1).astype(np.float32)
        u_r = (1.0e-4 * (query_points[:, 0] + i)).astype(np.float32)
        u_z = (1.0e-4 * query_points[:, 1]).astype(np.float32)
        sigma_vm = (1.0e8 * (1.0 + query_points[:, 0] + i * 0.01)).astype(np.float32)
        np.savez(
            field_dir / f"sample_{i:03d}.npz",
            sample_id=f"sample_{i:03d}",
            query_points=query_points,
            query_mask=np.ones(query_points.shape[0], dtype=np.uint8),
            u_r=u_r,
            u_z=u_z,
            sigma_vm=sigma_vm,
            cells=np.array([[0, 1, 2]], dtype=np.int32),
        )
    return geometry_dir, field_dir, manifest_csv, condition_csv


class FieldPipelineTest(unittest.TestCase):
    def _dataset_and_batch(self, tmp: str) -> tuple[FieldDiskDataset, dict[str, object]]:
        geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(Path(tmp))
        base = FieldDiskDataset(geometry_dir, field_dir, manifest_csv, condition_csv, query_count=8, random_query_sampling=False)
        normalizer = fit_field_normalizer(base, max_points_per_sample=None)
        dataset = FieldDiskDataset(
            geometry_dir,
            field_dir,
            manifest_csv,
            condition_csv,
            normalizer=normalizer,
            query_count=8,
            random_query_sampling=False,
        )
        return dataset, next(iter(DataLoader(dataset, batch_size=2)))

    def test_field_dataset_loads_one_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, batch = self._dataset_and_batch(tmp)
            self.assertEqual(batch["geometry_grid"].ndim, 4)
            self.assertEqual(batch["query_points"].shape[-1], 2)
            self.assertEqual(batch["query_mask"].shape[-1], 8)
            self.assertEqual(batch["field_target"]["u_r"].shape[-1], 1)

    def test_random_query_sampling_keeps_legacy_shape_and_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(Path(tmp), n=1)
            base = FieldDiskDataset(geometry_dir, field_dir, manifest_csv, condition_csv, query_count=8, random_query_sampling=False)
            normalizer = fit_field_normalizer(base, max_points_per_sample=None)
            dataset = FieldDiskDataset(
                geometry_dir,
                field_dir,
                manifest_csv,
                condition_csv,
                normalizer=normalizer,
                query_count=8,
                random_query_sampling=True,
                sampling_policy="random",
            )
            item = dataset[0]
            self.assertEqual(item["query_points"].shape, (8, 2))
            self.assertEqual(float(item["query_mask"].sum()), 8.0)

    def test_hotspot_query_sampling_includes_high_sigma_points(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(Path(tmp), n=1)
            base = FieldDiskDataset(geometry_dir, field_dir, manifest_csv, condition_csv, query_count=8, random_query_sampling=False)
            normalizer = fit_field_normalizer(base, max_points_per_sample=None)
            dataset = FieldDiskDataset(
                geometry_dir,
                field_dir,
                manifest_csv,
                condition_csv,
                normalizer=normalizer,
                query_count=10,
                random_query_sampling=True,
                sampling_policy="hotspot_mixed",
                hotspot_fraction=0.4,
                hotspot_top_fraction=0.1,
            )
            item = dataset[0]
            sigma = item["field_target_raw"]["sigma_vm"].numpy().reshape(-1)
            raw = dataset.get_raw_item(0)
            cutoff = np.partition(raw.field_target["sigma_vm"].reshape(-1), -2)[-2]
            self.assertGreaterEqual(int(np.sum(sigma >= cutoff)), 4)

    def test_physics_norm_field_scaling_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(Path(tmp), n=1)
            base = FieldDiskDataset(geometry_dir, field_dir, manifest_csv, condition_csv, query_count=8, random_query_sampling=False)
            normalizer = fit_field_normalizer(base, max_points_per_sample=None, field_scaling="physics_norm")
            dataset = FieldDiskDataset(
                geometry_dir,
                field_dir,
                manifest_csv,
                condition_csv,
                normalizer=normalizer,
                query_count=8,
                random_query_sampling=False,
            )
            item = dataset[0]
            denorm = normalizer.denormalize_field_prediction(
                {key: value.numpy() for key, value in item["field_target"].items()},
                condition=item["condition_raw"].numpy(),
            )
            for key in ("u_r", "u_z", "sigma_vm"):
                self.assertTrue(np.allclose(denorm[key], item["field_target_raw"][key].numpy(), rtol=1.0e-5, atol=1.0e-8))

    def test_field_model_forward_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, batch = self._dataset_and_batch(tmp)
            model = build_field_fnogno(
                FieldFNOGNOConfig(
                    in_channels=batch["geometry_grid"].shape[1],
                    condition_dim=batch["condition"].shape[1],
                    backend="fallback",
                    fallback_hidden_channels=8,
                    fallback_encoder_layers=2,
                    fallback_decoder_hidden_dim=16,
                )
            )
            pred = model(batch["geometry_grid"], batch["condition"], batch["query_points"], batch["query_mask"])
            self.assertEqual(pred["u_r"].shape, batch["field_target"]["u_r"].shape)
            self.assertEqual(pred["u_z"].shape, batch["field_target"]["u_z"].shape)
            self.assertEqual(pred["sigma_vm"].shape, batch["field_target"]["sigma_vm"].shape)

    def test_field_loss_finite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, batch = self._dataset_and_batch(tmp)
            model = build_field_fnogno(
                FieldFNOGNOConfig(
                    in_channels=batch["geometry_grid"].shape[1],
                    condition_dim=batch["condition"].shape[1],
                    backend="fallback",
                    fallback_hidden_channels=8,
                    fallback_encoder_layers=2,
                    fallback_decoder_hidden_dim=16,
                )
            )
            pred = model(batch["geometry_grid"], batch["condition"], batch["query_points"], batch["query_mask"])
            loss = field_mse_loss(pred, batch["field_target"], query_mask=batch["query_mask"], point_weight=batch["point_weight"])
            self.assertTrue(torch.isfinite(loss))

    def test_field_loss_weights_are_applied(self) -> None:
        pred = {
            "u_r": torch.tensor([[[1.0]]]),
            "u_z": torch.tensor([[[2.0]]]),
            "sigma_vm": torch.tensor([[[3.0]]]),
        }
        target = {
            "u_r": torch.tensor([[[0.0]]]),
            "u_z": torch.tensor([[[0.0]]]),
            "sigma_vm": torch.tensor([[[0.0]]]),
        }
        components = field_loss_components(
            pred,
            target,
            loss_weights={"u_r": 1.0, "u_z": 0.5, "sigma_vm": 2.0, "hotspot": 0.0},
        )
        self.assertAlmostEqual(float(components["loss_u_r"]), 1.0)
        self.assertAlmostEqual(float(components["loss_u_z"]), 4.0)
        self.assertAlmostEqual(float(components["loss_sigma_vm"]), 9.0)
        self.assertAlmostEqual(float(components["loss_total"]), 21.0)

    def test_field_one_train_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, batch = self._dataset_and_batch(tmp)
            model = build_field_fnogno(
                FieldFNOGNOConfig(
                    in_channels=batch["geometry_grid"].shape[1],
                    condition_dim=batch["condition"].shape[1],
                    backend="fallback",
                    fallback_hidden_channels=8,
                    fallback_encoder_layers=2,
                    fallback_decoder_hidden_dim=16,
                )
            )
            opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
            loss = train_field_one_step(model, batch, opt)
            self.assertTrue(torch.isfinite(loss))

    def test_chunked_prediction_matches_full_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, batch = self._dataset_and_batch(tmp)
            model = build_field_fnogno(
                FieldFNOGNOConfig(
                    in_channels=batch["geometry_grid"].shape[1],
                    condition_dim=batch["condition"].shape[1],
                    backend="fallback",
                    fallback_hidden_channels=8,
                    fallback_encoder_layers=2,
                    fallback_decoder_hidden_dim=16,
                )
            )
            full = predict_field_model(model, batch)
            chunked = predict_field_model(model, batch, query_chunk_size=3)
            for key in ("u_r", "u_z", "sigma_vm"):
                self.assertTrue(torch.allclose(full[key], chunked[key]))

    def test_evaluate_max_samples_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(Path(tmp), n=5)
            base = FieldDiskDataset(geometry_dir, field_dir, manifest_csv, condition_csv, query_count=8, random_query_sampling=False)
            normalizer = fit_field_normalizer(base, max_points_per_sample=None)
            dataset = FieldDiskDataset(
                geometry_dir,
                field_dir,
                manifest_csv,
                condition_csv,
                normalizer=normalizer,
                query_count=8,
                random_query_sampling=False,
            )
            batch = next(iter(DataLoader(dataset, batch_size=2)))
            model = build_field_fnogno(
                FieldFNOGNOConfig(
                    in_channels=batch["geometry_grid"].shape[1],
                    condition_dim=batch["condition"].shape[1],
                    backend="fallback",
                    fallback_hidden_channels=8,
                    fallback_encoder_layers=2,
                    fallback_decoder_hidden_dim=16,
                )
            )
            metrics = evaluate_field_model(
                model,
                DataLoader(dataset, batch_size=2),
                normalizer=normalizer,
                max_samples=3,
                query_chunk_size=3,
            )
            self.assertEqual(metrics["sample_count"], 3.0)
            self.assertEqual(metrics["max_samples"], 3.0)

    def test_fnogno_predictor_api_or_model_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geometry_dir, field_dir, manifest_csv, condition_csv = _write_field_fixture(Path(tmp))
            base = FieldDiskDataset(geometry_dir, field_dir, manifest_csv, condition_csv, query_count=8, random_query_sampling=False)
            normalizer = fit_field_normalizer(base, max_points_per_sample=None)
            item = FieldDiskDataset(
                geometry_dir,
                field_dir,
                manifest_csv,
                condition_csv,
                normalizer=normalizer,
                query_count=8,
                random_query_sampling=False,
            )[0]
            model = build_field_fnogno(
                FieldFNOGNOConfig(
                    in_channels=item["geometry_grid"].shape[0],
                    condition_dim=item["condition"].shape[0],
                    backend="fallback",
                    fallback_hidden_channels=8,
                    fallback_encoder_layers=2,
                    fallback_decoder_hidden_dim=16,
                )
            )
            predictor = FieldNotPredictor(model=model, normalizer=normalizer)
            pred = predictor.predict(
                geometry_npz_path=geometry_dir / "sample_000.npz",
                condition={
                    "omega": 100.0,
                    "E": 200.0e9,
                    "nu": 0.29,
                    "rho": 7800.0,
                    "sigma_allow": 500.0e6,
                    "u_allow": 0.001,
                },
                query_points=item["query_points_raw"].numpy(),
            )
            self.assertEqual(pred["u_r"].shape, (8, 1))
            self.assertEqual(pred["u_z"].shape, (8, 1))
            self.assertEqual(pred["sigma_vm"].shape, (8, 1))


if __name__ == "__main__":
    unittest.main()
