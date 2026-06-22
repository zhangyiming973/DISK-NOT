from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.eval.ood import ConditionOODScorer, assert_disjoint_splits
from disk_not.eval.uq import (
    active_learning_rows,
    conformal_upper_quantile,
    ensemble_field_statistics,
    field_scalar_uq,
    interval_coverage,
    uq_safety_metrics,
)


class UQPipelineTest(unittest.TestCase):
    def test_ensemble_mean_std_shape(self) -> None:
        predictions = [
            {
                "u_r": torch.zeros((2, 3, 1)),
                "u_z": torch.ones((2, 3, 1)),
                "sigma_vm": torch.full((2, 3, 1), 10.0),
            },
            {
                "u_r": torch.ones((2, 3, 1)),
                "u_z": torch.full((2, 3, 1), 3.0),
                "sigma_vm": torch.full((2, 3, 1), 14.0),
            },
        ]
        stats = ensemble_field_statistics(predictions)
        self.assertEqual(stats["field_mean"]["sigma_vm"].shape, (2, 3, 1))
        self.assertEqual(stats["field_std"]["sigma_vm"].shape, (2, 3, 1))
        self.assertTrue(np.allclose(stats["field_mean"]["sigma_vm"], 12.0))

    def test_ensemble_std_positive_when_predictions_disagree(self) -> None:
        predictions = [
            {"u_r": np.zeros((1, 2, 1)), "u_z": np.zeros((1, 2, 1)), "sigma_vm": np.array([[[10.0], [20.0]]])},
            {"u_r": np.zeros((1, 2, 1)), "u_z": np.zeros((1, 2, 1)), "sigma_vm": np.array([[[14.0], [28.0]]])},
        ]
        stats = ensemble_field_statistics(predictions)
        self.assertGreater(float(stats["field_std"]["sigma_vm"].max()), 0.0)
        scalar = field_scalar_uq(stats, sigma_allow=np.array([100.0]), safety_factor=np.array([2.0]))
        self.assertEqual(scalar["max_sigma_vm_mean"].shape, (1,))
        self.assertGreater(float(scalar["max_sigma_vm_std"][0]), 0.0)

    def test_conformal_upper_bound_uses_calibration_residual(self) -> None:
        q_hat = conformal_upper_quantile(y_true=np.array([11.0, 13.0, 16.0]), y_pred=np.array([10.0, 10.0, 10.0]), coverage=0.80)
        self.assertEqual(q_hat, 6.0)
        upper = np.array([10.0]) + q_hat
        self.assertEqual(float(upper[0]), 16.0)

    def test_uq_gate_reduces_false_safe_on_constructed_case(self) -> None:
        metrics = uq_safety_metrics(
            true_max_sigma_vm=np.array([60.0]),
            pred_max_sigma_vm_mean=np.array([45.0]),
            pred_max_sigma_vm_upper=np.array([65.0]),
            allowable_eff=np.array([50.0]),
        )
        self.assertEqual(metrics["false_safe_rate_mean_gate"], 1.0)
        self.assertEqual(metrics["false_safe_rate_uq_gate"], 0.0)

    def test_uq_gate_may_increase_false_reject_on_constructed_case(self) -> None:
        metrics = uq_safety_metrics(
            true_max_sigma_vm=np.array([40.0]),
            pred_max_sigma_vm_mean=np.array([45.0]),
            pred_max_sigma_vm_upper=np.array([55.0]),
            allowable_eff=np.array([50.0]),
        )
        self.assertEqual(metrics["false_reject_rate_uq_gate"], 1.0)

    def test_condition_ood_score_increases_for_out_of_range_condition(self) -> None:
        scorer = ConditionOODScorer.fit(np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, -1.0]]), threshold_quantile=0.95)
        in_score = scorer.score(np.array([[0.1, -0.1]]))[0]
        out_score = scorer.score(np.array([[10.0, 10.0]]))[0]
        self.assertGreater(out_score, in_score)
        self.assertTrue(bool(scorer.flag(np.array([[10.0, 10.0]]))[0]))

    def test_calibration_split_is_not_train_or_val(self) -> None:
        assert_disjoint_splits(train_ids=["a"], val_ids=["b"], calibration_ids=["c"], test_ids=["d"])
        with self.assertRaisesRegex(ValueError, "calibration"):
            assert_disjoint_splits(train_ids=["a"], val_ids=["b"], calibration_ids=["b"], test_ids=["d"])

    def test_uq_metrics_ignore_query_mask_padding(self) -> None:
        predictions = [
            {"u_r": np.zeros((1, 2, 1)), "u_z": np.zeros((1, 2, 1)), "sigma_vm": np.array([[[40.0], [1.0e9]]])},
            {"u_r": np.zeros((1, 2, 1)), "u_z": np.zeros((1, 2, 1)), "sigma_vm": np.array([[[42.0], [2.0e9]]])},
        ]
        stats = ensemble_field_statistics(predictions, query_mask=np.array([[1.0, 0.0]]))
        scalar = field_scalar_uq(stats, sigma_allow=np.array([100.0]), safety_factor=np.array([2.0]), query_mask=np.array([[1.0, 0.0]]))
        self.assertAlmostEqual(float(scalar["max_sigma_vm_mean"][0]), 41.0)

    def test_interval_coverage_and_active_learning_export_fields(self) -> None:
        coverage = interval_coverage(
            y_true=np.array([9.0, 11.0, 15.0]),
            lower=np.array([8.0, 8.0, 8.0]),
            upper=np.array([12.0, 12.0, 12.0]),
        )
        self.assertAlmostEqual(coverage["coverage"], 2.0 / 3.0)
        rows = active_learning_rows(
            sample_ids=["s0"],
            geometry_ids=["g0"],
            condition_ids=["c0"],
            max_sigma_vm_mean=np.array([45.0]),
            max_sigma_vm_std=np.array([5.0]),
            max_sigma_vm_upper=np.array([55.0]),
            allowable_eff=np.array([50.0]),
            condition_ood_score=np.array([3.0]),
            ood_flag=np.array([True]),
        )
        self.assertIn("safe_by_mean", rows[0])
        self.assertIn("safe_by_uq", rows[0])
        self.assertIn("active_learning_score", rows[0])
        self.assertGreater(rows[0]["active_learning_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
