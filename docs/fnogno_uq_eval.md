# FNOGNO Field UQ Evaluation

This layer is an evaluation and risk-control layer for field FNOGNO runs. It
does not modify the model architecture or training objective.

## Signals

The implementation uses three low-cost signals:

- Deep ensemble disagreement across independently trained checkpoints.
- Conformal residuals from an independent calibration split.
- Condition OOD score from training-set condition statistics.

The current OOD implementation covers condition vectors. Geometry OOD scoring is
reported as unavailable until a stable geometry descriptor is added.

## Safety Gates

Mean gate:

```text
pred_max_sigma_vm <= sigma_allow / safety_factor_eff
```

UQ gate:

```text
pred_max_sigma_vm_upper <= sigma_allow / safety_factor_eff
```

If `safety_factor` is not present in the condition schema, the code defaults to
`1.0`. Metrics still use `CONDITION_KEYS` to locate `sigma_allow` instead of a
hard-coded column index.

## Reported Metrics

The UQ functions and CLI report:

```text
false_safe_rate_mean_gate
false_safe_rate_uq_gate
false_reject_rate_uq_gate
coverage_80 / coverage_90 / coverage_95
mean_interval_width
normalized_interval_width
condition_ood_score
ood_flag
active_learning_score
```

The toy CLI writes an active-learning CSV with:

```text
sample_id
geometry_id
condition_id
max_sigma_vm_mean
max_sigma_vm_std
max_sigma_vm_upper
allowable_eff
utilization_mean
utilization_upper
safe_by_mean
safe_by_uq
condition_ood_score
geometry_ood_score
ood_flag
active_learning_score
active_learning_reason
```

## Validity Boundaries

UQ is useful only when:

- The calibration split is independent of train, validation, and final test.
- The calibration split is close to the deployment distribution.
- Ensemble members were trained independently, for example different seeds or
  splits.
- Group coverage is acceptable across geometry, load, and temperature groups.

UQ is weak or invalid when:

- The geometry family is outside the training set.
- Temperature, speed, or load combinations are outside the covered range.
- FE labels contain unit errors or large solver noise.
- Ensemble members are effectively identical.
- Calibration contains only easy random samples.
- OOD score is already high but the ordinary interval is still used as if in
  distribution.

## Active Learning Triggers

Exported rows are intended for selection, not automatic retraining. Prioritize
new FE solves when:

- `max_sigma_vm_std` is high.
- `max_sigma_vm_upper` is near or above `allowable_eff`.
- `safe_by_mean=True` but `safe_by_uq=False`.
- `ood_flag=True`.
- The interval width is too large for the engineering decision.
- A geometry/load/temperature group has poor coverage.
- Holdout splits show high false-safe rate.
- Hotspot location uncertainty is high.
