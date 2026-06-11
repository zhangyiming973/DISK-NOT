# FNOGNO-Disk Handoff - 2026-06-11

This branch adds a reusable field NOT baseline for disk FEM fields. It is intended
as the starting point for the next GPU machine to run full official
`neuraloperator` FNOGNO experiments.

## Repository State

- Repository: `/home/vipuser/NOTtest`
- Branch: `branch1-fnogno`
- Base branch before work: `master`
- Main new target: FEM mesh-node field prediction for `u_r`, `u_z`, and
  `sigma_vm`
- Large data and run outputs remain ignored by `.gitignore`

## Implemented Pipeline

The shared field model API is:

```python
pred = model(
    geometry_grid=geometry_grid,  # [B, C, H, W]
    condition=condition,          # [B, C_cond]
    query_points=query_points,    # [B, Nq, 2]
    query_mask=query_mask,        # optional [B, Nq]
)
```

Output:

```python
{
    "u_r": Tensor[B, Nq, 1],
    "u_z": Tensor[B, Nq, 1],
    "sigma_vm": Tensor[B, Nq, 1],
}
```

New code:

- `src/disk_not/data/field_dataset.py`
- `src/disk_not/data/field_normalizer.py`
- `src/disk_not/losses/field_loss.py`
- `src/disk_not/eval/field_metrics.py`
- `src/disk_not/models/field_fnogno.py`
- `src/disk_not/models/field_query_decoder.py`
- `src/disk_not/train/train_field_fnogno.py`
- `src/disk_not/api/field_not_predictor.py`
- `scripts/train_fnogno_field_smoke.py`
- `scripts/eval_fnogno_field.py`
- `tests/test_field_pipeline.py`

Also changed:

- `src/disk_not/data/conditions.py` now accepts both JSONL and CSV condition
  specs. This is needed for
  `.../not_fem/.../conditions/conditions.csv`.
- `pyproject.toml` includes `neuraloperator`.

## Data Contract

The field dataset consumes the existing local FEM data layout:

```text
GE90HPTSTG1_1000/data/not_fem/ge90_pdf_axisym_boremean_all_geometry_jobs20/
  geometry_npz/
  conditions/conditions.csv
  fe_scalar/scalar_labels.csv
  fe_field/*.npz
  manifest.csv
```

Field NPZ keys used:

- `query_points`: `[N, 2]`, meters
- `query_mask`: `[N]`, optional but present in current data
- `u_r`: `[N]` or `[N, 1]`, meters
- `u_z`: `[N]` or `[N, 1]`, meters
- `sigma_vm`: `[N]` or `[N, 1]`, Pa
- `cells`: optional, not used for first training loop

Current geometry loader already has the important `design_mask` behavior:
missing `design_mask` defaults to `solid_mask`.

## Normalizer

Saved as:

```text
runs/<run_name>/field_normalizer.json
```

Strategy:

- `u_r`, `u_z`, `sigma_vm`: global mean/std in SI units
- `query_points`: global r/z min-max to `[0, 1]`
- `condition`: mean/std for `omega,E,nu,rho,sigma_allow,u_allow`
- `sdf`: scalar mean/std on base geometry channel 0

## Model Backends

`src/disk_not/models/field_fnogno.py` supports:

- `backend="neuralop"`: official `neuralop.models.FNOGNO`
- `backend="fallback"`: local FNOGNO-style baseline
- `backend="auto"`: try official backend, fall back if `neuralop` is missing

The fallback model is:

```text
geometry_grid -> CNN encoder -> bilinear query feature sampling
query_points + local_feature + condition -> MLP decoder
```

This fallback is intentionally named `DiskQueryDecoderBaseline`; it is not
claimed to be official FNOGNO.

Official `neuralop` adapter notes:

- Uses `FNOGNO.forward(in_p, out_p, f)`.
- `in_p` is taken from geometry grid channels 5 and 6 (`r_norm`, `z_norm`).
- `f` is `geometry_grid[b].permute(1, 2, 0)`.
- Current adapter loops over batch items and stacks results. This is correct
  but not the most efficient possible implementation.

## Verified Locally

Python used for verification:

```bash
/home/vipuser/miniconda3/bin/python
```

Tests:

```bash
/home/vipuser/miniconda3/bin/python -m unittest discover -s tests -v
```

Result:

```text
Ran 13 tests in 0.577s
OK
```

Official backend forward smoke after installing `neuraloperator==2.0.0`:

```text
neuralop
{'u_r': (1, 4, 1), 'u_z': (1, 4, 1), 'sigma_vm': (1, 4, 1)}
```

Fallback real-data smoke train:

```bash
/home/vipuser/miniconda3/bin/python scripts/train_fnogno_field_smoke.py \
  --epochs 1 \
  --batch-size 1 \
  --train-nq 64 \
  --eval-nq 64 \
  --backend fallback \
  --hidden-channels 8 \
  --encoder-layers 2 \
  --decoder-hidden-dim 16 \
  --split-dir GE90HPTSTG1_1000/data/splits/fnogno_field_smoke_test \
  --run-dir runs/fnogno_field_smoke_test \
  --device cpu
```

Observed output:

```text
train_size: 792
val_size: 198
resolved_backend: fallback
```

Eval CLI smoke also worked:

```bash
/home/vipuser/miniconda3/bin/python scripts/eval_fnogno_field.py \
  --checkpoint runs/fnogno_field_smoke_test/best_model.pt \
  --normalizer runs/fnogno_field_smoke_test/field_normalizer.json \
  --output-json runs/fnogno_field_smoke_test/metrics_eval.json \
  --batch-size 1 \
  --eval-nq 64 \
  --device cpu
```

## Recommended Next GPU Experiment

Goal: verify full official FNOGNO trainability and loss trend over 20 epochs.

Start conservative:

```bash
/home/vipuser/miniconda3/bin/python scripts/train_fnogno_field_smoke.py \
  --backend neuralop \
  --epochs 20 \
  --batch-size 1 \
  --train-nq 1024 \
  --eval-nq 2048 \
  --device cuda \
  --run-dir runs/fnogno_field_neuralop_20ep \
  --split-dir GE90HPTSTG1_1000/data/splits/fnogno_field_smoke
```

If GPU memory is fine, try:

```text
train_nq=2048
eval_nq=4096
batch_size=2
```

Watch:

- `train_history.csv`
- `train_loss`
- `val_loss`
- `val_weighted_rel_l2_u_r`
- `val_weighted_rel_l2_u_z`
- `val_weighted_rel_l2_sigma_vm`
- epoch wall time
- GPU memory
- NaN/inf loss

## Known Limitations

- Official backend adapter is currently batch-looped, not fully batched GNO.
- Query sampling is uniform random FEM-node sampling only.
- No hotspot/boundary oversampling yet.
- Field metrics are first-pass engineering metrics. `hotspot_topk_recall_sigma_vm`
  and `hotspot_location_error` are implemented simply, not finalized.
- Count metrics are aggregated as sums in evaluator; rates are recomputed from
  total counts.
- 20 epochs should be treated as trainability validation, not final accuracy.

## Good Next Changes

1. Run official `backend=neuralop` 1 epoch on GPU and record epoch time/memory.
2. If stable, run 20 epochs.
3. Compare `backend=neuralop` vs `backend=fallback` on the same split and query
   count.
4. Tune `gno_radius`, `fno_hidden_channels`, `fno_n_modes`, and query count.
5. Add hotspot/boundary oversampling once baseline loss reliably decreases.
