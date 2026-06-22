# DISK-NOT

Neural operator baselines for axisymmetric disk meridian geometries with
external finite-element labels. The repository contains the scalar NOT loop and
the field FNOGNO/FNOGNO-style loop for FEM node fields.

The repository keeps code, small metadata, smoke labels, split files, and compact
run metrics in Git. Large generated geometry, raw CAD/PDF output, full FEM
fields, and model checkpoints stay outside Git and are excluded by `.gitignore`.

## Repository Layout

```text
src/disk_not/                 Python package
scripts/                      CLI entry points for label prep, training, eval
tests/                        Unit tests for geometry/data/model API
configs/                      JSON configs for repeatable field training runs
docs/scalar_not_minimal_loop.md
docs/fnogno_disk_handoff_2026-06-11.md
docs/fnogno_t2t4_eval_handoff_2026-06-13.md
GE90HPTSTG1_1000/             GE90 1000-sample data pipeline scripts and metadata
runs/not_scalar_smoke/        Small tracked smoke-run metrics/config only
```

## External FEM Data Interface

The finite-element solver is external to this repository. Bring solver results
into DISK-NOT through CSV files, not by importing solver internals.

For scalar training, provide a JAX-FEM-style batch summary CSV with at least:

```text
sample,returncode,max_vm_MPa,max_u_mm,min_yield_margin,nodes,cells,solve_s
```

Then convert it into the project label contract:

```bash
python scripts/prepare_scalar_labels_from_jaxfem_summary.py \
  --summary-csv /path/to/summary_batch.csv \
  --meridian-index-csv GE90HPTSTG1_1000/data/processed/meridian_index.csv \
  --out-dir GE90HPTSTG1_1000/data/fe_scalar
```

The converter writes:

```text
GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv
GE90HPTSTG1_1000/data/fe_scalar/scalar_failures.csv
```

`scalar_labels.csv` is the training input and must contain:

```text
sample_id,template_id,generator_type,status,mass,max_vm,max_u,min_safety_margin,mesh_nodes,mesh_elements,solve_time_sec
```

Only rows with `status == ok` are used for training. Failed FEM rows are kept in
`scalar_failures.csv` for audit and dataset governance.

All label values are SI units after conversion:

```text
mass: kg
max_vm: Pa
max_u: m
```

Conditions are loaded separately from `condition_specs.jsonl` or defaults:

```text
rpm,E,nu,rho,sigma_allow,u_allow
```

The model consumes geometry NPZ files plus the condition vector:

Geometry masks follow the project NPZ contract: missing `fixed_mask` and
`forbidden_mask` are zero masks, while missing `design_mask` defaults to
`solid_mask` rather than the full image or an empty mask.

```python
from disk_not.api.scalar_not_predictor import load_scalar_predictor

predictor = load_scalar_predictor(
    checkpoint_path="runs/not_scalar_smoke/best_model.pt",
    normalizer_path="runs/not_scalar_smoke/normalizer.json",
    device="cpu",
)

prediction = predictor.predict(
    geometry_npz_path="GE90HPTSTG1_1000/data/processed/meridian_samples/sample_021.npz",
    condition={
        "rpm": 11292.0,
        "E": 158.0e9,
        "nu": 0.29,
        "rho": 8190.0,
        "sigma_allow": 1030.0e6,
        "u_allow": 2.0e-3,
    },
)
```

See `docs/scalar_not_minimal_loop.md` for the full tensor contract and commands.

## Field FNOGNO Quick Start

The field pipeline predicts FEM node fields:

```text
u_r, u_z, sigma_vm
```

The reusable model API is:

```python
pred = model(
    geometry_grid=geometry_grid,
    condition=condition,
    query_points=query_points,
    query_mask=query_mask,
)
```

Backends:

```text
backend=neuralop   official neuralop.models.FNOGNO adapter
backend=fallback   local CNN/query-decoder baseline for CPU smoke tests
backend=auto       try neuralop, then fallback
```

For reproducible experiments, pass the backend explicitly when loading a
predictor:

```python
from disk_not.api.field_not_predictor import load_field_predictor

predictor = load_field_predictor(
    checkpoint_path="runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/best_model.pt",
    normalizer_path="runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/field_normalizer.json",
    backend="neuralop",
    device="cuda",
)
```

If `backend="neuralop"` is requested and neuraloperator is unavailable, loading
raises instead of silently using fallback.

## Development

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

For CUDA machines, install the PyTorch build that matches the local CUDA driver
first, then install project dependencies. The field neuralop backend requires
`neuraloperator`; CPU smoke tests can use `backend=fallback`.

Run tests:

```bash
python -m unittest discover -s tests -v
```

Train the scalar smoke model:

```bash
python scripts/train_not_scalar_smoke.py \
  --geometry-dir GE90HPTSTG1_1000/data/processed/meridian_samples \
  --labels-csv GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv \
  --condition-specs GE90HPTSTG1_1000/data/processed/condition_specs.jsonl \
  --split-dir GE90HPTSTG1_1000/data/splits/not_scalar_smoke \
  --run-dir runs/not_scalar_smoke \
  --epochs 20 \
  --batch-size 16
```

Run the field fallback smoke path:

```bash
python scripts/train_fnogno_field_smoke.py \
  --epochs 1 \
  --batch-size 1 \
  --train-nq 64 \
  --eval-nq 64 \
  --backend fallback \
  --hidden-channels 8 \
  --encoder-layers 2 \
  --decoder-hidden-dim 16 \
  --run-dir runs/fnogno_field_smoke_test \
  --device cpu
```

The same smoke run can be launched from JSON:

```bash
python scripts/train_fnogno_field_smoke.py --config configs/fnogno_field_smoke.json
```

Run the T2 long-training configuration from the handoff:

```bash
python scripts/train_fnogno_field_smoke.py --config configs/fnogno_t2_long_20ep.json
```

T2 means `loss_weight_sigma_vm=3.0` and `loss_weight_hotspot=0.25`. In the
T0-T4 handoff it was the best 8-epoch candidate on primary sigma/hotspot
metrics, but those records are experiment logs, not final generalization claims.

Evaluate a field checkpoint:

```bash
python scripts/eval_fnogno_field.py \
  --checkpoint runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/best_model.pt \
  --normalizer runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/field_normalizer.json \
  --backend neuralop \
  --batch-size 1 \
  --eval-nq 2048 \
  --device cuda \
  --output-json runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/metrics_eval.json
```

Run the lightweight UQ dry-run:

```bash
python scripts/eval_fnogno_field_uq.py \
  --toy-fixture \
  --output-json runs/fnogno_field_uq/metrics_uq.json \
  --output-csv runs/fnogno_field_uq/active_learning.csv
```

The UQ layer computes ensemble disagreement, conformal upper residuals,
mean-vs-UQ safety gates, condition OOD score, and active-learning selection
fields. It does not change model training.

## Git Boundary

Before pushing, verify the tracked set with:

```bash
git status --short
git ls-files
```

Do not force-add files under:

```text
GE90HPTSTG1_1000/data/raw/
GE90HPTSTG1_1000/data/processed/
GE90HPTSTG1_1000/data/results/
GE90HPTSTG1_1000/data/not_fem/
runs/*/*.pt
```

Do not commit large `runs/` directories, checkpoints, or generated FEM data.
