# Scalar NOT minimal loop

This project now contains a minimal scalar NOT baseline for axisymmetric disk
meridian samples.

## Data contract

The preferred geometry NPZ keys are:

```text
sample_id
template_id optional
generator_type optional
sdf                 float32[H,W]
solid_mask          uint8[H,W]
fixed_mask          uint8[H,W] optional
forbidden_mask      uint8[H,W] optional
design_mask         uint8[H,W] optional
grid_rz             float32[H,W,2], SI meters
params_vec          float32[Cp] optional
```

The existing GE90 files are also supported:

```text
sdf2d_norm
semantic_mask
r_grid, z_grid      mm, converted to m
```

Missing `fixed_mask` and `forbidden_mask` are left as empty zero masks.
Missing `design_mask` defaults to `solid_mask`, so the whole resolved solid
geometry is designable at the current stage. If future data includes explicit
no-design regions, write `design_mask` into the NPZ and it will be used as-is.

The scalar label CSV is:

```text
sample_id,template_id,generator_type,status,mass,max_vm,max_u,min_safety_margin,mesh_nodes,mesh_elements,solve_time_sec
```

Training uses only `status == ok`. Failed FEM rows belong in
`scalar_failures.csv` and should be preserved for later gate/data governance.

All training labels and conditions are SI:

```text
mass: kg
max_vm: Pa
max_u: m
E: Pa
rho: kg/m^3
omega: rad/s
sigma_allow: Pa
u_allow: m
```

## Tensor shapes

For scalar training:

```text
base geometry channels: [7,H,W]
  sdf
  solid_mask
  fixed_mask
  forbidden_mask
  design_mask
  normalized_r_grid
  normalized_z_grid

condition vector: [6]
  omega, E, nu, rho, sigma_allow, u_allow

geometry_grid: [13,H,W]
  base geometry + 6 broadcast normalized condition channels

model call:
  pred = model(geometry_grid=[B,13,H,W], condition=[B,6], query_points=None)

scalar target: [B,3]
  log_mass
  max_vm_norm = max_vm / sigma_allow
  max_u_norm = max_u / u_allow
```

## Commands

Convert one JAX-FEM batch summary into standard scalar labels:

```bash
/home/vipuser/miniconda3/bin/python scripts/prepare_scalar_labels_from_jaxfem_summary.py \
  --summary-csv /home/vipuser/sdfdata/data/results/ge90_pdf_axisym_workflow_021_040_boremean_jobs10/summary_batch.csv \
  --meridian-index-csv GE90HPTSTG1_1000/data/processed/meridian_index.csv \
  --out-dir GE90HPTSTG1_1000/data/fe_scalar
```

Run smoke training:

```bash
/home/vipuser/miniconda3/bin/python scripts/train_not_scalar_smoke.py \
  --geometry-dir GE90HPTSTG1_1000/data/processed/meridian_samples \
  --labels-csv GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv \
  --condition-specs GE90HPTSTG1_1000/data/processed/condition_specs.jsonl \
  --split-dir GE90HPTSTG1_1000/data/splits/not_scalar_smoke \
  --run-dir runs/not_scalar_smoke \
  --epochs 20 \
  --batch-size 16
```

Evaluate a checkpoint:

```bash
/home/vipuser/miniconda3/bin/python scripts/eval_not_scalar.py \
  --checkpoint runs/not_scalar_smoke/best_model.pt \
  --normalizer runs/not_scalar_smoke/normalizer.json
```

Run tests:

```bash
/home/vipuser/miniconda3/bin/python -m unittest discover -s tests -v
```

## Importable API

```python
from disk_not.api.scalar_not_predictor import load_scalar_predictor

predictor = load_scalar_predictor(
    checkpoint_path="runs/not_scalar_smoke/best_model.pt",
    normalizer_path="runs/not_scalar_smoke/normalizer.json",
    device="cpu",
)

pred = predictor.predict(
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

## Field NOT path

The scalar model already uses a unified operator-style signature:

```python
model(geometry_grid, condition, query_points=None, query_mask=None)
```

A later field model can keep the same dataset/normalizer/evaluator boundary and
replace only the model branch with an FNOGNO-style encoder/query decoder:

```text
geometry_grid + condition
-> CNN/FNO latent grid
-> bilinear sample at query_points
-> MLP decoder
-> u_r, u_z, sigma_vm
```

GINO/GNOT/FNOGNO should be introduced after this scalar baseline is stable.
