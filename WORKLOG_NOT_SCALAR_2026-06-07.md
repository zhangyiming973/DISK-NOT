# Work Log: Scalar NOT Minimal Loop

Date: 2026-06-07

Project root used for this task:

```text
/home/vipuser/NOTtest
```

Related upstream FEM/data workspace inspected:

```text
/home/vipuser/sdfdata
```

## Goal

Build the first minimal closed loop for:

```text
disk meridian geometry + condition
-> scalar dataset
-> normalizer
-> scalar NOT baseline
-> train/val smoke
-> metrics/report
-> importable predictor API
```

The target outputs are:

```text
log_mass
max_vm_norm = max_vm / sigma_allow
max_u_norm = max_u / u_allow
```

This work intentionally does not implement GINO/GNOT/FNOGNO yet. The baseline is
a stable CNN encoder plus MLP scalar head, with the model call signature kept
compatible with later operator-learning backbones.

## Existing Repository/Data Inspection

`NOTtest` was not a git repository at the beginning of this log. The actual
sample project under it is:

```text
GE90HPTSTG1_1000/
```

Important files/directories found:

```text
GE90HPTSTG1_1000/README.md
GE90HPTSTG1_1000/configs/dataset.yaml
GE90HPTSTG1_1000/data/processed/condition_specs.jsonl
GE90HPTSTG1_1000/data/processed/meridian_index.csv
GE90HPTSTG1_1000/data/processed/meridian_samples/*.npz
GE90HPTSTG1_1000/scripts/
```

The current sample data contains:

```text
1000 PDF files
1000 rows in meridian_index.csv
990 processed meridian NPZ files
```

Missing processed NPZ samples observed earlier:

```text
sample_101
sample_499
sample_521
sample_683
sample_774
sample_817
sample_825
sample_865
sample_884
sample_929
```

Existing GE90 NPZ schema observed:

```text
sample_id
condition_id
csv_row_id
source_pdf_path
raw_contour_points
pdf_contour_points
sdf2d_mm
sdf2d_norm
semantic_mask
r_grid
z_grid
engineering_curves_json
physics_summary_json
physics_points_json
quality_report_json
provenance_json
```

`sdfdata` contains JAX-FEM components and batch results:

```text
sdfdata/scripts/jaxfem_axisym_spin_minimal.py
sdfdata/scripts/jaxfem_axisym_thermo_mech_oneway.py
sdfdata/scripts/ge90_axisym_pdf_workflow.py
sdfdata/scripts/run_ge90_pdf_batch.py
sdfdata/docs/ge90_axisym_pdf_workflow.md
```

The JAX-FEM summary used for this smoke label set:

```text
/home/vipuser/sdfdata/data/results/ge90_pdf_axisym_workflow_021_040_boremean_jobs10/summary_batch.csv
```

## Data Contract Implemented

Preferred geometry NPZ contract:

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

Compatibility with existing GE90 legacy NPZ:

```text
sdf2d_norm -> sdf
semantic_mask > 0 -> solid_mask
r_grid/z_grid in mm -> grid_rz in m
```

Current corrected mask-default decision:

```text
fixed_mask and forbidden_mask are left empty when absent.
design_mask defaults to the resolved solid_mask when absent.
If a design_mask key is present, it is used as-is.
```

Condition contract:

```text
omega
E
nu
rho
sigma_allow
u_allow
```

Supported legacy aliases include:

```text
speed_rpm -> omega
omega_rad_s -> omega
density_kg_per_mm3 -> rho kg/m^3
stress_limit_mpa -> sigma_allow Pa
E_MPa -> E Pa
u_allow_mm -> u_allow m
```

All training quantities are converted to SI:

```text
length: m
stress: Pa
density: kg/m^3
omega: rad/s
mass: kg
max_u: m
```

## Scalar Label Files Created

Created from one JAX-FEM summary CSV:

```text
GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv
GE90HPTSTG1_1000/data/fe_scalar/scalar_failures.csv
```

The label CSV has the requested schema:

```text
sample_id,template_id,generator_type,status,mass,max_vm,max_u,min_safety_margin,mesh_nodes,mesh_elements,solve_time_sec
```

The failure CSV has the requested schema:

```text
sample_id,template_id,generator_type,status,failure_stage,failure_reason,mesh_nodes,mesh_elements
```

Current generated label count:

```text
20 ok labels
0 failures
```

The 20 rows are only enough for smoke validation. They are not evidence of
useful surrogate accuracy.

## Model and Tensor Shapes

Base geometry channels:

```text
[7,H,W]
0 sdf
1 solid_mask
2 fixed_mask
3 forbidden_mask
4 design_mask
5 normalized_r_grid
6 normalized_z_grid
```

Condition vector:

```text
[6]
omega, E, nu, rho, sigma_allow, u_allow
```

Final model input:

```text
geometry_grid: [B,13,H,W]
condition:     [B,6]
```

The last six `geometry_grid` channels are broadcast normalized condition
channels. The condition vector is also passed separately to preserve a stable
operator-model interface.

Scalar target:

```text
[B,3]
log_mass
max_vm_norm
max_u_norm
```

Model output:

```python
{
    "log_mass": Tensor[B, 1],
    "max_vm_norm": Tensor[B, 1],
    "max_u_norm": Tensor[B, 1],
}
```

Unified call signature:

```python
model(
    geometry_grid=geometry_grid,
    condition=condition,
    query_points=None,
    query_mask=None,
)
```

## Code Added

Package:

```text
src/disk_not/
```

Core data modules:

```text
src/disk_not/data/conditions.py
src/disk_not/data/geometry_dataset.py
src/disk_not/data/scalar_dataset.py
src/disk_not/data/normalizer.py
src/disk_not/data/split_builder.py
```

Model/loss/metrics:

```text
src/disk_not/models/not_interface.py
src/disk_not/models/scalar_cnn.py
src/disk_not/losses/scalar_loss.py
src/disk_not/eval/scalar_metrics.py
```

Training/API:

```text
src/disk_not/train/train_scalar_not.py
src/disk_not/api/scalar_not_predictor.py
```

Scripts:

```text
scripts/prepare_scalar_labels_from_jaxfem_summary.py
scripts/train_not_scalar_smoke.py
scripts/eval_not_scalar.py
```

Tests:

```text
tests/test_geometry_schema.py
tests/test_scalar_pipeline.py
```

Project metadata/documentation:

```text
pyproject.toml
requirements.txt
docs/scalar_not_minimal_loop.md
.gitignore
WORKLOG_NOT_SCALAR_2026-06-07.md
```

## Normalizer

The normalizer is saved as JSON:

```text
runs/not_scalar_smoke/normalizer.json
```

It stores:

```text
sdf_mean
sdf_std
condition_mean
condition_std
condition_keys
condition_defaults
```

Training and validation both reuse the train-fitted normalizer. Predictor API
also consumes the same normalizer.

## Metrics Implemented

Scalar metrics:

```text
mass_relative_mae
max_vm_relative_mae
max_u_relative_mae
mass_spearman
max_vm_spearman
max_u_spearman
false_safe_count
unsafe_count
false_safe_rate
```

False-safe definition:

```text
true max_vm_norm > 1 and predicted max_vm_norm <= 1
```

## Smoke Training Run

Command used:

```bash
/home/vipuser/miniconda3/bin/python scripts/train_not_scalar_smoke.py \
  --geometry-dir GE90HPTSTG1_1000/data/processed/meridian_samples \
  --labels-csv GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv \
  --condition-specs GE90HPTSTG1_1000/data/processed/condition_specs.jsonl \
  --split-dir GE90HPTSTG1_1000/data/splits/not_scalar_smoke \
  --run-dir runs/not_scalar_smoke \
  --epochs 1 \
  --batch-size 4 \
  --hidden-channels 8 \
  --num-blocks 2 \
  --mlp-hidden-dim 32 \
  --device cpu
```

Run outputs:

```text
runs/not_scalar_smoke/config.json
runs/not_scalar_smoke/normalizer.json
runs/not_scalar_smoke/best_model.pt
runs/not_scalar_smoke/train_history.csv
runs/not_scalar_smoke/metrics_val.json
runs/not_scalar_smoke/metrics_eval.json
```

The checkpoint is treated as a run artifact and is ignored by git.

Smoke split:

```text
train_size: 16
val_size: 4
```

The 1-epoch metrics are only path-validation metrics and should not be used as
research conclusions.

## Evaluation Run

Command used:

```bash
/home/vipuser/miniconda3/bin/python scripts/eval_not_scalar.py \
  --geometry-dir GE90HPTSTG1_1000/data/processed/meridian_samples \
  --labels-csv GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv \
  --condition-specs GE90HPTSTG1_1000/data/processed/condition_specs.jsonl \
  --checkpoint runs/not_scalar_smoke/best_model.pt \
  --normalizer runs/not_scalar_smoke/normalizer.json \
  --batch-size 4 \
  --device cpu \
  --output-json runs/not_scalar_smoke/metrics_eval.json
```

Observed eval metrics:

```json
{
  "false_safe_count": 0.0,
  "false_safe_rate": 0.0,
  "loss": 7.795519638061523,
  "mass_relative_mae": 0.9902202486991882,
  "mass_spearman": 0.929270390980201,
  "max_u_relative_mae": 1.0849215984344482,
  "max_u_spearman": 0.07368421052631578,
  "max_vm_relative_mae": 0.8569343686103821,
  "max_vm_spearman": -0.26165413533834586,
  "unsafe_count": 0.0
}
```

Again, these are smoke metrics from 20 labels and 1 epoch.

## Tests Passed

Command:

```bash
/home/vipuser/miniconda3/bin/python -m unittest discover -s tests -v
```

Result:

```text
Ran 6 tests
OK
```

Tests cover:

```text
standard geometry schema
legacy GE90 NPZ schema
empty missing fixed/forbidden masks; missing design_mask follows solid_mask
dataset one-batch load
model forward output shape
one train step finite loss
false-safe metric
predictor API
```

Import check:

```bash
PYTHONPATH=src /home/vipuser/miniconda3/bin/python -c \
  "from disk_not.models.scalar_cnn import build_scalar_not; print(build_scalar_not().__class__.__name__)"
```

Result:

```text
ScalarCnnNot
```

## Importable Predictor API

Example:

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

## Clean Architecture Notes

The implementation is separated by responsibility:

```text
data contract and unit conversion: disk_not.data.conditions
geometry loading/adaptation:       disk_not.data.geometry_dataset
scalar dataset/targets:            disk_not.data.scalar_dataset
normalizer:                        disk_not.data.normalizer
model:                             disk_not.models.scalar_cnn
loss:                              disk_not.losses.scalar_loss
metrics:                           disk_not.eval.scalar_metrics
training loop:                     disk_not.train.train_scalar_not
external prediction API:           disk_not.api.scalar_not_predictor
CLI wrappers:                      scripts/
```

Core modules do not depend on CLI argument parsing or experiment directories.
Scripts call importable functions.

## Git Snapshot Policy

Because `GE90HPTSTG1_1000/data` is about 1.7GB, the git snapshot excludes large
raw/processed/report data and model checkpoints. It tracks the code, docs,
tests, small scalar label CSVs, split IDs, metrics, config, and normalizer.

Ignored by `.gitignore`:

```text
raw PDF data
processed NPZ data
reports/figures
__pycache__
checkpoint files (*.pt, *.pth, *.ckpt)
```

Tracked small metadata includes:

```text
GE90HPTSTG1_1000/data/fe_scalar/scalar_labels.csv
GE90HPTSTG1_1000/data/fe_scalar/scalar_failures.csv
GE90HPTSTG1_1000/data/splits/not_scalar_smoke/train_ids.txt
GE90HPTSTG1_1000/data/splits/not_scalar_smoke/val_ids.txt
runs/not_scalar_smoke/config.json
runs/not_scalar_smoke/metrics_eval.json
runs/not_scalar_smoke/metrics_val.json
runs/not_scalar_smoke/normalizer.json
runs/not_scalar_smoke/train_history.csv
```

## Next Steps

1. Generate more JAX-FEM scalar labels with one consistent workflow and append
   them to `fe_scalar/scalar_labels.csv`.
2. Train for a real number of epochs and use a proper validation split.
3. Add group split support when multiple templates are available.
4. Add field-label dataset once `u_r`, `u_z`, and `sigma_vm` labels are ready.
5. Replace scalar CNN only after the scalar closed loop is stable, using the
   existing `model(geometry_grid, condition, query_points, query_mask)` boundary.
6. For field NOT, use an FNOGNO-style path:

```text
regular grid geometry + condition
-> CNN/FNO latent grid
-> query point bilinear sample
-> MLP decoder
-> u_r, u_z, sigma_vm
```

## Follow-up: Full FEM Label Dataset Generated

Later in this same work stream, generated FEM labels for all currently
available GE90 processed geometry samples using the frozen `sdfdata`
axisymmetric PDF workflow.

Automation added in the related FEM workspace:

```text
/home/vipuser/sdfdata/scripts/build_not_fem_dataset.py
/home/vipuser/sdfdata/scripts/run_not_fem_remaining.py
```

The run used:

```text
/home/vipuser/sdfdata/scripts/ge90_axisym_pdf_workflow.py
bc_mode = bore_mean_ur0
jobs = 20
```

Execution notes:

```text
1000 PDF files were present.
990 processed geometry NPZ files were present.
10 PDF ids had no processed geometry NPZ and were skipped.
990 FEM labels were completed successfully.
0 FEM failures were recorded.
```

Skipped ids due to missing processed geometry NPZ:

```text
sample_101
sample_499
sample_521
sample_683
sample_774
sample_817
sample_825
sample_865
sample_884
sample_929
```

Final NOT FEM dataset:

```text
GE90HPTSTG1_1000/data/not_fem/ge90_pdf_axisym_boremean_all_geometry_jobs20
```

Validated contents:

```text
geometry_npz: 990
fe_field:    990
scalar rows: 990
failures:    0
manifest:    990 rows
```

The dataset contains:

```text
geometry_npz/*.npz
conditions/conditions.csv
fe_scalar/scalar_labels.csv
fe_scalar/scalar_failures.csv
fe_field/*.npz
manifest.csv
dataset_metadata.json
README.md
```

Units exported for NOT consumption:

```text
length: m
stress: Pa
mass: kg
density: kg/m^3
omega: rad/s
```

Field labels use FEM mesh nodes as query points:

```text
query_points [N,2] in meters
u_r, u_z in meters
sigma_vm in Pa
cells for triangle connectivity
```

Data policy:

```text
The generated raw FEM results are about 12 GB.
The exported NOT FEM dataset is about 7.3 GB.
Both are kept on disk but ignored by git, rather than committed to ordinary git.
```
