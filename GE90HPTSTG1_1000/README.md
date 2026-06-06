# GE90HPTSTG1 1000-sample design

This folder expands the original GE90 150-sample design to 1000 samples.

- `design_1000.csv`: NX design input with 1000 rows.
- `data/raw/param_table.csv`: downstream parameter table aligned with `design_1000.csv`.
- `nx_ge90_1000_batch_update_export_pdf.py`: NX batch script that updates expressions and exports PDFs to `data/raw/pdf`.
- `configs/dataset.yaml`: dataset paths for this 1000-sample set.
- `generate_ge90_1000_design.py`: deterministic generator used to build the CSV files.
- `build_condition_specs.py`, `build_sdf_samples.py`, `run_quality_report.py`: local wrappers for the existing processing pipeline using this folder's config.

Sampling policy:

- `sample_001` through `sample_150` preserve the original five GE90 design parameters from `D:\sdfdata\design_150.csv`.
- `sample_151` through `sample_1000` are deterministic Latin-hypercube samples.
- `r_bore_mm` is added as a sampled parameter. Existing samples keep the template value `87.5`; added samples use `87.5 mm +/- 10%`, i.e. `78.75` to `96.25`.
- Other ranges match the original GE90 generator: `angle_web_deg` 2.8-4.0, `r_bore2_mm` 120-130, `r_outer2_mm` 320-335, `r_trans_bore_web_mm` 80-100, `z_min` 7-10.

Typical workflow:

1. Run `nx_ge90_1000_batch_update_export_pdf.py` inside NX to export the 1000 PDFs.
2. Run `python build_condition_specs.py`.
3. Run `python build_sdf_samples.py`.
4. Run `python run_quality_report.py`.
