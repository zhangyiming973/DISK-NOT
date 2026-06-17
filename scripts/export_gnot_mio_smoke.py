from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from disk_not.data.field_dataset import FieldDiskDataset
from disk_not.data.field_normalizer import fit_field_normalizer, load_field_normalizer
from disk_not.gnot.export_mio import GNOTMIOConfig, export_gnot_mio_dataset

DEFAULT_FEM_ROOT = "GE90HPTSTG1_1000/data/not_fem/ge90_pdf_axisym_boremean_all_geometry_jobs20"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a small disk field dataset in official GNOT MIO-style format")
    parser.add_argument("--dataset-root", default=DEFAULT_FEM_ROOT)
    parser.add_argument("--output-dir", default="runs/gnot_mio_smoke")
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--geometry-tokens", type=int, default=1024)
    parser.add_argument("--query-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--normalizer-json", default=None)
    parser.add_argument("--fit-normalizer-max-points", type=int, default=8192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)
    geometry_dir = root / "geometry_npz"
    field_dir = root / "fe_field"
    manifest_csv = root / "manifest.csv"
    condition_csv = root / "conditions" / "conditions.csv"

    base = FieldDiskDataset(
        geometry_dir=geometry_dir,
        field_dir=field_dir,
        manifest_csv=manifest_csv,
        condition_specs_path=condition_csv,
        query_count=None,
        random_query_sampling=False,
    )
    if args.normalizer_json:
        normalizer = load_field_normalizer(args.normalizer_json)
    else:
        fit_indices = range(min(int(args.max_samples), len(base))) if args.max_samples is not None else None
        normalizer = fit_field_normalizer(base, indices=fit_indices, max_points_per_sample=args.fit_normalizer_max_points)

    dataset = FieldDiskDataset(
        geometry_dir=geometry_dir,
        field_dir=field_dir,
        manifest_csv=manifest_csv,
        condition_specs_path=condition_csv,
        normalizer=normalizer,
        query_count=None,
        random_query_sampling=False,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    normalizer.save(output_dir / "normalizer.json")
    config = GNOTMIOConfig(
        geometry_tokens=args.geometry_tokens,
        query_tokens=args.query_tokens,
        seed=args.seed,
    )
    report = export_gnot_mio_dataset(dataset, output_dir, config, max_samples=args.max_samples)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
