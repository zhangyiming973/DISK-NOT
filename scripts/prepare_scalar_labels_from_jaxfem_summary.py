#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


LABEL_FIELDS = [
    "sample_id",
    "template_id",
    "generator_type",
    "status",
    "mass",
    "max_vm",
    "max_u",
    "min_safety_margin",
    "mesh_nodes",
    "mesh_elements",
    "solve_time_sec",
]

FAILURE_FIELDS = [
    "sample_id",
    "template_id",
    "generator_type",
    "status",
    "failure_stage",
    "failure_reason",
    "mesh_nodes",
    "mesh_elements",
]


def _read_csv_by_sample(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "sample_id" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: expected sample_id column")
        return {row["sample_id"]: row for row in reader}


def _sample_from_summary_row(row: dict[str, str]) -> str:
    sample = row.get("sample") or row.get("sample_id")
    if not sample:
        raise ValueError("summary row is missing sample/sample_id")
    return sample


def _float_or_blank(value: str | None, scale: float = 1.0) -> str:
    if value in (None, ""):
        return ""
    return repr(float(value) * scale)


def _int_or_blank(value: str | None) -> str:
    if value in (None, ""):
        return ""
    return str(int(float(value)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert one JAX-FEM summary_batch.csv into scalar_labels.csv/scalar_failures.csv"
    )
    parser.add_argument("--summary-csv", required=True, help="One JAX-FEM summary_batch.csv")
    parser.add_argument(
        "--meridian-index-csv",
        default="GE90HPTSTG1_1000/data/processed/meridian_index.csv",
        help="Index CSV containing mass_kg per sample",
    )
    parser.add_argument("--out-dir", default="GE90HPTSTG1_1000/data/fe_scalar")
    parser.add_argument("--template-id", default="GE90HPTSTG1")
    parser.add_argument("--generator-type", default="parametric_lhs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary_csv)
    index_path = Path(args.meridian_index_csv)
    if not summary_path.exists():
        raise FileNotFoundError(f"summary CSV not found: {summary_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"meridian index CSV not found: {index_path}")

    index_by_sample = _read_csv_by_sample(index_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "scalar_labels.csv"
    failures_path = out_dir / "scalar_failures.csv"

    labels: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"sample", "returncode"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{summary_path}: missing required columns {sorted(missing)}")
        for row in reader:
            sample_id = _sample_from_summary_row(row)
            index_row = index_by_sample.get(sample_id, {})
            returncode = int(float(row.get("returncode") or 1))
            if returncode == 0:
                if sample_id not in index_by_sample:
                    raise ValueError(f"{index_path}: missing mass row for {sample_id}")
                labels.append(
                    {
                        "sample_id": sample_id,
                        "template_id": args.template_id,
                        "generator_type": args.generator_type,
                        "status": "ok",
                        "mass": _float_or_blank(index_row.get("mass_kg"), 1.0),
                        "max_vm": _float_or_blank(row.get("max_vm_MPa"), 1.0e6),
                        "max_u": _float_or_blank(row.get("max_u_mm"), 1.0e-3),
                        "min_safety_margin": _float_or_blank(row.get("min_yield_margin"), 1.0),
                        "mesh_nodes": _int_or_blank(row.get("nodes")),
                        "mesh_elements": _int_or_blank(row.get("cells")),
                        "solve_time_sec": _float_or_blank(row.get("solve_s") or row.get("internal_total_s"), 1.0),
                    }
                )
            else:
                failures.append(
                    {
                        "sample_id": sample_id,
                        "template_id": args.template_id,
                        "generator_type": args.generator_type,
                        "status": "failed",
                        "failure_stage": "jaxfem",
                        "failure_reason": row.get("stderr") or f"returncode={returncode}",
                        "mesh_nodes": _int_or_blank(row.get("nodes")),
                        "mesh_elements": _int_or_blank(row.get("cells")),
                    }
                )

    with labels_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        writer.writerows(labels)
    with failures_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FAILURE_FIELDS)
        writer.writeheader()
        writer.writerows(failures)
    print(f"wrote {len(labels)} ok labels to {labels_path}")
    print(f"wrote {len(failures)} failures to {failures_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise

