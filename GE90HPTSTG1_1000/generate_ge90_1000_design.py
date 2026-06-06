import argparse
import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent

DESIGN_FIELDS = [
    "id",
    "angle_web_deg",
    "r_bore_mm",
    "r_bore2_mm",
    "r_outer2_mm",
    "r_trans_bore_web_mm",
    "z_min",
]

PARAM_TABLE_FIELDS = [
    "row_id",
    "id",
    "pdf_path",
    "disk_type",
    "material_id",
    "speed_rpm",
    "temperature_c",
    "r_bore_mm",
    "r_outer_mm",
    "z_bore_mm",
    "z_rim_mm",
    "z_width_mm",
    "angle_web_deg",
    "r_bore2_mm",
    "r_outer2_mm",
    "r_trans_bore_web_mm",
    "z_min",
    "hub_r_end_mm",
    "web_r_start_mm",
    "web_r_end_mm",
    "rim_r_start_mm",
]

DEFAULTS = {
    "disk_type": "HPT",
    "material_id": "Inco718",
    "speed_rpm": 11292.0,
    "temperature_c": 650.0,
    "r_bore_mm": 87.5,
    "r_outer_mm": 356.0,
    "z_bore_mm": 48.15,
    "z_rim_mm": 14.0,
}

PARAMETER_RANGES = [
    ("angle_web_deg", 2.8, 4.0),
    # Base r_bore is 87.5 mm. The 1000-sample set allows +/-10% sampling.
    ("r_bore_mm", 78.75, 96.25),
    ("r_bore2_mm", 120.0, 130.0),
    ("r_outer2_mm", 320.0, 335.0),
    ("r_trans_bore_web_mm", 80.0, 100.0),
    ("z_min", 7.0, 10.0),
]


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as csvfile:
        return list(csv.DictReader(csvfile))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_value(value):
    return "{:.6g}".format(float(value))


def latin_hypercube_samples(count, seed):
    rng = random.Random(seed)
    columns = []

    for _, low, high in PARAMETER_RANGES:
        fractions = [(i + 0.5) / float(count) for i in range(count)]
        rng.shuffle(fractions)
        columns.append([low + fraction * (high - low) for fraction in fractions])

    rows = []
    for i in range(count):
        row = {}
        for (name, _, _), values in zip(PARAMETER_RANGES, columns):
            row[name] = format_value(values[i])
        rows.append(row)
    return rows


def build_design_rows(existing_rows, total_count, seed):
    if len(existing_rows) > total_count:
        raise ValueError("existing row count exceeds requested total count")

    out = []
    for i, row in enumerate(existing_rows, start=1):
        sample_id = row.get("id") or "sample_{:03d}".format(i)
        preserved = {"id": sample_id}
        for key in DESIGN_FIELDS[1:]:
            if key == "r_bore_mm":
                preserved[key] = format_value(row.get(key) or DEFAULTS["r_bore_mm"])
            else:
                preserved[key] = format_value(row[key])
        out.append(preserved)

    extra_count = total_count - len(out)
    for offset, row in enumerate(latin_hypercube_samples(extra_count, seed), start=len(out) + 1):
        row["id"] = "sample_{:03d}".format(offset)
        out.append({key: row[key] for key in DESIGN_FIELDS})

    return out


def row_number_from_id(sample_id, fallback):
    suffix = "".join(ch for ch in str(sample_id) if ch.isdigit())
    return int(suffix) if suffix else fallback


def build_param_table_rows(design_rows):
    pdf_dir = ROOT / "data" / "raw" / "pdf"
    rows = []
    for i, row in enumerate(design_rows, start=1):
        sample_id = row["id"]
        row_id = row_number_from_id(sample_id, i)
        r_bore_mm = float(row["r_bore_mm"])
        r_bore2_mm = float(row["r_bore2_mm"])
        r_outer2_mm = float(row["r_outer2_mm"])
        z_bore_mm = DEFAULTS["z_bore_mm"]

        rows.append(
            {
                "row_id": row_id,
                "id": sample_id,
                "pdf_path": str(pdf_dir / "{}.pdf".format(sample_id)),
                "disk_type": DEFAULTS["disk_type"],
                "material_id": DEFAULTS["material_id"],
                "speed_rpm": DEFAULTS["speed_rpm"],
                "temperature_c": DEFAULTS["temperature_c"],
                "r_bore_mm": r_bore_mm,
                "r_outer_mm": DEFAULTS["r_outer_mm"],
                "z_bore_mm": z_bore_mm,
                "z_rim_mm": DEFAULTS["z_rim_mm"],
                "z_width_mm": 2.0 * z_bore_mm,
                "angle_web_deg": float(row["angle_web_deg"]),
                "r_bore2_mm": r_bore2_mm,
                "r_outer2_mm": r_outer2_mm,
                "r_trans_bore_web_mm": float(row["r_trans_bore_web_mm"]),
                "z_min": float(row["z_min"]),
                "hub_r_end_mm": r_bore2_mm,
                "web_r_start_mm": r_bore2_mm,
                "web_r_end_mm": r_outer2_mm,
                "rim_r_start_mm": r_outer2_mm,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing", default=str(WORKSPACE_ROOT / "design_150.csv"))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260606)
    args = parser.parse_args()

    if args.count <= 0:
        raise ValueError("--count must be positive")

    existing_rows = read_csv(Path(args.existing))
    design_rows = build_design_rows(existing_rows, args.count, args.seed)
    param_rows = build_param_table_rows(design_rows)

    write_csv(ROOT / "design_1000.csv", design_rows, DESIGN_FIELDS)
    write_csv(ROOT / "data" / "raw" / "param_table.csv", param_rows, PARAM_TABLE_FIELDS)
    print("Wrote {} design rows and {} parameter rows under {}".format(len(design_rows), len(param_rows), ROOT))


if __name__ == "__main__":
    main()
