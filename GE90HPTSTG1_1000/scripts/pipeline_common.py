import argparse
import csv
import json
import math
import os
import random
import re
import traceback
import zlib
from collections import defaultdict, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import yaml
from matplotlib.path import Path as MplPath
from scipy import ndimage
from skimage import measure


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "dataset.yaml"
FIELD_MAPPING_PATH = ROOT / "configs" / "field_mapping.yaml"


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config():
    cfg = load_yaml(CONFIG_PATH)
    cfg["_root"] = str(ROOT)
    return cfg


def as_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def ensure_dirs(cfg):
    paths = [
        as_path(cfg["raw_pdf_dir"]),
        as_path(cfg["condition_specs_path"]).parent,
        as_path(cfg["meridian_samples_dir"]),
        as_path(cfg["reports_dir"]),
        as_path(cfg["reports_dir"]) / "figures" / "pdf_contour_overlay",
        as_path(cfg["reports_dir"]) / "figures" / "rz_contour",
        as_path(cfg["reports_dir"]) / "figures" / "sdf_preview",
        as_path(cfg["reports_dir"]) / "figures" / "sdf_zero_overlay",
        as_path(cfg["reports_dir"]) / "figures" / "semantic_mask_preview",
        as_path(cfg["reports_dir"]) / "figures" / "curves",
    ]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def read_template_params(xlsx_path):
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.worksheets[0]
    params = {}
    for name, value in ws.iter_rows(values_only=True):
        if name is None:
            continue
        params[str(name).strip()] = value
    return params


def read_csv_rows(csv_path):
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_float(value, default=None):
    if value is None or value == "":
        return default
    try:
        return float(value)
    except Exception:
        return default


def row_number_from_id(sample_name, fallback):
    match = re.search(r"(\d+)$", str(sample_name))
    if match:
        return int(match.group(1))
    return fallback


def build_param_table(design_csv, template_xlsx, output_csv, cfg=None):
    cfg = cfg or load_config()
    defaults = cfg["defaults"]
    raw_pdf_dir = as_path(cfg["raw_pdf_dir"])
    template = read_template_params(template_xlsx)
    rows = read_csv_rows(design_csv)
    out_rows = []

    for i, row in enumerate(rows, start=1):
        sample_name = row.get("id") or "sample_{:03d}".format(i)
        row_id = row_number_from_id(sample_name, i)
        merged = dict(template)
        for key, value in row.items():
            if key:
                merged[key] = value

        r_bore_mm = to_float(merged.get("r_bore_mm"), defaults["r_bore_mm"])
        r_outer_mm = to_float(merged.get("r_outer_mm"), defaults["r_outer_mm"])
        z_bore_mm = to_float(merged.get("z_bore_mm"), defaults["z_bore_mm"])
        z_rim_mm = to_float(merged.get("z_rim_mm"), defaults["z_rim_mm"])
        hub_r_end_mm = to_float(merged.get("r_bore2_mm"), r_bore_mm)
        rim_r_start_mm = to_float(merged.get("r_outer2_mm"), r_outer_mm)

        out = {
            "row_id": row_id,
            "id": sample_name,
            "pdf_path": str(raw_pdf_dir / "{}.pdf".format(sample_name)),
            "disk_type": defaults["disk_type"],
            "material_id": defaults["material_id"],
            "speed_rpm": defaults["speed_rpm"],
            "temperature_c": defaults["temperature_c"],
            "r_bore_mm": r_bore_mm,
            "r_outer_mm": r_outer_mm,
            "z_bore_mm": z_bore_mm,
            "z_rim_mm": z_rim_mm,
            "z_width_mm": 2.0 * z_bore_mm,
            "hub_r_end_mm": hub_r_end_mm,
            "web_r_start_mm": hub_r_end_mm,
            "web_r_end_mm": rim_r_start_mm,
            "rim_r_start_mm": rim_r_start_mm,
        }
        for key in [
            "angle_web_deg",
            "r_bore2_mm",
            "r_outer2_mm",
            "r_trans_bore_web_mm",
            "z_min",
        ]:
            out[key] = to_float(merged.get(key), None)
        out_rows.append(out)

    fieldnames = [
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
    write_csv_rows(output_csv, out_rows, fieldnames)
    return out_rows


def semantic_regions_from_row(row):
    r_bore = to_float(row["r_bore_mm"])
    r_outer = to_float(row["r_outer_mm"])
    hub_end = to_float(row.get("hub_r_end_mm"), r_bore)
    web_start = to_float(row.get("web_r_start_mm"), hub_end)
    web_end = to_float(row.get("web_r_end_mm"), web_start)
    rim_start = to_float(row.get("rim_r_start_mm"), web_end)
    return [
        {"id": 1, "name": "hub", "r_range_mm": [r_bore, hub_end]},
        {"id": 2, "name": "hub_web_transition", "r_range_mm": [hub_end, web_start]},
        {"id": 3, "name": "web", "r_range_mm": [web_start, web_end]},
        {"id": 4, "name": "web_rim_transition", "r_range_mm": [web_end, rim_start]},
        {"id": 5, "name": "rim", "r_range_mm": [rim_start, r_outer]},
    ]


def make_condition_spec(row, cfg):
    defaults = cfg["defaults"]
    row_id = int(to_float(row.get("row_id"), 0))
    sample_id = str(row.get("id") or "sample_{:03d}".format(row_id))
    material_id = row.get("material_id") or defaults["material_id"]
    speed_rpm = to_float(row.get("speed_rpm"), defaults["speed_rpm"])
    temperature_c = to_float(row.get("temperature_c"), defaults["temperature_c"])
    r_bore = to_float(row.get("r_bore_mm"), defaults["r_bore_mm"])
    r_outer = to_float(row.get("r_outer_mm"), defaults["r_outer_mm"])
    omega = None if speed_rpm is None else 2.0 * math.pi * speed_rpm / 60.0

    condition_id = "C_{}_RPM{:g}_T{:g}_OR{:g}_BR{:g}".format(
        material_id,
        speed_rpm,
        temperature_c,
        r_outer,
        r_bore,
    )
    source_pdf_path = str(Path(row["pdf_path"]).resolve())
    expected_columns = [
        "row_id",
        "pdf_path",
        "r_bore_mm",
        "r_outer_mm",
        "z_bore_mm",
        "z_rim_mm",
        "hub_r_end_mm",
        "rim_r_start_mm",
    ]
    missing = [name for name in expected_columns if row.get(name) in (None, "")]

    return {
        "condition_id": condition_id,
        "sample_id": sample_id,
        "canonical_sample_id": "S_PDF_{:06d}".format(row_id),
        "geometry_id": "G_PDF_{:06d}".format(row_id),
        "source_pdf_path": source_pdf_path,
        "csv_row_id": str(row_id),
        "disk_type": row.get("disk_type") or defaults["disk_type"],
        "material_id": material_id,
        "speed_rpm": speed_rpm,
        "omega_rad_s": omega,
        "temperature_c": temperature_c,
        "r_bore_mm": r_bore,
        "r_outer_mm": r_outer,
        "z_width_mm": to_float(row.get("z_width_mm"), 2.0 * defaults["z_bore_mm"]),
        "semantic_regions": semantic_regions_from_row(row),
        "pdf_transform": {
            "method": "contour_bbox_fit",
            "pdf_x_maps_to": "z_mm",
            "pdf_y_maps_to": "r_mm",
            "estimated_during_contour_extraction": True,
        },
        "hard_constraints": {
            "radius_tolerance_mm": cfg["quality"]["radius_tolerance_mm"],
            "width_tolerance_mm": cfg["quality"]["width_tolerance_mm"],
            "min_thickness_mm": cfg["quality"]["min_thickness_mm"],
        },
        "units": {
            "length": "mm",
            "speed": "rpm",
            "omega": "rad/s",
            "temperature": "degC",
            "density": "kg/mm^3",
        },
        "source": {
            "param_table": str(as_path(cfg["param_table_path"])),
            "pdf": source_pdf_path,
            "template_xlsx": str(ROOT / "paramentset.xlsx"),
            "missing_fields": missing,
            "label_available": len(missing) == 0,
        },
        "version": "condition_v0.1",
    }


def build_condition_specs(param_table_path=None, cfg=None):
    cfg = cfg or load_config()
    param_table_path = param_table_path or as_path(cfg["param_table_path"])
    rows = read_csv_rows(param_table_path)
    specs = [make_condition_spec(row, cfg) for row in rows]
    out_path = as_path(cfg["condition_specs_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for spec in specs:
            f.write(json.dumps(spec, ensure_ascii=False) + "\n")
    return specs


def read_condition_specs(cfg=None):
    cfg = cfg or load_config()
    path = as_path(cfg["condition_specs_path"])
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def decompressed_pdf_streams(pdf_path):
    data = Path(pdf_path).read_bytes()
    streams = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        raw = match.group(1)
        try:
            streams.append(zlib.decompress(raw).decode("latin1", errors="replace"))
        except Exception:
            continue
    return streams


TOKEN_RE = re.compile(
    r"/[A-Za-z0-9_.]+|[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?|f\*|[A-Za-z\*]+"
)


def cubic_points(p0, p1, p2, p3, n=32):
    t = np.linspace(0.0, 1.0, n)
    return (
        ((1 - t) ** 3)[:, None] * p0
        + (3 * ((1 - t) ** 2) * t)[:, None] * p1
        + (3 * (1 - t) * (t**2))[:, None] * p2
        + (t**3)[:, None] * p3
    )


def parse_pdf_path_segments(pdf_path):
    segments = []
    all_segments = []

    for stream in decompressed_pdf_streams(pdf_path):
        stack = []
        current = None
        subpath_start = None
        path_segments = []
        gs_name = None
        width = None

        def flush_stroke():
            nonlocal path_segments
            for seg in path_segments:
                seg["gs"] = gs_name
                seg["width"] = width
                segments.append(seg)
                all_segments.append(seg)
            path_segments = []

        for token in TOKEN_RE.findall(stream):
            if token.startswith("/"):
                stack.append(token)
                continue
            try:
                stack.append(float(token))
                continue
            except ValueError:
                pass

            if token == "gs":
                if stack:
                    gs_name = str(stack[-1]).lstrip("/")
                stack = []
            elif token == "w":
                if stack:
                    width = float(stack[-1])
                stack = []
            elif token == "m" and len(stack) >= 2:
                current = np.array([float(stack[-2]), float(stack[-1])], dtype=float)
                subpath_start = current.copy()
                stack = []
            elif token == "l" and len(stack) >= 2 and current is not None:
                p1 = np.array([float(stack[-2]), float(stack[-1])], dtype=float)
                points = np.vstack([current, p1])
                path_segments.append({"kind": "line", "start": current, "end": p1, "points": points})
                current = p1
                stack = []
            elif token == "c" and len(stack) >= 6 and current is not None:
                p1 = np.array([float(stack[-6]), float(stack[-5])], dtype=float)
                p2 = np.array([float(stack[-4]), float(stack[-3])], dtype=float)
                p3 = np.array([float(stack[-2]), float(stack[-1])], dtype=float)
                points = cubic_points(current, p1, p2, p3)
                path_segments.append({"kind": "cubic", "start": current, "end": p3, "points": points})
                current = p3
                stack = []
            elif token == "h" and current is not None and subpath_start is not None:
                points = np.vstack([current, subpath_start])
                path_segments.append(
                    {"kind": "line", "start": current, "end": subpath_start, "points": points}
                )
                current = subpath_start.copy()
                stack = []
            elif token == "S":
                flush_stroke()
                current = None
                subpath_start = None
                stack = []
            elif token in ("f", "f*", "F"):
                path_segments = []
                current = None
                subpath_start = None
                stack = []
            else:
                stack = []

    return segments, all_segments


def point_key(point, tol=0.05):
    return (round(float(point[0]) / tol), round(float(point[1]) / tol))


def connected_segment_components(segments):
    key_to_segments = defaultdict(list)
    for idx, seg in enumerate(segments):
        key_to_segments[point_key(seg["start"])].append(idx)
        key_to_segments[point_key(seg["end"])].append(idx)

    neighbors = defaultdict(set)
    for segs in key_to_segments.values():
        for idx in segs:
            neighbors[idx].update(segs)

    seen = set()
    components = []
    for idx in range(len(segments)):
        if idx in seen:
            continue
        queue = deque([idx])
        seen.add(idx)
        comp = []
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in neighbors[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        components.append(comp)
    return components


def assemble_component(segments, component):
    incident = defaultdict(list)
    for idx in component:
        seg = segments[idx]
        incident[point_key(seg["start"])].append((idx, "start"))
        incident[point_key(seg["end"])].append((idx, "end"))

    closed_like = all(len(items) >= 2 and len(items) % 2 == 0 for items in incident.values())
    if not closed_like:
        return None

    adjacency = defaultdict(list)
    edge_lookup = {}
    for idx in component:
        start_key = point_key(segments[idx]["start"])
        end_key = point_key(segments[idx]["end"])
        adjacency[start_key].append((end_key, idx))
        adjacency[end_key].append((start_key, idx))
        edge_lookup[idx] = (start_key, end_key)

    start_node = point_key(segments[component[0]]["start"])
    stack = [(start_node, None)]
    used_edges = set()
    edge_path = []

    while stack:
        node, incoming_edge = stack[-1]
        while adjacency[node] and adjacency[node][-1][1] in used_edges:
            adjacency[node].pop()
        if adjacency[node]:
            next_node, edge_id = adjacency[node].pop()
            if edge_id in used_edges:
                continue
            used_edges.add(edge_id)
            stack.append((next_node, edge_id))
        else:
            node, incoming_edge = stack.pop()
            if incoming_edge is not None:
                edge_path.append((incoming_edge, node))

    if len(used_edges) != len(component):
        return None

    edge_path = list(reversed(edge_path))
    points = []
    current_node = start_node
    for edge_id, arrival_node in edge_path:
        seg = segments[edge_id]
        start_key, end_key = edge_lookup[edge_id]
        if current_node == start_key and arrival_node == end_key:
            seg_points = seg["points"]
            current_node = end_key
        elif current_node == end_key and arrival_node == start_key:
            seg_points = seg["points"][::-1]
            current_node = start_key
        elif arrival_node == start_key:
            seg_points = seg["points"][::-1]
            current_node = start_key
        else:
            seg_points = seg["points"]
            current_node = end_key
        if points:
            points.append(seg_points[1:])
        else:
            points.append(seg_points)

    contour = np.vstack(points)
    if np.linalg.norm(contour[0] - contour[-1]) > 0.5:
        contour = np.vstack([contour, contour[0]])
    return contour


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def extract_vector_contour_from_pdf(pdf_path, cfg=None):
    segments, all_segments = parse_pdf_path_segments(pdf_path)
    components = connected_segment_components(segments)
    candidates = []
    for component in components:
        contour = assemble_component(segments, component)
        if contour is None or len(contour) < 20:
            continue
        bbox_min = contour.min(axis=0)
        bbox_max = contour.max(axis=0)
        bbox_size = bbox_max - bbox_min
        area = abs(polygon_area(contour))
        if area <= 1.0 or bbox_size[0] <= 1.0 or bbox_size[1] <= 1.0:
            continue
        aspect = max(bbox_size[0], bbox_size[1]) / max(1e-9, min(bbox_size[0], bbox_size[1]))
        if bbox_size[0] < 50.0 and bbox_size[1] < 50.0 and aspect < 1.3:
            continue
        candidates.append(
            {
                "contour": contour,
                "area": area,
                "bbox_area": float(bbox_size[0] * bbox_size[1]),
                "bbox_min": bbox_min,
                "bbox_max": bbox_max,
            }
        )

    if not candidates:
        raise RuntimeError("NO_CONTOUR_EXTRACTED")

    candidates.sort(key=lambda item: (item["area"], item["bbox_area"]), reverse=True)
    contour = candidates[0]["contour"]
    return contour, all_segments, candidates


def resample_closed_polyline(points, count=500):
    points = np.asarray(points, dtype=float)
    if np.linalg.norm(points[0] - points[-1]) > 1e-9:
        points = np.vstack([points, points[0]])
    seg = np.diff(points, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = cumulative[-1]
    if total <= 0:
        return points
    targets = np.linspace(0.0, total, count, endpoint=False)
    out = []
    j = 0
    for target in targets:
        while j < len(lengths) - 1 and cumulative[j + 1] < target:
            j += 1
        frac = 0.0 if lengths[j] == 0 else (target - cumulative[j]) / lengths[j]
        out.append(points[j] + frac * (points[j + 1] - points[j]))
    out.append(out[0])
    return np.asarray(out)


def transform_pdf_to_rz(pdf_points, condition):
    pdf_points = np.asarray(pdf_points, dtype=float)
    x_min, y_min = pdf_points.min(axis=0)
    x_max, y_max = pdf_points.max(axis=0)
    r_bore = float(condition["r_bore_mm"])
    r_outer = float(condition["r_outer_mm"])
    scale = (r_outer - r_bore) / (y_max - y_min)
    x_center = 0.5 * (x_min + x_max)
    r = r_bore + (pdf_points[:, 1] - y_min) * scale
    z = (pdf_points[:, 0] - x_center) * scale
    rz = np.column_stack([r, z])
    transform = {
        "method": "contour_bbox_fit",
        "scale_x_mm_per_pdf": scale,
        "scale_y_mm_per_pdf": scale,
        "origin_pdf_x": x_center,
        "origin_pdf_y": y_min,
        "r_offset_mm": r_bore,
        "z_offset_mm": 0.0,
        "flip_y": False,
        "pdf_bbox": [x_min, y_min, x_max, y_max],
    }
    return rz, transform


def polygon_centroid(points):
    points = np.asarray(points)
    if np.linalg.norm(points[0] - points[-1]) > 1e-9:
        points = np.vstack([points, points[0]])
    x = points[:, 0]
    y = points[:, 1]
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = 0.5 * np.sum(cross)
    if abs(area) < 1e-12:
        return np.array([np.nan, np.nan])
    cx = np.sum((x[:-1] + x[1:]) * cross) / (6.0 * area)
    cy = np.sum((y[:-1] + y[1:]) * cross) / (6.0 * area)
    return np.array([cx, cy])


def make_grids(contour_rz, condition, cfg):
    ny, nx = cfg["sdf"]["grid_shape"]
    margin = float(cfg["sdf"]["bbox_margin_mm"])
    r_min = max(0.0, min(np.min(contour_rz[:, 0]), condition["r_bore_mm"]) - margin)
    r_max = max(np.max(contour_rz[:, 0]), condition["r_outer_mm"]) + margin
    z_min = np.min(contour_rz[:, 1]) - margin
    z_max = np.max(contour_rz[:, 1]) + margin
    r = np.linspace(r_min, r_max, nx)
    z = np.linspace(z_min, z_max, ny)
    r_grid, z_grid = np.meshgrid(r, z)
    return r_grid, z_grid


def rasterize_polygon(contour_rz, r_grid, z_grid):
    points = np.column_stack([r_grid.ravel(), z_grid.ravel()])
    path = MplPath(contour_rz[:, :2])
    inside = path.contains_points(points).reshape(r_grid.shape)
    return inside


def build_sdf(contour_rz, condition, cfg):
    r_grid, z_grid = make_grids(contour_rz, condition, cfg)
    inside = rasterize_polygon(contour_rz, r_grid, z_grid)
    dr = abs(r_grid[0, 1] - r_grid[0, 0])
    dz = abs(z_grid[1, 0] - z_grid[0, 0])
    outside_dist = ndimage.distance_transform_edt(~inside, sampling=(dz, dr))
    inside_dist = ndimage.distance_transform_edt(inside, sampling=(dz, dr))
    sdf = outside_dist.astype(float)
    sdf[inside] = -inside_dist[inside]
    sdf_clip = float(cfg["sdf"]["sdf_clip_mm"])
    sdf_norm = np.clip(sdf / sdf_clip, -1.0, 1.0)
    return r_grid, z_grid, sdf, sdf_norm, inside


def semantic_region_id(r_value, regions):
    for region in regions:
        lo, hi = region["r_range_mm"]
        if hi <= lo:
            continue
        if lo <= r_value <= hi:
            return int(region["id"])
    if regions and r_value >= regions[-1]["r_range_mm"][0]:
        return int(regions[-1]["id"])
    return 0


def build_semantic_mask(r_grid, sdf, condition):
    mask = np.zeros(r_grid.shape, dtype=np.uint8)
    inside = sdf < 0
    regions = condition["semantic_regions"]
    for region in regions:
        lo, hi = region["r_range_mm"]
        if hi <= lo:
            continue
        region_mask = inside & (r_grid >= lo) & (r_grid <= hi)
        mask[region_mask] = int(region["id"])
    still_inside = inside & (mask == 0)
    if np.any(still_inside):
        rim_id = int(regions[-1]["id"])
        mask[still_inside & (r_grid >= regions[-1]["r_range_mm"][0])] = rim_id
        hub_id = int(regions[0]["id"])
        mask[still_inside & (r_grid <= regions[0]["r_range_mm"][1])] = hub_id
        web_id = 3
        mask[inside & (mask == 0)] = web_id
    return mask


def vertical_intersections(contour, r_value):
    pts = contour
    if np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
        pts = np.vstack([pts, pts[0]])
    z_values = []
    for p0, p1 in zip(pts[:-1], pts[1:]):
        r0, z0 = p0
        r1, z1 = p1
        if abs(r1 - r0) < 1e-12:
            continue
        if (r0 <= r_value < r1) or (r1 <= r_value < r0):
            t = (r_value - r0) / (r1 - r0)
            z_values.append(z0 + t * (z1 - z0))
    z_values = sorted(z_values)
    return z_values


def engineering_curves(contour_rz, condition, count=256):
    r_min = float(np.min(contour_rz[:, 0]))
    r_max = float(np.max(contour_rz[:, 0]))
    r_curve = np.linspace(r_min, r_max, count)
    z_front = np.full(count, np.nan)
    z_back = np.full(count, np.nan)
    multi_interval = np.zeros(count, dtype=bool)
    region_id = np.zeros(count, dtype=np.uint8)

    for i, r_value in enumerate(r_curve):
        zs = vertical_intersections(contour_rz, r_value)
        if len(zs) >= 2:
            z_back[i] = min(zs)
            z_front[i] = max(zs)
            multi_interval[i] = len(zs) > 2
        region_id[i] = semantic_region_id(r_value, condition["semantic_regions"])

    thickness = z_front - z_back
    valid = np.isfinite(thickness)
    curvature_proxy = np.full(count, np.nan)
    if np.count_nonzero(valid) > 4:
        z_mid = 0.5 * (z_front + z_back)
        curvature_proxy[valid] = np.abs(np.gradient(np.gradient(z_mid[valid], r_curve[valid]), r_curve[valid]))
    return {
        "r_curve": r_curve.tolist(),
        "z_front": z_front.tolist(),
        "z_back": z_back.tolist(),
        "thickness": thickness.tolist(),
        "curvature_proxy": curvature_proxy.tolist(),
        "region_id": region_id.astype(int).tolist(),
        "multi_interval_count": int(np.count_nonzero(multi_interval)),
    }


def physics_labels(contour_rz, r_grid, z_grid, inside, curves, condition, cfg):
    area = abs(polygon_area(contour_rz))
    centroid = polygon_centroid(contour_rz)
    centroid_r = float(centroid[0])
    volume = 2.0 * math.pi * centroid_r * area
    rho = float(cfg["defaults"]["density_kg_per_mm3"])
    mass = rho * volume

    dr = abs(r_grid[0, 1] - r_grid[0, 0])
    dz = abs(z_grid[1, 0] - z_grid[0, 0])
    cell_area = dr * dz
    polar_inertia = float(np.sum(2.0 * math.pi * rho * (r_grid[inside] ** 3) * cell_area))

    thickness = np.array(curves["thickness"], dtype=float)
    r_curve = np.array(curves["r_curve"], dtype=float)
    valid = np.isfinite(thickness)
    min_thickness = float(np.nanmin(thickness)) if np.any(valid) else float("nan")
    max_thickness = float(np.nanmax(thickness)) if np.any(valid) else float("nan")
    min_idx = int(np.nanargmin(thickness)) if np.any(valid) else 0

    omega = condition.get("omega_rad_s") or 0.0
    stress_limit = float(cfg["defaults"]["stress_limit_mpa"])
    proxy = rho * (omega**2) * (float(condition["r_outer_mm"]) ** 2) / max(min_thickness, 1e-6)
    sigma_proxy = float(proxy)
    risk_score = float(np.clip(sigma_proxy / stress_limit, 0.0, 10.0))

    return {
        "area_mm2": float(area),
        "volume_mm3": float(volume),
        "mass_kg": float(mass),
        "polar_inertia_kg_mm2": polar_inertia,
        "min_thickness_mm": min_thickness,
        "max_thickness_mm": max_thickness,
        "max_width_mm": max_thickness,
        "sigma_vm_proxy_mpa": sigma_proxy,
        "risk_score_proxy": risk_score,
        "max_risk_point": {"r_mm": float(condition["r_outer_mm"]), "z_mm": 0.0},
        "min_thickness_point": {
            "r_mm": float(r_curve[min_idx]) if len(r_curve) else float("nan"),
            "z_mm": 0.0,
        },
    }


def contour_zero_level_error(contour_rz, r_grid, z_grid, sdf):
    try:
        zero = measure.find_contours(sdf, 0.0)
    except Exception:
        return float("nan"), False
    if not zero:
        return float("nan"), False
    best = max(zero, key=len)
    rows = best[:, 0]
    cols = best[:, 1]
    r = np.interp(cols, np.arange(r_grid.shape[1]), r_grid[0, :])
    z = np.interp(rows, np.arange(z_grid.shape[0]), z_grid[:, 0])
    zero_pts = np.column_stack([r, z])
    if len(zero_pts) == 0:
        return float("nan"), False
    sample = contour_rz[:: max(1, len(contour_rz) // 200), :]
    dists = []
    for p in sample:
        diff = zero_pts - p
        dists.append(float(np.sqrt(np.min(np.sum(diff * diff, axis=1)))))
    return float(np.mean(dists)), True


def quality_checks(contour_rz, pdf_contour, condition, cfg, sdf, inside, semantic_mask, curves, zero_error):
    reason_codes = []
    qcfg = cfg["quality"]
    if len(contour_rz) < int(qcfg["min_contour_points"]):
        reason_codes.append("TOO_FEW_CONTOUR_POINTS")
    if np.linalg.norm(contour_rz[0] - contour_rz[-1]) > 1.0:
        reason_codes.append("CONTOUR_NOT_CLOSED")
    if abs(float(np.min(contour_rz[:, 0])) - float(condition["r_bore_mm"])) > qcfg["radius_tolerance_mm"]:
        reason_codes.append("BORE_RADIUS_MISMATCH")
    if abs(float(np.max(contour_rz[:, 0])) - float(condition["r_outer_mm"])) > qcfg["radius_tolerance_mm"]:
        reason_codes.append("OUTER_RADIUS_MISMATCH")
    z_width = float(np.max(contour_rz[:, 1]) - np.min(contour_rz[:, 1]))
    if abs(z_width - float(condition["z_width_mm"])) > qcfg["width_tolerance_mm"]:
        reason_codes.append("WIDTH_MISMATCH")
    if np.min(contour_rz[:, 0]) < -1e-6:
        reason_codes.append("NEGATIVE_RADIUS")
    if polygon_area(contour_rz) == 0:
        reason_codes.append("INVALID_POLYGON")
    thickness = np.array(curves["thickness"], dtype=float)
    if np.any(np.isfinite(thickness)) and np.nanmin(thickness) < qcfg["min_thickness_mm"]:
        reason_codes.append("TOO_THIN")
    if curves["multi_interval_count"] > 0:
        reason_codes.append("MULTI_INTERVAL_AT_R")
    if not np.any(inside):
        reason_codes.append("TOO_FEW_INSIDE_PIXELS")
    elif int(np.count_nonzero(inside)) < int(qcfg["min_inside_pixels"]):
        reason_codes.append("TOO_FEW_INSIDE_PIXELS")
    if not np.isfinite(zero_error):
        reason_codes.append("SDF_ZERO_CONTOUR_FAILED")
    else:
        dr = abs(float(condition["r_outer_mm"] - condition["r_bore_mm"])) / (sdf.shape[1] - 1)
        max_err = float(qcfg["max_zero_level_error_grid_cells"]) * dr
        if zero_error > max_err:
            reason_codes.append("SDF_RECON_ERROR_HIGH")
    if np.any((semantic_mask != 0) & (sdf >= 0)):
        reason_codes.append("MASK_OUTSIDE_BODY")
    for rid, code in [(1, "MISSING_HUB_PIXELS"), (3, "MISSING_WEB_PIXELS"), (5, "MISSING_RIM_PIXELS")]:
        if np.count_nonzero(semantic_mask == rid) == 0:
            reason_codes.append(code)
    ranges = [region["r_range_mm"] for region in condition["semantic_regions"]]
    for prev, cur in zip(ranges[:-1], ranges[1:]):
        if cur[0] < prev[1] - 1e-9:
            reason_codes.append("INVALID_SEMANTIC_REGION_ORDER")
            break
    return sorted(set(reason_codes))


def semantic_coverage(mask):
    inside_count = max(1, int(np.count_nonzero(mask)))
    return {
        "semantic_hub_coverage": float(np.count_nonzero(mask == 1) / inside_count),
        "semantic_web_coverage": float(np.count_nonzero(mask == 3) / inside_count),
        "semantic_rim_coverage": float(np.count_nonzero(mask == 5) / inside_count),
    }


def save_previews(sample_id, pdf_segments, pdf_contour, contour_rz, r_grid, z_grid, sdf_norm, mask, curves, physics, cfg):
    fig_root = as_path(cfg["reports_dir"]) / "figures"
    dpi = int(cfg["preview"]["dpi"])

    fig, ax = plt.subplots(figsize=(6, 8), dpi=dpi)
    for seg in pdf_segments:
        pts = seg["points"]
        ax.plot(pts[:, 0], pts[:, 1], color="0.78", lw=0.6)
    ax.plot(pdf_contour[:, 0], pdf_contour[:, 1], color="#d62728", lw=1.3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(sample_id)
    ax.set_xlabel("pdf x")
    ax.set_ylabel("pdf y")
    fig.tight_layout()
    fig.savefig(fig_root / "pdf_contour_overlay" / "{}.png".format(sample_id))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=dpi)
    ax.plot(contour_rz[:, 0], contour_rz[:, 1], color="#1f77b4", lw=1.4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("r mm")
    ax.set_ylabel("z mm")
    ax.set_title("{} r-z contour".format(sample_id))
    fig.tight_layout()
    fig.savefig(fig_root / "rz_contour" / "{}.png".format(sample_id))
    plt.close(fig)

    extent = [r_grid.min(), r_grid.max(), z_grid.min(), z_grid.max()]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=dpi)
    im = ax.imshow(sdf_norm, origin="lower", extent=extent, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax.plot(contour_rz[:, 0], contour_rz[:, 1], color="black", lw=0.8)
    ax.set_xlabel("r mm")
    ax.set_ylabel("z mm")
    ax.set_title("{} SDF".format(sample_id))
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(fig_root / "sdf_preview" / "{}.png".format(sample_id))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=dpi)
    ax.contour(r_grid, z_grid, sdf_norm, levels=[0.0], colors=["#d62728"], linewidths=1.2)
    ax.plot(contour_rz[:, 0], contour_rz[:, 1], color="black", lw=0.7, alpha=0.75)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("r mm")
    ax.set_ylabel("z mm")
    ax.set_title("{} zero level".format(sample_id))
    fig.tight_layout()
    fig.savefig(fig_root / "sdf_zero_overlay" / "{}.png".format(sample_id))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=dpi)
    im = ax.imshow(mask, origin="lower", extent=extent, aspect="auto", cmap="tab10", vmin=0, vmax=5)
    ax.contour(r_grid, z_grid, sdf_norm, levels=[0.0], colors=["black"], linewidths=0.8)
    ax.set_xlabel("r mm")
    ax.set_ylabel("z mm")
    ax.set_title("{} semantic mask".format(sample_id))
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(fig_root / "semantic_mask_preview" / "{}.png".format(sample_id))
    plt.close(fig)

    r_curve = np.array(curves["r_curve"], dtype=float)
    thickness = np.array(curves["thickness"], dtype=float)
    curvature = np.array(curves["curvature_proxy"], dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(7, 5), dpi=dpi, sharex=True)
    axes[0].plot(r_curve, thickness, color="#1f77b4", lw=1.2)
    axes[0].set_ylabel("thickness mm")
    axes[0].axhline(physics["min_thickness_mm"], color="#d62728", lw=0.8, ls="--")
    axes[1].plot(r_curve, curvature, color="#2ca02c", lw=1.0)
    axes[1].set_xlabel("r mm")
    axes[1].set_ylabel("curvature proxy")
    fig.suptitle("{} curves".format(sample_id))
    fig.tight_layout()
    fig.savefig(fig_root / "curves" / "{}.png".format(sample_id))
    plt.close(fig)


def process_condition(condition, cfg):
    sample_id = condition["sample_id"]
    pdf_path = Path(condition["source_pdf_path"])
    if not pdf_path.exists():
        return {
            "sample_id": sample_id,
            "condition_id": condition["condition_id"],
            "csv_row_id": condition["csv_row_id"],
            "source_pdf_path": str(pdf_path),
            "passed_quality": False,
            "reason_codes": ["PDF_NOT_FOUND"],
        }

    pdf_contour, pdf_segments, candidates = extract_vector_contour_from_pdf(pdf_path, cfg)
    pdf_contour = resample_closed_polyline(pdf_contour, 501)
    contour_rz, transform = transform_pdf_to_rz(pdf_contour, condition)
    condition = dict(condition)
    condition["pdf_transform"] = transform

    r_grid, z_grid, sdf, sdf_norm, inside = build_sdf(contour_rz, condition, cfg)
    mask = build_semantic_mask(r_grid, sdf, condition)
    curves = engineering_curves(contour_rz, condition)
    physics = physics_labels(contour_rz, r_grid, z_grid, inside, curves, condition, cfg)
    zero_error, zero_ok = contour_zero_level_error(contour_rz, r_grid, z_grid, sdf)
    reason_codes = quality_checks(
        contour_rz, pdf_contour, condition, cfg, sdf, inside, mask, curves, zero_error
    )
    coverage = semantic_coverage(mask)
    passed = len(reason_codes) == 0

    quality = {
        "passed_quality": passed,
        "reason_codes": reason_codes,
        "contour_candidate_count": len(candidates),
        "contour_point_count": int(len(contour_rz)),
        "sdf_zero_level_error_mm": zero_error,
        "inside_pixels": int(np.count_nonzero(inside)),
        **coverage,
    }
    provenance = {
        "dataset_version": cfg["dataset_version"],
        "contour_extract_version": "vector_pdf_v0.1",
        "contour_source": "vector",
        "pdf_transform": transform,
    }

    save_previews(
        sample_id,
        pdf_segments,
        pdf_contour,
        contour_rz,
        r_grid,
        z_grid,
        sdf_norm,
        mask,
        curves,
        physics,
        cfg,
    )

    npz_path = as_path(cfg["meridian_samples_dir"]) / "{}.npz".format(sample_id)
    np.savez_compressed(
        npz_path,
        sample_id=np.array(sample_id),
        condition_id=np.array(condition["condition_id"]),
        csv_row_id=np.array(condition["csv_row_id"]),
        source_pdf_path=np.array(str(pdf_path)),
        raw_contour_points=contour_rz,
        pdf_contour_points=pdf_contour,
        sdf2d_mm=sdf,
        sdf2d_norm=sdf_norm,
        semantic_mask=mask,
        r_grid=r_grid,
        z_grid=z_grid,
        engineering_curves_json=np.array(json.dumps(curves)),
        physics_summary_json=np.array(json.dumps(physics)),
        physics_points_json=np.array(
            json.dumps(
                {
                    "max_risk_point": physics["max_risk_point"],
                    "min_thickness_point": physics["min_thickness_point"],
                }
            )
        ),
        quality_report_json=np.array(json.dumps(quality)),
        provenance_json=np.array(json.dumps(provenance)),
    )

    return {
        "sample_id": sample_id,
        "condition_id": condition["condition_id"],
        "csv_row_id": condition["csv_row_id"],
        "source_pdf_path": str(pdf_path),
        "npz_path": str(npz_path),
        "preview_path": str(as_path(cfg["reports_dir"]) / "figures" / "pdf_contour_overlay" / "{}.png".format(sample_id)),
        "extract_method": "vector",
        "passed_quality": passed,
        "reason_codes": ";".join(reason_codes),
        "material_id": condition["material_id"],
        "speed_rpm": condition["speed_rpm"],
        "temperature_c": condition["temperature_c"],
        "r_bore_mm": condition["r_bore_mm"],
        "r_outer_mm": condition["r_outer_mm"],
        "z_width_mm": condition["z_width_mm"],
        "area_mm2": physics["area_mm2"],
        "volume_mm3": physics["volume_mm3"],
        "min_thickness_mm": physics["min_thickness_mm"],
        "max_width_mm": physics["max_width_mm"],
        "sdf_zero_level_error_mm": zero_error,
        "semantic_hub_coverage": coverage["semantic_hub_coverage"],
        "semantic_web_coverage": coverage["semantic_web_coverage"],
        "semantic_rim_coverage": coverage["semantic_rim_coverage"],
        "mass_kg": physics["mass_kg"],
        "polar_inertia_kg_mm2": physics["polar_inertia_kg_mm2"],
        "sigma_vm_proxy_mpa": physics["sigma_vm_proxy_mpa"],
        "risk_score_proxy": physics["risk_score_proxy"],
        "dataset_version": cfg["dataset_version"],
    }


INDEX_FIELDS = [
    "sample_id",
    "condition_id",
    "csv_row_id",
    "source_pdf_path",
    "npz_path",
    "preview_path",
    "extract_method",
    "passed_quality",
    "reason_codes",
    "material_id",
    "speed_rpm",
    "temperature_c",
    "r_bore_mm",
    "r_outer_mm",
    "z_width_mm",
    "area_mm2",
    "volume_mm3",
    "min_thickness_mm",
    "max_width_mm",
    "sdf_zero_level_error_mm",
    "semantic_hub_coverage",
    "semantic_web_coverage",
    "semantic_rim_coverage",
    "mass_kg",
    "polar_inertia_kg_mm2",
    "sigma_vm_proxy_mpa",
    "risk_score_proxy",
    "dataset_version",
]


def process_all_samples(cfg=None, limit=None):
    cfg = cfg or load_config()
    ensure_dirs(cfg)
    specs = read_condition_specs(cfg)
    if limit:
        specs = specs[:limit]
    rows = []
    for i, condition in enumerate(specs, start=1):
        try:
            result = process_condition(condition, cfg)
        except Exception as exc:
            result = {
                "sample_id": condition.get("sample_id", ""),
                "condition_id": condition.get("condition_id", ""),
                "csv_row_id": condition.get("csv_row_id", ""),
                "source_pdf_path": condition.get("source_pdf_path", ""),
                "npz_path": "",
                "preview_path": "",
                "extract_method": "vector",
                "passed_quality": False,
                "reason_codes": str(exc) if str(exc).isupper() else "PROCESSING_EXCEPTION",
                "material_id": condition.get("material_id", ""),
                "speed_rpm": condition.get("speed_rpm", ""),
                "temperature_c": condition.get("temperature_c", ""),
                "r_bore_mm": condition.get("r_bore_mm", ""),
                "r_outer_mm": condition.get("r_outer_mm", ""),
                "z_width_mm": condition.get("z_width_mm", ""),
                "dataset_version": cfg["dataset_version"],
            }
            error_log = as_path(cfg["reports_dir"]) / "processing_errors.log"
            with open(error_log, "a", encoding="utf-8") as f:
                f.write(condition.get("sample_id", "") + "\n")
                f.write(traceback.format_exc() + "\n")
        rows.append(result)
        print("[{}/{}] {} {}".format(i, len(specs), result["sample_id"], "passed" if result["passed_quality"] else result["reason_codes"]))

    write_csv_rows(as_path(cfg["meridian_index_path"]), rows, INDEX_FIELDS)
    return rows


def run_quality_report(cfg=None):
    cfg = cfg or load_config()
    index_path = as_path(cfg["meridian_index_path"])
    rows = read_csv_rows(index_path)
    total = len(rows)
    passed = sum(str(row.get("passed_quality")).lower() == "true" for row in rows)
    failed_rows = [row for row in rows if str(row.get("passed_quality")).lower() != "true"]
    reason_counts = defaultdict(int)
    for row in failed_rows:
        for code in str(row.get("reason_codes", "")).split(";"):
            if code:
                reason_counts[code] += 1

    random.seed(int(cfg["preview"]["random_seed"]))
    review = random.sample(rows, min(int(cfg["preview"]["random_review_count"]), len(rows))) if rows else []

    report_path = as_path(cfg["reports_dir"]) / "data_quality_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Data Quality Report\n\n")
        f.write("- Dataset version: `{}`\n".format(cfg["dataset_version"]))
        f.write("- Total PDFs processed: `{}`\n".format(total))
        f.write("- Passed: `{}`\n".format(passed))
        f.write("- Failed: `{}`\n\n".format(total - passed))
        f.write("## Failure Reason Counts\n\n")
        if reason_counts:
            for code, count in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0])):
                f.write("- `{}`: {}\n".format(code, count))
        else:
            f.write("- None\n")
        f.write("\n## Top Failed Samples\n\n")
        for row in failed_rows[:20]:
            f.write(
                "- `{}`: `{}`\n".format(
                    row.get("sample_id", ""),
                    row.get("reason_codes", ""),
                )
            )
        if not failed_rows:
            f.write("- None\n")
        f.write("\n## Random Review Set\n\n")
        for row in review:
            sample = row["sample_id"]
            overlay = as_path(cfg["reports_dir"]) / "figures" / "pdf_contour_overlay" / "{}.png".format(sample)
            rz = as_path(cfg["reports_dir"]) / "figures" / "rz_contour" / "{}.png".format(sample)
            f.write(
                "- `{}`: [{}]({}), [{}]({})\n".format(
                    sample,
                    "pdf overlay",
                    overlay.as_posix(),
                    "r-z contour",
                    rz.as_posix(),
                )
            )
        f.write("\n## Notes\n\n")
        f.write("- PDF contours are extracted from decompressed vector path commands.\n")
        f.write("- `r` is fitted from contour PDF y-bounds to `r_bore_mm`/`r_outer_mm`.\n")
        f.write("- `z` uses the same scale and is centered on the contour PDF x-bounds.\n")
        f.write("- SDF convention is inside negative, outside positive.\n")
        f.write("- Physics labels are low-fidelity smoke-test proxies, not validated stress analysis.\n")
    return report_path


def main_build_condition_specs():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design-csv", default=str(ROOT / "design_150.csv"))
    parser.add_argument("--template-xlsx", default=str(ROOT / "paramentset.xlsx"))
    parser.add_argument("--param-table", default=None)
    args = parser.parse_args()
    cfg = load_config()
    ensure_dirs(cfg)
    param_table = args.param_table or as_path(cfg["param_table_path"])
    build_param_table(args.design_csv, args.template_xlsx, param_table, cfg)
    specs = build_condition_specs(param_table, cfg)
    print("Wrote {} condition specs to {}".format(len(specs), as_path(cfg["condition_specs_path"])))


def main_build_sdf_samples():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config()
    rows = process_all_samples(cfg, limit=args.limit)
    print("Wrote index with {} rows to {}".format(len(rows), as_path(cfg["meridian_index_path"])))


def main_quality_report():
    cfg = load_config()
    report_path = run_quality_report(cfg)
    print("Wrote {}".format(report_path))
