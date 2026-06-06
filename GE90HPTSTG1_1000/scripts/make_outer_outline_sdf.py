from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from scipy import ndimage
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "reports" / "figures" / "custom_outer_outline_sdf"
NPZ_DIR = ROOT / "data" / "processed" / "custom_sdf"


def _side_from_reference_pixels(points, count=520):
    """Fit one side as x(y) through hand-picked anchors from the reference image."""
    points = np.asarray(points, dtype=float)
    y_px = points[:, 1]
    x_px = points[:, 0]
    interp = PchipInterpolator(y_px, x_px)
    y_sample = np.linspace(y_px[0], y_px[-1], count)

    top_y = 50.0
    bottom_y = 519.0
    top_z = 145.0
    bottom_z = -145.0
    scale = (top_z - bottom_z) / (bottom_y - top_y)
    center_x = 209.0

    return np.column_stack(
        [
            (interp(y_sample) - center_x) * scale,
            top_z - (y_sample - top_y) * scale,
        ]
    )


def build_outer_contour():
    left_pixels = [
        (73, 50),
        (82, 82),
        (81, 100),
        (70, 114),
        (56, 126),
        (50, 143),
        (53, 161),
        (66, 174),
        (91, 181),
        (108, 187),
        (119, 201),
        (121, 222),
        (112, 239),
        (96, 252),
        (84, 265),
        (80, 280),
        (86, 299),
        (102, 310),
        (130, 317),
        (143, 331),
        (146, 349),
        (136, 367),
        (118, 382),
        (104, 400),
        (97, 422),
        (100, 448),
        (108, 478),
        (124, 505),
        (156, 519),
    ]
    right_pixels = [
        (345, 50),
        (337, 83),
        (336, 104),
        (349, 122),
        (365, 140),
        (367, 157),
        (356, 171),
        (335, 179),
        (315, 184),
        (302, 196),
        (298, 215),
        (305, 233),
        (322, 249),
        (337, 263),
        (338, 280),
        (330, 295),
        (314, 305),
        (295, 313),
        (281, 326),
        (273, 342),
        (276, 359),
        (292, 377),
        (308, 398),
        (318, 424),
        (320, 451),
        (314, 480),
        (300, 505),
        (275, 518),
        (266, 519),
    ]

    left_side_top_down = _side_from_reference_pixels(left_pixels)
    right_side = _side_from_reference_pixels(right_pixels)

    top_edge = np.column_stack(
        [
            np.linspace(left_side_top_down[0, 0], right_side[0, 0], 130),
            np.full(130, right_side[0, 1]),
        ]
    )

    bottom_edge = np.column_stack(
        [
            np.linspace(right_side[-1, 0], left_side_top_down[-1, 0], 85),
            np.full(85, right_side[-1, 1]),
        ]
    )

    contour = np.vstack(
        [
            top_edge,
            right_side[1:],
            bottom_edge[1:],
            left_side_top_down[-2::-1],
            top_edge[:1],
        ]
    )
    return contour


def rasterize_polygon(contour, r_grid, z_grid):
    points = np.column_stack([r_grid.ravel(), z_grid.ravel()])
    inside = MplPath(contour).contains_points(points)
    return inside.reshape(r_grid.shape)


def build_sdf(contour, grid_shape=(320, 320), margin_mm=18.0, clip_mm=22.0):
    r_min, z_min = contour.min(axis=0) - margin_mm
    r_max, z_max = contour.max(axis=0) + margin_mm
    n_z, n_r = grid_shape
    r_axis = np.linspace(r_min, r_max, n_r)
    z_axis = np.linspace(z_min, z_max, n_z)
    r_grid, z_grid = np.meshgrid(r_axis, z_axis)
    inside = rasterize_polygon(contour, r_grid, z_grid)

    dr = float(r_axis[1] - r_axis[0])
    dz = float(z_axis[1] - z_axis[0])
    outside_dist = ndimage.distance_transform_edt(~inside, sampling=(dz, dr))
    inside_dist = ndimage.distance_transform_edt(inside, sampling=(dz, dr))
    sdf = outside_dist.astype(np.float32)
    sdf[inside] = -inside_dist[inside]
    sdf_norm = np.clip(sdf / clip_mm, -1.0, 1.0).astype(np.float32)
    return r_grid.astype(np.float32), z_grid.astype(np.float32), sdf, sdf_norm, inside


def save_outputs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    NPZ_DIR.mkdir(parents=True, exist_ok=True)

    contour = build_outer_contour().astype(np.float32)
    r_grid, z_grid, sdf, sdf_norm, inside = build_sdf(contour)
    extent = [float(r_grid.min()), float(r_grid.max()), float(z_grid.min()), float(z_grid.max())]

    npz_path = NPZ_DIR / "outer_outline_sdf.npz"
    np.savez_compressed(
        npz_path,
        sample_id=np.array("outer_outline_sdf"),
        raw_contour_points=contour,
        sdf2d_mm=sdf,
        sdf2d_norm=sdf_norm,
        inside_mask=inside,
        r_grid=r_grid,
        z_grid=z_grid,
        sdf_sign=np.array("inside_negative"),
    )

    sdf_path = OUT_DIR / "outer_outline_sdf.png"
    fig, ax = plt.subplots(figsize=(5.2, 7.0), dpi=150)
    image = ax.imshow(
        sdf_norm,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )
    ax.plot(contour[:, 0], contour[:, 1], color="black", lw=1.35)
    ax.set_xlabel("r mm")
    ax.set_ylabel("z mm")
    ax.set_title("outer_outline_sdf")
    fig.colorbar(image, ax=ax, shrink=0.78)
    fig.tight_layout()
    fig.savefig(sdf_path)
    plt.close(fig)

    outline_path = OUT_DIR / "outer_outline_only.png"
    fig, ax = plt.subplots(figsize=(4.6, 6.5), dpi=180)
    ax.plot(contour[:, 0], contour[:, 1], color="black", lw=2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(outline_path, facecolor="white")
    plt.close(fig)

    outline_axes_path = OUT_DIR / "outer_outline_axes.png"
    fig, ax = plt.subplots(figsize=(5.2, 7.0), dpi=150)
    ax.plot(contour[:, 0], contour[:, 1], color="black", lw=1.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("r mm")
    ax.set_ylabel("z mm")
    ax.set_title("outer outline")
    fig.tight_layout()
    fig.savefig(outline_axes_path)
    plt.close(fig)

    print("Wrote {}".format(npz_path))
    print("Wrote {}".format(sdf_path))
    print("Wrote {}".format(outline_path))
    print("Wrote {}".format(outline_axes_path))


if __name__ == "__main__":
    save_outputs()
