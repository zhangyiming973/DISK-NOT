from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = ROOT / "data" / "processed" / "custom_sdf" / "outer_outline_sdf.npz"
OUT_DIR = ROOT / "data" / "reports" / "figures" / "custom_outer_outline_sdf"


def render_landscape_outline():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(NPZ_PATH) as data:
        contour = data["raw_contour_points"]
        sdf_norm = data["sdf2d_norm"]
        r_grid = data["r_grid"]
        z_grid = data["z_grid"]

    x = contour[:, 1]
    y = -contour[:, 0]

    width = float(x.max() - x.min())
    height = float(y.max() - y.min())
    pad_x = 0.05 * width
    pad_y = max(0.05 * height, 0.5 * (width / (4.0 / 3.0) - height))

    fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
    ax.plot(x, y, color="black", lw=2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(float(x.min() - pad_x), float(x.max() + pad_x))
    ax.set_ylim(float(y.min() - pad_y), float(y.max() + pad_y))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    main_path = OUT_DIR / "outer_outline_only.png"
    landscape_path = OUT_DIR / "outer_outline_only_landscape_4x3.png"
    fig.savefig(main_path, facecolor="white")
    fig.savefig(landscape_path, facecolor="white")
    plt.close(fig)

    print("Wrote {}".format(main_path))
    print("Wrote {}".format(landscape_path))

    sdf_image = np.flipud(sdf_norm.T)
    sdf_extent = [
        float(z_grid.min()),
        float(z_grid.max()),
        float(-r_grid.max()),
        float(-r_grid.min()),
    ]
    fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
    image = ax.imshow(
        sdf_image,
        origin="lower",
        extent=sdf_extent,
        aspect="equal",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )
    ax.plot(x, y, color="black", lw=1.5)
    ax.set_xlabel("z mm")
    ax.set_ylabel("r mm")
    ax.set_title("outer_outline_sdf")
    fig.colorbar(image, ax=ax, shrink=0.78)
    fig.tight_layout()

    sdf_main_path = OUT_DIR / "outer_outline_sdf_landscape_4x3.png"
    fig.savefig(sdf_main_path, facecolor="white")
    plt.close(fig)

    print("Wrote {}".format(sdf_main_path))


if __name__ == "__main__":
    render_landscape_outline()
