"""Presentation figures of the labelled rail corridor (no new results).

  results/figures/hero_segmentation_<tile>.png   oblique 3D view, final-model
                                                 prediction (5 cm voxels)
  results/figures/corridor_3view_<tile>.png      top / side / cross-section
                                                 views, ground-truth labels

Inputs: data/processed/<split>/<tile>.npz and the final predictions in
data/processed/predictions/<split>_final/ (src/evaluate.py).

Usage:
    .venv/bin/python src/render.py [--split test --tile sncf_08 --length 40]
"""

from __future__ import annotations

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from pointio import RESULTS_DIR
from rfcommon import PRED_DIR, class_names, split_files
from sanity_checks import INK2, LABEL_COLOURS

FIG_DIR = RESULTS_DIR / "figures"
GROUPS = ["Ground", "Vegetation", "Rail", "Poles", "Wires", "Other"]
KEEP_ALL = {"Rail", "Poles", "Wires", "Other"}   # thin classes: never subsampled
SUBSAMPLE = 6                                    # keep 1 in N ground/vegetation voxels (3D view)


def load(split: str, tile: str) -> dict:
    src = next(p for p in split_files(split) if p.stem == tile)
    with np.load(src) as d:
        xyz, lab, tdir, org = d["xyz"].astype(np.float64), d["label"], d["track_dir"], d["track_origin"]
    pred = np.load(PRED_DIR / f"{split}_final" / src.name)["pred"]
    names = class_names()
    lut = np.array([GROUPS.index(n) if n in GROUPS else GROUPS.index("Other") for n in names])
    c = xyz[:, :2] - org
    s, u = c @ tdir, c @ np.array([-tdir[1], tdir[0]])
    return {"s": s - s.min(), "u": u, "z": xyz[:, 2], "true": lut[lab], "pred": lut[pred]}


def colours(g: np.ndarray) -> np.ndarray:
    pal = np.array([plt.matplotlib.colors.to_rgb(LABEL_COLOURS[n]) for n in GROUPS])
    return pal[g]


def legend(fig, y: float) -> None:
    fig.legend(handles=[Patch(color=LABEL_COLOURS[n], label=n) for n in GROUPS], ncol=6, frameon=False,
               loc="upper left", bbox_to_anchor=(0.04, y), handlelength=1.2, columnspacing=1.2)


def hero(d: dict, tile: str, s0: float, length: float, out) -> None:
    w = (d["s"] >= s0) & (d["s"] < s0 + length)
    g = d["pred"][w]
    thin = np.isin(g, [GROUPS.index(n) for n in KEEP_ALL])
    keep = thin | (np.random.default_rng(0).random(len(g)) < 1 / SUBSAMPLE)
    s, u, z, g = d["s"][w][keep] - s0, d["u"][w][keep], d["z"][w][keep], g[keep]
    z = z - np.percentile(z, 1)
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    order = np.argsort(np.isin(g, [GROUPS.index(n) for n in KEEP_ALL]))  # thin classes drawn last
    sizes = np.where(np.isin(g, [GROUPS.index(n) for n in KEEP_ALL]), 0.5, 0.25)
    ax.scatter(s[order], u[order], z[order], c=colours(g[order]), s=sizes[order], linewidths=0, depthshade=False)
    ax.set_box_aspect((np.ptp(s), np.ptp(u), np.ptp(z)), zoom=1.55)
    ax.view_init(elev=28, azim=-62)
    ax.set_axis_off()
    fig.suptitle(f"Test tile {tile}: Random Forest segmentation of a {length:.0f} m section "
                 "(final model, 5 cm voxels)", x=0.04, y=0.97, ha="left", fontsize=11)
    legend(fig, 0.93)
    fig.text(0.04, 0.03, "Ground and vegetation shown at 1 in 6 voxels; rails, poles, wires and other "
             "classes at full density. 'Other' = fence, signalling, installation.", color=INK2, fontsize=8,
             bbox=dict(facecolor="white", edgecolor="none", pad=2))
    fig.subplots_adjust(left=-0.08, right=1.08, top=1.08, bottom=-0.1)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def raster(a: np.ndarray, b: np.ndarray, depth: np.ndarray, g: np.ndarray, px: float, top_first: bool):
    """Orthographic raster: per pixel, the voxel nearest to the viewer wins."""
    i = np.floor((a - a.min()) / px).astype(int)
    j = np.floor((b - b.min()) / px).astype(int)
    img = np.ones((j.max() + 1, i.max() + 1, 3))
    o = np.argsort(depth if top_first else -depth)
    img[j[o], i[o]] = colours(g[o])
    return img, (a.min(), a.max(), b.min(), b.max())


def three_view(d: dict, tile: str, s0: float, length: float, out) -> None:
    z0 = np.percentile(d["z"], 1)
    w = (d["s"] >= s0) & (d["s"] < s0 + length)
    s, u, z, g = d["s"][w] - s0, d["u"][w], d["z"][w] - z0, d["true"][w]
    rail = g == GROUPS.index("Rail")
    lo, hi = np.percentile(u[rail], 1), np.percentile(u[rail], 99)
    fig = plt.figure(figsize=(11, 13))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 0.55, 0.6, 0.45], hspace=0.55)

    def panel(k, a, b, depth, mask, px, title, xlab, ylab):
        ax = fig.add_subplot(gs[k])
        img, ext = raster(a[mask], b[mask], depth[mask], g[mask], px, True)
        ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", aspect="equal")
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

    corr = (u > lo - 9) & (u < hi + 9)
    panel(0, s, u, z, corr, 0.06, "Top view of the corridor (highest voxel per 6 cm pixel)", "along track (m)",
          "across (m)")
    side = (u > lo - 4) & (u < hi + 4)  # outer rails +- 4 m, so trees do not hide the track
    panel(1, s, z, u, side, 0.05, "Side view (outer rails +- 4 m)", "along track (m)", "height (m)")
    slab = np.abs(s - length / 2) < 1.0
    panel(2, u, z, s, slab, 0.04, "Cross-section (2 m slab in the middle of the section)", "across (m)",
          "height (m)")
    ztop = np.percentile(z[slab & rail], 99)
    zoom = slab & (u > lo - 0.6) & (u < hi + 0.6) & (z > ztop - 0.6) & (z < ztop + 0.25)
    panel(3, u, z, s, zoom, 0.02, "Zoom on the same slab: four rails on the ballast (2 cm pixels)", "across (m)",
          "height (m)")
    fig.suptitle(f"Tile {tile}: ground-truth labels, {length:.0f} m section (5 cm voxels)", x=0.06, y=0.94,
                 ha="left", fontsize=11)
    legend(fig, 0.925)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tile", default="sncf_08")
    ap.add_argument("--start", type=float, default=30.0, help="start of the section along the track (m)")
    ap.add_argument("--length", type=float, default=40.0)
    args = ap.parse_args(argv)
    d = load(args.split, args.tile)
    hero(d, args.tile, args.start, args.length, FIG_DIR / f"hero_segmentation_{args.tile}.png")
    three_view(d, args.tile, args.start, args.length, FIG_DIR / f"corridor_3view_{args.tile}.png")
    print(f"Wrote hero_segmentation_{args.tile}.png and corridor_3view_{args.tile}.png in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
