"""Sanity checks for Step 2 and 3 outputs (saved to results/).

  results/figures/feature_boxplots_train.png   main features per class (train only)
  results/figures/topdown_<tile>.png           one tile from above: labels,
                                               linearity, height above ground
  results/feature_checks.md                    per-class medians, one-vs-rest AUC,
                                               runtime and peak memory per file

Only the TRAIN split is used for the feature plots. Looking closely at the
validation/test distributions while designing features is a quiet form of
leakage: decisions start to fit the data we will score on.

Usage:
    .venv/bin/python src/sanity_checks.py [--tile sncf_05]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from inspect_data import md_table  # noqa: E402
from pointio import PROCESSED_DIR, RESULTS_DIR  # noqa: E402

FIG_DIR = RESULTS_DIR / "figures"
SAMPLE_PER_CLASS = 60_000
BOX_FEATURES = [
    ("linearity_0.25", "Linearity (0.25 m)"),
    ("planarity_0.25", "Planarity (0.25 m)"),
    ("sphericity_0.25", "Sphericity (0.25 m)"),
    ("verticality_0.25", "Verticality (0.25 m)"),
    ("linearity_0.50", "Linearity (0.50 m)"),
    ("height_above_ground", "Height above ground (m)"),
    ("z_range_0.50", "z range within 0.5 m (m)"),
    ("n_neighbours_0.25", "Neighbours within 0.25 m"),
    ("intensity", "Intensity"),
]

# Chart ink and palette (dataviz skill reference palette, light mode).
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BOX_FILL = "#84b9f3"   # blue step 250
BOX_EDGE = "#1757ac"   # blue step 600
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
# Map view: at most 3 categorical hues (all-pairs limit); everything else neutral.
LABEL_COLOURS = {
    "Ground": "#d9d9d9", "Vegetation": "#9e9e9e", "Other": "#4d4d4d",
    "Rail": "#257de0", "Poles": "#f47230", "Wires": "#00b894",
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})


def class_names() -> list[str]:
    m = json.loads((RESULTS_DIR / "class_mapping.json").read_text())["id_to_name"]
    return [m[str(i)] for i in range(len(m))]


def load_train_sample(rng: np.random.Generator) -> tuple[pd.DataFrame, list[str]]:
    """Up to SAMPLE_PER_CLASS points per class from all train files."""
    feats, labs, names = [], [], None
    for p in sorted((PROCESSED_DIR / "train").glob("*.npz")):
        with np.load(p) as d:
            if "features" not in d.files:
                raise RuntimeError(f"{p} has no features; run src/features.py")
            feats.append(d["features"])
            labs.append(d["label"])
            names = [str(s) for s in d["feature_names"]]
    X, y = np.concatenate(feats), np.concatenate(labs)
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        keep.append(rng.choice(idx, min(SAMPLE_PER_CLASS, len(idx)), replace=False))
    keep = np.concatenate(keep)
    df = pd.DataFrame(X[keep], columns=names)
    df["label"] = y[keep]
    return df, names


def boxplots(df: pd.DataFrame, cnames: list[str], out: Path) -> None:
    present = sorted(df["label"].unique())
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharey=True)
    for ax, (col, title) in zip(axes.flat, BOX_FEATURES):
        data = [df.loc[df["label"] == c, col].to_numpy() for c in present]
        ax.boxplot(data, orientation="horizontal", widths=0.6, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=BOX_FILL, edgecolor=BOX_EDGE, linewidth=1),
                   medianprops=dict(color=INK, linewidth=2),
                   whiskerprops=dict(color=BOX_EDGE, linewidth=1),
                   capprops=dict(color=BOX_EDGE, linewidth=1))
        ax.set_title(title, loc="left")
        ax.set_yticks(range(1, len(present) + 1), [cnames[c] for c in present])
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        if col in ("height_above_ground", "z_range_0.50"):
            ax.set_xlim(left=-0.2)
    fig.suptitle("Train split: feature distribution per class (box = middle 50 %, line = median, "
                 "whiskers = 1.5 IQR, outliers hidden)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def raster_top(u: np.ndarray, v: np.ndarray, z: np.ndarray, val: np.ndarray, px: float):
    """Top-down image: each pixel shows the value of its HIGHEST point."""
    i = np.floor((u - u.min()) / px).astype(np.int64)
    j = np.floor((v - v.min()) / px).astype(np.int64)
    w, h = i.max() + 1, j.max() + 1
    order = np.argsort(z)  # later (higher) points overwrite lower ones
    img = np.full((h, w), np.nan)
    img[j[order], i[order]] = val[order]
    return img, (0, w * px, 0, h * px)


def topdown(tile: Path, cnames: list[str], out: Path) -> None:
    with np.load(tile) as d:
        xyz, lab, F = d["xyz"].astype(np.float64), d["label"], d["features"]
        names = [str(s) for s in d["feature_names"]]
        tdir, block = d["track_dir"], d["block_id"]
    # Rotate into track coordinates: u along the track, v across it.
    c = xyz[:, :2] - xyz[:, :2].mean(axis=0)
    u = c @ tdir
    v = c @ np.array([-tdir[1], tdir[0]])
    z = xyz[:, 2]
    px = 0.10

    group = {"Ground": 0, "Vegetation": 1, "Rail": 3, "Poles": 4, "Wires": 5}
    order_names = ["Ground", "Vegetation", "Other", "Rail", "Poles", "Wires"]
    lab_grp = np.array([group.get(cnames[k], 2) for k in range(len(cnames))])[lab]
    lab_img, ext = raster_top(u, v, z, lab_grp.astype(float), px)
    lin_img, _ = raster_top(u, v, z, F[:, names.index("linearity_0.25")], px)
    hag_img, _ = raster_top(u, v, z, F[:, names.index("height_above_ground")], px)

    # Fixed grid: image column + a narrow colour-bar column, so all three
    # panels get exactly the same width (the label panel has no colour bar).
    fig = plt.figure(figsize=(8.6, 12))
    gs = fig.add_gridspec(3, 2, width_ratios=(1, 0.02), wspace=0.03, hspace=0.38)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    caxes = [fig.add_subplot(gs[i, 1]) for i in range(3)]
    caxes[0].set_visible(False)

    cmap_lab = ListedColormap([LABEL_COLOURS[n] for n in order_names])
    axes[0].imshow(lab_img, origin="lower", extent=ext, cmap=cmap_lab, vmin=-0.5, vmax=5.5,
                   interpolation="nearest")
    axes[0].set_title("Ground-truth labels (highest point per 10 cm pixel)", loc="left", pad=22)
    axes[0].legend(handles=[Patch(color=LABEL_COLOURS[n], label=n) for n in order_names],
                   ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False,
                   handlelength=1.2, columnspacing=1.2, borderaxespad=0.2)

    im1 = axes[1].imshow(lin_img, origin="lower", extent=ext, cmap=SEQ, vmin=0, vmax=1,
                         interpolation="nearest")
    axes[1].set_title("Linearity at 0.25 m (0 = not line-like, 1 = line)", loc="left")
    fig.colorbar(im1, cax=caxes[1])

    im2 = axes[2].imshow(hag_img, origin="lower", extent=ext, cmap=SEQ, vmin=0, vmax=10,
                         interpolation="nearest")
    axes[2].set_title("Height above local ground (m, clipped at 10 m)", loc="left")
    fig.colorbar(im2, cax=caxes[2])

    # Mark the block cut (50 m) on every panel.
    cut = u[block == 1].min() - u.min() if (block == 1).any() else None
    for ax in axes:
        ax.set_xlabel("along track (m)")
        ax.set_ylabel("across (m)")
        if cut is not None:
            ax.axvline(cut, color=INK, linewidth=1, linestyle="--")
    axes[0].text(cut + 0.5 if cut else 0, ext[3] - 2, "block cut", color=INK, fontsize=8, va="top")
    fig.suptitle(f"Top-down view of {tile.parent.name}/{tile.stem} (5 cm voxels)",
                 x=0.06, y=0.95, ha="left", fontsize=11)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def separation_tables(df: pd.DataFrame, names: list[str], cnames: list[str]) -> tuple[str, str]:
    """Per-class medians, and one-vs-rest AUC per feature.

    AUC (area under the ROC curve) here answers: "if I pick one point of this
    class and one point of any other class, how often does this single
    feature rank the class point higher?" 0.5 = no help, 1.0 = perfect,
    0.0 = perfect but in the opposite direction (class has LOW values).
    """
    present = sorted(df["label"].unique())
    med = df.groupby("label")[names].median().T
    med.columns = [cnames[c] for c in present]
    med.insert(0, "feature", med.index)

    auc = {}
    for c in present:
        y = (df["label"] == c).to_numpy()
        auc[cnames[c]] = [roc_auc_score(y, df[f]) for f in names]
    auc_df = pd.DataFrame(auc, index=names)
    auc_df.insert(0, "feature", auc_df.index)
    return md_table(med.reset_index(drop=True), "{:.3f}"), md_table(auc_df.reset_index(drop=True), "{:.2f}")


def runtime_table() -> str:
    parts = []
    for step, f in (("preprocess", "runtime_preprocess.csv"), ("features", "runtime_features.csv")):
        p = RESULTS_DIR / f
        if p.exists():
            d = pd.read_csv(p)
            d["step"] = step
            cols = ["step", "split", "file", "points_after" if step == "preprocess" else "points",
                    "seconds", "peak_mem_mb", "npz_mb"]
            parts.append(d[cols].rename(columns={"points_after": "points"}))
    if not parts:
        return "No runtime files found."
    t = pd.concat(parts)
    t["points"] = t["points"].astype(int)
    total = t.groupby("step")[["seconds"]].sum().reset_index()
    return (md_table(t) + "\n\nTotal seconds per step: "
            + ", ".join(f"{r.step} {r.seconds:.0f}" for r in total.itertuples()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", default="sncf_05", help="train tile for the top-down image")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cnames = class_names()

    df, names = load_train_sample(rng)
    boxplots(df, cnames, FIG_DIR / "feature_boxplots_train.png")
    tile = PROCESSED_DIR / "train" / f"{args.tile}.npz"
    topdown(tile, cnames, FIG_DIR / f"topdown_{args.tile}.png")
    med, auc = separation_tables(df, names, cnames)

    counts = df["label"].value_counts().sort_index()
    L = ["# Step 3: feature sanity checks", "",
         f"Train split only. Sample: up to {SAMPLE_PER_CLASS:,} points per class "
         f"({', '.join(f'{cnames[c]} {n:,}' for c, n in counts.items())}).", "",
         "Figures: `results/figures/feature_boxplots_train.png`, "
         f"`results/figures/topdown_{args.tile}.png`", "",
         "## Median feature value per class", "", med, "",
         "## One-vs-rest AUC per feature", "",
         "0.5 = the feature alone does not separate this class from the rest; "
         "near 1 = the class has high values; near 0 = the class has low values.", "",
         auc, "",
         "## Runtime and peak memory per file", "",
         "Each file runs in its own process; peak memory is that process's maximum resident size.", "",
         runtime_table(), ""]
    (RESULTS_DIR / "feature_checks.md").write_text("\n".join(L))
    print(f"Wrote {RESULTS_DIR / 'feature_checks.md'} and figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
