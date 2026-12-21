"""Step 4b: evaluate the selected Random Forest on validation and test.

  - predict every 5 cm voxel of validation and test; save compressed uint8
    predictions to data/processed/predictions/<split>/<name>.npz
  - per-class IoU, precision, recall, mIoU (validation and test)
  - test mIoU with and without Signalling (test has no Signalling voxels)
  - row-normalised confusion matrix (test)
  - permutation importance on a class-balanced validation sample
  - top-down render of one test tile: truth, prediction, errors only
  - training/prediction time, model size, peak memory; tuning and ablations
Report: results/rf_baseline.md (+ figures in results/figures/).

Usage:
    .venv/bin/python src/evaluate.py [--tile sncf_08]

Plain-language notes
- Permutation importance: shuffle one feature's column (break its link to
  the labels) and measure how much validation mIoU drops. A big drop means
  the model relies on that feature. Unlike the "impurity" importance built
  into Random Forests, it is measured on held-out data and is not biased
  towards features with many distinct values. Caveat: if two features carry
  the same information (e.g. linearity at 0.25 and 0.50 m), shuffling one
  barely hurts because the other covers for it, so both can look unimportant.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.inspection import permutation_importance

from inspect_data import md_table
from pointio import PROJECT_ROOT, RESULTS_DIR
from rfcommon import (
    PRED_DIR, SEED, class_names, column_indices, confusion, load_xy, miou, miou_score,
    per_class_metrics, split_files,
)
from runinfo import run_isolated
from sanity_checks import BOX_EDGE, BOX_FILL, GRID, INK, INK2, LABEL_COLOURS, SEQ, raster_top
from train_rf import predict_file

FIG_DIR = RESULTS_DIR / "figures"
PERM_PER_CLASS = 20_000
PERM_REPEATS = 3


def load_selected() -> tuple[dict, dict]:
    info = json.loads((RESULTS_DIR / "rf_selected.json").read_text())
    bundle = joblib.load(PROJECT_ROOT / info["model_path"])
    return info, bundle


def cols_for(bundle: dict) -> list[int]:
    """Column indices of the model's features in the stored feature matrix."""
    with np.load(split_files("validation")[0]) as d:
        all_names = [str(s) for s in d["feature_names"]]
    drop = [n for n in all_names if n not in bundle["features"]]
    return column_indices(all_names, drop)


# --------------------------------------------------------------------------- #
# Jobs that load the model (each in its own process)
# --------------------------------------------------------------------------- #
def predict_split(split: str) -> dict:
    _, bundle = load_selected()
    model, cols = bundle["model"], cols_for(bundle)
    k = len(class_names())
    cm = np.zeros((k, k), dtype=np.int64)
    per_file = {}
    t0 = time.perf_counter()
    for f in split_files(split):
        X, y = load_xy(f)
        pred = predict_file(model, X[:, cols])
        out = PRED_DIR / split / f.name
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, pred=pred)
        c = confusion(y, pred, k)
        cm += c
        per_file[f.stem] = {"voxels": int(len(y)), "mIoU": miou(c)}
        del X, y, pred
    return {"cm": cm.tolist(), "predict_s": time.perf_counter() - t0, "per_file": per_file}


def perm_importance() -> dict:
    """Permutation importance (mIoU drop) on a class-balanced validation sample."""
    _, bundle = load_selected()
    model, cols = bundle["model"], cols_for(bundle)
    k = len(class_names())
    rng = np.random.default_rng(SEED)
    Xs, ys = [], []
    for f in split_files("validation"):
        X, y = load_xy(f)
        Xs.append(X[:, cols])
        ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    del Xs, ys
    keep = np.concatenate([
        idx if len(idx) <= PERM_PER_CLASS else rng.choice(idx, PERM_PER_CLASS, replace=False)
        for idx in (np.flatnonzero(y == c) for c in np.unique(y))])
    X, y = X[keep], y[keep]
    t0 = time.perf_counter()
    r = permutation_importance(model, X, y, scoring=lambda est, A, b: miou_score(b, est.predict(A), k),
                               n_repeats=PERM_REPEATS, random_state=SEED, n_jobs=1)
    return {"features": bundle["features"], "mean": r.importances_mean.tolist(),
            "std": r.importances_std.tolist(), "n": int(len(y)),
            "baseline_mIoU": miou_score(y, model.predict(X), k), "seconds": time.perf_counter() - t0}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_confusion(cm: np.ndarray, names: list[str], out, title: str) -> None:
    support = cm.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.where(support > 0, cm / support, np.nan)
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1)
    k = len(names)
    for i in range(k):
        for j in range(k):
            v = norm[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", color=INK2, fontsize=8)
            elif v >= 0.005:
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 else INK)
    ax.set_xticks(range(k), names, rotation=40, ha="right")
    ax.set_yticks(range(k), [f"{n} ({support[i, 0]:,})" for i, n in enumerate(names)])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class (voxels)")
    ax.set_title(title, loc="left")
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("share of the true class (row sums to 100 %)")
    fig.text(0.01, 0.01, "Numbers are % of each true class. '–' = class absent from this split.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_importance(imp: dict, out) -> None:
    order = np.argsort(imp["mean"])
    f = np.array(imp["features"])[order]
    m = np.array(imp["mean"])[order]
    s = np.array(imp["std"])[order]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.barh(range(len(f)), m, xerr=s, color=BOX_FILL, edgecolor=BOX_EDGE, linewidth=0.8,
            error_kw=dict(ecolor=INK2, lw=1, capsize=2), height=0.7)
    ax.set_yticks(range(len(f)), f)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("drop in mIoU when the feature is shuffled")
    ax.set_title(f"Permutation importance (validation, balanced sample of {imp['n']:,} voxels, "
                 f"{PERM_REPEATS} repeats)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_topdown_errors(tile: str, names: list[str], out) -> dict:
    src = next(p for p in split_files("test") if p.stem == tile)
    with np.load(src) as d:
        xyz, lab, tdir = d["xyz"].astype(np.float64), d["label"], d["track_dir"]
    with np.load(PRED_DIR / "test" / src.name) as d:
        pred = d["pred"]
    c = xyz[:, :2] - xyz[:, :2].mean(axis=0)
    u, v, z = c @ tdir, c @ np.array([-tdir[1], tdir[0]]), xyz[:, 2]

    group = {"Ground": 0, "Vegetation": 1, "Rail": 3, "Poles": 4, "Wires": 5}
    order_names = ["Ground", "Vegetation", "Other", "Rail", "Poles", "Wires"]
    lut = np.array([group.get(n, 2) for n in names])
    t_img, ext = raster_top(u, v, z, lut[lab].astype(float), 0.10)
    p_img, _ = raster_top(u, v, z, lut[pred].astype(float), 0.10)
    wrong = pred != lab
    # Errors view: wrong voxels coloured by their TRUE class; right ones pale.
    # Wrong voxels are drawn on top so a correct canopy does not hide them.
    e_val = np.where(wrong, lut[lab], 6).astype(float)
    e_img, _ = raster_top(u, v, np.where(wrong, z + 1000, z), e_val, 0.10)

    cmap6 = ListedColormap([LABEL_COLOURS[n] for n in order_names])
    cmap7 = ListedColormap([LABEL_COLOURS[n] for n in order_names] + ["#f3f3f3"])
    fig = plt.figure(figsize=(8.6, 12))
    gs = fig.add_gridspec(3, 1, hspace=0.42)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    axes[0].imshow(t_img, origin="lower", extent=ext, cmap=cmap6, vmin=-0.5, vmax=5.5, interpolation="nearest")
    axes[0].set_title("Ground truth (highest voxel per 10 cm pixel)", loc="left", pad=22)
    axes[0].legend(handles=[Patch(color=LABEL_COLOURS[n], label=n) for n in order_names],
                   ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False,
                   handlelength=1.2, columnspacing=1.2, borderaxespad=0.2)
    axes[1].imshow(p_img, origin="lower", extent=ext, cmap=cmap6, vmin=-0.5, vmax=5.5, interpolation="nearest")
    axes[1].set_title("Random Forest prediction", loc="left")
    axes[2].imshow(e_img, origin="lower", extent=ext, cmap=cmap7, vmin=-0.5, vmax=6.5, interpolation="nearest")
    axes[2].set_title(f"Errors only, coloured by TRUE class ({100 * wrong.mean():.1f} % of voxels wrong; "
                      "pale = correct)", loc="left")
    for ax in axes:
        ax.set_xlabel("along track (m)")
        ax.set_ylabel("across (m)")
    fig.suptitle(f"Test tile {tile}: truth, prediction, errors", x=0.06, y=0.95, ha="left", fontsize=11)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return {"tile": tile, "error_pct": float(100 * wrong.mean())}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def ablation_table(path) -> str:
    if not path.exists():
        return "Not run."
    abl = pd.read_csv(path)
    ref = abl.iloc[0]
    rows = []
    for _, d in abl.iterrows():
        rows.append({
            "run": d["run"], "dropped": d["dropped"],
            "val mIoU": f"{d['val_mIoU']:.4f}", "Δ mIoU": f"{d['val_mIoU'] - ref['val_mIoU']:+.4f}",
            "Rail IoU": f"{d['IoU Rail']:.4f}", "Δ Rail": f"{d['IoU Rail'] - ref['IoU Rail']:+.4f}",
            "Wires IoU": f"{d['IoU Wires']:.4f}", "Δ Wires": f"{d['IoU Wires'] - ref['IoU Wires']:+.4f}",
        })
    return md_table(pd.DataFrame(rows))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", default="sncf_08", help="test tile for the error render")
    args = ap.parse_args(argv)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = class_names()
    sig = names.index("Signalling")
    info = json.loads((RESULTS_DIR / "rf_selected.json").read_text())

    res = {}
    for split in ("validation", "test"):
        print(f"  predicting {split} ...", end="", flush=True)
        res[split] = run_isolated(predict_split, (split,))
        print(f" {res[split]['predict_s']:.0f}s, peak {res[split]['peak_mem_mb']:.0f} MB", flush=True)
    cm_val, cm_test = np.array(res["validation"]["cm"]), np.array(res["test"]["cm"])
    np.savez_compressed(RESULTS_DIR / "rf_confusion_counts.npz", validation=cm_val, test=cm_test,
                        classes=np.array(names))

    print("  permutation importance ...", end="", flush=True)
    imp = run_isolated(perm_importance, ())
    print(f" {imp['seconds']:.0f}s", flush=True)

    plot_confusion(cm_test, names, FIG_DIR / "rf_confusion_test.png",
                   "Test confusion matrix, Random Forest baseline (5 cm voxels)")
    plot_confusion(cm_val, names, FIG_DIR / "rf_confusion_validation.png",
                   "Validation confusion matrix, Random Forest baseline (5 cm voxels)")
    plot_importance(imp, FIG_DIR / "rf_permutation_importance.png")
    render = plot_topdown_errors(args.tile, names, FIG_DIR / f"rf_topdown_errors_{args.tile}.png")

    tun = pd.read_csv(RESULTS_DIR / "rf_tuning.csv")
    tun_t = tun[["run", "max_features", "max_depth", "val_mIoU", "fit_s", "peak_mem_mb", "n_nodes", "model_mb"]]
    imp_df = pd.DataFrame({"feature": imp["features"], "mIoU drop (mean)": imp["mean"],
                           "std": imp["std"]}).sort_values("mIoU drop (mean)", ascending=False)
    pf = pd.DataFrame([{"split": s, "file": f, **v} for s in res for f, v in res[s]["per_file"].items()])

    L = ["# Step 4: Random Forest baseline", "",
         f"Generated by `src/evaluate.py` on {time.strftime('%Y-%m-%d %H:%M')}.",
         "**All metrics are on 5 cm voxels, not raw points.**", "",
         "## Setup", "",
         f"- Training data: class-balanced sample from TRAIN only, up to {info['per_class_cap']:,} voxels "
         f"per class ({info['train_sample_voxels']:,} voxels in total), seed {SEED}.",
         f"- Model: `RandomForestClassifier` with {json.dumps(info['params'])}.",
         f"- Features: all {len(info['features'])} features from Step 3, unchanged.",
         "- Selection: best validation mIoU over the grid below. The test split was not used for any decision.",
         "", "### Tuning grid (validation)", "", md_table(tun_t, "{:.4f}"), "",
         "## Results", "",
         "| split | mIoU | mIoU without Signalling |", "|---|---|---|",
         f"| validation | {miou(cm_val):.4f} | {miou(cm_val, exclude=(sig,)):.4f} |",
         f"| test | {miou(cm_test):.4f} | {miou(cm_test, exclude=(sig,)):.4f} |", "",
         "Test has no Signalling voxels. 'mIoU' on test still counts Signalling as IoU = 0 if the model "
         "predicts any Signalling there (all such predictions are false positives); "
         "'without Signalling' leaves that class out of the mean.", "",
         "### Validation per class", "", md_table(per_class_metrics(cm_val, names), "{:.3f}"), "",
         "### Test per class", "", md_table(per_class_metrics(cm_test, names), "{:.3f}"), "",
         "### mIoU per file", "", md_table(pf, "{:.4f}"), "",
         "Figures: `results/figures/rf_confusion_test.png` (row-normalised), "
         "`results/figures/rf_confusion_validation.png`, "
         f"`results/figures/rf_topdown_errors_{args.tile}.png` "
         f"({render['error_pct']:.1f} % of that tile's voxels wrong).", "",
         "## Permutation importance (validation)", "",
         f"Class-balanced validation sample of {imp['n']:,} voxels (≤ {PERM_PER_CLASS:,} per class), "
         f"{PERM_REPEATS} repeats, score = mIoU on that sample (baseline {imp['baseline_mIoU']:.4f}). "
         "Correlated features share credit, so a low value does not prove a feature is useless.", "",
         md_table(imp_df, "{:.4f}"), "", "Figure: `results/figures/rf_permutation_importance.png`", "",
         "## Ablations (validation; same settings, retrained)", "",
         "Δ = change against the model with all features.", "",
         ablation_table(RESULTS_DIR / "rf_ablations.csv"), "",
         "## Cost", "",
         f"- Training (selected model): {info['fit_s']:.0f} s on 8 CPU cores; "
         f"peak memory {info['peak_mem_mb_fit_and_val_predict']:,.0f} MB (fit + validation prediction).",
         f"- Model: {info['n_nodes']:,} tree nodes; {info['model_mb_compressed']:.0f} MB on disk (joblib, compressed).",
         f"- Prediction: validation {res['validation']['predict_s']:.0f} s "
         f"(peak {res['validation']['peak_mem_mb']:,.0f} MB), test {res['test']['predict_s']:.0f} s "
         f"(peak {res['test']['peak_mem_mb']:,.0f} MB), including model loading.",
         f"- Permutation importance: {imp['seconds']:.0f} s.", ""]
    (RESULTS_DIR / "rf_baseline.md").write_text("\n".join(L))
    print(f"Wrote {RESULTS_DIR / 'rf_baseline.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
