"""Step 5: evaluate the FROZEN final configuration (results/rf_best.json).

Run this ONCE on test, after the final configuration was chosen on validation
(src/select_final.py). It never changes the choice.

  - features: the 21 Step-3 features + the 5 rail features
    (data/processed/features_extra/, src/features_rail.py), built exactly
    as in training (improve_rf.design)
  - predict validation and test; apply the smoothing step if the config has
    one; save compressed uint8 predictions to
    data/processed/predictions/<split>_final/<name>.npz
  - per-class IoU, precision, recall, mIoU over classes present in the truth
  - side by side with the baseline (results/rf_confusion_counts.npz and the
    baseline predictions in data/processed/predictions/<split>/)
  - Ground->Rail false positives and the share within 10 cm of a true rail
  - confusion matrix (test) and a top-down render of one test tile
Report: results/final_test.md (+ figures in results/figures/).

The Step-4 baseline report (results/rf_baseline.md) was written by an
earlier version of this script (git history, commit b3268ba); it is not
overwritten.

Usage:
    .venv/bin/python src/evaluate.py [--tile sncf_08]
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
from scipy.spatial import cKDTree

from improve_rf import smooth_labels, split_matrix
from inspect_data import md_table
from pointio import PROJECT_ROOT, RESULTS_DIR
from rfcommon import PRED_DIR, class_names, confusion, miou_present, per_class_metrics, split_files
from runinfo import run_isolated
from sanity_checks import INK, INK2, LABEL_COLOURS, SEQ, raster_top
from train_rf import predict_file

FIG_DIR = RESULTS_DIR / "figures"
NEAR_RAIL_M = 0.10


def load_final() -> tuple[dict, dict]:
    info = json.loads((RESULTS_DIR / "rf_best.json").read_text())
    if not info.get("frozen"):
        raise SystemExit("rf_best.json is not frozen: run src/select_final.py first (validation only).")
    return info, joblib.load(PROJECT_ROOT / info["model_path"])


def near_rail(xyz: np.ndarray, lab: np.ndarray, pred: np.ndarray, g: int, r: int) -> tuple[int, int]:
    """Ground->Rail false positives and how many lie within 10 cm (3D) of a true rail voxel."""
    fp = (lab == g) & (pred == r)
    if not fp.any():
        return 0, 0
    d, _ = cKDTree(xyz[lab == r]).query(xyz[fp], distance_upper_bound=NEAR_RAIL_M + 1e-6, workers=-1)
    return int(fp.sum()), int((d <= NEAR_RAIL_M).sum())


# --------------------------------------------------------------------------- #
# Job that loads the model (own process)
# --------------------------------------------------------------------------- #
def predict_split(split: str) -> dict:
    info, bundle = load_final()
    model, cfg, radius = bundle["model"], bundle["config"], info["smoothing_radius_m"]
    names = class_names()
    k, g, r = len(names), names.index("Ground"), names.index("Rail")
    cm = np.zeros((k, k), dtype=np.int64)
    per_file, fp_stats = {}, {"final": [0, 0], "baseline": [0, 0]}
    out_dir = PRED_DIR / f"{split}_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for f in split_files(split):
        X, y, fnames = split_matrix(f, cfg)
        if fnames != bundle["features"]:
            raise SystemExit(f"Feature mismatch for {f.name}: {fnames} vs {bundle['features']}")
        pred = predict_file(model, X)
        del X
        with np.load(f) as d:
            xyz = d["xyz"].astype(np.float64)
        if radius:
            pred = smooth_labels(xyz, pred, radius, k)
        np.savez_compressed(out_dir / f.name, pred=pred)
        c = confusion(y, pred, k)
        cm += c
        per_file[f.stem] = {"voxels": int(len(y)), "mIoU (present)": miou_present(c)}
        for tag, p in (("final", pred), ("baseline", np.load(PRED_DIR / split / f.name)["pred"])):
            a, b = near_rail(xyz, y, p, g, r)
            fp_stats[tag][0] += a
            fp_stats[tag][1] += b
        del xyz, y, pred
    return {"cm": cm.tolist(), "seconds": time.perf_counter() - t0, "per_file": per_file, "fp": fp_stats}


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


def plot_topdown_errors(tile: str, names: list[str], pred_dir, label: str, out) -> dict:
    src = next(p for p in split_files("test") if p.stem == tile)
    with np.load(src) as d:
        xyz, lab, tdir = d["xyz"].astype(np.float64), d["label"], d["track_dir"]
    with np.load(pred_dir / src.name) as d:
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
    axes[1].set_title(f"Prediction: Random Forest {label}", loc="left")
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
def side_by_side(cm_b: np.ndarray, cm_f: np.ndarray, names: list[str]) -> pd.DataFrame:
    b = per_class_metrics(cm_b, names).set_index("class")
    f = per_class_metrics(cm_f, names).set_index("class")
    rows = []
    for n in names:
        absent = cm_f[names.index(n)].sum() == 0
        cell = (lambda x: "–") if absent else (lambda x: f"{x:.3f}")  # noqa: E731
        rows.append({"class": n, "true voxels": int(cm_f[names.index(n)].sum()),
                     "IoU baseline": cell(b.loc[n, "IoU"]), "IoU final": cell(f.loc[n, "IoU"]),
                     "Δ IoU": "–" if absent else f"{f.loc[n, 'IoU'] - b.loc[n, 'IoU']:+.3f}",
                     "precision baseline": cell(b.loc[n, "precision"]), "precision final": cell(f.loc[n, "precision"]),
                     "recall baseline": cell(b.loc[n, "recall"]), "recall final": cell(f.loc[n, "recall"])})
    return pd.DataFrame(rows)


def fp_line(name: str, fp: list[int]) -> str:
    share = 100 * fp[1] / fp[0] if fp[0] else float("nan")
    return f"| {name} | {fp[0]:,} | {fp[1]:,} | {share:.1f} % |"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", default="sncf_08", help="test tile for the error render")
    args = ap.parse_args(argv)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = class_names()
    info, _ = load_final()
    label = info["configuration"]
    radius_txt = f"{info['smoothing_radius_m']:.2f} m" if info["smoothing_radius_m"] else "none"
    base =np.load(RESULTS_DIR / "rf_confusion_counts.npz")

    res = {}
    for split in ("validation", "test"):
        print(f"  predicting {split} ...", end="", flush=True)
        res[split] = run_isolated(predict_split, (split,))
        print(f" {res[split]['seconds']:.0f}s, peak {res[split]['peak_mem_mb']:.0f} MB, "
              f"mIoU {miou_present(np.array(res[split]['cm'])):.4f}", flush=True)
    cm = {s: np.array(res[s]["cm"]) for s in res}
    np.savez_compressed(RESULTS_DIR / "final_confusion_counts.npz", validation=cm["validation"], test=cm["test"],
                        classes=np.array(names))
    if abs(miou_present(cm["validation"]) - info["val_mIoU_present"]) > 1e-6:
        print(f"WARNING: validation mIoU {miou_present(cm['validation']):.6f} differs from rf_best.json "
              f"{info['val_mIoU_present']:.6f}")

    plot_confusion(cm["test"], names, FIG_DIR / "final_confusion_test.png",
                   f"Test confusion matrix, final Random Forest {label} (5 cm voxels)")
    render = plot_topdown_errors(args.tile, names, PRED_DIR / "test_final", label,
                                 FIG_DIR / f"final_topdown_errors_{args.tile}.png")

    g, r = names.index("Ground"), names.index("Rail")
    absent = [n for i, n in enumerate(names) if cm["test"][i].sum() == 0]
    pf = pd.DataFrame([{"split": s, "file": f, **v} for s in res for f, v in res[s]["per_file"].items()])
    L = ["# Step 5: final model on the test split (one-time evaluation)", "",
         f"Generated by `src/evaluate.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
         "**All metrics are on 5 cm voxels, not raw points.**", "",
         "## Setup", "",
         f"- Final configuration (frozen before this run, chosen on validation): **{label}**. "
         f"{info.get('choice_reason', '')}",
         f"- Model: `{info['model_path']}`, `RandomForestClassifier` with {json.dumps(info['params'])}; "
         "21 Step-3 features + 5 rail features (track alignment and vertical-cylinder z features).",
         f"- Smoothing radius: {radius_txt} (majority label within the radius, after the Random Forest).",
         "- Baseline: the Step-4 Random Forest (21 features), from `results/rf_baseline.md`.",
         f"- Headline metric: mIoU over the classes present in the split's ground truth. "
         f"Absent from test: {', '.join(absent) or 'none'}.", "",
         "## Headline", "",
         "| split | baseline mIoU | final mIoU | Δ |", "|---|---|---|---|"]
    for s in ("validation", "test"):
        mb, mf = miou_present(base[s]), miou_present(cm[s])
        L.append(f"| {s} | {mb:.4f} | {mf:.4f} | {mf - mb:+.4f} |")
    L += ["", "## Test per class (baseline vs final)", "", md_table(side_by_side(base["test"], cm["test"], names)), "",
          "'–' = class absent from the test truth (not part of the mIoU).", "",
          "## Ground → Rail false positives (test)", "",
          f"Ground voxels predicted as Rail, and how many lie within {100 * NEAR_RAIL_M:.0f} cm (3D) "
          "of a voxel labelled Rail.", "",
          "| model | Ground→Rail FP | within 10 cm of a true rail | share |", "|---|---|---|---|",
          fp_line("baseline", res["test"]["fp"]["baseline"]), fp_line(f"final {label}", res["test"]["fp"]["final"]),
          "", f"Confusion-matrix check: final Ground→Rail = {int(cm['test'][g, r]):,}.", "",
          "## mIoU per file (final)", "", md_table(pf, "{:.4f}"), "",
          "## Figures", "",
          "- `results/figures/final_confusion_test.png`: row-normalised test confusion matrix.",
          f"- `results/figures/final_topdown_errors_{args.tile}.png`: truth, prediction and errors "
          f"({render['error_pct']:.1f} % of that tile's voxels wrong).", "",
          "## Cost", "",
          f"- Prediction (features loaded, model, smoothing, near-rail check): validation "
          f"{res['validation']['seconds']:.0f} s (peak {res['validation']['peak_mem_mb']:,.0f} MB), "
          f"test {res['test']['seconds']:.0f} s (peak {res['test']['peak_mem_mb']:,.0f} MB).", ""]
    (RESULTS_DIR / "final_test.md").write_text("\n".join(L))
    print(f"Wrote {RESULTS_DIR / 'final_test.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
