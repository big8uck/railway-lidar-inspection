"""Step 4b: targeted improvements, each measured separately on VALIDATION.

Configurations (same RF settings as the selected baseline):
  baseline   21 Step-3 features (existing model and predictions)
  +A         + 5 rail features (src/features_rail.py)
  +A+B       + rail features, raw neighbour counts replaced by ratios
             count_0.10/count_0.50 and count_0.25/count_0.50
  +A+B+C     +A+B predictions, then spatial majority smoothing; radius
             chosen on validation from 0.10, 0.15, 0.25 m
Headline metric: mIoU over classes present in the validation truth.
The test split is never read. Only the best model is kept on disk.

Outputs: results/rf_improvements.md, results/rf_best.json,
         results/figures/rf_rail_crop_<tile>.png,
         data/processed/predictions/validation_<config>/

Usage:
    .venv/bin/python src/improve_rf.py

Plain-language notes
- Count ratios: the raw number of neighbours depends on how far the point
  was from the scanner (near = dense). The ratio "neighbours within 0.10 m
  / neighbours within 0.50 m" mostly cancels that density and keeps the
  shape information (a thin wire has few close neighbours relative to its
  wider neighbourhood; a flat surface has more).
- Smoothing: each voxel takes the most common predicted label among its
  neighbours within r. A lone "Poles" voxel inside a tree is outvoted.
  In a tie the voxel keeps its own label.
"""

from __future__ import annotations

import itertools
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier

from inspect_data import md_table
from pointio import PROJECT_ROOT, RESULTS_DIR
from rfcommon import (
    MODEL_DIR, PRED_DIR, class_names, confusion, count_features, load_extra, load_sample,
    load_xy, miou_present, per_class_metrics, split_files,
)
from runinfo import run_isolated
from sanity_checks import INK2, LABEL_COLOURS
from train_rf import BASE_PARAMS, PER_CLASS, predict_file

SMOOTH_RADII = (0.10, 0.15, 0.25)
CHUNK_NEIGHBOURS = 8_000_000
CONFIGS = {
    "+A": {"extra": True, "ratios": False},
    "+A+B": {"extra": True, "ratios": True},
}
CROP_TILE = "sncf_09"
RUN_KEYS = ("seconds", "peak_mem_mb")  # added by run_isolated


# --------------------------------------------------------------------------- #
# Feature matrices
# --------------------------------------------------------------------------- #
def design(base: np.ndarray, base_names: list[str], extra: np.ndarray | None, extra_names: list[str],
           cfg: dict) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    counts = count_features(base_names)
    for i, n in enumerate(base_names):
        if cfg["ratios"] and n in counts:
            continue
        cols.append(base[:, i])
        names.append(n)
    if cfg["ratios"]:
        c = {n: base[:, base_names.index(n)] for n in counts}
        cols += [c["n_neighbours_0.10"] / c["n_neighbours_0.50"], c["n_neighbours_0.25"] / c["n_neighbours_0.50"]]
        names += ["count_ratio_0.10_0.50", "count_ratio_0.25_0.50"]
    if cfg["extra"]:
        cols += [extra[:, j] for j in range(extra.shape[1])]
        names += extra_names
    return np.column_stack(cols).astype(np.float32), names


def train_matrix(cfg: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    s = load_sample(PER_CLASS)
    base_names = [str(n) for n in s["feature_names"]]
    files = split_files("train")
    extra = None
    extra_names: list[str] = []
    if cfg["extra"]:
        extra = np.empty((len(s["y"]), 5), dtype=np.float32)
        for i, f in enumerate(files):
            m = s["file_id"] == i
            E, extra_names = load_extra(f)
            extra[m] = E[s["row"][m]]
    X, names = design(s["X"], base_names, extra, extra_names, cfg)
    return X, s["y"], names


def split_matrix(path: Path, cfg: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X, y = load_xy(path)
    with np.load(path) as d:
        base_names = [str(n) for n in d["feature_names"]]
    E, en = load_extra(path) if cfg["extra"] else (None, [])
    Xd, names = design(X, base_names, E, en, cfg)
    return Xd, y, names


# --------------------------------------------------------------------------- #
# Jobs (each in its own process)
# --------------------------------------------------------------------------- #
def fit_config(tag: str, cfg: dict, params: dict, model_out: str) -> dict:
    X, y, names = train_matrix(cfg)
    model = RandomForestClassifier(**{**BASE_PARAMS, **params})
    t0 = time.perf_counter()
    model.fit(X, y)
    fit_s = time.perf_counter() - t0
    del X, y
    k = len(class_names())
    cm = np.zeros((k, k), dtype=np.int64)
    out_dir = PRED_DIR / f"validation_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in split_files("validation"):
        Xv, yv, _ = split_matrix(f, cfg)
        pred = predict_file(model, Xv)
        np.savez_compressed(out_dir / f.name, pred=pred)
        cm += confusion(yv, pred, k)
        del Xv
    joblib.dump({"model": model, "features": names, "config": cfg, "params": params}, model_out, compress=3)
    return {"cm": cm.tolist(), "fit_s": fit_s, "features": names,
            "model_mb": Path(model_out).stat().st_size / 1e6}


def smooth_labels(xyz: np.ndarray, pred: np.ndarray, r: float, k: int) -> np.ndarray:
    """Majority label among neighbours within r (3D); ties keep the own label."""
    tree = cKDTree(xyz)
    counts = tree.query_ball_point(xyz, r, return_length=True, workers=-1).astype(np.int64)
    out = np.empty_like(pred)
    ends = np.cumsum(counts)
    start = 0
    while start < len(xyz):
        base = ends[start - 1] if start else 0
        stop = max(int(np.searchsorted(ends, base + CHUNK_NEIGHBOURS, side="right")), start + 1)
        c = counts[start:stop]
        nb = tree.query_ball_point(xyz[start:stop], r, workers=-1, return_sorted=False)
        idx = np.fromiter(itertools.chain.from_iterable(nb), dtype=np.int64, count=int(c.sum()))
        seg = np.repeat(np.arange(stop - start), c)
        votes = np.bincount(seg * k + pred[idx], minlength=(stop - start) * k).reshape(-1, k).astype(float)
        votes[np.arange(stop - start), pred[start:stop]] += 0.5  # tie-break: keep own label
        out[start:stop] = votes.argmax(axis=1)
        start = stop
    return out


def smooth_job(tag: str, radii: tuple[float, ...] = SMOOTH_RADII) -> dict:
    k = len(class_names())
    res = {}
    for r in radii:
        cm = np.zeros((k, k), dtype=np.int64)
        t0 = time.perf_counter()
        out_dir = PRED_DIR / f"validation_{tag}_smooth{r:.2f}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in split_files("validation"):
            with np.load(f) as d:
                xyz, y = d["xyz"].astype(np.float64), d["label"]
            with np.load(PRED_DIR / f"validation_{tag}" / f.name) as d:
                pred = d["pred"]
            sm = smooth_labels(xyz, pred, r, k)
            np.savez_compressed(out_dir / f.name, pred=sm)
            cm += confusion(y, sm, k)
        res[f"{r:.2f}"] = {"cm": cm.tolist(), "seconds": time.perf_counter() - t0}
    return res


# --------------------------------------------------------------------------- #
# Report pieces
# --------------------------------------------------------------------------- #
def row(name: str, cm: np.ndarray, names: list[str], note: str = "") -> dict:
    pc = per_class_metrics(cm, names).set_index("class")
    g, r = names.index("Ground"), names.index("Rail")
    return {"configuration": name, "val mIoU": miou_present(cm), "Rail IoU": pc.loc["Rail", "IoU"],
            "Rail precision": pc.loc["Rail", "precision"], "Poles IoU": pc.loc["Poles", "IoU"],
            "Fence IoU": pc.loc["Fence", "IoU"], "Wires IoU": pc.loc["Wires", "IoU"],
            "Ground→Rail FP": int(cm[g, r]), "note": note}


def rail_crop(tile: str, base_dir: Path, best_dir: Path, best_label: str, names: list[str], out: Path) -> None:
    src = next(p for p in split_files("validation") if p.stem == tile)
    with np.load(src) as d:
        xyz, lab, tdir = d["xyz"].astype(np.float64), d["label"], d["track_dir"]
        hag = d["features"][:, [str(s) for s in d["feature_names"]].index("height_above_ground")]
    preds = {"Baseline": np.load(base_dir / src.name)["pred"], best_label: np.load(best_dir / src.name)["pred"]}
    c = xyz[:, :2] - xyz[:, :2].mean(axis=0)
    u, v = c @ tdir, c @ np.array([-tdir[1], tdir[0]])
    rail = names.index("Rail")
    vr = v[lab == rail]
    # 20 m along the track in the middle of the tile; across: the rails +- 1.5 m.
    win = (np.abs(u) < 10) & (v > np.percentile(vr, 0.5) - 1.5) & (v < np.percentile(vr, 99.5) + 1.5) & (hag < 1.0)
    u, v, z, lab = u[win], v[win], xyz[win, 2], lab[win]
    preds = {k: p[win] for k, p in preds.items()}

    groups = ["Ground", "Vegetation", "Other", "Rail", "Ground predicted as Rail"]
    colours = [LABEL_COLOURS["Ground"], LABEL_COLOURS["Vegetation"], LABEL_COLOURS["Other"],
               LABEL_COLOURS["Rail"], LABEL_COLOURS["Poles"]]  # orange = slot 2
    gmap = {"Ground": 0, "Vegetation": 1, "Rail": 3}
    lut = np.array([gmap.get(n, 2) for n in names])
    g = names.index("Ground")

    def raster(val: np.ndarray, px: float = 0.05) -> tuple[np.ndarray, tuple]:
        i = np.floor((u - u.min()) / px).astype(int)
        j = np.floor((v - v.min()) / px).astype(int)
        img = np.full((j.max() + 1, i.max() + 1), np.nan)
        o = np.argsort(z)
        img[j[o], i[o]] = val[o]
        return img, (0, (i.max() + 1) * px, 0, (j.max() + 1) * px)

    panels = [("Ground truth", lut[lab].astype(float))]
    for k_, p in preds.items():
        val = lut[p].astype(float)
        fp = (lab == g) & (p == rail)
        val[fp] = 4
        panels.append((f"{k_}: {int(fp.sum()):,} Ground voxels predicted as Rail (orange) in this crop", val))
    fig = plt.figure(figsize=(9, 9))
    gs = fig.add_gridspec(3, 1, hspace=0.45)
    cmap = ListedColormap(colours)
    for n_, (title, val) in enumerate(panels):
        ax = fig.add_subplot(gs[n_])
        img, ext = raster(val)
        ax.imshow(img, origin="lower", extent=ext, cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest")
        ax.set_title(title, loc="left", pad=22 if n_ == 0 else 6)
        ax.set_xlabel("along track (m)")
        ax.set_ylabel("across (m)")
        if n_ == 0:
            ax.legend(handles=[Patch(color=c_, label=l_) for l_, c_ in zip(groups, colours)], ncol=5,
                      loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1.2,
                      columnspacing=1.0, borderaxespad=0.2, fontsize=8)
    fig.suptitle(f"Validation tile {tile}: 20 m rail section, voxels < 1 m above ground, top view",
                 x=0.06, y=0.97, ha="left", fontsize=11)
    fig.text(0.06, 0.02, "Wires and poles above 1 m are hidden so the rails are visible.", color=INK2, fontsize=8)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    names = class_names()
    sel = json.loads((RESULTS_DIR / "rf_selected.json").read_text())
    params = {k: sel["params"][k] for k in ("max_features", "max_depth")}
    base_cm = np.load(RESULTS_DIR / "rf_confusion_counts.npz")["validation"]
    print(f"Baseline params {params}; free disk {shutil.disk_usage(MODEL_DIR).free / 1e9:.1f} GB")

    rows = [row("baseline", base_cm, names, "21 Step-3 features")]
    results = {"baseline": {"cm": base_cm, "model": PROJECT_ROOT / sel["model_path"]}}
    for tag, cfg in CONFIGS.items():
        safe = tag.replace("+", "plus")
        print(f"  fitting {tag} ...", end="", flush=True)
        r = run_isolated(fit_config, (safe, cfg, params, str(MODEL_DIR / f"rf_{safe}.joblib")))
        cm = np.array(r["cm"])
        results[tag] = {"cm": cm, "model": MODEL_DIR / f"rf_{safe}.joblib", "pred": PRED_DIR / f"validation_{safe}"}
        rows.append(row(tag, cm, names, f"{len(r['features'])} features"))
        print(f" val mIoU {miou_present(cm):.4f}, fit {r['fit_s']:.0f}s, peak {r['peak_mem_mb']:.0f} MB, "
              f"model {r['model_mb']:.0f} MB", flush=True)

    print("  smoothing +A+B ...", end="", flush=True)
    sm = run_isolated(smooth_job, ("plusAplusB",))
    radii = [r for r in sm if r not in RUN_KEYS]
    srows = [row(f"+A+B+C r={r}", np.array(sm[r]["cm"]), names, f"{sm[r]['seconds']:.0f}s") for r in radii]
    best_r = max(radii, key=lambda r: miou_present(np.array(sm[r]["cm"])))
    print(f" best radius {best_r} m", flush=True)
    rows.append(row(f"+A+B+C (r = {best_r} m)", np.array(sm[best_r]["cm"]), names, "radius chosen on validation"))

    # ---- choose the best configuration; keep only its model --------------------
    table = pd.DataFrame(rows)
    best_i = int(table["val mIoU"].idxmax())
    best_name = table.loc[best_i, "configuration"]
    model_tag = "+A+B" if best_name.startswith("+A+B") else best_name
    keep = Path(results[model_tag]["model"])
    for v in results.values():
        if Path(v["model"]) != keep and Path(v["model"]).exists():
            Path(v["model"]).unlink()
    best_model = MODEL_DIR / "rf_best.joblib"
    keep.replace(best_model)
    for r in radii:  # keep only the chosen smoothed predictions
        if r != best_r:
            shutil.rmtree(PRED_DIR / f"validation_plusAplusB_smooth{r}", ignore_errors=True)
    smooth_radius = float(best_r) if "+C" in best_name else None
    (RESULTS_DIR / "rf_best.json").write_text(json.dumps({
        "configuration": best_name, "model_path": str(best_model.relative_to(PROJECT_ROOT)),
        "feature_config": CONFIGS.get(model_tag, {"extra": False, "ratios": False}),
        "smoothing_radius_m": smooth_radius, "params": {**BASE_PARAMS, **params},
        "val_mIoU_present": float(table.loc[best_i, "val mIoU"]),
        "selected_by": "validation mIoU over present classes; test never used",
    }, indent=2) + "\n")

    best_pred_dir = (PRED_DIR / f"validation_plusAplusB_smooth{best_r}" if "+C" in best_name
                     else results[model_tag].get("pred", PRED_DIR / "validation"))
    rail_crop(CROP_TILE, PRED_DIR / "validation", best_pred_dir, best_name, names,
              RESULTS_DIR / "figures" / f"rf_rail_crop_{CROP_TILE}.png")

    iou = lambda cm: per_class_metrics(cm, names).set_index("class")["IoU"].to_dict()  # noqa: E731
    full = pd.DataFrame([{"configuration": n, **iou(results[n]["cm"])} for n in ("baseline", "+A", "+A+B")]
                        + [{"configuration": rows[-1]["configuration"], **iou(np.array(sm[best_r]["cm"]))}])
    L = ["# Step 4b: targeted improvements (validation only)", "",
         f"Generated by `src/improve_rf.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
         "Metrics on 5 cm voxels; mIoU over classes present in the validation truth (all 8). "
         "The test split was not read.", "",
         f"Same Random Forest settings for every row: {json.dumps({**BASE_PARAMS, **params})}, "
         "class-balanced train sample (≤ 200k voxels per class).", "",
         "## Main table", "", md_table(table, "{:.4f}"), "",
         f"**Best: {best_name}.** Only its model is kept: `{best_model.relative_to(PROJECT_ROOT)}`.", "",
         "## Smoothing radius (applied to +A+B predictions)", "", md_table(pd.DataFrame(srows), "{:.4f}"), "",
         "## IoU of every class", "", md_table(full, "{:.4f}"), "",
         f"Figure: `results/figures/rf_rail_crop_{CROP_TILE}.png` (baseline vs best, 20 m rail section).", ""]
    (RESULTS_DIR / "rf_improvements.md").write_text("\n".join(L))
    print(f"Wrote {RESULTS_DIR / 'rf_improvements.md'}; best = {best_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
