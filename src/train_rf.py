"""Step 4a: Random Forest baseline, light tuning and ablations.

  1. Class-balanced training sample from TRAIN only (<= 200k voxels per
     class, all voxels of rarer classes), fixed seed.
  2. RandomForestClassifier(n_estimators=200, min_samples_leaf=5).
  3. Grid on VALIDATION only: max_features {sqrt, 0.3} x max_depth {None, 20}.
     Pick the best validation mIoU. The test split is never read here.
  4. Ablations with the chosen settings: no RGB, no neighbour counts, no both.

Outputs:
  data/processed/models/rf_selected.joblib   chosen model (compressed)
  results/rf_tuning.csv, results/rf_ablations.csv, results/rf_selected.json

Usage:
    .venv/bin/python src/train_rf.py

Plain-language notes
- A Random Forest is many decision trees, each trained on a random resample
  of the data and a random subset of features at each split; the forest
  votes. max_features = how many features each split may look at;
  max_depth = how many questions a tree may ask in a row.
- Class-balanced sampling: if we trained on the natural mix (~80 %
  Vegetation), the forest would learn that "Vegetation" is almost always a
  safe answer. Equal-ish counts per class force it to learn the rare ones.
- Each fit runs in its own process (src/runinfo.py) so time and peak memory
  are measured per fit and memory is released afterwards.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pointio import PROJECT_ROOT, RESULTS_DIR
from rfcommon import (
    MODEL_DIR, RGB_FEATURES, SEED, class_names, column_indices, confusion, count_features,
    feature_names, load_sample, load_xy, miou, per_class_metrics, split_files,
)
from runinfo import run_isolated

PER_CLASS = 200_000
BASE_PARAMS = {"n_estimators": 200, "min_samples_leaf": 5, "n_jobs": -1, "random_state": SEED}
GRID = [{"max_features": mf, "max_depth": md} for mf in ("sqrt", 0.3) for md in (None, 20)]
PREDICT_CHUNK = 1_000_000


def predict_file(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    out = np.empty(len(X), dtype=np.uint8)
    for s in range(0, len(X), PREDICT_CHUNK):
        out[s:s + PREDICT_CHUNK] = model.predict(X[s:s + PREDICT_CHUNK])
    return out


def fit_and_validate(params: dict, drop: list[str], model_out: str | None) -> dict:
    """Fit on the balanced train sample; confusion matrix on all validation voxels."""
    s = load_sample(PER_CLASS)
    names = [str(n) for n in s["feature_names"]]
    cols = column_indices(names, drop)
    k = len(class_names())

    model = RandomForestClassifier(**BASE_PARAMS, **params)
    t0 = time.perf_counter()
    model.fit(s["X"][:, cols], s["y"])
    fit_s = time.perf_counter() - t0
    n_train = len(s["y"])
    del s

    t0 = time.perf_counter()
    cm = np.zeros((k, k), dtype=np.int64)
    for f in split_files("validation"):
        X, y = load_xy(f)
        cm += confusion(y, predict_file(model, X[:, cols]), k)
        del X, y
    pred_s = time.perf_counter() - t0

    out = {"fit_s": fit_s, "predict_val_s": pred_s, "n_train": n_train,
           "n_nodes": int(sum(e.tree_.node_count for e in model.estimators_)),
           "cm": cm.tolist(), "val_mIoU": miou(cm)}
    if model_out:
        Path(model_out).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "features": [names[i] for i in cols], "params": params},
                    model_out, compress=3)
        out["model_mb"] = Path(model_out).stat().st_size / 1e6
    return out


def summarise(tag: str, params: dict, drop: list[str], r: dict, names: list[str]) -> dict:
    pc = per_class_metrics(np.array(r["cm"]), names).set_index("class")
    row = {"run": tag, "max_features": params["max_features"], "max_depth": params["max_depth"],
           "dropped": ", ".join(drop) or "-", "val_mIoU": r["val_mIoU"]}
    row.update({f"IoU {c}": pc.loc[c, "IoU"] for c in names})
    row.update({"fit_s": r["fit_s"], "predict_val_s": r["predict_val_s"], "peak_mem_mb": r["peak_mem_mb"],
                "n_nodes": r["n_nodes"], "model_mb": r.get("model_mb", np.nan)})
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-ablations", action="store_true")
    args = ap.parse_args(argv)

    names = class_names()
    feats = feature_names()
    s = load_sample(PER_CLASS)  # build the cache once, in this process
    print(f"Train sample: {len(s['y']):,} voxels, per class {np.bincount(s['y']).tolist()}")
    del s
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    selected = MODEL_DIR / "rf_selected.joblib"

    # ---- Grid on validation ------------------------------------------------
    rows, best = [], None
    for i, p in enumerate(GRID):
        tmp = MODEL_DIR / f"rf_grid_{i}.joblib"
        print(f"  grid {p} ...", end="", flush=True)
        r = run_isolated(fit_and_validate, (p, [], str(tmp)))
        rows.append(summarise(f"grid_{i}", p, [], r, names))
        print(f" val mIoU {r['val_mIoU']:.4f}, fit {r['fit_s']:.0f}s, peak {r['peak_mem_mb']:.0f} MB, "
              f"model {r['model_mb']:.0f} MB", flush=True)
        # Keep only the best model on disk (disk is nearly full).
        if best is None or r["val_mIoU"] > best[1]["val_mIoU"]:
            if best is not None:
                best[2].unlink(missing_ok=True)
            best = (p, r, tmp)
        else:
            tmp.unlink(missing_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "rf_tuning.csv", index=False)
    best_params, best_r, best_path = best
    best_path.replace(selected)
    print(f"Selected {best_params} (validation mIoU {best_r['val_mIoU']:.4f})")

    (RESULTS_DIR / "rf_selected.json").write_text(json.dumps({
        "params": {**BASE_PARAMS, **best_params}, "features": feats,
        "model_path": str(selected.relative_to(PROJECT_ROOT)),
        "train_sample_voxels": best_r["n_train"], "per_class_cap": PER_CLASS,
        "fit_s": best_r["fit_s"], "peak_mem_mb_fit_and_val_predict": best_r["peak_mem_mb"],
        "model_mb_compressed": best_r["model_mb"], "n_nodes": best_r["n_nodes"],
        "val_mIoU": best_r["val_mIoU"], "selected_by": "validation mIoU (test never used)",
    }, indent=2) + "\n")

    # ---- Ablations (same settings, retrain) -------------------------------
    if not args.skip_ablations:
        abl = {"no_rgb": list(RGB_FEATURES), "no_counts": count_features(feats),
               "no_rgb_no_counts": list(RGB_FEATURES) + count_features(feats)}
        arows = [summarise("all_features", best_params, [], best_r, names)]
        for tag, drop in abl.items():
            print(f"  ablation {tag} ...", end="", flush=True)
            r = run_isolated(fit_and_validate, (best_params, drop, None))
            arows.append(summarise(tag, best_params, drop, r, names))
            print(f" val mIoU {r['val_mIoU']:.4f}", flush=True)
        pd.DataFrame(arows).to_csv(RESULTS_DIR / "rf_ablations.csv", index=False)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
