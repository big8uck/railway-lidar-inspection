"""Follow-up to Experiment 3: train on randomly thinned scans. Does that fix the failure at 10 % density?

Same features (+A), forest settings, smoothing and number of training rows per
class as the frozen model. Only the density of the training scans changes. The
frozen model is not replaced. Validation only; the test split is never read.

Usage:
    .venv/bin/python src/density_aug.py --step train    # thinned train tiles, fit
    .venv/bin/python src/density_aug.py --step eval     # degraded validation tiles
    .venv/bin/python src/density_aug.py --step report   # results/density_aug.md

Plain-language notes
- Each train tile gets 3 thinned copies. The kept share is random (log-uniform)
  in 50-100 %, 22-50 % and 7-22 %, so the model sees many densities.
- A quarter of the training rows of each class comes from each density level
  (original + 3). If a level has too few rows, original rows fill the gap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import rfcommon
from features import features_file
from improve_rf import CONFIGS, smooth_labels, split_matrix, train_matrix
from pointio import find_data_dir, load_points
from preprocess import BLOCK_M, VOXEL_M, load_mapping, load_offset, preprocess_file
from rfcommon import class_names, confusion, miou_present, split_files
from robustness import CONTROL, SETTINGS, degrade_job
from runinfo import run_isolated
from synthetic import (
    EXTRA, SYN_DIR, cached, check_space, clean_npz, cleanup, measure_job, paths, rail_job, raw_path, store, tiles,
    write_ply,
)
from train_rf import BASE_PARAMS, predict_file

SEED = 7
LEVELS = {"thin_a": (0.50, 1.00), "thin_b": (0.22, 0.50), "thin_c": (0.07, 0.22)}
EVAL = (CONTROL, "keep50", "keep25", "keep10")
MODEL = SYN_DIR / "rf_density.joblib"
INFO = SYN_DIR / "metrics" / "density_train.json"


def train_tiles() -> list[str]:
    return [p.stem for p in split_files("train")]


def kept_share(level: str, tile: str) -> float:
    rng = np.random.default_rng([SEED, list(LEVELS).index(level), train_tiles().index(tile)])
    return float(np.exp(rng.uniform(*np.log(LEVELS[level]))))


def thin_job(level: str, tile: str) -> dict:
    src = find_data_dir() / "train" / f"{tile}.ply"
    arr, _, _ = load_points(src)
    rng = np.random.default_rng([SEED, 100 + list(LEVELS).index(level), train_tiles().index(tile)])
    pts = np.array(arr[rng.random(len(arr)) < kept_share(level, tile)])
    write_ply(pts, src, paths(level, tile)["ply"])
    return {"kept": len(pts)}


def has_features(npz: Path) -> bool:
    """True if the voxel file exists and already holds the 21 base features (files are written atomically)."""
    if not npz.exists():
        return False
    with np.load(npz) as d:
        return "features" in d.files


def make_features(run: str, tile: str, split: str) -> float:
    """PLY -> voxels -> all features, with the unchanged pipeline steps."""
    p = paths(run, tile)
    if has_features(p["npz"]):  # interrupted run: only the rail features are missing
        return run_isolated(rail_job, (run, tile))["seconds"]
    raw_to_id, _ = load_mapping()
    jobs = [(preprocess_file, (str(p["ply"]), split, load_offset().tolist(), raw_to_id, VOXEL_M, BLOCK_M,
                               str(p["npz"]))),
            (features_file, (str(p["npz"]),)), (rail_job, (run, tile))]
    return sum(run_isolated(f, a)["seconds"] for f, a in jobs)


def fit_job(out: str) -> dict:
    """Same rows per class as the frozen model's sample, spread over 4 density levels."""
    X0, y0, names = train_matrix(CONFIGS["+A"])
    rfcommon.EXTRA_DIR = EXTRA
    rng = np.random.default_rng(SEED)
    n = np.bincount(y0, minlength=len(class_names()))
    quota = n // (len(LEVELS) + 1)
    Xs, ys, used = [], [], {}
    for level in LEVELS:
        # Choose the rows from the labels alone, then load one tile at a time (8 GB RAM).
        labels = []
        for t in train_tiles():
            with np.load(paths(level, t)["npz"]) as d:
                labels.append(d["label"])
        y, start = np.concatenate(labels), np.cumsum([0, *map(len, labels)])
        rows = []
        for c, q in enumerate(quota):
            idx = np.flatnonzero(y == c)
            rows.append(idx if len(idx) <= q else rng.choice(idx, q, replace=False))
        used[level] = [len(r) for r in rows]
        rows = np.concatenate(rows)
        Xl = np.empty((len(rows), len(names)), dtype=np.float32)
        for i, t in enumerate(train_tiles()):
            Xt, _, nt = split_matrix(paths(level, t)["npz"], CONFIGS["+A"])
            if nt != names:
                raise RuntimeError("feature mismatch")
            m = (rows >= start[i]) & (rows < start[i + 1])
            Xl[m] = Xt[rows[m] - start[i]]
            del Xt
        Xs.append(Xl)
        ys.append(y[rows])
    left = n - np.sum(list(used.values()), axis=0)
    rows = np.concatenate([rng.choice(np.flatnonzero(y0 == c), k, replace=False) for c, k in enumerate(left)])
    used["original"] = left.tolist()
    X, y = np.concatenate([X0[rows], *Xs]), np.concatenate([y0[rows], *ys])
    del X0, Xs
    perm = rng.permutation(len(y))
    info = json.loads((rfcommon.RESULTS_DIR / "rf_best.json").read_text())
    params = {**BASE_PARAMS, "max_features": "sqrt", "max_depth": None}
    if {k: info["params"][k] for k in params if k in info["params"]} != {k: params[k] for k in params
                                                                        if k in info["params"]}:
        raise RuntimeError(f"settings differ from the frozen model: {info['params']}")
    model = RandomForestClassifier(**params).fit(X[perm], y[perm])
    joblib.dump({"model": model, "features": names, "config": CONFIGS["+A"]}, out, compress=3)
    return {"rows": used, "n_train": len(y)}


def predict_job(npz: str, out: str, synthetic: bool) -> dict:
    if synthetic:
        rfcommon.EXTRA_DIR = EXTRA
    b = joblib.load(MODEL)
    X, y, names = split_matrix(Path(npz), b["config"])
    if names != b["features"]:
        raise RuntimeError("feature mismatch")
    with np.load(npz) as d:
        xyz = d["xyz"].astype(np.float64)
    radius = json.loads((rfcommon.RESULTS_DIR / "rf_best.json").read_text())["smoothing_radius_m"]
    pred = smooth_labels(xyz, predict_file(b["model"], X), radius, len(class_names()))
    np.savez_compressed(out, density=pred)
    return {"cm": confusion(y, pred, len(class_names())).tolist()}


def step_train() -> None:
    if MODEL.exists() and INFO.exists():  # INFO is written last, so the model is complete
        print("model already fitted", flush=True)
        return
    shares = {lv: {t: round(kept_share(lv, t), 3) for t in train_tiles()} for lv in LEVELS}
    print("kept shares", shares, flush=True)
    for level in LEVELS:
        for t in train_tiles():
            p = paths(level, t)
            if (EXTRA / level / f"{t}.npz").exists():
                continue
            check_space()
            if not has_features(p["npz"]):
                run_isolated(thin_job, (level, t))
            s = make_features(level, t, "train")
            p["ply"].unlink(missing_ok=True)
            print(f"  {level}/{t}: {s:.0f}s", flush=True)
    r = run_isolated(fit_job, (str(MODEL),))
    INFO.write_text(json.dumps({"shares": shares, **r}))
    print(f"fit {r['seconds']:.0f}s, peak {r['peak_mem_mb']:.0f} MB, rows {r['rows']}", flush=True)
    for level in LEVELS:
        cleanup(level)


def step_eval() -> None:
    clean = json.loads((SYN_DIR / "metrics" / "rules.json").read_text())["clean"]
    for name in EVAL:
        for t in tiles():
            run = f"density_{name}"
            if cached(run, t):
                continue
            check_space()
            p = paths(run, t)
            p["pred"].parent.mkdir(parents=True, exist_ok=True)
            try:
                if name == CONTROL:
                    ply, npz = raw_path(t), clean_npz(t)
                else:
                    ply, npz = p["ply"], p["npz"]
                    run_isolated(degrade_job, (t, str(ply), *SETTINGS[name]))
                    make_features(run, t, "validation")
                r = run_isolated(predict_job, (str(npz), str(p["pred"]), name != CONTROL))
                old = np.array(cached(name, t)["cm_final"])
                if (np.array(r["cm"]).sum(axis=1) != old.sum(axis=1)).any():
                    raise RuntimeError("not the same scan as in Experiment 3")
                m = run_isolated(measure_job, (str(ply), str(npz), str(p["pred"]), "density", t, clean[t]))
                store({"run": run, "tile": t, "cm_density": r["cm"], "slices_density": m["slices"]})
                print(f"  {name}/{t}: mIoU {miou_present(old):.3f} -> {miou_present(np.array(r['cm'])):.3f}",
                      flush=True)
            finally:
                cleanup(run)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["train", "eval", "report"], required=True)
    step = ap.parse_args().step
    if step == "report":
        from density_aug_report import write_report

        write_report()
    else:
        {"train": step_train, "eval": step_eval}[step]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
