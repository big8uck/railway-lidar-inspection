"""Experiment 3: do segmentation and track geometry survive a sparser or noisier LiDAR?

Degrades the RAW validation points, then runs the unchanged pipeline with the
frozen model (+A+C). Nothing is tuned and the test split is never read.

Usage:
    .venv/bin/python src/robustness.py --step prepare   # comparison model (+A+B), control run
    .venv/bin/python src/robustness.py --step first     # first setting only, prints an estimate
    .venv/bin/python src/robustness.py --step rest      # all other settings
    .venv/bin/python src/robustness.py --step report    # results/robustness.md, CSVs, figures

Plain-language notes
- Thinning: keep each raw point with a fixed probability. The kept sets are
  nested (every point of the 10 % scan is also in the 25 % scan).
- Noise: add an independent random error to x, y and z of every point.
  Sigma 10 mm means about 2/3 of the errors are below 10 mm on each axis.
- Labels travel with their point, so the truth for a degraded scan is the
  majority label of the degraded voxels.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from improve_rf import CONFIGS, train_matrix
from pointio import load_points
from rfcommon import miou_present
from runinfo import run_isolated
from synthetic import (
    SYN_DIR, cached, check_space, clean_geometry, clean_stats_job, cleanup, paths, raw_path, run_pipeline, store, tiles,
    write_ply,
)
from train_rf import BASE_PARAMS

SEED = 2026
# name -> (share of points kept, noise sigma in metres)
SETTINGS = {
    "keep50": (0.50, 0.0), "keep25": (0.25, 0.0), "keep10": (0.10, 0.0),
    "noise10": (1.0, 0.010), "noise20": (1.0, 0.020), "keep25_noise10": (0.25, 0.010),
}
CONTROL = "control"
RATIO_MODEL = SYN_DIR / "rf_ratios.joblib"


def degrade_job(tile: str, out: str, keep: float, sigma: float) -> dict:
    from pathlib import Path

    arr, _, _ = load_points(raw_path(tile))
    rng_keep = np.random.default_rng([SEED, tiles().index(tile), 0])
    rng_noise = np.random.default_rng([SEED, tiles().index(tile), 1])
    mask = rng_keep.random(len(arr)) < keep
    pts = np.array(arr[mask])
    if sigma:
        for c in "xyz":  # same noise vector per raw point in every setting, only scaled
            pts[c] += (sigma * rng_noise.standard_normal(len(arr)))[mask]
    write_ply(pts, raw_path(tile), Path(out))
    return {"kept": len(pts), "raw": len(arr)}


def fit_ratio_model(out: str) -> dict:
    """+A+B from Step 4b: same features except count ratios instead of raw counts. Same settings, no tuning."""
    params = {"max_features": "sqrt", "max_depth": None}
    X, y, names = train_matrix(CONFIGS["+A+B"])
    model = RandomForestClassifier(**{**BASE_PARAMS, **params}).fit(X, y)
    joblib.dump({"model": model, "features": names, "config": CONFIGS["+A+B"], "params": params}, out, compress=3)
    return {"features": names}


def run_setting(name: str, keep: float, sigma: float, clean: dict[str, dict], only: list[str] | None = None) -> float:
    total = 0.0
    for tile in only or tiles():
        if cached(name, tile):
            print(f"  {name}/{tile}: already done")
            continue
        check_space()
        t0 = time.perf_counter()
        try:
            run_isolated(degrade_job, (tile, str(paths(name, tile)["ply"]), keep, sigma))
            store(run_pipeline(name, tile, clean[tile], str(RATIO_MODEL)))
        finally:
            cleanup(name)
        total += time.perf_counter() - t0
    return total


def check_control(tile: str) -> None:
    """The control run must reproduce the frozen model's stored result exactly."""
    got, want = cached(CONTROL, tile), run_isolated(clean_stats_job, (tile,))
    rules = json.loads((SYN_DIR / "metrics" / "rules.json").read_text())
    g, w = pd.DataFrame(got["slices_final"]), pd.DataFrame(rules["slices"][tile])
    cols = ["set", "track", "slice", "gauge_mm", "cant_mm", "twist_mm_per_m"]
    checks = {"confusion matrix": got["cm_final"] == want["cm_final"],
              "feature statistics": got["features"] == want["features"],
              "track slices": g[cols].astype({"gauge_mm": float}).equals(w[cols].astype({"gauge_mm": float}))}
    print(f"control {tile}: mIoU {miou_present(np.array(got['cm_final'])):.4f}, identical: {checks}", flush=True)
    if not all(checks.values()):
        raise SystemExit("control run differs from the frozen model")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["prepare", "first", "rest", "report"], required=True)
    step = ap.parse_args().step
    if step == "report":
        from robustness_report import write_report

        write_report()
        return 0
    print(f"Free disk {check_space():.1f} GB", flush=True)
    clean = {t: clean_geometry(t)[1] for t in tiles()}
    if step == "prepare":
        if not RATIO_MODEL.exists():
            r = run_isolated(fit_ratio_model, (str(RATIO_MODEL),))
            print(f"+A+B comparison model: {r['seconds']:.0f}s", flush=True)
        run_setting(CONTROL, 1.0, 0.0, clean)
        for t in tiles():
            check_control(t)
    elif step == "first":
        name = next(iter(SETTINGS))
        s = run_setting(name, *SETTINGS[name], clean)
        print(f"{name}: {s:.0f}s for {len(tiles())} tiles")
    else:
        for name, (keep, sigma) in SETTINGS.items():
            s = run_setting(name, keep, sigma, clean)
            print(f"{name}: {s:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
