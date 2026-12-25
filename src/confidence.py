"""Does the frozen model know when it is wrong? France (validation) against Hungary.

Usage:
    .venv/bin/python src/confidence.py --step run       # one tile at a time (can be continued)
    .venv/bin/python src/confidence.py --step report    # results/confidence.md and figure

Confidence = the share of the forest's vote for the winning class, before smoothing.
Nothing is trained or tuned. The French test split is not read.

Fixed before any result was seen:
- Warning rule: review a voxel if its confidence is below T. T is the value that marks
  the 10 % least certain voxels of the French validation tiles. The same T is used in Hungary.
- Building has no French class, so every prediction there is wrong. It is left out of the
  accuracy and shown separately: is the model less sure on something it has never seen?
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import rfcommon
from cross_country import EXTRA, OUT, cached, load_model, store
from improve_rf import split_matrix
from rfcommon import class_names, split_files
from runinfo import run_isolated

BINS, REVIEW_SHARE, CHUNK = 200, 0.10, 200_000


def confidence_job(npz: str, hungary: bool) -> dict:
    """Counts of voxels for each (confidence bin, true class, predicted class)."""
    if hungary:
        rfcommon.EXTRA_DIR = EXTRA
    b, k = load_model("frozen"), len(class_names())
    with np.load(npz) as d:
        y, xyz = d["label"].astype(np.int64), d["xyz"].astype(np.float64)
    X, _, names = split_matrix(Path(npz), b["config"])
    if names != b["features"]:
        raise RuntimeError("feature mismatch")
    c = names.index("intensity")
    if X[:, c].max() > 255:  # same units as the headline run
        X[:, c] /= 257
    conf, pred = np.empty(len(X), np.float32), np.empty(len(X), np.int64)
    for i in range(0, len(X), CHUNK):
        p = b["model"].predict_proba(X[i:i + CHUNK])
        conf[i:i + CHUNK], pred[i:i + CHUNK] = p.max(axis=1), b["model"].classes_[p.argmax(axis=1)]
    q = np.minimum((conf * BINS).astype(np.int64), BINS - 1)
    count = lambda m: np.bincount(((q * (k + 1) + y) * k + pred)[m], minlength=BINS * (k + 1) * k).tolist()
    out = {"hist": count(np.ones(len(y), bool))}
    if Path(npz).stem == "hmls_20":  # the second track that the model mostly misses
        from second_track import split_tracks

        rail = np.flatnonzero(y == class_names().index("Rail"))
        m = np.zeros(len(y), bool)
        m[rail[~split_tracks(xyz[rail])]] = True
        out["short_track"] = count(m)
    return out


def step_run() -> None:
    jobs = [(f, False) for f in split_files("validation")] + [(f, True) for f in sorted((OUT / "hmls").glob("*.npz"))]
    for f, hungary in jobs:
        if not cached(f"confidence_{f.stem}"):
            r = run_isolated(confidence_job, (str(f), hungary))
            store(f"confidence_{f.stem}", r)
            print(f"{f.stem}: {r['seconds']:.0f} s, {r['peak_mem_mb']:.0f} MB", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["run", "report"], required=True)
    if ap.parse_args().step == "run":
        step_run()
    else:
        from confidence_report import write_report

        write_report()
