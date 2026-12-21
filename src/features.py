"""Step 3: per-point features for every downsampled point.

Reads and rewrites data/processed/<split>/<name>.npz, adding
  features       float32 (N, F)
  feature_names  str     (F,)

Usage:
    .venv/bin/python src/features.py                # all files
    .venv/bin/python src/features.py --only sncf_05 # one file

Features (labels are never used here: that would leak the answer):
  For each radius r in 0.10, 0.25, 0.50 m:
    linearity_r, planarity_r, sphericity_r, verticality_r, n_neighbours_r
  height_above_ground   z minus the 2nd percentile of z in its 1 m x 1 m cell
  z_range_0.50          highest minus lowest z within 0.5 m
  red, green, blue      0..1
  intensity             raw scanner value (0..255)

Plain-language notes
- Neighbourhood shape: take all points within r of a point and measure how
  they spread. The covariance matrix has 3 eigenvalues l1 >= l2 >= l3, the
  spread along the 3 main directions.
    linearity  = (l1 - l2) / l1   high for lines (rails, wires, pole edges)
    planarity  = (l2 - l3) / l1   high for flat surfaces (ground, fences)
    sphericity = l3 / l1          high for scattered 3D clutter (vegetation)
  The three always add up to 1.
- Verticality = 1 - |z part of the surface normal|. The normal is the
  direction of least spread (eigenvector of l3). Flat ground: normal points
  up, verticality ~0. Walls and fences: normal is horizontal, verticality ~1.
- Too few neighbours (< 5) gives an unreliable shape: set NaN, then fill with
  the value at the next larger radius; if that is NaN too, the file median.
- Cost control at 0.50 m: about 430 neighbours per point on average. The
  shape at 0.50 m (and z_range) uses a 10 cm voxel copy of the cloud as the
  neighbour set, which has ~5x fewer points and gives almost the same shape.
  n_neighbours is always counted exactly on the full 5 cm cloud.
- Neighbour searches use a KD-tree (scipy cKDTree): a spatial index that
  finds points within a radius without checking every point.
"""

from __future__ import annotations

import argparse
import itertools
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pointio import PROCESSED_DIR, RESULTS_DIR, SPLITS
from runinfo import run_isolated

RADII = (0.10, 0.25, 0.50)
# Voxel size of the neighbour set per radius (None = the full 5 cm cloud).
SUPPORT_VOXEL = {0.10: None, 0.25: None, 0.50: 0.10}
MIN_NEIGHBOURS = 5
GROUND_CELL_M = 1.0
GROUND_PERCENTILE = 2.0
ZRANGE_RADIUS = 0.50
CHUNK_NEIGHBOURS = 8_000_000  # neighbour indices held in memory at once
SHAPE = ("linearity", "planarity", "sphericity", "verticality")


def feature_names() -> list[str]:
    names = []
    for r in RADII:
        names += [f"{n}_{r:.2f}" for n in (*SHAPE, "n_neighbours")]
    return names + ["height_above_ground", f"z_range_{ZRANGE_RADIUS:.2f}", "red", "green", "blue", "intensity"]


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def voxel_centroids(xyz: np.ndarray, voxel: float) -> np.ndarray:
    """Mean position per voxel (a coarser copy of the cloud)."""
    ijk = np.floor(xyz / voxel).astype(np.int64)
    ijk -= ijk.min(axis=0)
    dims = ijk.max(axis=0) + 1
    _, inv, cnt = np.unique((ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2],
                            return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(inv, weights=xyz[:, i]) / cnt for i in range(3)])


def neighbourhood_stats(query: np.ndarray, support: np.ndarray, tree: cKDTree, r: float,
                        want_zrange: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Covariance (n,3,3) of the support points within r of each query point.

    Works in chunks so at most CHUNK_NEIGHBOURS indices are in memory.
    Sums are accumulated per point with np.add.reduceat (a sum over each
    point's run of neighbours), then cov = E[p p^T] - E[p] E[p]^T.
    Points with no support neighbours get NaN.
    """
    n = len(query)
    counts = tree.query_ball_point(query, r, return_length=True, workers=-1).astype(np.int64)
    cov = np.full((n, 3, 3), np.nan)
    zr = np.full(n, np.nan) if want_zrange else None

    ends = np.cumsum(counts)
    start = 0
    while start < n:
        base = ends[start - 1] if start else 0
        stop = max(int(np.searchsorted(ends, base + CHUNK_NEIGHBOURS, side="right")), start + 1)
        c = counts[start:stop]
        ok = np.flatnonzero(c > 0) + start
        if len(ok):
            nb = tree.query_ball_point(query[start:stop], r, workers=-1, return_sorted=False)
            idx = np.fromiter(itertools.chain.from_iterable(nb), dtype=np.int64, count=int(c.sum()))
            del nb
            # Coordinates relative to the query point, for numerical precision.
            rel = support[idx] - np.repeat(query[start:stop], c, axis=0)
            del idx
            ck = c[c > 0]
            seg = np.cumsum(ck) - ck
            m = np.column_stack([np.add.reduceat(rel[:, i], seg) for i in range(3)]) / ck[:, None]
            for i in range(3):
                for j in range(i, 3):
                    v = np.add.reduceat(rel[:, i] * rel[:, j], seg) / ck - m[:, i] * m[:, j]
                    cov[ok, i, j] = v
                    cov[ok, j, i] = v
            if want_zrange:
                zr[ok] = np.maximum.reduceat(rel[:, 2], seg) - np.minimum.reduceat(rel[:, 2], seg)
            del rel
        start = stop
    return cov, zr


def shape_features(cov: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    """Eigenvalue features; NaN where not valid."""
    n = len(cov)
    res = {k: np.full(n, np.nan) for k in SHAPE}
    valid = valid & np.isfinite(cov).all(axis=(1, 2))
    if not valid.any():
        return res
    w, v = np.linalg.eigh(cov[valid])  # ascending eigenvalues: l3, l2, l1
    w = np.clip(w, 0, None)
    l3, l2, l1 = w[:, 0], w[:, 1], w[:, 2]
    good = l1 > 0
    safe = np.where(good, l1, 1.0)
    vals = {
        "linearity": (l1 - l2) / safe,
        "planarity": (l2 - l3) / safe,
        "sphericity": l3 / safe,
        "verticality": 1 - np.abs(v[:, 2, 0]),  # z component of the l3 eigenvector
    }
    for k in SHAPE:
        res[k][valid] = np.where(good, vals[k], np.nan)
    return res


def height_above_ground(xyz: np.ndarray, cell: float, pct: float) -> np.ndarray:
    """z minus a low percentile of z in each cell x cell column.

    The 2nd percentile (not the minimum) ignores a few noise points below
    the ground. Limitation: under dense canopy with no ground returns the
    "ground" is the lowest leaves.
    """
    ij = np.floor(xyz[:, :2] / cell).astype(np.int64)
    ij -= ij.min(axis=0)
    key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
    order = np.lexsort((xyz[:, 2], key))
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    lens = np.diff(np.r_[starts, len(ks)])
    pick = starts + np.floor(pct / 100 * (lens - 1)).astype(np.int64)
    ground = np.empty(len(xyz))
    ground[order] = np.repeat(xyz[order[pick], 2], lens)
    return xyz[:, 2] - ground


def fill_missing(cols: dict[str, np.ndarray]) -> None:
    """NaN -> value at the next larger radius; largest radius -> file median."""
    for k in SHAPE:
        largest = cols[f"{k}_{RADII[-1]:.2f}"]
        m = np.isnan(largest)
        if m.any():
            largest[m] = np.nanmedian(largest) if (~m).any() else 0.0
        for small, large in zip(RADII[-2::-1], RADII[:0:-1]):  # 0.25<-0.50, then 0.10<-0.25
            a, b = cols[f"{k}_{small:.2f}"], cols[f"{k}_{large:.2f}"]
            m = np.isnan(a)
            a[m] = b[m]


# --------------------------------------------------------------------------- #
# Per-file job (runs in a child process)
# --------------------------------------------------------------------------- #
def features_file(path: str) -> dict:
    p = Path(path)
    with np.load(p) as d:
        data = {k: d[k] for k in d.files if k not in ("features", "feature_names")}
    xyz = data["xyz"].astype(np.float64)
    n = len(xyz)
    timing: dict[str, float] = {}

    t0 = time.perf_counter()
    full_tree = cKDTree(xyz)
    timing["tree_s"] = time.perf_counter() - t0

    cols: dict[str, np.ndarray] = {}
    nan_pct: dict[str, float] = {}
    for r in RADII:
        t0 = time.perf_counter()
        sv = SUPPORT_VOXEL[r]
        if sv is None:
            support, tree = xyz, full_tree
        else:
            support = voxel_centroids(xyz, sv)
            tree = cKDTree(support)
        want_z = abs(r - ZRANGE_RADIUS) < 1e-9
        cov, zr = neighbourhood_stats(xyz, support, tree, r, want_z)
        # Validity follows the exact count on the full 5 cm cloud.
        cnt = full_tree.query_ball_point(xyz, r, return_length=True, workers=-1)
        sf = shape_features(cov, cnt >= MIN_NEIGHBOURS)
        del cov, tree, support
        for k in SHAPE:
            cols[f"{k}_{r:.2f}"] = sf[k]
        cols[f"n_neighbours_{r:.2f}"] = cnt.astype(np.float64)
        if want_z:
            zr[np.isnan(zr)] = 0.0
            cols[f"z_range_{ZRANGE_RADIUS:.2f}"] = zr
        nan_pct[f"nan_{r:.2f}_pct"] = float(100 * np.mean(np.isnan(sf["linearity"])))
        timing[f"r{r:.2f}_s"] = time.perf_counter() - t0

    fill_missing(cols)

    t0 = time.perf_counter()
    cols["height_above_ground"] = height_above_ground(xyz, GROUND_CELL_M, GROUND_PERCENTILE)
    timing["ground_s"] = time.perf_counter() - t0
    rgb = data["rgb"] / 255.0
    cols["red"], cols["green"], cols["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cols["intensity"] = data["intensity"]

    names = feature_names()
    feats = np.column_stack([cols[k] for k in names]).astype(np.float32)
    if np.isnan(feats).any():
        raise RuntimeError(f"{p}: NaN left in features")

    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, **data, features=feats, feature_names=np.array(names))
    tmp.replace(p)  # atomic

    return {"split": str(data["split"]), "file": p.stem, "points": n, "n_features": len(names),
            "npz_mb": p.stat().st_size / 1e6, **nan_pct, **timing}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="process only files whose name contains this text")
    args = ap.parse_args(argv)

    paths = [p for s in SPLITS for p in sorted((PROCESSED_DIR / s).glob("*.npz"))
             if not p.name.endswith(".tmp.npz") and (not args.only or args.only in p.name)]
    if not paths:
        print("No processed files. Run src/preprocess.py first.")
        return 1
    print(f"Free disk before: {shutil.disk_usage(PROCESSED_DIR).free / 1e9:.1f} GB")

    rows = []
    for p in paths:
        print(f"  {p.parent.name}/{p.name} ...", end="", flush=True)
        r = run_isolated(features_file, (str(p),))
        print(f" {r['points']:,} pts, {r['seconds']:.0f}s, peak {r['peak_mem_mb']:.0f} MB, "
              f"{r['npz_mb']:.0f} MB, NaN filled at 0.10 m: {r['nan_0.10_pct']:.1f}%")
        rows.append(r)

    print(f"Free disk after: {shutil.disk_usage(PROCESSED_DIR).free / 1e9:.1f} GB")
    if not args.only:
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "runtime_features.csv", index=False)
        print(f"Wrote {RESULTS_DIR / 'runtime_features.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
