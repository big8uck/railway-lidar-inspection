"""Step 4b-A: rail-specific features (labels are never used).

Writes data/processed/features_extra/<split>/<name>.npz with
  features (float32, N x 5), feature_names, in the same row order as the
  processed file:
    track_align_0.10, track_align_0.25   |e1 . track_dir|
    z_minus_min_cyl_0.30                 z - min z within 0.3 m horizontally
    z_minus_median_cyl_0.50              z - median z within 0.5 m horizontally
    z_std_cyl_0.15                       std of z within 0.15 m horizontally

Usage:
    .venv/bin/python src/features_rail.py                    # train + validation
    .venv/bin/python src/features_rail.py --splits validation

Test is NOT processed by default (decisions are made on validation only).

Plain-language notes
- Track alignment: e1 is the direction in which a point's neighbours spread
  the most. Rails and wires run along the track, so e1 is parallel to the
  track direction (value ~1). Sleepers run across the track (~0); poles are
  vertical (~0). Fewer than 5 neighbours: NaN, filled from the larger radius,
  then the file median.
- Cylinder features look straight up and down: "within 0.3 m horizontally"
  means all points whose x,y lie within 0.3 m, at any height. A rail head
  sticks up ~15 cm above the sleepers and ballast around it.
- Speed: an exact cylinder search would collect thousands of points under
  every tree. Instead, x,y is cut into 5 cm grid cells, and each cell's
  value comes from the cells whose centres lie within the radius. Results are
  exact up to the 5 cm cell size. The median is the median of the cells'
  own median z (each cell counts once, however many points it holds).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from features import MIN_NEIGHBOURS, neighbourhood_stats
from rfcommon import EXTRA_DIR, split_files
from runinfo import run_isolated

ALIGN_RADII = (0.10, 0.25)
CELL = 0.05
MIN_CYL, MEDIAN_CYL, STD_CYL = 0.30, 0.50, 0.15
NAMES = [f"track_align_{r:.2f}" for r in ALIGN_RADII] + [
    f"z_minus_min_cyl_{MIN_CYL:.2f}", f"z_minus_median_cyl_{MEDIAN_CYL:.2f}", f"z_std_cyl_{STD_CYL:.2f}"]
MEDIAN_CHUNK = 150_000


def track_alignment(xyz: np.ndarray, tree: cKDTree, r: float, d2: np.ndarray) -> np.ndarray:
    cov, _ = neighbourhood_stats(xyz, xyz, tree, r, False)
    cnt = tree.query_ball_point(xyz, r, return_length=True, workers=-1)
    ok = (cnt >= MIN_NEIGHBOURS) & np.isfinite(cov).all(axis=(1, 2))
    out = np.full(len(xyz), np.nan)
    _, v = np.linalg.eigh(cov[ok])
    e1 = v[:, :, 2]  # eigenvector of the largest eigenvalue
    out[ok] = np.abs(e1[:, 0] * d2[0] + e1[:, 1] * d2[1])
    return out


def disk(rcells: int) -> np.ndarray:
    g = np.arange(-rcells, rcells + 1)
    return (g[:, None] ** 2 + g[None, :] ** 2) <= rcells ** 2


def cylinder_features(xyz: np.ndarray) -> dict[str, np.ndarray]:
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(axis=0)) / CELL).astype(np.int64)
    H, W = ij[:, 0].max() + 1, ij[:, 1].max() + 1
    flat = ij[:, 0] * W + ij[:, 1]
    z = xyz[:, 2]
    zc = z - np.median(z)  # centred, for numerically safe variance

    # z minus the lowest z within MIN_CYL
    zmin = np.full(H * W, np.inf)
    np.minimum.at(zmin, flat, z)
    zmin_f = ndimage.minimum_filter(zmin.reshape(H, W), footprint=disk(round(MIN_CYL / CELL)),
                                    mode="constant", cval=np.inf).ravel()
    z_minus_min = z - zmin_f[flat]

    # std of z within STD_CYL (sums over the disk of cells)
    fp = disk(round(STD_CYL / CELL)).astype(float)
    n = ndimage.correlate(np.bincount(flat, minlength=H * W).astype(float).reshape(H, W), fp, mode="constant")
    s1 = ndimage.correlate(np.bincount(flat, weights=zc, minlength=H * W).reshape(H, W), fp, mode="constant")
    s2 = ndimage.correlate(np.bincount(flat, weights=zc * zc, minlength=H * W).reshape(H, W), fp, mode="constant")
    n, s1, s2 = n.ravel()[flat], s1.ravel()[flat], s2.ravel()[flat]
    z_std = np.sqrt(np.clip(s2 / n - (s1 / n) ** 2, 0, None))

    # z minus the median of per-cell median z within MEDIAN_CYL
    order = np.lexsort((z, flat))
    fs = flat[order]
    starts = np.flatnonzero(np.r_[True, fs[1:] != fs[:-1]])
    lens = np.diff(np.r_[starts, len(fs)])
    cells = fs[starts]
    cell_med = np.full(H * W, np.nan, dtype=np.float32)
    cell_med[cells] = z[order[starts + (lens - 1) // 2]]
    R = round(MEDIAN_CYL / CELL)
    padded = np.pad(cell_med.reshape(H, W), R, constant_values=np.nan)
    di, dj = np.nonzero(disk(R))
    di, dj = di - R, dj - R
    ci, cj = cells // W + R, cells % W + R
    med_of_cell = np.empty(len(cells), dtype=np.float64)
    for s in range(0, len(cells), MEDIAN_CHUNK):
        vals = padded[ci[s:s + MEDIAN_CHUNK, None] + di[None, :], cj[s:s + MEDIAN_CHUNK, None] + dj[None, :]]
        med_of_cell[s:s + MEDIAN_CHUNK] = np.nanmedian(vals, axis=1)
    med_full = np.empty(H * W)
    med_full[cells] = med_of_cell
    z_minus_median = z - med_full[flat]
    return {NAMES[2]: z_minus_min, NAMES[3]: z_minus_median, NAMES[4]: z_std}


def rail_features_file(path: str) -> dict:
    p = Path(path)
    with np.load(p) as d:
        xyz = d["xyz"].astype(np.float64)
        d2 = d["track_dir"]
    t = {}
    t0 = time.perf_counter()
    tree = cKDTree(xyz)
    cols = {}
    for r in ALIGN_RADII:
        cols[f"track_align_{r:.2f}"] = track_alignment(xyz, tree, r, d2)
    a_small, a_large = cols[NAMES[0]], cols[NAMES[1]]
    nan_small = float(100 * np.isnan(a_small).mean())
    m = np.isnan(a_large)
    a_large[m] = np.nanmedian(a_large)
    m = np.isnan(a_small)
    a_small[m] = a_large[m]
    t["align_s"] = time.perf_counter() - t0
    del tree

    t0 = time.perf_counter()
    cols.update(cylinder_features(xyz))
    t["cylinder_s"] = time.perf_counter() - t0

    feats = np.column_stack([cols[n] for n in NAMES]).astype(np.float32)
    if np.isnan(feats).any():
        raise RuntimeError(f"{p}: NaN in rail features")
    out = EXTRA_DIR / p.parent.name / p.name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, features=feats, feature_names=np.array(NAMES))
    tmp.replace(out)
    return {"file": f"{p.parent.name}/{p.stem}", "points": len(xyz), "nan_align_0.10_pct": nan_small,
            "npz_mb": out.stat().st_size / 1e6, **t}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--only")
    args = ap.parse_args(argv)
    if "test" in args.splits:
        print("Warning: computing features for TEST (only do this when the user allows test evaluation).")
    print(f"Free disk before: {shutil.disk_usage(EXTRA_DIR.parent).free / 1e9:.1f} GB")
    for split in args.splits:
        for f in split_files(split):
            if args.only and args.only not in f.name:
                continue
            print(f"  {split}/{f.name} ...", end="", flush=True)
            r = run_isolated(rail_features_file, (str(f),))
            print(f" {r['seconds']:.0f}s (align {r['align_s']:.0f}s, cylinders {r['cylinder_s']:.0f}s), "
                  f"peak {r['peak_mem_mb']:.0f} MB, {r['npz_mb']:.0f} MB", flush=True)
    print(f"Free disk after: {shutil.disk_usage(EXTRA_DIR.parent).free / 1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
