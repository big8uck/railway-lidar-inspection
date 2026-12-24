"""Experiment 4: can the pipeline find known, injected track and clearance faults?

Injects faults into the RAW points of a validation tile, runs the unchanged
pipeline with the frozen model, and applies simple alarm rules. The alarm
thresholds come from the CLEAN validation tiles only (zero false alarms there).
The test split is never read.

Usage:
    .venv/bin/python src/defects.py --step rules    # thresholds from the clean tiles
    .venv/bin/python src/defects.py --step run      # inject and run (resumable)
    .venv/bin/python src/defects.py --step report   # results/defects.md, CSVs, figures

Injected faults (tile sncf_09)
  A  gauge widening: the right rail of track 2 is moved outward by 10/20/30 mm
     over 10 m (chainage 45-55 m), with 2 m ramps at each end.
  B  twist: the same rail is lowered by 10/20 mm. 3 m ramp down (46.5-49.5 m),
     3 m low, 3 m ramp up (52.5-55.5 m). Twist over a 3 m base = size / 3 m.
  C  clearance: 10 balls of random points, 0.4 m across, with the point count,
     colour and intensity of real vegetation; 5 inside and 5 just outside the
     envelope.

Alarm rules
  gauge   |gauge - median gauge of the same track| > T for >= N slices in a row,
          all on the same side. N = 5 (2.5 m) was fixed first; T = the smallest
          whole mm that gives no alarm on the clean tiles.
  twist   |twist| > T for >= 3 slices in a row (a 3 m ramp gives a short signal).
  veg     >= 10 connected voxels (gap <= 0.15 m) predicted as Vegetation inside
          the envelope |u - track centre| <= 1.6 m, 0-4.5 m above rail top.
  A slice without a valid value ends a run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import geometry as geo
from pointio import RAIL_LABEL, get_label_field, load_points
from preprocess import load_offset
from rfcommon import PRED_DIR, class_names
from runinfo import run_isolated
from synthetic import (
    SPLIT, SYN_DIR, cached, check_space, clean_geometry, clean_npz, cleanup, frame, local_xyz, paths, raw_path,
    run_pipeline, store, tiles, write_ply,
)

TILE, TRACK = "sncf_09", 2
N_GAUGE, N_TWIST = 5, 3
CLEAR_HALF_M, CLEAR_TOP_M, LINK_M, MIN_CLUSTER = 1.6, 4.5, 0.15, 10
GAUGE_RUNS = {f"gauge{m}": m for m in (10, 20, 30)}
TWIST_RUNS = {f"twist{m}": m for m in (10, 20)}
GAUGE_KNOTS = (43.0, 45.0, 55.0, 57.0)   # chainage: ramp start, full, full, ramp end
TWIST_KNOTS = (46.5, 49.5, 52.5, 55.5)
BLOB_R, SEED = 0.20, 2026
RULES = SYN_DIR / "metrics" / "rules.json"
# name: (track, chainage m, sideways from the track centre m, height above rail top m, inside?)
BLOBS = {
    "in1": (1, 15.0, 0.0, 1.5, True), "in2": (1, 30.0, -1.3, 0.5, True), "in3": (1, 70.0, 0.8, 3.0, True),
    "in4": (2, 45.0, 1.3, 1.0, True), "in5": (2, 80.0, -0.5, 0.4, True),
    "out1": (1, 22.0, -1.9, 1.0, False), "out2": (1, 55.0, -1.9, 2.5, False),
    "out3": (2, 35.0, 1.9, 0.6, False), "out4": (2, 65.0, 1.9, 3.0, False),
    "out5": (2, 90.0, 0.0, 4.8, False),
}


# --------------------------------------------------------------------------- #
# Alarm rules
# --------------------------------------------------------------------------- #
def runs_over(x: np.ndarray, t: float, n: int) -> list[tuple[int, int, int]]:
    """(first, last, sign) of every run of >= n slices with x > t (sign +1) or x < -t (sign -1)."""
    out = []
    for sign in (1, -1):
        m = np.nan_to_num(sign * x, nan=-np.inf) > t
        e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        out += [(int(a), int(b - 1), sign) for a, b in zip(e[::2], e[1::2]) if b - a >= n]
    return sorted(out)


def signal(df: pd.DataFrame, track: int, kind: str) -> np.ndarray:
    d = df[(df["set"] == "pred") & (df["track"] == track)].sort_values("slice")
    if kind == "twist":
        return d["twist_mm_per_m"].to_numpy(float)
    return (d["gauge_mm"] - d["gauge_mm"].median()).to_numpy(float)


def smallest_threshold(xs: list[np.ndarray], n: int) -> int:
    t = 1
    while any(runs_over(x, t, n) for x in xs):
        t += 1
    return t


# --------------------------------------------------------------------------- #
# Clearance envelope
# --------------------------------------------------------------------------- #
def rail_top(df: pd.DataFrame, track: int) -> tuple[np.ndarray, float]:
    d = df[(df["set"] == "pred") & (df["track"] == track)].sort_values("slice")
    top = d[["top_left_m", "top_right_m"]].astype(float).mean(axis=1).interpolate(limit_direction="both")
    return top.to_numpy(), float(d["track_u_m"].iloc[0])


def envelope_job(npz: str, pred: str, key: str, tile: str, slices: dict, clean: dict, blobs: dict | None,
                 crop: str | None) -> dict:
    """Clusters of predicted (and, for reference, labelled) vegetation inside each track's envelope."""
    names = class_names()
    veg = names.index("Vegetation")
    df = pd.DataFrame(slices)
    with np.load(npz) as d:
        xyz, lab = d["xyz"].astype(np.float64), d["label"]
    p = np.load(pred)[key]
    org, t, v = frame(tile)
    ch, u = (xyz[:, :2] - org) @ t - clean["s0"], (xyz[:, :2] - org) @ v
    k = np.clip((ch / geo.SLICE_M).astype(int), 0, clean["n_slices"] - 1)
    clusters, content, tops = [], [], {}
    for tr in sorted(clean["track_u"], key=int):
        top, uc = rail_top(df, int(tr))
        tops[int(tr)] = (top, uc)
        h, du = xyz[:, 2] - top[k], u - uc
        inside = (np.abs(du) <= CLEAR_HALF_M) & (h >= 0) & (h <= CLEAR_TOP_M)
        content += [{"tile": tile, "track": int(tr), "class": n, "labelled voxels": int((lab[inside] == i).sum()),
                     "predicted voxels": int((p[inside] == i).sum())} for i, n in enumerate(names)]
        for source, L in (("pred", p), ("label", lab)):
            w = np.flatnonzero(inside & (L == veg))
            if not len(w):
                continue
            P = np.column_stack([ch[w], du[w], h[w]])
            tree = cKDTree(P)
            _, cid = connected_components(tree.sparse_distance_matrix(tree, LINK_M).tocsr(), directed=False)
            for c in np.unique(cid):
                q = P[cid == c]
                clusters.append({"tile": tile, "track": int(tr), "source": source, "voxels": len(q),
                                 "chainage_m": q[:, 0].mean(), "from_m": q[:, 0].min(), "to_m": q[:, 0].max(),
                                 "u_m": q[:, 1].mean(), "h_min_m": q[:, 2].min(), "h_max_m": q[:, 2].max(),
                                 "true_veg_share": float((lab[w][cid == c] == veg).mean())})
    out = {"clusters": clusters, "content": content, "blobs": []}
    for name, (tr, c0, du0, h0, ins) in (blobs or {}).items():
        top, uc = tops[tr]
        P = np.column_stack([ch - c0, u - uc - du0, xyz[:, 2] - top[int(c0 / geo.SLICE_M)] - h0])
        near = (np.linalg.norm(P, axis=1) < BLOB_R + 0.06) & (lab == veg)
        got = np.bincount(p[near], minlength=len(names))
        out["blobs"].append({"blob": name, "voxels": int(near.sum()), "predicted Vegetation": int(got[veg]),
                             "main class predicted": names[int(got.argmax())]})
    if crop:  # small file for the figure
        h = xyz[:, 2] - tops[TRACK][0][k]
        us = [x[1] for x in tops.values()]
        m = (u > min(us) - 3.2) & (u < max(us) + 3.2) & (h > -0.6) & (h < 5.6)
        np.savez_compressed(crop, ch=ch[m].astype(np.float32), u=u[m].astype(np.float32),
                            h=h[m].astype(np.float32), pred=p[m], lab=lab[m], track_u=np.array(us))
    return out


# --------------------------------------------------------------------------- #
# Injection (own process, writes one temporary PLY)
# --------------------------------------------------------------------------- #
def rail_frame(arr: np.ndarray, xyz: np.ndarray, clean: dict) -> tuple:
    """Chainage, distance to the target rail, and the sideways unit vector (square to the rails)."""
    org, t, v = frame(TILE)
    s, u = (xyz[:, :2] - org) @ t, (xyz[:, :2] - org) @ v
    rail = np.asarray(arr[get_label_field(arr)]).astype(int) == RAIL_LABEL
    sr, ur, ang = geo.align_to_rails(s[rail], u[rail])
    fits = geo.find_rails(sr, ur)
    a, b = geo.pair_rails(fits, clean["s0"] + clean["n_slices"] * geo.SLICE_M / 2)[TRACK - 1]
    on = np.zeros(len(arr), dtype=bool)
    on[np.flatnonzero(rail)[np.abs(ur - np.polyval(fits[b], sr)) < 0.25]] = True
    return s - clean["s0"], on, -np.sin(ang) * t + np.cos(ang) * v


def inject_job(run: str, clean: dict, slices: dict) -> dict:
    arr0, _, _ = load_points(raw_path(TILE))
    arr = np.array(arr0)
    xyz = local_xyz(arr)
    info: dict = {}
    if run in GAUGE_RUNS or run in TWIST_RUNS:
        ch, on, side = rail_frame(arr, xyz, clean)
        size, knots = (GAUGE_RUNS[run], GAUGE_KNOTS) if run in GAUGE_RUNS else (TWIST_RUNS[run], TWIST_KNOTS)
        d = np.where(on, np.interp(ch, knots, (0, 1, 1, 0)), 0.0) * size / 1000
        if run in GAUGE_RUNS:
            arr["x"] += d * side[0]
            arr["y"] += d * side[1]
        else:
            arr["z"] -= d
        info = {"moved_points": int((d > 0).sum())}
    else:
        rng = np.random.default_rng(SEED)
        lf = get_label_field(arr)
        veg = np.flatnonzero(np.asarray(arr[lf]).astype(int) == class_names().index("Vegetation") + 1)
        df = pd.DataFrame(slices)
        org, t, v = frame(TILE)
        n = blob_points(xyz, veg, df, org, v)
        tree, new = cKDTree(xyz), []
        for name, (tr, c0, du, h0, _) in BLOBS.items():
            top, uc = rail_top(df, tr)
            xy = org + (c0 + clean["s0"]) * t + (uc + du) * v
            centre = np.r_[xy, top[int(c0 / geo.SLICE_M)] + h0]
            if tree.query_ball_point(centre, BLOB_R + 0.05, return_length=True):
                raise RuntimeError(f"{name}: position is not free")
            g = rng.standard_normal((n, 3))
            ball = centre + BLOB_R * rng.random((n, 1)) ** (1 / 3) * g / np.linalg.norm(g, axis=1, keepdims=True)
            pts = arr[rng.choice(veg, n)].copy()   # colour, intensity and label of real vegetation points
            for i, c in enumerate("xyz"):
                pts[c] = ball[:, i] + load_offset()[i]
            new.append(pts)
        arr = np.concatenate([arr, *new])
        info = {"points_per_blob": n}
    write_ply(arr, raw_path(TILE), paths(run, TILE)["ply"])
    return info


def blob_points(xyz: np.ndarray, veg: np.ndarray, df: pd.DataFrame, org: np.ndarray, v: np.ndarray) -> int:
    """Median number of raw vegetation points in a 0.2 m ball, for real vegetation close to the line."""
    tops = [rail_top(df, t) for t in (1, 2)]
    h = xyz[veg, 2] - np.median(tops[0][0])
    du = (xyz[veg, :2] - org) @ v - np.mean([x[1] for x in tops])
    P = xyz[veg][(np.abs(du) < 9) & (h > 0.3) & (h < CLEAR_TOP_M)]
    q = P[np.random.default_rng(0).choice(len(P), 3000, replace=False)]
    return int(np.median(cKDTree(P).query_ball_point(q, BLOB_R, return_length=True)))


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
def make_rules() -> dict:
    dfs, clean, env = {}, {}, {}
    for tile in tiles():
        dfs[tile], clean[tile] = clean_geometry(tile)
        env[tile] = run_isolated(envelope_job, (str(clean_npz(tile)), str(PRED_DIR / f"{SPLIT}_final" / f"{tile}.npz"),
                                                "pred", tile, dfs[tile].to_dict("list"), clean[tile], None, None))
    sig = {k: [signal(d, tr, k) for d in dfs.values() for tr in (1, 2)] for k in ("gauge", "twist")}
    r = {"T_gauge": smallest_threshold(sig["gauge"], N_GAUGE), "N_gauge": N_GAUGE,
         "T_twist": smallest_threshold(sig["twist"], N_TWIST), "N_twist": N_TWIST,
         "clean": clean, "slices": {t: d.to_dict("list") for t, d in dfs.items()}, "envelope": env}
    RULES.parent.mkdir(parents=True, exist_ok=True)
    RULES.write_text(json.dumps(r))
    return r


def run_all() -> None:
    r = json.loads(RULES.read_text())
    clean, slices = r["clean"][TILE], r["slices"][TILE]
    for run in [*GAUGE_RUNS, *TWIST_RUNS, "blobs"]:
        if cached(run, TILE):
            print(f"  {run}: already done")
            continue
        check_space()
        try:
            info = run_isolated(inject_job, (run, clean, slices))
            out = run_pipeline(run, TILE, clean)
            out["inject"] = info
            if run == "blobs":
                p = paths(run, TILE)
                out["envelope"] = run_isolated(envelope_job, (
                    str(p["npz"]), str(p["pred"]), "final", TILE, out["slices_final"], clean, BLOBS,
                    str(SYN_DIR / "metrics" / "blob_crop.npz")))
            store(out)
        finally:
            cleanup(run)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["rules", "run", "report"], required=True)
    step = ap.parse_args().step
    if step == "rules":
        r = make_rules()
        print({k: r[k] for k in ("T_gauge", "N_gauge", "T_twist", "N_twist")})
        for t, e in r["envelope"].items():
            print(t, [c for c in e["clusters"] if c["source"] == "pred" and c["voxels"] >= MIN_CLUSTER])
    elif step == "run":
        run_all()
    else:
        from defects_report import write_report

        write_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
