"""Run the unchanged pipeline on a modified copy of a VALIDATION tile.

Shared by src/robustness.py (degraded scans) and src/defects.py (injected
faults). The steps are the existing functions, called on a temporary PLY:
  preprocess.preprocess_file -> features.features_file ->
  features_rail.rail_features_file -> frozen model + smoothing -> geometry.measure

Rules
- Only validation tiles. The original files are opened read-only.
- All temporary files go to data/processed/synthetic/ and are deleted by cleanup().
- Every heavy step runs in its own process (memory).

Plain-language note on the measuring frame: chainage and sideways position are
always taken in the frame of the CLEAN tile (same origin, same direction, same
slice borders). So slice 57 is the same half metre of track in every run. The
frame is only a ruler; the features use whatever the modified tile gives.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import features_rail
import geometry as geo
import rfcommon
from evaluate import load_final
from features import features_file
from improve_rf import smooth_labels, split_matrix
from pointio import PROCESSED_DIR, RAIL_LABEL, find_data_dir, get_label_field, load_points, read_ply_header
from preprocess import BLOCK_M, VOXEL_M, load_mapping, load_offset, preprocess_file
from rfcommon import PRED_DIR, class_names, confusion, split_files
from runinfo import run_isolated
from train_rf import predict_file

SPLIT = "validation"
SYN_DIR = PROCESSED_DIR / "synthetic"
EXTRA = SYN_DIR / "extra"
MIN_FREE_GB = 2.0


def tiles() -> list[str]:
    return [p.stem for p in split_files(SPLIT)]


def raw_path(tile: str) -> Path:
    return find_data_dir() / SPLIT / f"{tile}.ply"


def clean_npz(tile: str) -> Path:
    return PROCESSED_DIR / SPLIT / f"{tile}.npz"


def check_space() -> float:
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(SYN_DIR).free / 1e9
    if free < MIN_FREE_GB:
        raise SystemExit(f"Only {free:.1f} GB free; need {MIN_FREE_GB} GB. Stopped before writing.")
    return free


def paths(run: str, tile: str) -> dict[str, Path]:
    """Temporary files of one run. The run name is the folder, so runs never mix."""
    return {"ply": SYN_DIR / run / f"{tile}.ply", "npz": SYN_DIR / run / f"{tile}.npz",
            "extra": EXTRA / run / f"{tile}.npz", "pred": SYN_DIR / run / f"{tile}_pred.npz"}


def cleanup(run: str) -> None:
    for d in (SYN_DIR / run, EXTRA / run):
        shutil.rmtree(d, ignore_errors=True)


def write_ply(arr: np.ndarray, like: Path, out: Path) -> None:
    """Write points with the same fields and types as `like` (binary PLY)."""
    if SYN_DIR not in out.parents:
        raise ValueError(f"refusing to write outside {SYN_DIR}: {out}")
    h = read_ply_header(like)
    if arr.dtype != h.dtype:
        raise ValueError("field layout changed")
    with open(like, "rb") as f:
        head = f.read(h.data_offset)
    old = f"element vertex {h.n_vertex}".encode()
    if head.count(old) != 1:
        raise ValueError("vertex count not found in header")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(head.replace(old, f"element vertex {len(arr)}".encode()))
        arr.tofile(f)


def local_xyz(arr: np.ndarray) -> np.ndarray:
    return np.column_stack([np.asarray(arr[c], dtype=np.float64) for c in "xyz"]) - load_offset()


def frame(tile: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean-tile origin, along-track unit vector, sideways unit vector."""
    with np.load(clean_npz(tile)) as d:
        t, org = d["track_dir"].astype(np.float64), d["track_origin"].astype(np.float64)
    return org, t, np.array([-t[1], t[0]])


# --------------------------------------------------------------------------- #
# Jobs (each in its own process)
# --------------------------------------------------------------------------- #
def rail_job(run: str, tile: str) -> dict:
    features_rail.EXTRA_DIR = EXTRA  # only in this child process: write to the synthetic folder
    return features_rail.rail_features_file(str(paths(run, tile)["npz"]))


def predict_job(run: str, tile: str, ratio_model: str | None) -> dict:
    """Frozen +A+C prediction; optionally also the +A+B comparison model (same smoothing)."""
    rfcommon.EXTRA_DIR = EXTRA
    p = paths(run, tile)
    info, bundle = load_final()
    models = {"final": bundle}
    if ratio_model:
        models["ratios"] = joblib.load(ratio_model)
    k = len(class_names())
    with np.load(p["npz"]) as d:
        xyz, y = d["xyz"].astype(np.float64), d["label"]
    preds, out = {}, {}
    for tag in list(models):
        b = models.pop(tag)
        X, _, names = split_matrix(p["npz"], b["config"])
        if names != b["features"]:
            raise RuntimeError(f"feature mismatch: {names}")
        if tag == "final":
            out["features"] = feature_stats(X, y, names)
        preds[tag] = smooth_labels(xyz, predict_file(b["model"], X), info["smoothing_radius_m"], k)
        out[f"cm_{tag}"] = confusion(y, preds[tag], k).tolist()
        del X, b
    np.savez_compressed(p["pred"], **preds)
    return out


def feature_stats(X: np.ndarray, y: np.ndarray, names: list[str]) -> list[dict]:
    """Count, mean and standard deviation of every feature, for all voxels and per class."""
    rows = []
    for c in [None, *np.unique(y)]:
        S = X if c is None else X[y == c]
        m, s = S.mean(axis=0, dtype=np.float64), S.std(axis=0, dtype=np.float64)
        cls = "all" if c is None else class_names()[c]
        rows += [{"class": cls, "feature": n, "n": len(S), "mean": float(m[i]), "std": float(s[i])}
                 for i, n in enumerate(names)]
    return rows


def clean_stats_job(tile: str) -> dict:
    """Feature statistics and confusion matrix of the clean tile (existing processed files)."""
    _, bundle = load_final()
    X, y, names = split_matrix(clean_npz(tile), bundle["config"])
    pred = np.load(PRED_DIR / f"{SPLIT}_final" / f"{tile}.npz")["pred"]
    return {"features": feature_stats(X, y, names), "cm_final": confusion(y, pred, len(class_names())).tolist()}


def measure_job(ply: str, npz: str, pred: str, key: str, tile: str, clean: dict | None) -> dict:
    """Slices from the raw points: labelled rail and predicted rail, in the clean frame.

    clean = {"s0", "n_slices", "track_u"} from the clean tile; None when measuring it.
    """
    org, t, v = frame(tile)
    rail = class_names().index("Rail")
    arr, _, _ = load_points(Path(ply))
    xyz = local_xyz(arr)
    raw_rail = np.asarray(arr[get_label_field(arr)]).astype(np.int64) == RAIL_LABEL
    del arr
    p = np.load(pred)[key]
    inv = geo.raw_to_voxel(xyz, VOXEL_M)
    with np.load(npz) as d:
        true_vox = d["label"] == rail
    if inv.max() + 1 != len(p):
        raise RuntimeError("raw points and voxels do not match")
    masks = {"true": raw_rail, "pred": (p == rail)[inv]}
    any_rail = raw_rail | masks["pred"] | true_vox[inv]
    del inv
    c = xyz[any_rail, :2] - org
    s, u, h = c @ t, c @ v, xyz[any_rail, 2]
    if clean is None:
        s0 = float(np.floor(s.min()))
        n = int(np.ceil((s.max() - s0) / geo.SLICE_M))
    else:
        s0, n = clean["s0"], clean["n_slices"]
    rows, info = [], {}
    for name, m in masks.items():
        sub = m[any_rail]
        r, i = geo.measure(s[sub], u[sub], h[sub], s0, n)
        for x in r:
            if clean is not None:  # keep the clean track numbers; drop pairs that are not a real track
                near = [k for k, cu in clean["track_u"].items() if abs(cu - x["track_u_m"]) < 0.3]
                if not near:
                    continue
                x["track"] = int(near[0])
            rows.append({"split": SPLIT, "tile": tile, "set": name, **x})
        info[name] = i
    df = geo.add_twist(pd.DataFrame(rows))
    tu = {int(k): float(g["track_u_m"].iloc[0]) for k, g in df[df["set"] == "true"].groupby("track")}
    return {"slices": df.to_dict("list"), "info": info,
            "clean": clean or {"s0": s0, "n_slices": n, "track_u": tu}}


# --------------------------------------------------------------------------- #
# Drivers
# --------------------------------------------------------------------------- #
def clean_geometry(tile: str) -> tuple[pd.DataFrame, dict]:
    r = run_isolated(measure_job, (str(raw_path(tile)), str(clean_npz(tile)),
                                   str(PRED_DIR / f"{SPLIT}_final" / f"{tile}.npz"), "pred", tile, None))
    return pd.DataFrame(r["slices"]), r["clean"]


def run_pipeline(run: str, tile: str, clean: dict, ratio_model: str | None = None) -> dict:
    """PLY (already written) -> voxels -> features -> prediction -> slices. Prints step times."""
    check_space()
    p = paths(run, tile)
    raw_to_id, _ = load_mapping()
    t0 = time.perf_counter()
    pre = run_isolated(preprocess_file, (str(p["ply"]), SPLIT, load_offset().tolist(), raw_to_id,
                                         VOXEL_M, BLOCK_M, str(p["npz"])))
    fea = run_isolated(features_file, (str(p["npz"]),))
    rai = run_isolated(rail_job, (run, tile))
    prd = run_isolated(predict_job, (run, tile, ratio_model))
    out = {"run": run, "tile": tile, "raw_points": pre["points_before"], "voxels": pre["points_after"],
           "nan_0.10_pct": fea["nan_0.10_pct"], "cm_final": prd["cm_final"], "features": prd["features"]}
    keys = {"final": "final"}
    if ratio_model:
        out["cm_ratios"] = prd["cm_ratios"]
        keys["ratios"] = "ratios"
    for tag in keys:
        m = run_isolated(measure_job, (str(p["ply"]), str(p["npz"]), str(p["pred"]), tag, tile, clean))
        out[f"slices_{tag}"] = m["slices"]
        out[f"info_{tag}"] = m["info"]
    out["seconds"] = time.perf_counter() - t0
    out["peak_mem_mb"] = max(x["peak_mem_mb"] for x in (pre, fea, rai, prd))
    print(f"  {run}/{tile}: {out['raw_points']:,} raw, {out['voxels']:,} voxels, {out['seconds']:.0f}s "
          f"(preprocess {pre['seconds']:.0f}, features {fea['seconds']:.0f}, rail features {rai['seconds']:.0f}, "
          f"predict {prd['seconds']:.0f}), peak {out['peak_mem_mb']:.0f} MB", flush=True)
    return out


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def cached(run: str, tile: str) -> dict | None:
    p = SYN_DIR / "metrics" / f"{run}__{tile}.json"
    return json.loads(p.read_text()) if p.exists() else None


def store(r: dict) -> None:
    """Small JSON per run, so an interrupted experiment can continue."""
    p = SYN_DIR / "metrics" / f"{r['run']}__{r['tile']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, default=_plain))
