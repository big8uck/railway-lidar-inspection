"""Cross-country test: Random Forests trained in France on the Hungarian Rail3D test tiles (HMLS).

Usage:
    .venv/bin/python src/cross_country.py --step run       # all tiles, one at a time (can be continued)
    .venv/bin/python src/cross_country.py --step report    # results/cross_country.md

Nothing is trained or tuned on Hungary. The French test split is not read. The
input folder is hmls/ (or $HMLS_DIR), read only. Working files go to
data/processed/hungary/ (git-ignored).

Fixed before the first score was seen:
- Pipeline unchanged. Hungary gets its own offset (another coordinate system).
- Building (raw label 9) has no French class. These voxels are left out of the
  score; the report shows what they are predicted as.
- Intensity: the headline "units" divides 16-bit tiles (0-65535) by 257, so all
  tiles are 0-255. Two checks with the frozen model: "raw" (values as stored) and
  "matched" (mapped to the distribution of the French train tiles, without labels).

Fixed after hmls_12 was seen and before the other 5 tiles:
- Direction: a tile is "direction uncertain" if its PCA ratio is below 1.3 (standard
  deviation of the voxels along the main direction / across it).
- Rare class: fewer than 1,000 true voxels.
- Three models with the same smoothing: frozen (+A+C), density (trained on
  thinned scans) and ratios (+A+B+C, count ratios; refitted with the settings of
  Experiment 3).

Changed during the run, before the scores of the 5 new tiles were seen:
- Gauge and cant use the main track only. hmls_20 has a second track that bends
  away; geometry.measure found no rail pair there, not even in the labels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial import cKDTree

import features_rail
import geometry as geo
import rfcommon
from curved_track import measure_sets
from density_aug import MODEL as DENSITY_MODEL, has_features
from evaluate import load_final, near_rail
from features import features_file
from improve_rf import smooth_labels, split_matrix
from pointio import PROCESSED_DIR, PROJECT_ROOT, RAIL_LABEL, find_data_dir, get_label_field, load_points
from preprocess import BLOCK_M, VOXEL_M, load_mapping, preprocess_file
from rfcommon import class_names, confusion, split_files
from robustness import RATIO_MODEL, fit_ratio_model
from runinfo import run_isolated
from train_rf import predict_file

SRC = Path(os.environ.get("HMLS_DIR", PROJECT_ROOT / "hmls"))
OUT = PROCESSED_DIR / "hungary"
EXTRA = OUT / "extra"
BUILDING_RAW, BUILDING_ID = 9, 8
# prediction set -> (model, intensity version); the first three are the comparison
RUNS = {"frozen": ("frozen", "units"), "density": ("density", "units"), "ratios": ("ratios", "units"),
        "frozen_raw": ("frozen", "raw"), "frozen_matched": ("frozen", "matched")}
MODELS = ("frozen", "density", "ratios")
MIN_PCA_RATIO = 1.3
RARE_VOXELS = 1000


def offset_job() -> dict:
    mins = []
    for f in sorted(SRC.glob("*.ply")):
        arr, _, _ = load_points(f)
        mins.append([float(np.min(arr[c])) for c in "xyz"])
    return {"offset": np.min(mins, axis=0).tolist()}


def rail_job(npz: str) -> dict:
    features_rail.EXTRA_DIR = EXTRA  # only in this child process
    return features_rail.rail_features_file(npz)


def match_to_french_train(x: np.ndarray) -> np.ndarray:
    ref = []
    for f in split_files("train"):
        with np.load(f) as d:
            ref.append(d["intensity"][::10])
    q = np.linspace(0, 1, 1001)
    src = np.quantile(x, q)
    src, first = np.unique(src, return_index=True)
    return np.interp(x, src, np.quantile(np.concatenate(ref), q)[first]).astype(np.float32)


def angle_to_rail(xy: np.ndarray, d: np.ndarray) -> float:
    """Check only: angle (degrees) between the pipeline's track direction and the labelled rails."""
    _, _, vt = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)
    return float(np.degrees(np.arccos(min(1.0, abs(vt[0] @ d)))))


def load_model(name: str) -> dict:
    return load_final()[1] if name == "frozen" else joblib.load({"density": DENSITY_MODEL, "ratios": RATIO_MODEL}[name])


def pca_ratio(xy: np.ndarray) -> float:
    w = np.linalg.eigvalsh(np.cov(xy.T))
    return float(np.sqrt(w[1] / w[0]))


def predict_job(npz: str) -> dict:
    rfcommon.EXTRA_DIR = EXTRA
    radius, k = load_final()[0]["smoothing_radius_m"], len(class_names())
    with np.load(npz) as d:
        xyz, y, track_dir = d["xyz"].astype(np.float64), d["label"], d["track_dir"]
    ground, rail, known = class_names().index("Ground"), class_names().index("Rail"), y != BUILDING_ID
    out = {"voxels": len(y), "building_voxels": int((~known).sum()), "pca_ratio": pca_ratio(xyz[:, :2]),
           "track_angle_error_deg": angle_to_rail(xyz[y == rail, :2], track_dir),
           "cm": {}, "building_as": {}, "near_rail": {}}
    preds = {}
    for model in MODELS:
        b = load_model(model)
        X, _, names = split_matrix(Path(npz), b["config"])
        if names != b["features"]:
            raise RuntimeError(f"{model}: feature mismatch")
        col = names.index("intensity")
        raw = X[:, col].copy()
        values = {"raw": raw, "units": raw / 257 if raw.max() > 255 else raw}
        if model == "frozen":
            values["matched"] = match_to_french_train(raw)
            out["median_intensity"] = {v: float(np.median(x)) for v, x in values.items()}
            n = X[:, names.index("n_neighbours_0.50")]
            out["neighbours_0.5m"] = {"all": float(np.median(n)), "rail": float(np.median(n[y == rail]))}
        for tag, (m, version) in RUNS.items():
            if m == model:
                X[:, col] = values[version]
                p = preds[tag] = smooth_labels(xyz, predict_file(b["model"], X), radius, k)
                out["cm"][tag] = confusion(y[known], p[known], k).tolist()
                out["building_as"][tag] = np.bincount(p[~known], minlength=k).tolist()
                out["near_rail"][tag] = near_rail(xyz, y, p, ground, rail)
        del X, b
    np.savez_compressed(OUT / "predictions" / Path(npz).name, **preds)
    return out


def raw_xyz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    arr, _, _ = load_points(path)
    return (np.column_stack([np.asarray(arr[c], dtype=np.float64) for c in "xyz"]),
            np.asarray(arr[get_label_field(arr)]).astype(np.int64))


def geometry_job(tile: str, offset: list[float]) -> dict:
    xyz, lab = raw_xyz(SRC / f"{tile}.ply")
    xyz -= np.asarray(offset)
    inv, rail = geo.raw_to_voxel(xyz, VOXEL_M), class_names().index("Rail")
    masks = {"true": lab == RAIL_LABEL}
    with np.load(OUT / "predictions" / f"{tile}.npz") as d:
        for m in MODELS:
            if inv.max() + 1 != len(d[m]):
                raise RuntimeError("raw points and voxels do not match")
            masks[m] = (d[m] == rail)[inv]
    df, info = measure_sets(xyz, masks, tile)
    return {"slices": df.to_dict("list"), "info": info}


def spacing_job(path: str) -> dict:
    """Median distance to the nearest other raw point: all points and labelled rail (20,000 samples each)."""
    xyz, lab = raw_xyz(Path(path))
    tree, rng, out = cKDTree(xyz), np.random.default_rng(0), {}
    for name, idx in (("all", np.arange(len(xyz))), ("rail", np.flatnonzero(lab == RAIL_LABEL))):
        q = xyz[rng.choice(idx, min(20_000, len(idx)), replace=False)]
        out[name] = 1000 * float(np.median(tree.query(q, k=2, workers=-1)[0][:, 1]))
    return out


def french_neighbours() -> dict:
    out = {}
    for split in ("train", "validation"):  # never test
        for f in split_files(split):
            with np.load(f) as d:
                n = d["features"][:, [str(x) for x in d["feature_names"]].index("n_neighbours_0.50")]
                out[f.stem] = {"all": float(np.median(n)), "rail": float(np.median(n[d["label"] == 2])),
                               "pca_ratio": pca_ratio(d["xyz"][:, :2].astype(np.float64))}
    return out


def store(name: str, r: dict) -> dict:
    path = OUT / "metrics" / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, default=lambda o: o.item()))
    tmp.replace(path)
    return json.loads(path.read_text())


def cached(name: str) -> dict | None:
    path = OUT / "metrics" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def run_tile(tile: str, offset: list[float]) -> None:
    if cached(f"tile_{tile}"):
        print(f"{tile}: already done", flush=True)
        return
    npz = OUT / "hmls" / f"{tile}.npz"
    raw_to_id = {**load_mapping()[0], BUILDING_RAW: BUILDING_ID}
    steps = {"spacing": (spacing_job, (str(SRC / f"{tile}.ply"),))}
    if not has_features(npz):
        steps |= {"preprocess": (preprocess_file, (str(SRC / f"{tile}.ply"), "hmls", offset, raw_to_id, VOXEL_M,
                                                   BLOCK_M, str(npz))),
                  "features": (features_file, (str(npz),))}
    if not (EXTRA / "hmls" / f"{tile}.npz").exists():
        steps["rail features"] = (rail_job, (str(npz),))
    steps |= {"predict": (predict_job, (str(npz),)), "geometry": (geometry_job, (tile, offset))}
    res = {name: run_isolated(fn, args) for name, (fn, args) in steps.items()}
    store(f"tile_{tile}", {"tile": tile, "seconds": {k: round(v["seconds"], 1) for k, v in res.items()},
                           "peak_mem_mb": max(v["peak_mem_mb"] for v in res.values()), **res})
    print(f"{tile}: done, {sum(v['seconds'] for v in res.values()):.0f} s", flush=True)


def step_run() -> None:
    tiles = [p.stem for p in sorted(SRC.glob("*.ply"))]
    if not tiles:
        raise SystemExit(f"No tiles in {SRC}")
    for d in ("metrics", "predictions"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    if not RATIO_MODEL.exists():
        tmp = RATIO_MODEL.with_suffix(".tmp.joblib")
        print(f"count-ratio model fitted: {run_isolated(fit_ratio_model, (str(tmp),))['seconds']:.0f} s", flush=True)
        tmp.replace(RATIO_MODEL)
    offset_file = OUT / "offset.json"
    if not offset_file.exists():
        offset_file.write_text(json.dumps(run_isolated(offset_job, ())["offset"]))
    offset = json.loads(offset_file.read_text())
    for t in tiles:
        run_tile(t, offset)
    if not cached("france"):
        r = french_neighbours()
        for split in ("train", "validation"):
            for f in split_files(split):
                path = find_data_dir() / split / f"{f.stem}.ply"
                r[f.stem]["spacing"] = run_isolated(spacing_job, (str(path),))
        store("france", r)
    print("ALL DONE", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["run", "report"], required=True)
    if ap.parse_args().step == "run":
        step_run()
    else:
        from cross_country_report import write_report

        write_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
