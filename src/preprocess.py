"""Step 2: preprocess the raw tiles.

For every .ply/.las/.laz file in train/, validation/ and test/:
  1. subtract one global offset (saved to results/offset.json)
  2. map raw labels to contiguous ids 0..K-1 (saved to results/class_mapping.json)
  3. voxel-downsample to 5 cm (mean xyz, RGB, intensity; majority label)
  4. find the track direction with PCA on x,y and cut the tile into ~50 m blocks
  5. save data/processed/<split>/<name>.npz (compressed)

Usage:
    .venv/bin/python src/preprocess.py                # all files, writes the report
    .venv/bin/python src/preprocess.py --only sncf_05 # one file (for testing)

Plain-language notes
- Offset: the coordinates are about 1.7 million and 3.1 million metres.
  float32 keeps only ~7 significant digits, so at 3,100,000 m the smallest
  step is 0.25 m. After subtracting one shared offset the numbers are below
  1 km and float32 is precise to well under 1 mm. One shared offset (not one
  per file) keeps neighbouring tiles in the same coordinate frame.
- Voxel downsampling: cut space into 5 cm cubes and replace all points in a
  cube by one point (their average). This evens out the density (points near
  the scanner are much denser) and makes the next steps faster.
- Majority label: a cube that holds 3 Rail points and 1 Ground point becomes
  Rail. We record how often cubes mix classes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pointio import (
    PROCESSED_DIR, RAIL3D_CLASSES, RESULTS_DIR, SPLITS,
    find_data_dir, get_label_field, list_split_files, load_points,
)
from runinfo import run_isolated

VOXEL_M = 0.05
BLOCK_M = 50.0
OFFSET_PATH = RESULTS_DIR / "offset.json"
MAPPING_PATH = RESULTS_DIR / "class_mapping.json"


# --------------------------------------------------------------------------- #
# Global offset and class mapping (one pass over all files)
# --------------------------------------------------------------------------- #
def scan_all(files: list[Path]) -> tuple[np.ndarray, list[int]]:
    """Return the float64 minimum of x, y, z over all files and the sorted raw labels."""
    mins, labels = [], set()
    for p in files:
        arr, _, _ = load_points(p)
        mins.append([float(np.min(arr[c])) for c in ("x", "y", "z")])
        lf = get_label_field(arr)
        if lf is None:
            raise ValueError(f"{p}: no label field")
        lab = np.asarray(arr[lf])
        if lab.dtype.kind == "f" and not np.all(np.mod(lab, 1) == 0):
            raise ValueError(f"{p}: non-integer labels")
        labels.update(np.unique(lab.astype(np.int64)).tolist())
        del arr
    return np.min(np.array(mins), axis=0), sorted(labels)


def save_offset(offset: np.ndarray, files: list[Path]) -> None:
    OFFSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    OFFSET_PATH.write_text(json.dumps({
        "offset_xyz": offset.tolist(),
        "description": "float64 minimum of x, y, z over all files; subtract before casting to float32",
        "crs": "RGF93 / CC44 (EPSG:3944), heights NGF-IGN69",
        "computed_from": [f"{p.parent.name}/{p.name}" for p in files],
    }, indent=2) + "\n")


def load_offset() -> np.ndarray:
    return np.asarray(json.loads(OFFSET_PATH.read_text())["offset_xyz"], dtype=np.float64)


def save_mapping(raw_labels: list[int]) -> dict[int, int]:
    raw_to_id = {raw: i for i, raw in enumerate(raw_labels)}
    MAPPING_PATH.write_text(json.dumps({
        "raw_to_id": {str(r): i for r, i in raw_to_id.items()},
        "id_to_raw": {str(i): r for r, i in raw_to_id.items()},
        "id_to_name": {str(i): RAIL3D_CLASSES.get(r, f"raw_{r}") for r, i in raw_to_id.items()},
        "description": "raw Rail3D labels present in the data, mapped to 0..K-1 in sorted order",
    }, indent=2) + "\n")
    return raw_to_id


def load_mapping() -> tuple[dict[int, int], dict[int, str]]:
    m = json.loads(MAPPING_PATH.read_text())
    return ({int(k): v for k, v in m["raw_to_id"].items()},
            {int(k): v for k, v in m["id_to_name"].items()})


# --------------------------------------------------------------------------- #
# Per-file processing (runs in a child process)
# --------------------------------------------------------------------------- #
def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, inten: np.ndarray, lab: np.ndarray,
                     n_classes: int, voxel: float) -> dict[str, np.ndarray]:
    """Average points per voxel; majority vote for the label."""
    ijk = np.floor(xyz / voxel).astype(np.int64)
    ijk -= ijk.min(axis=0)
    dims = ijk.max(axis=0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    del ijk
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    del key
    nv = len(cnt)

    def vmean(col: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=col, minlength=nv) / cnt

    out_xyz = np.column_stack([vmean(xyz[:, i]) for i in range(3)])
    out_rgb = np.column_stack([vmean(rgb[:, i]) for i in range(3)]).astype(np.float32)
    out_int = vmean(inten).astype(np.float32)
    votes = np.bincount(inv * n_classes + lab, minlength=nv * n_classes).reshape(nv, n_classes)
    out_lab = votes.argmax(axis=1).astype(np.uint8)
    purity = (votes.max(axis=1) / cnt).astype(np.float32)
    return {"xyz": out_xyz, "rgb": out_rgb, "intensity": out_int, "label": out_lab,
            "n_raw": cnt.astype(np.int32), "label_purity": purity}


def track_blocks(xy: np.ndarray, block_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut the tile into blocks of ~block_m metres along its main (PCA) direction.

    Returns (block_id per point, unit direction, origin, along-track coordinate).
    PCA finds the direction in which the points spread the most; for a
    railway tile that is the direction of the track.
    """
    origin = xy.mean(axis=0)
    c = xy - origin
    _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 500_000)], full_matrices=False)
    d = vt[0]
    if d[0] < 0:  # make the sign repeatable
        d = -d
    t = c @ d
    t0, length = t.min(), np.ptp(t)
    n_blocks = max(1, int(round(length / block_m)))
    block = np.clip(np.floor((t - t0) / length * n_blocks), 0, n_blocks - 1).astype(np.int8)
    return block, d, origin, t


def preprocess_file(src: str, split: str, offset: list[float], raw_to_id: dict[int, int],
                    voxel: float, block_m: float, out: str) -> dict:
    src_p = Path(src)
    arr, _, _ = load_points(src_p)
    n_before = len(arr)
    off = np.asarray(offset, dtype=np.float64)
    xyz = np.column_stack([np.asarray(arr[c], dtype=np.float64) for c in ("x", "y", "z")]) - off

    lut = np.full(max(raw_to_id) + 1, -1, dtype=np.int64)
    for raw, i in raw_to_id.items():
        lut[raw] = i
    raw_lab = np.asarray(arr[get_label_field(arr)]).astype(np.int64)
    if raw_lab.min() < 0 or raw_lab.max() >= len(lut) or np.any(lut[raw_lab] < 0):
        raise ValueError(f"{src}: label not in class_mapping.json; rerun the full preprocess")
    lab = lut[raw_lab]
    n_classes = len(raw_to_id)
    before_counts = np.bincount(lab, minlength=n_classes)

    rgb = np.column_stack([np.asarray(arr[c], dtype=np.float32) for c in ("red", "green", "blue")])
    inten_field = next(n for n in arr.dtype.names if "intensity" in n.lower())
    inten = np.asarray(arr[inten_field], dtype=np.float32)
    del arr, raw_lab

    v = voxel_downsample(xyz, rgb, inten, lab, n_classes, voxel)
    del xyz, rgb, inten, lab
    block, d, origin, t = track_blocks(v["xyz"][:, :2], block_m)

    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(out_p.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        xyz=v["xyz"].astype(np.float32), rgb=v["rgb"], intensity=v["intensity"],
        label=v["label"], n_raw=v["n_raw"], label_purity=v["label_purity"], block_id=block,
        track_dir=d, track_origin=origin, offset=off, voxel_size=np.float64(voxel),
        source=np.str_(f"{split}/{src_p.name}"), split=np.str_(split),
    )
    tmp.replace(out_p)  # atomic: never leaves a half-written file behind

    after_counts = np.bincount(v["label"], minlength=n_classes)
    blocks = {int(b): {"points": int((block == b).sum()),
                       "length_m": float(np.ptp(t[block == b]))} for b in np.unique(block)}
    return {
        "split": split, "file": src_p.stem, "points_before": n_before, "points_after": len(block),
        "mixed_voxels_pct": float(100 * np.mean(v["label_purity"] < 1)),
        "track_bearing_deg": float(np.degrees(np.arctan2(d[0], d[1])) % 180),  # from north
        "n_blocks": len(blocks), "blocks": blocks,
        "before_counts": before_counts.tolist(), "after_counts": after_counts.tolist(),
        "npz_mb": out_p.stat().st_size / 1e6,
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_report(rows: list[dict], id_to_name: dict[int, str], offset: np.ndarray, voxel: float) -> None:
    from inspect_data import md_table

    names = [id_to_name[i] for i in range(len(id_to_name))]
    L = ["# Step 2: preprocessing summary", "",
         f"- Generated by `src/preprocess.py` on {time.strftime('%Y-%m-%d %H:%M')}",
         f"- Global offset (x, y, z): {offset[0]:.3f}, {offset[1]:.3f}, {offset[2]:.3f} (`results/offset.json`)",
         f"- Voxel size: {voxel * 100:.0f} cm. Label mapping: `results/class_mapping.json`",
         "- Runtime and peak memory are measured per file in a separate process.", "",
         "## Points before and after downsampling", ""]
    t = pd.DataFrame([{
        "split": r["split"], "file": r["file"], "points before": r["points_before"],
        "points after": r["points_after"], "kept %": 100 * r["points_after"] / r["points_before"],
        "mixed-label voxels %": r["mixed_voxels_pct"], "bearing (deg)": r["track_bearing_deg"],
        "blocks": r["n_blocks"],
        "block lengths (m)": " / ".join(f"{b['length_m']:.1f}" for b in r["blocks"].values()),
        "block points": " / ".join(f"{b['points']:,}" for b in r["blocks"].values()),
        "npz (MB)": r["npz_mb"], "time (s)": r["seconds"], "peak mem (MB)": r["peak_mem_mb"],
    } for r in rows])
    L += [md_table(t), "",
          "- `mixed-label voxels %`: share of 5 cm voxels whose original points had more than one label.",
          "- `bearing`: track direction in degrees clockwise from grid north.", ""]

    L += ["## Class shares before and after downsampling (% of points)", ""]
    recs = []
    for i, n in enumerate(names):
        rec = {"id": i, "class": n}
        for split in SPLITS:
            rs = [r for r in rows if r["split"] == split]
            if not rs:
                continue
            b = sum(r["before_counts"][i] for r in rs) / sum(r["points_before"] for r in rs)
            a = sum(r["after_counts"][i] for r in rs) / sum(r["points_after"] for r in rs)
            rec[f"{split} before"] = 100 * b
            rec[f"{split} after"] = 100 * a
            rec[f"{split} pts after"] = int(sum(r["after_counts"][i] for r in rs))
        recs.append(rec)
    L += [md_table(pd.DataFrame(recs)), ""]
    (RESULTS_DIR / "preprocess_summary.md").write_text("\n".join(L) + "\n")

    flat = pd.DataFrame([{k: v for k, v in r.items() if k not in ("blocks", "before_counts", "after_counts")}
                         for r in rows])
    flat.to_csv(RESULTS_DIR / "runtime_preprocess.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voxel", type=float, default=VOXEL_M)
    ap.add_argument("--block", type=float, default=BLOCK_M)
    ap.add_argument("--only", help="process only files whose name contains this text")
    args = ap.parse_args(argv)

    data_dir = find_data_dir()
    by_split = list_split_files(data_dir)
    all_files = [p for s in SPLITS for p in by_split[s]]
    print(f"Data folder: {data_dir} ({len(all_files)} files)")

    # The offset and mapping always come from ALL files, even with --only,
    # so every processed file shares the same frame and label ids.
    print("Scanning all files for the global offset and label set ...")
    offset, raw_labels = scan_all(all_files)
    save_offset(offset, all_files)
    raw_to_id = save_mapping(raw_labels)
    _, id_to_name = load_mapping()
    print(f"  offset = {offset.round(3).tolist()}, labels = {raw_labels} -> 0..{len(raw_labels) - 1}")

    rows = []
    for split in SPLITS:
        for p in by_split[split]:
            if args.only and args.only not in p.name:
                continue
            out = PROCESSED_DIR / split / f"{p.stem}.npz"
            print(f"  {split}/{p.name} ...", end="", flush=True)
            r = run_isolated(preprocess_file, (str(p), split, offset.tolist(), raw_to_id,
                                               args.voxel, args.block, str(out)))
            print(f" {r['points_before']:,} -> {r['points_after']:,} pts, "
                  f"{r['seconds']:.0f}s, peak {r['peak_mem_mb']:.0f} MB, {r['npz_mb']:.0f} MB on disk")
            rows.append(r)

    if not args.only:
        write_report(rows, id_to_name, offset, args.voxel)
        print(f"Wrote {RESULTS_DIR / 'preprocess_summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
