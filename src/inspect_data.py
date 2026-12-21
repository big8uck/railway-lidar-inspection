"""Step 1: explore the Rail3D point clouds.

Reports, per split (train / validation / test):
  - number of files and total points
  - fields and their data types
  - bounding box and approximate track length per file
  - point count and percentage per class
  - approximate point spacing (median nearest-neighbour distance on a sample)

Usage:
    .venv/bin/python src/inspect_data.py                 # writes results/data_summary.md
    .venv/bin/python src/inspect_data.py --sample 20000  # change NN sample size

The data folder is found automatically (see find_data_dir). Files are only
read, never modified.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

from pointio import (  # shared readers, see src/pointio.py
    PROJECT_ROOT, RAIL3D_CLASSES, RAIL_LABEL, SPLITS,
    find_data_dir, get_label_field, list_split_files, load_points,
)

# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
def corridor_width(xy: np.ndarray) -> float:
    """Extent across the main direction (second PCA axis), in metres."""
    c = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 200_000)], full_matrices=False)
    return float(np.ptp(c @ vt[1]))


def track_length(xy: np.ndarray, bin_m: float = 5.0) -> tuple[float, float]:
    """Approximate the length of the corridor in metres.

    Railway scans are long and thin. PCA finds the main direction of the
    cloud. Two estimates:
      - straight: the extent along that main direction (exact for a straight
        track, too short for a curved one)
      - polyline: cut the cloud into bins along the main direction, take the
        centre of each bin, and add up the distances between centres. This
        follows gentle curves.
    """
    c = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 200_000)], full_matrices=False)
    t = c @ vt[0]
    straight = float(t.max() - t.min())
    bins = np.floor((t - t.min()) / bin_m).astype(np.int64)
    counts = np.bincount(bins)
    cx = np.bincount(bins, weights=xy[:, 0]) / np.maximum(counts, 1)
    cy = np.bincount(bins, weights=xy[:, 1]) / np.maximum(counts, 1)
    keep = counts > 0
    pts = np.column_stack([cx[keep], cy[keep]])
    polyline = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    return straight, polyline


def nn_spacing(xyz: np.ndarray, n_sample: int, rng: np.random.Generator) -> dict[str, float]:
    """Median distance from a sampled point to its nearest other point.

    We build a KD-tree (a spatial index for fast neighbour search) on all
    points, then query a random sample. k=2 because the nearest point to a
    point is itself (distance 0). Coordinates are shifted to the cloud's
    minimum first to keep float precision on large map coordinates.
    """
    pts = np.ascontiguousarray(xyz - xyz.min(axis=0))
    tree = KDTree(pts, leaf_size=40)
    idx = rng.choice(len(pts), size=min(n_sample, len(pts)), replace=False)
    d, _ = tree.query(pts[idx], k=2)
    d1 = d[:, 1]
    nonzero = d1[d1 > 0]
    return {
        "median_nn_m": float(np.median(d1)),
        "p10_nn_m": float(np.percentile(d1, 10)),
        "p90_nn_m": float(np.percentile(d1, 90)),
        "dup_fraction": float(np.mean(d1 == 0)),
        "median_nn_nonzero_m": float(np.median(nonzero)) if len(nonzero) else float("nan"),
    }


def inspect_file(path: Path, split: str, n_sample: int, rng: np.random.Generator) -> dict:
    t0 = time.time()
    arr, fields, comments = load_points(path)
    n = len(arr)
    xyz = np.column_stack([np.asarray(arr[c], dtype=np.float64) for c in ("x", "y", "z")])
    mn, mx = xyz.min(axis=0), xyz.max(axis=0)
    straight, poly = track_length(xyz[:, :2])

    info = {
        "split": split, "file": path.name, "format": path.suffix.lower().lstrip("."),
        "size_mb": path.stat().st_size / 1e6, "points": n, "fields": fields,
        "comments": comments,
        "xmin": mn[0], "ymin": mn[1], "zmin": mn[2], "xmax": mx[0], "ymax": mx[1], "zmax": mx[2],
        "dx": mx[0] - mn[0], "dy": mx[1] - mn[1], "dz": mx[2] - mn[2],
        "len_straight_m": straight, "len_polyline_m": poly,
        "width_m": corridor_width(xyz[:, :2]),
    }

    # Other fields: ranges, and whether colour is real or a constant fill.
    stats = {}
    for name in arr.dtype.names:
        if name in ("x", "y", "z"):
            continue
        v = np.asarray(arr[name])
        stats[name] = {
            "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
            "n_unique_sample": int(len(np.unique(v[:: max(1, n // 1_000_000)]))),
            "nan": int(np.isnan(v).sum()) if v.dtype.kind == "f" else 0,
        }
    info["field_stats"] = stats

    lf = get_label_field(arr)
    info["label_field"] = lf
    if lf is not None:
        lab = np.asarray(arr[lf])
        if lab.dtype.kind == "f" and not np.all(np.mod(lab, 1) == 0):
            info["label_warning"] = "non-integer label values found"
        lab_i = lab.astype(np.int64)
        u, c = np.unique(lab_i, return_counts=True)
        info["class_counts"] = dict(zip(u.tolist(), c.tolist()))
        # A second length estimate from the Rail points only: vegetation and
        # buildings beside the track make the full cloud wide, but rails
        # follow the track exactly.
        rail = lab_i == RAIL_LABEL
        if rail.sum() > 100:
            info["len_rail_m"] = track_length(xyz[rail, :2], bin_m=2.0)[0]
    else:
        info["class_counts"] = {}
    info.setdefault("len_rail_m", float("nan"))

    info.update(nn_spacing(xyz, n_sample, rng))
    info["density_pts_per_m"] = n / poly if poly > 0 else float("nan")
    info["seconds"] = time.time() - t0
    del arr
    return info


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def class_name(c: int) -> str:
    return RAIL3D_CLASSES.get(c, f"unknown ({c})")


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.2f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def build_report(data_dir: Path, files: dict[str, list[Path]], infos: list[dict], n_sample: int) -> str:
    L = ["# Rail3D data summary", ""]
    L.append(f"- Data folder: `{data_dir}`")
    L.append(f"- Generated by `src/inspect_data.py` on {time.strftime('%Y-%m-%d %H:%M')}")
    L.append(f"- Nearest-neighbour sample: {n_sample:,} points per file")
    L.append("- Class names: Rail3D GitHub README (labels 1-9)")
    L.append("")

    # Files and formats
    L += ["## 1. Files per split", ""]
    rows = []
    for split in SPLITS:
        fs = files[split]
        fmts = sorted({p.suffix.lower() for p in fs}) or ["-"]
        rows.append({"split": split, "files": len(fs), "formats": ", ".join(fmts),
                     "names": ", ".join(p.name for p in fs) or "-",
                     "size (GB)": sum(p.stat().st_size for p in fs) / 1e9})
    L += [md_table(pd.DataFrame(rows)), ""]

    if not infos:
        L.append("No point files found.")
        return "\n".join(L)

    df = pd.DataFrame(infos)

    # Totals
    L += ["## 2. Points per split", ""]
    tot = df.groupby("split", sort=False).agg(files=("file", "count"), points=("points", "sum"),
                                              length_m=("len_polyline_m", "sum")).reset_index()
    tot["points (M)"] = tot.pop("points") / 1e6
    tot["approx track (m)"] = tot.pop("length_m")
    L += [md_table(tot), ""]

    # Fields
    L += ["## 3. Fields and data types", ""]
    all_schemas = {tuple(i["fields"].items()) for i in infos}
    if len(all_schemas) == 1:
        L.append("All files share the same fields:")
    else:
        L.append("**Files have different fields.** Schema of the first file:")
    L += ["", md_table(pd.DataFrame([{"field": k, "dtype": v} for k, v in infos[0]["fields"].items()])), ""]
    if len(all_schemas) > 1:
        for i in infos:
            L.append(f"- {i['split']}/{i['file']}: {', '.join(f'{k}:{v}' for k, v in i['fields'].items())}")
        L.append("")
    L.append(f"Header comments (first file): {'; '.join(infos[0]['comments'])}")
    L.append("")

    L += ["### Value ranges of non-coordinate fields", ""]
    rows = []
    for i in infos:
        for name, s in i["field_stats"].items():
            rows.append({"split": i["split"], "file": i["file"], "field": name, **s})
    L += [md_table(pd.DataFrame(rows)), "",
          "`n_unique_sample` counts distinct values in a 1-in-N subsample (about 1M points).", ""]

    # Geometry
    L += ["## 4. Bounding box and track length per file", ""]
    g = df[["split", "file", "points", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax",
            "dx", "dy", "dz", "len_straight_m", "len_polyline_m", "len_rail_m", "width_m",
            "density_pts_per_m"]].copy()
    g["points"] = g["points"].astype(int)
    L += [md_table(g), "",
          "- Coordinates: RGF93 / CC44 (EPSG:3944) metres, heights NGF-IGN69 (from the Rail3D README).",
          "- `len_straight_m`: extent along the main (PCA) direction.",
          "- `len_polyline_m`: length of a line through 5 m bin centres (follows curves).",
          "- `len_rail_m`: extent of the Rail-class points along their main direction.",
          "- `width_m`: extent across the main direction (corridor width).",
          "- `density_pts_per_m`: points per metre of track.", ""]

    # Classes
    L += ["## 5. Classes", ""]
    if all(not i["class_counts"] for i in infos):
        L.append("No label field found.")
    else:
        L.append(f"Label field: `{infos[0]['label_field']}`")
        warn = [f"{i['file']}: {i['label_warning']}" for i in infos if "label_warning" in i]
        if warn:
            L += ["", "**Warnings:** " + "; ".join(warn)]
        L.append("")
        classes = sorted({c for i in infos for c in i["class_counts"]})
        rows = []
        for c in classes:
            r = {"label": c, "name": class_name(c)}
            for split in SPLITS:
                n = sum(i["class_counts"].get(c, 0) for i in infos if i["split"] == split)
                total = sum(i["points"] for i in infos if i["split"] == split)
                r[f"{split} pts"] = int(n)
                r[f"{split} %"] = 100 * n / total if total else float("nan")
            allp = sum(i["class_counts"].get(c, 0) for i in infos)
            r["all %"] = 100 * allp / df["points"].sum()
            rows.append(r)
        L += ["### Per split", "", md_table(pd.DataFrame(rows)), ""]

        rows = []
        for i in infos:
            r = {"split": i["split"], "file": i["file"]}
            for c in classes:
                r[f"{c} {class_name(c).split(' ')[0]} %"] = 100 * i["class_counts"].get(c, 0) / i["points"]
            rows.append(r)
        L += ["### Per file (% of points)", "", md_table(pd.DataFrame(rows)), ""]

        missing = [(i["split"], i["file"], class_name(c)) for i in infos for c in classes
                   if i["class_counts"].get(c, 0) == 0]
        if missing:
            L.append("Classes absent from a file: " + "; ".join(f"{s}/{f}: {n}" for s, f, n in missing))
            L.append("")

    # Spacing
    L += ["## 6. Point spacing (nearest-neighbour distance)", ""]
    s = df[["split", "file", "median_nn_m", "p10_nn_m", "p90_nn_m", "dup_fraction", "median_nn_nonzero_m"]].copy()
    for col in ("median_nn_m", "p10_nn_m", "p90_nn_m", "median_nn_nonzero_m"):
        s[col.replace("_m", "_cm")] = s.pop(col) * 100
    s["duplicates %"] = s.pop("dup_fraction") * 100
    L += [md_table(s), "",
          "- Distances in cm. `duplicates %`: sampled points with another point at exactly the same position.",
          ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=20_000, help="points per file for NN spacing")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "data_summary.md")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    data_dir = find_data_dir()
    files = list_split_files(data_dir)
    rng = np.random.default_rng(args.seed)
    print(f"Data folder: {data_dir}")

    infos = []
    for split in SPLITS:
        for p in files[split]:
            print(f"  reading {split}/{p.name} ...", end="", flush=True)
            info = inspect_file(p, split, args.sample, rng)
            print(f" {info['points']:,} pts, {info['seconds']:.0f}s")
            infos.append(info)

    report = build_report(data_dir, files, infos, args.sample)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report + "\n")

    # Also save the per-file table as CSV for later steps.
    flat = pd.DataFrame([{k: v for k, v in i.items() if k not in ("fields", "field_stats", "comments", "class_counts")}
                         | {f"class_{c}": n for c, n in i["class_counts"].items()} for i in infos])
    flat.to_csv(args.out.with_name("data_summary_per_file.csv"), index=False)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
