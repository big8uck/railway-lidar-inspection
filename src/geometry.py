"""Step 6: track geometry (gauge, cant, twist) from rail points.

For every tile, the rail points are taken three times:
  true        RAW points whose own label is Rail (the reference)
  true_voxel  RAW points inside 5 cm voxels whose majority label is Rail
              (shows what the voxel grid alone does to the measurement)
  pred        RAW points inside voxels the final model predicts as Rail
              (data/processed/predictions/<split>_final/, src/evaluate.py)
Each set is measured with exactly the same steps; the predicted set never
sees a true label.

Steps
  1. Track coordinates: s = along track (track_dir from Step 2), u = sideways,
     h = height.
  2. Rails: histogram of u -> up to 4 peaks -> one rail each. A quadratic
     u(s) per rail follows any slight bend. Neighbouring rails 1.40-1.60 m
     apart (centre to centre) form a track.
  3. Slices of 0.5 m along s. Per rail: points within 12 cm of the rail
     line; rail top = 95th percentile of h; "head band" = points 0-30 mm
     below the rail top; gauge face = the inner edge of the band (5 %
     trimmed, see below).
  4. Per track: gauge = distance between the two gauge faces (mm), deviation
     from 1435 mm, cant = right rail top - left rail top (mm), twist = change
     of cant over a 3 m base (mm/m). Slices with too few points are skipped.
  5. Gauge quality control: a slice's gauge is rejected if the head band of
     either rail is wider than 90 mm (a real head is ~72 mm): then stray
     edge points ("mixed pixels", where the laser beam hits the head edge
     and returns a point between the head and the ground behind it) have
     entered the band. Seen on validation tile sncf_11, track 1, in the
     LABELLED points as well, so it is a data effect, not a classifier error.

Usage:
    .venv/bin/python src/geometry.py                       # validation + test
    .venv/bin/python src/geometry.py --splits validation   # development

Outputs: results/geometry.md, results/geometry_slices.csv,
         results/figures/geometry_<tile>.png

Plain-language notes
- Gauge is the distance between the INNER sides of the two rail heads
  (the sides the wheel flanges touch), measured a little below the rail top.
  Standard gauge is 1435 mm. The norm (EN 13848-1) measures 14 mm below the
  top; here the face is the innermost part of the 0-30 mm band.
- Cant is the height difference between the two rails. On a curve the outer
  rail is raised; on straight track cant should be about 0.
- Twist is how fast cant changes along the track. A large twist can lift a
  wheel; on straight track it should be about 0.
- Why "5 % trimmed": the scanner produces a few stray points next to sharp
  edges. The absolute innermost point is often such a stray point and makes
  the gauge too narrow. Trimming the innermost 5 % of the band points was
  chosen on VALIDATION because it makes the measured head width (inner to
  outer edge of the band) about 70 mm, close to a real rail head (60E1:
  72 mm). The gauge value itself was not used to choose it. The report shows
  how the gauge changes with other trims.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from inspect_data import md_table
from pointio import RAIL_LABEL, RESULTS_DIR, find_data_dir, get_label_field, load_points
from preprocess import VOXEL_M, load_offset
from rfcommon import PRED_DIR, class_names, split_files
from runinfo import run_isolated
from sanity_checks import GRID, INK, INK2

FIG_DIR = RESULTS_DIR / "figures"
NOMINAL_MM = 1435.0
SLICE_M = 0.5
WINDOW_M = 0.12          # half-width of the corridor around a rail line
TOP_Q = 95               # rail top = this percentile of h
BAND_M = 0.03            # head band: 0-30 mm below the rail top
FACE_TRIM = 5            # % of band points trimmed on the inner side
TRIMS = (0, 2, 5, 10)    # sensitivity check
MIN_RAIL_POINTS = 20     # per rail per slice
MIN_BAND_POINTS = 5      # per rail per slice
HEAD_W_MAX_MM = 90.0     # gauge QC: head band wider than 1.25 x 72 mm = contaminated
HEAD_W_NOMINAL_MM = 72.0  # 60E1 head width, used only for the centre-spacing diagnosis
TWIST_BASE_M = 3.0
PAIR_SPACING_M = (1.40, 1.60)
PEAK_SEP_M = 0.40
PEAK_MIN_SHARE = 0.10
SETS = ("true", "true_voxel", "pred")
SET_LABEL = {"true": "true rail (raw labels)", "true_voxel": "true rail voxels", "pred": "predicted rail"}
COLOURS = {"true": "#257de0", "pred": "#f47230"}  # categorical slots 1 and 2


# --------------------------------------------------------------------------- #
# Raw points -> voxels
# --------------------------------------------------------------------------- #
def raw_to_voxel(xyz: np.ndarray, voxel: float) -> np.ndarray:
    """Index of the Step-2 voxel that holds each raw point (same key as preprocess.voxel_downsample)."""
    ijk = np.floor(xyz / voxel).astype(np.int64)
    ijk -= ijk.min(axis=0)
    dims = ijk.max(axis=0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    del ijk
    _, inv = np.unique(key, return_inverse=True)
    return inv


# --------------------------------------------------------------------------- #
# Rails and slices
# --------------------------------------------------------------------------- #
def find_rails(s: np.ndarray, u: np.ndarray) -> list[np.ndarray]:
    """Up to 4 rails as quadratic u(s) coefficients, sorted by u."""
    edges = np.arange(u.min() - 0.1, u.max() + 0.12, 0.02)
    hist = np.convolve(np.histogram(u, edges)[0], np.ones(5), mode="same").astype(float)
    centres, top = [], hist.max()
    while len(centres) < 4 and hist.max() >= PEAK_MIN_SHARE * top:
        i = int(hist.argmax())
        centres.append(0.5 * (edges[i] + edges[i + 1]))
        hist[np.abs(0.5 * (edges[:-1] + edges[1:]) - centres[-1]) < PEAK_SEP_M] = 0
    fits = []
    for c in sorted(centres):
        w = np.abs(u - c) < 0.25              # wide start: the rail may drift a little along s
        f = np.polyfit(s[w], u[w], 1)
        for _ in range(2):                    # then tighten around the fitted line
            w = np.abs(u - np.polyval(f, s)) < WINDOW_M
            f = np.polyfit(s[w], u[w], 2)
        fits.append(f)
    return fits


def pair_rails(fits: list[np.ndarray], s_mid: float) -> list[tuple[int, int]]:
    c = [np.polyval(f, s_mid) for f in fits]
    pairs, i = [], 0
    while i < len(c) - 1:
        if PAIR_SPACING_M[0] <= c[i + 1] - c[i] <= PAIR_SPACING_M[1]:
            pairs.append((i, i + 1))
            i += 2
        else:
            i += 1
    return pairs


def rail_slice(s: np.ndarray, u: np.ndarray, h: np.ndarray, fit: np.ndarray, inner_sign: int) -> dict:
    """Rail top and gauge face in one slice. inner_sign = +1 if the track centre is at larger u."""
    w = np.abs(u - np.polyval(fit, s)) < WINDOW_M
    n = int(w.sum())
    out = {"n": n, "n_band": 0, "top": np.nan, **{f"face_q{q}": np.nan for q in TRIMS}, "head_w": np.nan,
           "centre": np.nan}
    if n < MIN_RAIL_POINTS:
        return out
    hh, uu = h[w], u[w]
    top = np.percentile(hh, TOP_Q)
    b = uu[(hh <= top) & (hh >= top - BAND_M)]
    out.update(top=top, n_band=len(b))
    if len(b) < MIN_BAND_POINTS:
        return out
    for q in TRIMS:  # inner edge: high percentile if inner side is +u, low if -u
        out[f"face_q{q}"] = np.percentile(b, 100 - q if inner_sign > 0 else q)
    outer = np.percentile(b, FACE_TRIM if inner_sign > 0 else 100 - FACE_TRIM)
    out["head_w"] = abs(out[f"face_q{FACE_TRIM}"] - outer)
    out["centre"] = np.median(b)  # robust head centre: a few stray points barely move the median
    return out


def align_to_rails(s: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Rotate (s, u) so that s follows the rails.

    The Step-2 direction comes from PCA of the whole tile (vegetation
    included) and can be off by ~0.5 degree (sncf_11). PCA of the rail points
    alone (long parallel lines) gives the rail direction.
    """
    c = np.column_stack([s, u])
    c = c - np.median(c, axis=0)
    _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 200_000)], full_matrices=False)
    d = vt[0] if vt[0][0] > 0 else -vt[0]
    ang = float(np.arctan2(d[1], d[0]))
    ca, sa = np.cos(ang), np.sin(ang)
    return s * ca + u * sa, -s * sa + u * ca, ang


def measure(s: np.ndarray, u: np.ndarray, h: np.ndarray, s0: float, n_slices: int) -> tuple[list[dict], dict]:
    s, u, ang = align_to_rails(s, u)
    fits = find_rails(s, u)
    pairs = pair_rails(fits, s0 + n_slices * SLICE_M / 2)
    info = {"rails": len(fits), "tracks": len(pairs), "angle_mrad": round(1000 * ang, 2),
            "rail_u_m": [round(float(np.polyval(f, s0 + n_slices * SLICE_M / 2)), 3) for f in fits]}
    sb = np.floor((s - s0) / SLICE_M).astype(np.int64)
    order = np.argsort(sb, kind="stable")
    bounds = np.searchsorted(sb[order], np.arange(n_slices + 1))
    rows = []
    for k in range(n_slices):
        idx = order[bounds[k]:bounds[k + 1]]
        ss, uu, hh = s[idx], u[idx], h[idx]
        for t, (a, b) in enumerate(pairs):
            L = rail_slice(ss, uu, hh, fits[a], +1)
            R = rail_slice(ss, uu, hh, fits[b], -1)
            row = {"track": t + 1, "slice": k, "chainage_m": (k + 0.5) * SLICE_M,
                   "track_u_m": info["rail_u_m"][a] / 2 + info["rail_u_m"][b] / 2,
                   "n_left": L["n"], "n_right": R["n"], "band_left": L["n_band"], "band_right": R["n_band"],
                   "top_left_m": L["top"], "top_right_m": R["top"],
                   "head_w_left_mm": 1000 * L["head_w"], "head_w_right_mm": 1000 * R["head_w"]}
            for q in TRIMS:
                row[f"gauge_q{q}_mm"] = 1000 * (R[f"face_q{q}"] - L[f"face_q{q}"])
            row["gauge_mm"] = row[f"gauge_q{FACE_TRIM}_mm"]
            row["cant_mm"] = 1000 * (R["top"] - L["top"])
            row["centre_spacing_mm"] = 1000 * (R["centre"] - L["centre"])
            row["gauge_centre_mm"] = row["centre_spacing_mm"] - HEAD_W_NOMINAL_MM
            rows.append(row)
    return rows, info


def tile_job(split: str, path: str) -> dict:
    """One tile, in its own process: raw points -> three rail sets -> slices."""
    with np.load(path) as d:
        name, tdir, org = str(d["source"]), d["track_dir"].astype(np.float64), d["track_origin"]
        stem = path.rsplit("/", 1)[-1][:-4]
    pred_vox = np.load(PRED_DIR / f"{split}_final" / f"{stem}.npz")["pred"]
    with np.load(path) as d:
        true_vox = d["label"]
    rail_id = class_names().index("Rail")

    arr, _, _ = load_points(find_data_dir() / name)
    xyz = np.column_stack([np.asarray(arr[c], dtype=np.float64) for c in "xyz"]) - load_offset()
    raw_rail = np.asarray(arr[get_label_field(arr)]).astype(np.int64) == RAIL_LABEL
    del arr
    inv = raw_to_voxel(xyz, VOXEL_M)
    if inv.max() + 1 != len(pred_vox):
        raise RuntimeError(f"{name}: {inv.max() + 1} voxels from raw points, {len(pred_vox)} in the npz")
    masks = {"true": raw_rail, "true_voxel": true_vox[inv] == rail_id, "pred": pred_vox[inv] == rail_id}
    del inv

    any_rail = masks["true"] | masks["true_voxel"] | masks["pred"]
    c = xyz[any_rail, :2] - org
    s_all = c @ tdir
    u_all = c @ np.array([-tdir[1], tdir[0]])
    h_all = xyz[any_rail, 2]
    s0 = float(np.floor(s_all.min()))
    n_slices = int(np.ceil((s_all.max() - s0) / SLICE_M))
    rows, info = [], {}
    for k, m in masks.items():
        sub = m[any_rail]
        r, info[k] = measure(s_all[sub], u_all[sub], h_all[sub], s0, n_slices)
        info[k]["raw_points"] = int(m.sum())
        rows += [{"split": split, "tile": stem, "set": k, **x} for x in r]
    return {"rows": rows, "info": info, "raw_points": int(len(xyz))}


# --------------------------------------------------------------------------- #
# Along-track quantities and statistics
# --------------------------------------------------------------------------- #
def add_twist(df: pd.DataFrame) -> pd.DataFrame:
    lag = int(round(TWIST_BASE_M / SLICE_M))
    valid = ((df[["n_left", "n_right"]].min(axis=1) >= MIN_RAIL_POINTS)
             & (df[["band_left", "band_right"]].min(axis=1) >= MIN_BAND_POINTS))
    df["valid"] = valid
    for c in ["gauge_mm", "cant_mm", "centre_spacing_mm", "gauge_centre_mm"] + [f"gauge_q{q}_mm" for q in TRIMS]:
        df.loc[~valid, c] = np.nan
    df["gauge_all_mm"] = df["gauge_mm"]
    df["gauge_qc"] = valid & (df[["head_w_left_mm", "head_w_right_mm"]].max(axis=1) <= HEAD_W_MAX_MM)
    df.loc[~df["gauge_qc"], "gauge_mm"] = np.nan
    df["deviation_mm"] = df["gauge_mm"] - NOMINAL_MM
    df = df.sort_values(["split", "tile", "set", "track", "slice"]).reset_index(drop=True)
    g = df.groupby(["split", "tile", "set", "track"])
    prev = g["cant_mm"].shift(lag)
    prev_slice = g["slice"].shift(lag)
    df["twist_mm_per_m"] = np.where(df["slice"] - prev_slice == lag, (df["cant_mm"] - prev) / TWIST_BASE_M, np.nan)
    return df


def q(x: pd.Series, p: float) -> float:
    x = x.dropna()
    return float(np.percentile(x, p)) if len(x) else float("nan")


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, tile, st, tr), d in df.groupby(["split", "tile", "set", "track"]):
        g, c, t = d["gauge_mm"], d["cant_mm"], d["twist_mm_per_m"]
        rows.append({"split": split, "tile": tile, "track": tr, "rail set": st,
                     "slices used": int(d["valid"].sum()), "skipped": int((~d["valid"]).sum()),
                     "gauge QC fail": int((d["valid"] & ~d["gauge_qc"]).sum()),
                     "gauge median (no QC)": d["gauge_all_mm"].median(),
                     "gauge median": g.median(), "gauge IQR": q(g, 75) - q(g, 25),
                     "|dev| p95": q((g - NOMINAL_MM).abs(), 95),
                     "cant median": c.median(), "cant IQR": q(c, 75) - q(c, 25), "|cant| p95": q(c.abs(), 95),
                     "|twist| p95 (mm/m)": q(t.abs(), 95),
                     "head width median": pd.concat([d["head_w_left_mm"], d["head_w_right_mm"]]).median()})
    return pd.DataFrame(rows)


def compare(df: pd.DataFrame, other: str) -> pd.DataFrame:
    """Per-slice difference (other - true) where both sets have a valid slice."""
    key = ["split", "tile", "track", "slice"]
    cols = ["gauge_mm", "cant_mm", "twist_mm_per_m"]
    a = df[df["set"] == "true"].set_index(key)[cols + ["track_u_m"]]
    b = df[df["set"] == other].set_index(key)[cols + ["track_u_m"]]
    j = a.merge(b, left_index=True, right_index=True, suffixes=("_t", "_o"))
    j = j[(j["track_u_m_t"] - j["track_u_m_o"]).abs() < 0.3]  # same track found in both sets
    rows = []
    for split, d in j.groupby(level="split"):
        r = {"split": split, "compared": other}
        for c, lab in zip(cols, ("gauge", "cant", "twist")):
            diff = (d[f"{c}_o"] - d[f"{c}_t"]).dropna()
            r[f"{lab} n"] = len(diff)
            r[f"{lab} bias"] = diff.mean()
            r[f"{lab} RMSE"] = float(np.sqrt((diff ** 2).mean()))
            r[f"{lab} |diff| p95"] = q(diff.abs(), 95)
        rows.append(r)
    return pd.DataFrame(rows)


def trim_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, st), d in df[df["set"].isin(["true", "pred"])].groupby(["split", "set"]):
        rows.append({"split": split, "rail set": st,
                     **{f"trim {t} %": d[f"gauge_q{t}_mm"].median() for t in TRIMS}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_tile(df: pd.DataFrame, split: str, tile: str, out) -> None:
    d = df[(df["tile"] == tile) & df["set"].isin(["true", "pred"])]
    tracks = sorted(d["track"].unique())
    rows = [("gauge_mm", "gauge (mm)", NOMINAL_MM), ("cant_mm", "cant (mm)", 0.0),
            ("twist_mm_per_m", f"twist, {TWIST_BASE_M:.0f} m base (mm/m)", 0.0)]
    fig, axes = plt.subplots(3, len(tracks), figsize=(5.2 * len(tracks), 7.6), sharex=True, squeeze=False)
    for j, tr in enumerate(tracks):
        for i, (col, lab, ref) in enumerate(rows):
            ax = axes[i, j]
            ax.axhline(ref, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
            for st in ("true", "pred"):
                e = d[(d["set"] == st) & (d["track"] == tr)]
                ax.plot(e["chainage_m"], e[col], color=COLOURS[st], linewidth=1.5,
                        alpha=0.9 if st == "true" else 0.85)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(f"Track {tr}", loc="left")
            if i == 2:
                ax.set_xlabel("chainage within the tile (m)")
    handles = [Line2D([], [], color=COLOURS[s], linewidth=2, label=SET_LABEL[s]) for s in ("true", "pred")]
    handles.append(Line2D([], [], color=INK2, linewidth=0.8, linestyle=(0, (4, 3)),
                          label="nominal (1435 mm gauge, 0 cant/twist)"))
    fig.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(0.06, 0.955), frameon=False)
    fig.suptitle(f"{split.capitalize()} tile {tile}: track geometry every {SLICE_M} m", x=0.06, y=0.995,
                 ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def centre_diagnosis(df: pd.DataFrame) -> list[str]:
    """Rail-centre spacing per track: does a low gauge come from stray inner-face points?"""
    rows = []
    for (split, tile, tr), d in df[df["set"].isin(["true", "pred"])].groupby(["split", "tile", "track"]):
        t, p = d[d["set"] == "true"], d[d["set"] == "pred"]
        rows.append({"split": split, "tile": tile, "track": tr,
                     "gauge (inner faces, QC)": t["gauge_mm"].median(),
                     "head width": pd.concat([t["head_w_left_mm"], t["head_w_right_mm"]]).median(),
                     "centre spacing": t["centre_spacing_mm"].median(),
                     "gauge from centres": t["gauge_centre_mm"].median(),
                     "gauge from centres (pred)": p["gauge_centre_mm"].median(),
                     "centre spacing IQR": q(t["centre_spacing_mm"], 75) - q(t["centre_spacing_mm"], 25)})
    tab = pd.DataFrame(rows).sort_values(["split", "tile", "track"])
    nominal = NOMINAL_MM + HEAD_W_NOMINAL_MM
    low = tab[tab["gauge (inner faces, QC)"] < NOMINAL_MM - 5]
    ok = low[(low["gauge from centres"] - NOMINAL_MM).abs() <= 5]
    tr = lambda d: ", ".join(f"{r.tile} track {r.track}" for r in d.itertuples()) or "none"  # noqa: E731
    return [
        "## Diagnosis: rail-centre spacing", "",
        "A second, independent gauge estimate. Head centre = MEDIAN sideways position of the head-band points "
        "(a few stray points barely move a median, unlike the innermost edge). Centre spacing = right centre - "
        f"left centre. Gauge from centres = centre spacing - {HEAD_W_NOMINAL_MM:.0f} mm (nominal 60E1 head "
        f"width), so a normal track gives a spacing of ~{nominal:.0f} mm. Same slices, same points as above; "
        "no setting was changed. (Note: 'centre spacing minus MEASURED head width' would be identical to the "
        "inner-face gauge when the centre is the midpoint of the two edges, so it cannot act as a check; the "
        "nominal width is used instead.)", "",
        "True-rail values (mm, medians over slices) unless marked `pred`:", "",
        md_table(tab.round(1), "{:.1f}"), "",
        f"Tracks whose inner-face gauge is > 5 mm low: {tr(low)}. Of these, gauge from centres within 5 mm of "
        f"1435 mm: {tr(ok)}.", "",
        "**Reading.** If a low-gauge track had a normal centre spacing (~1507 mm), the rails would be where "
        "they should be and the low gauge would come only from stray points on the inner side of the head. "
        "That is NOT what the data shows:", "",
        *[f"- Track {k}: centre spacing {g['centre spacing'].min():.0f}-{g['centre spacing'].max():.0f} mm, "
          f"gauge from centres {g['gauge from centres'].min():.0f}-{g['gauge from centres'].max():.0f} mm, "
          f"inner-face gauge {g['gauge (inner faces, QC)'].min():.0f}-{g['gauge (inner faces, QC)'].max():.0f} mm "
          f"(over {len(g)} tiles)." for k, g in tab.groupby("track")],
        "",
        "- Stray inner-face points explain PART of the deficit where the head band is clearly contaminated "
        "(largest head width), but the centre spacing of the low tracks stays ~7-15 mm below nominal. Both "
        "estimates agree that those tracks measure narrower than the others, in every tile.",
        "- Two explanations remain and this data cannot separate them: (a) the track really is a few mm "
        "narrow there; (b) a scanner-geometry effect that shifts the whole head, not just its inner edge (e.g. "
        "that track seen from further away and from one side only, so the median of the head points is pulled "
        "towards the visible side). A reference survey or the scanner trajectory would decide it.",
        "- Predicted rail gives the same centre spacing as true rail (within ~1-2 mm), so the classifier is "
        "again not the cause.",
        "",
        "Caveats: the nominal head width (72 mm) is assumed; the rail type is not given.",
    ]


def interpretation(summ: pd.DataFrame, comp: pd.DataFrame) -> list[str]:
    """Plain-language reading of the numbers (test split if present, else validation)."""
    split = "test" if (comp["split"] == "test").any() else "validation"
    c = comp[(comp["split"] == split) & (comp["compared"] == "pred")].iloc[0]
    cv = comp[(comp["split"] == split) & (comp["compared"] == "true_voxel")].iloc[0]
    t = summ[summ["rail set"] == "true"].sort_values(["tile", "track"])
    near = t[(t["gauge median"] - NOMINAL_MM).abs() <= 5]
    low = t[(t["gauge median"] - NOMINAL_MM) < -5]
    tr = lambda d: ", ".join(f"{r.tile} track {r.track}" for r in d.itertuples()) or "none"  # noqa: E731
    gt = pd.DataFrame({"tile": t["tile"], "track": t["track"],
                       "gauge QC pass %": 100 * (1 - t["gauge QC fail"] / t["slices used"]),
                       "gauge median (QC)": t["gauge median"], "gauge median (no QC)": t["gauge median (no QC)"],
                       "head width median": t["head width median"]})
    return [
        "## Are the numbers believable?", "",
        f"**Segmentation is good enough to measure with.** On {split}, geometry from predicted rail differs from "
        f"geometry from true rail by {c['gauge bias']:+.1f} mm in gauge (RMSE {c['gauge RMSE']:.1f} mm), "
        f"{c['cant bias']:+.1f} mm in cant (RMSE {c['cant RMSE']:.1f} mm) and {c['twist RMSE']:.2f} mm/m RMSE in "
        "twist. That is smaller than the method's own uncertainty (below), so the classifier is not the weak link. "
        "The extra Ground voxels that the model calls Rail lie at sleeper/ballast height, 12-15 cm below the "
        "rail top, so the 0-30 mm head band ignores them. The voxel grid alone (`true_voxel`) adds only "
        f"{cv['gauge RMSE']:.1f} mm gauge RMSE.", "",
        f"**Cant is near 0, as expected on straight track.** Medians per track lie between "
        f"{t['cant median'].min():+.1f} and {t['cant median'].max():+.1f} mm; the slice-to-slice scatter (IQR "
        f"{t['cant IQR'].min():.0f}-{t['cant IQR'].max():.0f} mm) is mostly measurement noise. Twist is the "
        f"change of that noisy cant over 3 m, so its 95th percentile (~{t['|twist| p95 (mm/m)'].median():.0f} mm/m) "
        "is an upper bound on what this data can resolve, not a sign of real twist.", "",
        "**Gauge: near 1435 mm on some tracks, 10-15 mm low on others.** True-rail gauge per track (all splits):",
        "", md_table(gt.round(1), "{:.1f}"), "",
        f"Within 5 mm of 1435 mm: {tr(near)}. More than 5 mm low: {tr(low)}. A gauge 10-15 mm below 1435 mm is "
        "unlikely on a line in service, so these low values most likely contain measurement bias; the centre-spacing diagnosis above shows that part of it, but not all, comes from stray inner-face points. "
        "Where it is worst, stray edge points next to the inner side of a rail head widen the head band (head "
        "width up to ~100-120 mm instead of ~72 mm) and pull the gauge face inwards; most of those slices fail "
        "the QC. The effect is in the labelled points too, so it comes from the scan, not from the model. "
        "The QC removes the worst slices but not the whole bias: tracks with a low gauge stay low even on "
        "QC-passed slices. The low tracks are all 'track 1' (the same side of the line in every tile). A "
        "possible cause is the scanner position (e.g. the survey train on the other track, so track 1 was seen "
        "from further away and at a flatter angle); the dataset has no trajectory, so this cannot be checked "
        "here.", "",
        "## Accuracy notes (what limits the numbers)", "",
        "- **Point spacing ~2.4 cm.** A 0.5 m slice holds ~60 points in the head band of each rail; the gauge "
        "face is found from a handful of them. Expect +-1-2 cm per slice, not the millimetre accuracy of a track "
        "recording car (gauge IQR per track here: "
        f"{t['gauge IQR'].min():.0f}-{t['gauge IQR'].max():.0f} mm).",
        "- **Definition of the face.** The median gauge moves by ~20 mm between no trim and a 10 % trim (table "
        "above). The 5 % trim was set on validation from the head width, but the absolute gauge carries a "
        "systematic uncertainty of several mm. Differences (predicted vs true, along-track changes) are much "
        "more reliable than absolute values.",
        "- **Scanner edge effects.** Mixed pixels at the rail-head edges (and possibly small misalignment "
        "between scan passes) depend on where the scanner was relative to each rail, so some tracks are "
        "affected and others are not. The head-width QC detects this but cannot correct it.",
        "- **Voxels and label edges.** Rail labels are per raw point, predictions per 5 cm voxel; voxels at the "
        "rail edge mix rail and ballast. Mapping voxels back to raw points keeps the measurement precise; the "
        "`true_voxel` comparison shows this costs < 1-2 mm.",
        "- **No reference survey.** There is no independent measurement (track recording car, gauge trolley) of "
        "these tiles. 'Near 1435 mm' and 'near 0 cant' are plausibility checks, not validation of the absolute "
        "accuracy. The rail type (head width) is assumed, not known.",
        "- **Straight tiles only.** All tiles are straight, so curves (real cant, gauge widening) are untested.",
    ]


def write_report(df: pd.DataFrame, infos: dict, runtimes: dict, figs: list[str]) -> None:
    summ = summary(df)
    comp = pd.concat([compare(df, "pred"), compare(df, "true_voxel")], ignore_index=True)
    rails = pd.DataFrame([{"split": k[0], "tile": k[1], "rail set": st, "raw points": v["raw_points"],
                           "rails found": v["rails"], "tracks": v["tracks"],
                           "rail centres u (m)": ", ".join(f"{x:.3f}" for x in v["rail_u_m"])}
                          for k, inf in infos.items() for st, v in inf.items()])
    main = summ[summ["rail set"] != "true_voxel"]
    L = ["# Step 6: track geometry from rail points", "",
         f"Generated by `src/geometry.py` on {time.strftime('%Y-%m-%d %H:%M')}. Developed on validation; "
         "test was added only after the method and all thresholds were fixed, for reporting. Nothing was tuned "
         "on test (later reruns changed only the wording of this report).", "",
         "## Method", "",
         "- Rail points: RAW points (not voxels). `true` = raw points labelled Rail; `pred` = raw points inside "
         "5 cm voxels that the final model (+A+C) predicts as Rail; `true_voxel` = raw points inside voxels whose "
         "majority label is Rail (isolates the effect of the voxel grid).",
         "- Track coordinates from the Step-2 track direction: s along, u sideways, h height. Rails = peaks of the "
         f"u histogram; quadratic u(s) per rail; rails {PAIR_SPACING_M[0]:.2f}-{PAIR_SPACING_M[1]:.2f} m apart "
         "form a track (track 1 = smaller u).",
         f"- Slices of {SLICE_M} m. Per rail: points within {100 * WINDOW_M:.0f} cm of the rail line; rail top = "
         f"{TOP_Q}th percentile of h; head band = 0-{1000 * BAND_M:.0f} mm below the top; gauge face = inner edge "
         f"of the band, innermost {FACE_TRIM} % trimmed as scanner noise.",
         f"- Gauge = right face - left face; cant = right top - left top; twist = (cant(s) - cant(s - "
         f"{TWIST_BASE_M:.0f} m)) / {TWIST_BASE_M:.0f} m.",
         f"- A slice is skipped if a rail has < {MIN_RAIL_POINTS} points or < {MIN_BAND_POINTS} points in the "
         "head band.",
         f"- Gauge quality control: if the head band of either rail is wider than {HEAD_W_MAX_MM:.0f} mm "
         "(1.25 x a 72 mm rail head), stray scanner points (edge 'mixed pixels') have entered the band and the "
         "gauge of that slice is not used. Cant and twist use the rail top only and are kept. The rule was set "
         "on validation from the physical head width, not from the gauge value.", "",
         "## Rails found", "", md_table(rails), "",
         "## Summary per track (mm unless stated)", "",
         "`skipped` = too few points. `gauge QC fail` = slices whose gauge was rejected by the head-width rule. "
         "Gauge statistics use QC-passed slices; `gauge median (no QC)` uses all slices. "
         "`|dev| p95` = 95th percentile of |gauge - 1435 mm|. `head width` = inner to outer edge of the head band "
         "(real 60E1 head: 72 mm).", "",
         md_table(main.round(1), "{:.1f}"), "",
         "## Predicted rail vs true rail (per slice, predicted - true)", "",
         "Bias = mean difference; RMSE = root mean square difference. `true_voxel` rows show the part of the "
         "difference caused by the 5 cm voxel grid and label edges alone (no classifier).", "",
         md_table(comp.round(2), "{:.2f}"), "",
         "## Sensitivity: median gauge (mm) vs the inner-edge trim", "",
         "The trim (fixed at 5 % on validation using the head width) moves the gauge by several mm. This is a "
         "systematic uncertainty of the method, not noise.", "",
         md_table(trim_table(df).round(1), "{:.1f}"), "",
         "## Figures", "",
         "Gauge, cant and twist along each tile; true rail (blue) and predicted rail (orange) on the same axes. "
         "Gaps in the gauge line = slices rejected by the gauge QC.", "",
         *[f"- `{f}`" for f in figs], "",
         *centre_diagnosis(df), "",
         *interpretation(summ, comp), "",
         "## Runtime", "", *[f"- {k}: {v['seconds']:.0f} s, peak {v['peak_mem_mb']:,.0f} MB" for k, v in runtimes.items()],
         "", "Per-slice values: `results/geometry_slices.csv`.", ""]
    (RESULTS_DIR / "geometry.md").write_text("\n".join(L))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    args = ap.parse_args(argv)
    print(f"Free disk: {shutil.disk_usage(RESULTS_DIR).free / 1e9:.1f} GB")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows, infos, runtimes = [], {}, {}
    for split in args.splits:
        for f in split_files(split):
            print(f"  {split}/{f.stem} ...", end="", flush=True)
            r = run_isolated(tile_job, (split, str(f)))
            rows += r["rows"]
            infos[(split, f.stem)] = r["info"]
            runtimes[f"{split}/{f.stem}"] = {"seconds": r["seconds"], "peak_mem_mb": r["peak_mem_mb"]}
            print(f" {r['seconds']:.0f}s, peak {r['peak_mem_mb']:.0f} MB, "
                  + ", ".join(f"{k}: {v['rails']} rails/{v['tracks']} tracks" for k, v in r["info"].items()),
                  flush=True)
    df = add_twist(pd.DataFrame(rows))
    df.to_csv(RESULTS_DIR / "geometry_slices.csv", index=False, float_format="%.5g")
    figs = []
    for (split, tile), _ in df.groupby(["split", "tile"]):
        out = FIG_DIR / f"geometry_{tile}.png"
        plot_tile(df, split, tile, out)
        figs.append(str(out.relative_to(RESULTS_DIR.parent)))
    write_report(df, infos, runtimes, figs)
    print(f"Wrote {RESULTS_DIR / 'geometry.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
