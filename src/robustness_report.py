"""Tables and figures for Experiment 3 (called by src/robustness.py --step report).

Reads only the small JSON files of the finished runs. Writes
results/robustness.md, results/robustness_*.csv and two figures.
The clean reference is the control run (unchanged points through the same code).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from inspect_data import md_table
from pointio import RESULTS_DIR
from rfcommon import class_names, miou_present, per_class_metrics
from robustness import CONTROL, SETTINGS
from sanity_checks import FIG_DIR, GRID, INK, INK2, SEQ
from synthetic import cached, tiles

BLUE, ORANGE = "#257de0", "#f47230"
LABEL = {CONTROL: "clean", "keep50": "50 % of points", "keep25": "25 % of points", "keep10": "10 % of points",
         "noise10": "10 mm noise", "noise20": "20 mm noise", "keep25_noise10": "25 % + 10 mm noise"}
MODELS = {"final": "final (+A+C)", "ratios": "count ratios (+A+B+C)"}
MIN_N = 30  # fewer common slices than this: no RMSE is shown
KEY = ["tile", "track", "slice"]
MEASURES = {"gauge": "gauge_mm", "cant": "cant_mm", "twist": "twist_mm_per_m"}


def rmse(x: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def cm_sum(runs: dict, name: str, model: str) -> np.ndarray:
    return sum(np.array(r[f"cm_{model}"]) for r in runs[name].values())


def slices(runs: dict, name: str, model: str, kind: str) -> pd.DataFrame:
    df = pd.concat([pd.DataFrame(r[f"slices_{model}"]) for r in runs[name].values()])
    return df[df["set"] == kind].set_index(KEY).sort_index()


def segmentation(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, cls = [], []
    for name in runs:
        row = {"setting": LABEL[name], "raw points (M)": sum(r["raw_points"] for r in runs[name].values()) / 1e6,
               "voxels (M)": sum(r["voxels"] for r in runs[name].values()) / 1e6}
        for m, lab in MODELS.items():
            cm = cm_sum(runs, name, m)
            row[f"mIoU {lab}"] = miou_present(cm)
            row[f"change {lab}"] = miou_present(cm) - miou_present(cm_sum(runs, CONTROL, m))
            pc = per_class_metrics(cm, class_names())
            cls += [{"setting": LABEL[name], "model": m, **r} for r in pc.to_dict("records")]
        for t, r in runs[name].items():
            row[f"{t} (final)"] = miou_present(np.array(r["cm_final"]))
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(cls)


def geometry(runs: dict) -> pd.DataFrame:
    """Predicted rail against labelled rail: in the same scan, and in the clean scan."""
    ref = slices(runs, CONTROL, "final", "true")
    rows = []
    for name in runs:
        for m in MODELS:
            p, t = slices(runs, name, m, "pred"), slices(runs, name, m, "true")
            row = {"setting": LABEL[name], "model": m, "slices with cant %": 100 * p["cant_mm"].count() / len(ref),
                   "slices with gauge %": 100 * p["gauge_mm"].count() / len(ref),
                   "labels: slices with cant %": 100 * t["cant_mm"].count() / len(ref),
                   "labels: slices with gauge %": 100 * t["gauge_mm"].count() / len(ref),
                   "head width (mm)": float(np.nanmedian(p[["head_w_left_mm", "head_w_right_mm"]]))}
            for q, col in MEASURES.items():
                same, clean = (p[col] - t[col]).dropna(), (p[col] - ref[col]).dropna()
                scan = (t[col] - ref[col]).dropna()
                row |= {f"{q} RMSE same scan": rmse(same), f"{q} bias vs clean": float(clean.mean()),
                        f"{q} RMSE vs clean": rmse(clean), f"{q} n vs clean": len(clean),
                        f"{q} RMSE labels vs clean": rmse(scan)}
            rows.append(row)
    return pd.DataFrame(rows)


def feature_shift(runs: dict) -> pd.DataFrame:
    """Change of the class mean, in units of the clean standard deviation of that class."""
    def pooled(name: str) -> pd.DataFrame:
        d = pd.concat([pd.DataFrame(r["features"]) for r in runs[name].values()])
        d["s1"], d["s2"] = d["n"] * d["mean"], d["n"] * (d["std"] ** 2 + d["mean"] ** 2)
        g = d.groupby(["class", "feature"])[["n", "s1", "s2"]].sum()
        mean = g["s1"] / g["n"]
        return pd.DataFrame({"mean": mean, "std": np.sqrt(np.maximum(g["s2"] / g["n"] - mean ** 2, 0))})

    c = pooled(CONTROL)
    out = {LABEL[n]: (pooled(n)["mean"] - c["mean"]) / c["std"] for n in runs if n != CONTROL}
    return pd.DataFrame(out).reset_index()


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def panels(axes, series, ylabel: str) -> None:
    """Left: fewer points. Right: more noise. `series` = (value by setting label, colour, dash)."""
    groups = [([CONTROL, "keep50", "keep25", "keep10"], ["100", "50", "25", "10"], "points kept (%)"),
              ([CONTROL, "noise10", "noise20"], ["0", "10", "20"], "noise sigma per axis (mm)")]
    for ax, (names, ticks, xl) in zip(axes, groups):
        for val, col, dash in series:
            ax.plot(range(len(names)), [val[LABEL[n]] for n in names], color=col, linewidth=2, linestyle=dash,
                    marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1)
        ax.set_xticks(range(len(names)), ticks)
        ax.set_xlabel(xl)
        ax.margins(x=0.08)
        style(ax)
    axes[0].set_ylabel(ylabel)


def fig_segmentation(seg: pd.DataFrame, cls: pd.DataFrame, out) -> None:
    fig = plt.figure(figsize=(11.5, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 0.8, 1.7), wspace=0.32, left=0.06, right=0.99, top=0.8, bottom=0.14)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1], sharey=a)
    s = seg.set_index("setting")
    panels((a, b), [(s[f"mIoU {MODELS['final']}"], BLUE, "-"), (s[f"mIoU {MODELS['ratios']}"], ORANGE, "-")], "mIoU")
    a.set_ylim(0, 0.85)
    fig.legend(handles=[Line2D([], [], color=c, linewidth=2, marker="o", label=MODELS[m])
                        for m, c in (("final", BLUE), ("ratios", ORANGE))],
               ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.05, 0.94))
    ax = fig.add_subplot(gs[2])
    names = [n for n in class_names() if cls[(cls["class"] == n) & (cls["support"] > 0)].size]
    t = cls[cls["model"] == "final"].pivot(index="class", columns="setting", values="IoU").loc[names, list(s.index)]
    ax.imshow(t.to_numpy(float), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.5 else INK)
    ax.set_xticks(range(t.shape[1]), [c.replace(" of points", "\npoints").replace(" + 10 mm noise", " +\n10 mm").replace(
        " noise", "\nnoise") for c in t], fontsize=8)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("IoU per class, final model", loc="left")
    fig.suptitle("Segmentation on degraded validation scans (sncf_09 + sncf_11)", x=0.06, ha="left", fontsize=11,
                 color=INK)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_geometry(geo: pd.DataFrame, out) -> None:
    g = geo[geo["model"] == "final"].set_index("setting")
    fig, axes = plt.subplots(3, 2, figsize=(8.6, 8.4), sharey="row", gridspec_kw={"width_ratios": (1.25, 1)})
    g = g.copy()
    for q in ("gauge", "cant"):  # an RMSE of a handful of slices says nothing
        g.loc[g[f"{q} n vs clean"] < MIN_N, f"{q} RMSE vs clean"] = np.nan
    dash = (0, (4, 3))
    for row, q in zip(axes, ("gauge", "cant")):
        panels(row, [(g[f"{q} RMSE vs clean"], BLUE, "-"), (g[f"{q} RMSE labels vs clean"], INK2, dash)],
               f"{q} RMSE (mm)")
        row[0].set_ylim(bottom=0)
    panels(axes[2], [(g["slices with gauge %"], BLUE, "-"), (g["labels: slices with gauge %"], INK2, dash)],
           "slices with a gauge (%)")
    axes[2, 0].set_ylim(0, 100)
    fig.legend(handles=[Line2D([], [], color=BLUE, linewidth=2, marker="o", label="predicted rail"),
                        Line2D([], [], color=INK2, linewidth=2, linestyle=dash, marker="o",
                               label="labelled rail (scan effect only)")],
               ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.08, 0.965))
    fig.suptitle("Track geometry on degraded scans, compared with labelled rail in the clean scan", x=0.09,
                 ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def table(d: pd.DataFrame, digits: int) -> str:
    return md_table(d, f"{{:,.{digits}f}}").replace("nan", "–")


def render(runs: dict, seg: pd.DataFrame, cls: pd.DataFrame, geo: pd.DataFrame, shift: pd.DataFrame) -> str:
    order = [LABEL[n] for n in runs]
    fin, rat = f"mIoU {MODELS['final']}", f"mIoU {MODELS['ratios']}"
    m = seg.set_index("setting")
    g = geo[geo["model"] == "final"].set_index("setting")
    gr = geo[geo["model"] == "ratios"].set_index("setting")
    rail = cls[cls["class"] == "Rail"].set_index(["model", "setting"])
    k10, k25, k50, n10, n20 = (LABEL[n] for n in ("keep10", "keep25", "keep50", "noise10", "noise20"))
    ri = class_names().index("Rail")
    lost = {a: cm_sum(runs, "keep10", a)[ri] / cm_sum(runs, "keep10", a)[ri].sum() for a in MODELS}
    ground = class_names().index("Ground")
    iou = {a: cls[cls["model"] == a].pivot(index="class", columns="setting", values="IoU").reindex(
        index=class_names(), columns=order).dropna(how="all").reset_index() for a in MODELS}
    seg_t = seg[["setting", "raw points (M)", "voxels (M)", fin, f"change {MODELS['final']}", rat,
                 f"change {MODELS['ratios']}", *[f"{t} (final)" for t in tiles()]]]
    geo_t = geo.copy()
    for q in MEASURES:
        geo_t.loc[geo_t[f"{q} n vs clean"] < MIN_N, [c for c in geo_t if c.startswith(q) and "labels" not in c
                                                     and " n " not in c]] = np.nan
    cover = geo[["setting", "model", "slices with cant %", "slices with gauge %", "labels: slices with cant %",
                 "labels: slices with gauge %", "head width (mm)"]]
    err = geo_t[["setting", "model", *[f"{q} {c}" for q in MEASURES for c in
                                       ("RMSE same scan", "RMSE vs clean", "RMSE labels vs clean")]]]
    bias = geo_t[["setting", "model", "gauge bias vs clean", "gauge n vs clean", "cant bias vs clean",
                  "cant n vs clean"]]
    sr = shift[shift["class"] == "Rail"].drop(columns="class")
    top = sr.loc[sr[[k10, n20]].abs().max(axis=1).sort_values(ascending=False).index].head(8)
    secs = sum(r["seconds"] for x in runs.values() for r in x.values())
    return f"""# Experiment 3: sparser and noisier scans

Generated by `src/robustness.py --step report`. Validation tiles only ({", ".join(tiles())}). The test split was not
read and nothing was tuned. All segmentation metrics are on 5 cm voxels.

**Question:** does the frozen model still work, and can the track still be measured, when the LiDAR is sparser or
noisier than the one it was trained on?

## Short answer

- **Down to 25 % of the points the pipeline holds.** mIoU goes from {m.at["clean", fin]:.3f} to {m.at[k25, fin]:.3f},
  Rail IoU from {rail.at[("final", "clean"), "IoU"]:.2f} to {rail.at[("final", k25), "IoU"]:.2f}, and
  {g.at[k25, "slices with cant %"]:.0f} % of the slices still give a cant.
- **At 10 % it fails.** Rail recall falls to {rail.at[("final", k10), "recall"]:.2f}
  ({100 * lost["final"][ground]:.0f} % of the rail voxels are called Ground) and almost no slice can be measured.
- **10 mm noise does not hurt the segmentation** (mIoU {m.at[n10, fin]:.3f}) **but it does hurt the gauge**: only
  {g.at[n10, "slices with gauge %"]:.0f} % of the slices pass the gauge quality control
  (clean: {g.at["clean", "slices with gauge %"]:.0f} %). At 20 mm it is {g.at[n20, "slices with gauge %"]:.0f} %.
- **Raw neighbour counts are the weak point of the frozen model.** The comparison model uses count ratios instead. It
  is worse on clean data ({m.at["clean", rat]:.3f}) but better at 10 % density ({m.at[k10, rat]:.3f} against
  {m.at[k10, fin]:.3f}).

## Setup

- The RAW points are degraded, then the unchanged pipeline runs: voxels, features, model, smoothing, geometry.
- **Thinning** keeps each point with a fixed probability. **Noise** adds an independent Gaussian error to x, y and z
  of each point; sigma is per axis.
- **Final model:** the frozen +A+C. **Comparison model:** +A+B from Step 4b with the same smoothing. The only
  difference is raw neighbour counts (final) or count ratios (comparison). It is a diagnostic; the final model stays
  as it was.
- **Control:** the undegraded points through the same code give exactly the stored result of the frozen model
  (confusion matrix, feature statistics and all track slices) on both tiles.
- Full scope: all {len(SETTINGS)} settings on both tiles. No setting was dropped.

## Segmentation

![mIoU and IoU per class](figures/robustness_segmentation.png)

{table(seg_t, 3)}

mIoU is over the classes present in the truth. The truth is rebuilt for each degraded scan (majority label of its
voxels), so the voxel sets differ. Small changes such as +0.006 at 50 % are not a real improvement: they come mostly
from Signalling and Installation, which have few voxels.

**IoU per class, final model**

{table(iou["final"], 3)}

**IoU per class, comparison model with count ratios**

{table(iou["ratios"], 3)}

**Rail precision and recall**

{table(cls[cls["class"] == "Rail"][["setting", "model", "support", "precision", "recall"]], 3)}

## Why it fails: feature shift on Rail

Change of the mean over the labelled Rail voxels, in units of the clean standard deviation. The 8 features with the
largest shift (all features and classes: `robustness_feature_shift.csv`).

{table(top, 1)}

- `n_neighbours_*` counts points, so it follows the density directly. At 10 % density the 0.5 m count of a rail voxel
  is about {abs(sr.set_index("feature").at["n_neighbours_0.50", k10]):.0f} standard deviations away from the clean
  value.
- Noise shifts the counts the other way: a blurred rail fills more voxels. At 20 mm the final model misses
  {100 * (1 - rail.at[("final", n20), "recall"]):.0f} % of the rail voxels; the comparison model misses
  {100 * (1 - rail.at[("ratios", n20), "recall"]):.0f} %.
- The two models differ only in the count features, so this points to the counts as the main cause.

## Track geometry

![Geometry errors](figures/robustness_geometry.png)

**How many slices can be measured** (% of the {len(slices(runs, CONTROL, "final", "true"))} slices). The `labels`
columns use the labelled rail points of the degraded scan: this is the limit of the scan and the method, with no
model error.

{table(cover, 1)}

**Errors in mm (twist in mm/m)**

- `same scan`: predicted rail against labelled rail in the same degraded scan. This is the model error.
- `vs clean`: predicted rail in the degraded scan against labelled rail in the clean scan. This is the total error.
- `labels vs clean`: labelled rail, degraded against clean. This is the scan effect alone.
- '–' = fewer than {MIN_N} common slices.

{table(err, 1)}

**Bias against the clean labelled rail (mm)**

{table(bias, 1)}

- **The scan limits the geometry, not the model.** For thinning to 25 % and 10 mm noise, the total error is about as
  large as the error with perfect labels.
- **At 10 % density a better model does not save the geometry.** The comparison model finds
  {100 * rail.at[("ratios", k10), "recall"]:.0f} % of the rail voxels, but only
  {gr.at[k10, "slices with cant %"]:.0f} % of its slices are valid. Even the labelled rail gives only
  {g.at[k10, "labels: slices with cant %"]:.0f} %, because the rule asks for 20 points per rail per 0.5 m. Longer
  slices would be needed; this was not tried.
- **Noise makes the gauge narrower** ({g.at[n10, "gauge bias vs clean"]:+.1f} mm at 10 mm). Noise widens the measured
  rail head ({g.at["clean", "head width (mm)"]:.0f} mm clean, {g.at[n20, "head width (mm)"]:.0f} mm at 20 mm noise),
  moves the inner edge inwards, and pushes slices over the 90 mm limit.
- **Thinning makes the gauge wider** ({g.at[k25, "gauge bias vs clean"]:+.1f} mm at 25 %) and lets MORE slices pass
  ({g.at[k25, "slices with gauge %"]:.0f} %). This is not an improvement: with fewer points the stray edge points are
  missed, so the head looks narrower.
- **Cant is more robust than gauge** because it uses the rail tops, not the edges.

## Limits of this experiment

- Two tiles from one scanner. The numbers show a trend, not a confidence interval.
- Random thinning is not a real sparse scanner. A real one has scan lines, and its density falls with distance.
- The noise is independent for each point. Real errors are partly shared (range offset, trajectory, registration), and
  shared errors do not average out.
- RMSE values use only slices that are valid in both scans. The hardest slices drop out, so the errors are optimistic
  when few slices remain.
- Rare classes (Signalling, Installation) move the mIoU a lot. Read the per-class table.

Compute time: {secs / 60:.0f} min for {sum(len(x) for x in runs.values())} tile runs, peak memory
{max(r["peak_mem_mb"] for x in runs.values() for r in x.values()) / 1000:.1f} GB. Tables: `results/robustness_*.csv`.
"""


def write_report() -> None:
    runs = {n: {t: r for t in tiles() if (r := cached(n, t))} for n in (CONTROL, *SETTINGS)}
    missing = [(n, t) for n in runs for t in tiles() if t not in runs[n]]
    if missing:
        raise SystemExit(f"Runs missing: {missing}")
    seg, cls = segmentation(runs)
    geo, shift = geometry(runs), feature_shift(runs)
    for name, d in (("segmentation", seg), ("per_class", cls), ("geometry", geo), ("feature_shift", shift)):
        d.round(5).to_csv(RESULTS_DIR / f"robustness_{name}.csv", index=False)
    fig_segmentation(seg, cls, FIG_DIR / "robustness_segmentation.png")
    fig_geometry(geo, FIG_DIR / "robustness_geometry.png")
    (RESULTS_DIR / "robustness.md").write_text(render(runs, seg, cls, geo, shift))
    print("Wrote results/robustness.md")
