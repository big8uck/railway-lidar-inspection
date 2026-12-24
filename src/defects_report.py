"""Tables, figures and text for Experiment 4 (called by src/defects.py --step report)."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from defects import (
    BLOBS, CLEAR_HALF_M, CLEAR_TOP_M, GAUGE_KNOTS, GAUGE_RUNS, LINK_M, MIN_CLUSTER, N_GAUGE, N_TWIST, RULES, TILE,
    TRACK, TWIST_KNOTS, TWIST_RUNS, runs_over, signal, smallest_threshold,
)
from geometry import SLICE_M, TWIST_BASE_M
from inspect_data import md_table
from pointio import RESULTS_DIR
from rfcommon import class_names, miou_present
from sanity_checks import FIG_DIR, GRID, INK, INK2
from synthetic import SYN_DIR, cached, tiles

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9e9e9e"
COL = {"gauge": "gauge_mm", "twist": "twist_mm_per_m"}


def slices(d: dict, kind: str = "pred", track: int = TRACK) -> pd.DataFrame:
    df = pd.DataFrame(d)
    return df[(df["set"] == kind) & (df["track"] == track)].set_index("slice").sort_index()


def expected(kind: str, size: float, ch: np.ndarray) -> np.ndarray:
    """Injected change of the measured value at each slice centre."""
    if kind == "gauge":
        return size * np.interp(ch, GAUGE_KNOTS, (0, 1, 1, 0))
    def cant(x):
        return -size * np.interp(x, TWIST_KNOTS, (0, 1, 1, 0))
    return (cant(ch) - cant(ch - TWIST_BASE_M)) / TWIST_BASE_M


def alarms(df: pd.DataFrame, rules: dict, zone: dict) -> list[dict]:
    """Every gauge and twist alarm in one run, on both tracks; is it at the injected fault?"""
    out = []
    for kind in ("gauge", "twist"):
        for tr in (1, 2):
            x, ch = signal(df, tr, kind), slices(df, track=tr)["chainage_m"].to_numpy()
            for a, b, sign in runs_over(x, rules[f"T_{kind}"], rules[f"N_{kind}"]):
                lo, hi = ch[a] - SLICE_M / 2, ch[b] + SLICE_M / 2
                z = zone.get(kind)
                out.append({"alarm": kind, "track": tr, "from_m": lo, "to_m": hi, "peak": float(x[a:b + 1][
                    np.argmax(sign * x[a:b + 1])]), "at fault": bool(z and tr == TRACK and lo < z[1] and hi > z[0])})
    return out


def fault_rows(rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = rules["slices"][TILE]
    rows, al = [], []
    for run, size in {**GAUGE_RUNS, **TWIST_RUNS, "blobs": 0}.items():
        r = cached(run, TILE)
        kind = "gauge" if run in GAUGE_RUNS else "twist" if run in TWIST_RUNS else None
        # a twist value looks back 3 m, so the fault reaches 3 m past its end
        zone = {"gauge": {"gauge": (GAUGE_KNOTS[0], GAUGE_KNOTS[-1])},
                "twist": {"twist": (TWIST_KNOTS[0], TWIST_KNOTS[-1] + TWIST_BASE_M)}}.get(kind, {})
        found = alarms(pd.DataFrame(r["slices_final"]), rules, zone)
        al += [{"run": run, **a} for a in found]
        if kind is None:
            continue
        row = {"run": run}
        for s in ("pred", "true"):
            d, c = slices(r["slices_final"], s), slices(clean, s)
            ch = d["chainage_m"].to_numpy()
            exp, got = expected(kind, size, ch), (d[COL[kind]] - c[COL[kind]]).to_numpy(float)
            full = np.abs(exp) > 0.99 * np.abs(exp).max()
            row |= {f"{s} injected": float(np.abs(exp).max()),
                    f"{s} measured": float(np.nanmean(got[full] * np.sign(exp[full]))),
                    f"{s} slices": f"{int(np.isfinite(got[full]).sum())} of {int(full.sum())}",
                    f"{s} RMSE": float(np.sqrt(np.nanmean((got - exp)[np.abs(exp) > 0] ** 2)))}
        hit = [a for a in found if a["at fault"]]
        row |= {"alarms at fault": len(hit), "alarms elsewhere": len(found) - len(hit),
                "alarm from-to (m)": "; ".join(f"{a['from_m']:.1f}-{a['to_m']:.1f}" for a in hit) or "none"}
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(al, columns=["run", "alarm", "track", "from_m", "to_m", "peak", "at fault"])


def blob_rows(r: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Match each ball with the envelope clusters; return leftover clusters as well."""
    env = r["envelope"]
    big = [c for c in env["clusters"] if c["source"] == "pred" and c["voxels"] >= MIN_CLUSTER]
    used, rows = set(), []
    for b in env["blobs"]:
        tr, ch, du, h, ins = BLOBS[b["blob"]]
        m = [i for i, c in enumerate(big) if c["track"] == tr and abs(c["chainage_m"] - ch) < 0.4
             and abs(c["u_m"] - du) < 0.4 and c["h_min_m"] - 0.3 < h < c["h_max_m"] + 0.3]
        used |= set(m)
        rows.append({"ball": b["blob"], "track": tr, "chainage (m)": ch, "sideways (m)": du, "height (m)": h,
                     "inside": "yes" if ins else "no", "voxels": b["voxels"],
                     "predicted Vegetation %": 100 * b["predicted Vegetation"] / b["voxels"],
                     "main class": b["main class predicted"], "alarm": "yes" if m else "no",
                     "correct": "yes" if bool(m) == ins else "NO"})
    return pd.DataFrame(rows), [c for i, c in enumerate(big) if i not in used]


def calibration(rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How much clean data is behind each threshold, and what each tile alone would give."""
    rows, sig = [], {}
    for t in tiles():
        d = pd.DataFrame(rules["slices"][t])
        for tr in (1, 2):
            row = {"tile": t, "track": tr}
            for kind, n in (("gauge", N_GAUGE), ("twist", N_TWIST)):
                x = signal(d, tr, kind)
                sig.setdefault((kind, t), []).append(x)
                ok = np.isfinite(x).astype(int)
                e = np.flatnonzero(np.diff(np.r_[0, ok, 0]))
                windows = int(np.maximum(e[1::2] - e[::2] - n + 1, 0).sum())
                row |= {f"valid {kind} slices": f"{ok.sum()} of {len(x)}", f"{kind} windows of {n}": windows}
            rows.append(row)
    cross = []
    for kind, n, unit in (("gauge", N_GAUGE, "mm"), ("twist", N_TWIST, "mm/m")):
        for fit, other in (tiles(), tiles()[::-1]):
            T = smallest_threshold(sig[kind, fit], n)
            cross.append({"alarm": kind, "threshold set on": fit, "threshold": f"{T} {unit}", "checked on": other,
                          "false alarms there": sum(len(runs_over(x, T, n)) for x in sig[kind, other])})
    return pd.DataFrame(rows), pd.DataFrame(cross)


def slide(rules: dict) -> pd.DataFrame:
    """Share of fault positions that give an alarm, with the fault added to the CLEAN measured signal.

    No pipeline run: the injected runs show that a moved rail adds to the measured signal almost exactly.
    """
    rows = []
    for kind, runs, knots in (("gauge", (5, 8, 10, 15, 20, 30), GAUGE_KNOTS), ("twist", (5, 10, 15, 20), TWIST_KNOTS)):
        length = knots[-1] - knots[0] + (TWIST_BASE_M if kind == "twist" else 0)
        for size in runs:
            row = {"fault": kind, "size (mm)": size}
            for tile in tiles():
                d = pd.DataFrame(rules["slices"][tile])
                for tr in (1, 2):
                    x, ch, hit = signal(d, tr, kind), slices(d, track=tr)["chainage_m"].to_numpy(), []
                    for sign in (1, -1):
                        for s in np.arange(0, 100 - length + 0.01, SLICE_M):
                            y = x + sign * expected(kind, size, ch - s + knots[0])
                            if kind == "gauge":
                                y = y - np.nanmedian(y)
                            hit.append(any(ch[b] > s and ch[a] < s + length for a, b, _ in runs_over(
                                y, rules[f"T_{kind}"], rules[f"N_{kind}"])))
                    row[f"{tile} track {tr} (%)"] = 100 * float(np.mean(hit))
            rows.append(row)
    return pd.DataFrame(rows)


def fig_track(rules: dict, out) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.6), sharex="col", sharey="col")
    clean = pd.DataFrame(rules["slices"][TILE])
    for j, (kind, runs, lim, xl) in enumerate((("gauge", GAUGE_RUNS, (-15, 42), (30, 70)),
                                               ("twist", TWIST_RUNS, (-10, 10), (35, 70)))):
        T = rules[f"T_{kind}"]
        for i, run in enumerate([None, *runs][-3:] if kind == "gauge" else [None, *runs]):
            ax = axes[i, j]
            d = clean if run is None else pd.DataFrame(cached(run, TILE)["slices_final"])
            x, ch = signal(d, TRACK, kind), slices(d)["chainage_m"].to_numpy()
            ax.axhspan(-T, T, color="#eeeeee", linewidth=0)
            if run:
                ax.plot(ch, expected(kind, runs[run], ch), color=INK2, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.plot(ch, x, color=BLUE, linewidth=2)
            for a, b, _ in runs_over(x, T, rules[f"N_{kind}"]):
                ax.plot(ch[a:b + 1], x[a:b + 1], color=ORANGE, linewidth=3.2)
            unit = "mm" if kind == "gauge" else "mm drop"
            ax.set_title("Clean scan" if run is None else f"{kind.capitalize()} fault, {runs[run]} {unit}", loc="left")
            ax.set_xlim(*xl)
            ax.set_ylim(*lim)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_ylabel("gauge - track median (mm)" if kind == "gauge" else "twist (mm/m)")
        axes[2, j].set_xlabel("chainage within the tile (m)")
    fig.legend(handles=[Line2D([], [], color=BLUE, linewidth=2, label="measured from predicted rail"),
                        Line2D([], [], color=ORANGE, linewidth=3.2, label="alarm"),
                        Line2D([], [], color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), label="injected fault"),
                        Rectangle((0, 0), 1, 1, color="#eeeeee", label="no-alarm band")],
               ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0.05, 0.965))
    fig.suptitle(f"Injected track faults, {TILE} track {TRACK}", x=0.06, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_clearance(blobs: pd.DataFrame, out) -> None:
    with np.load(SYN_DIR / "metrics" / "blob_crop.npz") as z:
        d = {k: z[k] for k in z.files}
    veg = class_names().index("Vegetation")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.4), sharey=True)
    for i, ax in enumerate(axes):
        du = d["u"] - d["track_u"][i]
        near = np.zeros(len(du), dtype=bool)
        sel = blobs[blobs["track"] == i + 1]
        for c in sel["chainage (m)"]:
            near |= np.abs(d["ch"] - c) < 0.5
        near &= np.abs(du) < 2.6
        v = d["pred"] == veg
        ax.scatter(du[near & ~v], d["h"][near & ~v], s=2, color=GREY, linewidths=0, rasterized=True)
        ax.scatter(du[near & v], d["h"][near & v], s=3, color=AQUA, linewidths=0, rasterized=True)
        ax.add_patch(Rectangle((-CLEAR_HALF_M, 0), 2 * CLEAR_HALF_M, CLEAR_TOP_M, fill=False, edgecolor=INK,
                               linewidth=1.4))
        for r in sel.to_dict("records"):
            ax.annotate(r["ball"],
                        (r["sideways (m)"], r["height (m)"] + 0.24), ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_aspect("equal")
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-0.6, 5.6)
        yes, no = (", ".join(sel.loc[sel["alarm"] == a, "ball"]) for a in ("yes", "no"))
        ax.set_title(f"Track {i + 1}   alarm: {yes}   no alarm: {no}", loc="left")
        ax.set_xlabel("sideways from the track centre (m)")
    axes[0].set_ylabel("height above rail top (m)")
    fig.legend(handles=[Line2D([], [], color=AQUA, marker="o", linestyle="", label="predicted Vegetation"),
                        Line2D([], [], color=GREY, marker="o", linestyle="", label="other classes"),
                        Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, label="simplified envelope")],
               ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.08, 0.95))
    fig.suptitle("Clearance test: slices of 1 m around each ball, seen along the track", x=0.09, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def table(d: pd.DataFrame, digits: int) -> str:
    return md_table(d, f"{{:,.{digits}f}}").replace("nan", "–")


def render(rules: dict, faults: pd.DataFrame, al: pd.DataFrame, blobs: pd.DataFrame, other: list[dict],
           calib: pd.DataFrame, cross: pd.DataFrame, moved: pd.DataFrame, miou: dict) -> str:
    T, W = rules["T_gauge"], rules["T_twist"]
    clean_veg = [c for e in rules["envelope"].values() for c in e["clusters"]
                 if c["source"] == "pred" and c["voxels"] >= MIN_CLUSTER]
    small = [c for c in cached("blobs", TILE)["envelope"]["clusters"] if c["source"] == "pred"
             and c["voxels"] < MIN_CLUSTER]
    inside, outside = blobs[blobs["inside"] == "yes"], blobs[blobs["inside"] == "no"]
    ten = moved[(moved["fault"] == "gauge") & (moved["size (mm)"] == 10)].iloc[0]
    tw = moved[(moved["fault"] == "twist") & (moved["size (mm)"] == 10)].iloc[0]
    size = {**GAUGE_RUNS, **TWIST_RUNS}
    main = pd.DataFrame({
        "run": faults["run"], "rail moved (mm)": faults["run"].map(size),
        "expected signal": faults["pred injected"], "measured (predicted rail)": faults["pred measured"],
        "measured (labelled rail)": faults["true measured"], "slices at full size": faults["pred slices"],
        "alarms at the fault": faults["alarms at fault"], "alarm chainage (m)": faults["alarm from-to (m)"],
        "alarms elsewhere": faults["alarms elsewhere"], "mIoU": faults["run"].map(miou).map("{:.3f}".format)})
    veg_t = pd.DataFrame(clean_veg)[["tile", "track", "chainage_m", "u_m", "h_max_m", "voxels", "true_veg_share"]]
    return f"""# Experiment 4: injected track and clearance faults

Generated by `src/defects.py --step report`. Validation tiles only. The test split was not read. The faults are
synthetic: they were added to the RAW points of {TILE}, and the unchanged pipeline with the frozen model (+A+C) then
ran on the modified scan.

**Question:** if the track had a known fault, would this pipeline raise an alarm in the right place?

## Short answer

- **All {len(faults)} injected track faults raised an alarm at the fault** (gauge +10/20/30 mm, rail lowered by 10/20
  mm), with {int(faults["alarms elsewhere"].sum())} alarms elsewhere in those runs.
- **All {len(inside)} vegetation balls inside the envelope raised an alarm, and none of the {len(outside)} balls just
  outside did.**
- **The gauge false-alarm rate is uncertain.** The threshold of {T} mm rests on {TILE} alone in practice
  (see *Calibration*).
- **The gauge alarm does not work on sncf_11.** Quality control rejects so many slices there that even a 30 mm fault
  gives no alarm.
- **The clearance envelope is simplified.** It is a rectangle, not a real structure gauge.

## Injected faults

- **Gauge (A):** the right rail of track {TRACK} moves outward by 10, 20 or 30 mm over 10 m (chainage 45-55 m), with
  2 m ramps.
- **Twist (B):** the same rail is lowered by 10 or 20 mm: 3 m ramp down, 3 m low, 3 m ramp up. This gives up to 3.3
  or 6.7 mm/m over the 3 m base ({faults["pred injected"].iloc[-2]:.1f} and {faults["pred injected"].iloc[-1]:.1f} at
  the slice centres).
- **Clearance (C):** 10 balls of random points, 0.4 m across, with the point count, colour and intensity of real
  vegetation. Five are inside the envelope. Five have their centre 0.3 m beyond its side or top edge.

## Alarm rules

| alarm | rule |
|---|---|
| gauge | more than {T} mm from the median gauge of the track, for at least {N_GAUGE} slices in a row (2.5 m), same side |
| twist | more than {W} mm/m, for at least {N_TWIST} slices in a row (1.5 m), same side |
| vegetation | at least {MIN_CLUSTER} connected predicted Vegetation voxels (gap up to {LINK_M} m) inside the envelope |

Each track threshold is the smallest whole number that gives no alarm on the clean validation tiles. These are NOT
maintenance limits from a standard. Real limits are set by the infrastructure manager and depend on line speed.

## Calibration: how far to trust the thresholds

{table(calib, 0)}

A gauge alarm needs {N_GAUGE} valid slices in a row. `windows` counts how many such places exist in the clean data.

- **The gauge threshold is calibrated mostly on sncf_09.** sncf_11 has few valid gauge slices after quality control
  (rail head measured wider than 90 mm), and it has no {N_GAUGE} valid slices in a row at all. So sncf_11 could not
  raise a gauge alarm at any threshold, and it adds no evidence.
- **So the gauge false-alarm rate is uncertain.** Zero clean alarms is true by construction, because the threshold was
  chosen to give zero on the same data. That data is about 200 m of track (two tracks of one tile), and the faults were
  injected into that same tile. A rate per kilometre cannot be given.
- Twist has valid slices on both tiles, so its threshold rests on about 400 m of track.

**Set the threshold on one tile, check it on the other**

{table(cross, 0)}

The gauge row with 0 false alarms on sncf_11 is empty evidence for the reason above. The twist threshold is the same
from either tile.

## Track faults

![Injected track faults](figures/defects_track.png)

Signals in mm (gauge) and mm/m (twist). `measured` = mean change against the clean scan where the fault has its full
size.

{table(main, 1)}

- **What the close match means.** The whole rail was moved by a known amount, and the scanner errors in the clean and
  the modified scan are the same, so they cancel. The match shows that the model still finds the moved rail and that
  the geometry code follows it. It does NOT show that the absolute gauge is accurate to 1 mm. That is about 1-2 cm per
  slice (see `geometry.md`).
- In a real inspection there is no clean scan of the same metre of track. The alarm must work against the scatter of
  the measurement, which is what the next table shows.

**Would another position also be found?** One position can be lucky. So the fault was also added to the clean measured
signal at every possible position, in both directions (no new pipeline runs). Values = % of positions with an alarm.

{table(moved, 0)}

- On {TILE}, faults of 15 mm or more are found at every position. A 10 mm gauge fault is found at
  {min(ten[f"{TILE} track {t} (%)"] for t in (1, 2)):.0f}-{max(ten[f"{TILE} track {t} (%)"] for t in (1, 2)):.0f} % and
  a 10 mm twist fault at about {tw[f"{TILE} track {TRACK} (%)"]:.0f} % of the positions. At 5 mm most are missed.
- On sncf_11 no gauge fault is found at any size. The system must report such track as **not measured**, not as good.

## Clearance

![Clearance test](figures/defects_clearance.png)

**The envelope is simplified:** a rectangle of {CLEAR_HALF_M} m to each side of the track centre, from the rail top to
{CLEAR_TOP_M} m. A real structure gauge has a stepped profile, and it grows in curves and with cant.

{table(blobs, 1)}

- Other predicted vegetation clusters of {MIN_CLUSTER} voxels or more in this scan: {len(other)}. There were
  {len(small)} smaller ones ({", ".join(str(c["voxels"]) for c in small)} voxels) at rail-top height below ball `in5`.
  They are not vegetation, and the size rule removes them.
- **This is an easy test.** The balls float free, are compact, and copy the colour and intensity of real vegetation. A
  thin branch, or a plant that touches the ground, is harder. The test covers the chain from model to alarm, not every
  kind of vegetation.

**Alarms in the clean scans:** {len(clean_veg)}, both on sncf_11.

{table(veg_t, 2)}

These are mostly labelled as Vegetation in the dataset, so they are real low plants near the edge of the rectangle and
not model errors. Whether they matter depends on the real structure gauge.

## Limits of this experiment

- One tile, one track and one position for the injected track faults.
- The faults are clean shifts of a rail. Real faults come with other changes, such as worn heads or moved ballast.
- Gauge is compared with the median of the same track. A track that is wide along the full 100 m gives no alarm.
- Only vegetation raises a clearance alarm. Other objects inside the envelope are ignored.

Tables: `results/defects_*.csv`.
"""


def write_report() -> None:
    rules = json.loads(RULES.read_text())
    missing = [r for r in (*GAUGE_RUNS, *TWIST_RUNS, "blobs") if not cached(r, TILE)]
    if missing:
        raise SystemExit(f"Runs missing: {missing}")
    faults, al = fault_rows(rules)
    blobs, other = blob_rows(cached("blobs", TILE))
    calib, cross = calibration(rules)
    for name, d in (("track", faults), ("alarms", al), ("clearance", blobs), ("calibration", calib)):
        d.to_csv(RESULTS_DIR / f"defects_{name}.csv", index=False, float_format="%.3f")
    fig_track(rules, FIG_DIR / "defects_track.png")
    fig_clearance(blobs, FIG_DIR / "defects_clearance.png")
    moved = slide(rules)
    moved.to_csv(RESULTS_DIR / "defects_positions.csv", index=False, float_format="%.1f")
    miou = {r: miou_present(np.array(cached(r, TILE)["cm_final"])) for r in (*GAUGE_RUNS, *TWIST_RUNS, "blobs")}
    (RESULTS_DIR / "defects.md").write_text(render(rules, faults, al, blobs, other, calib, cross, moved, miou))
    print("Wrote results/defects.md")
