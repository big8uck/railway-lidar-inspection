"""One-page inspection report for a validation tile: what a track engineer would receive.

Usage: .venv/bin/python src/inspection_report.py    -> results/figures/inspection_<tile>.png

Uses the saved measurements and alarm rules of src/defects.py --step rules (points
that the frozen model predicts as Rail). Nothing is computed again or tuned. A
part of the track where a rule cannot work is shown as "not checked", never as good.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geometry as geo
from defects import CLEAR_HALF_M, CLEAR_TOP_M, MIN_CLUSTER, RULES, runs_over, signal
from pointio import RESULTS_DIR

INK, INK2, GRID, GAP, ALARM = "#191919", "#666666", "#e7e7e7", "#b8b8b8", "#c62828"
TRACK_COLOUR = {1: "#257de0", 2: "#f47230"}


def checked(x: np.ndarray, n: int) -> np.ndarray:
    """Slices inside a run of at least n valid values: only there can the alarm rule work."""
    ok, out = np.isfinite(x), np.zeros(len(x), bool)
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for a, b in zip(e[::2], e[1::2]):
        out[a:b] = b - a >= n
    return out


def status(alarms: list, ok: np.ndarray) -> str:
    if alarms:
        return f"{len(alarms)} ALARM" + ("S" if len(alarms) > 1 else "")
    return "not checked" if not ok.any() else f"no alarm\n({100 * ok.mean():.0f} % checked)"


def report(tile: str, rules: dict) -> None:
    df = pd.DataFrame(rules["slices"][tile])
    df = df[df["set"] == "pred"]
    clusters = [c for c in rules["envelope"][tile]["clusters"] if c["source"] == "pred"]
    km = (np.arange(rules["clean"][tile]["n_slices"]) + 0.5) * geo.SLICE_M
    fig = plt.figure(figsize=(8.27, 11.0), dpi=150)
    gs = fig.add_gridspec(6, 1, height_ratios=[2.0, 2.6, 0.45, 1.6, 1.8, 2.0], hspace=0.62, left=0.1, right=0.96, top=0.915,
                          bottom=0.02)
    fig.text(0.04, 0.968, f"Track inspection report: {tile}", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.04, 0.945, f"{len(km) * geo.SLICE_M:.0f} m of double track, one value every {geo.SLICE_M} m. Rails found by the "
             "model, not by hand. Research example, not for operation.", fontsize=9, color=INK2)
    ax = {k: fig.add_subplot(gs[i]) for i, k in enumerate(("table", "gauge", "strip", "cant", "twist", "notes"))}
    rows = []
    for tr in (1, 2):
        d = df[df["track"] == tr].sort_values("slice")
        colour, res = TRACK_COLOUR[tr], {}
        for kind, t, n in (("gauge", rules["T_gauge"], rules["N_gauge"]), ("twist", rules["T_twist"], rules["N_twist"])):
            x = signal(df, tr, kind)
            al, ok = runs_over(x, t, n), checked(x, n)
            res[kind] = status(al, ok)
            ax[kind].plot(km, x, color=colour, lw=0.7, alpha=0.5)
            ax[kind].plot(km, x, color=colour, ls="", marker="o", ms=3, label=f"track {tr}")
            for a, b, _ in al:
                ax[kind].axvspan(km[a] - 0.25, km[b] + 0.25, color=ALARM, alpha=0.18, lw=0)
            if kind == "gauge":
                ax["strip"].fill_between(km, tr - 0.36, tr + 0.36, where=ok, step="mid", color=colour, lw=0)
                ax["strip"].fill_between(km, tr - 0.36, tr + 0.36, where=~ok, step="mid", color=GAP, lw=0)
        ax["cant"].plot(km, d["cant_mm"], color=colour, lw=1.6)
        mine = [c for c in clusters if c["track"] == tr]
        big = [c for c in mine if c["voxels"] >= MIN_CLUSTER]
        g = d["gauge_mm"].dropna()
        rows.append([f"Track {tr}", f"{g.median():,.0f} mm\n({100 * len(g) / len(km):.0f} % of slices)", res["gauge"],
                     f"{d['cant_mm'].median() + 0:.1f} mm".replace("-", "−"),
                     f"{d['twist_mm_per_m'].abs().max():.1f} mm/m", res["twist"],
                     f"{len(big)} ALARM{'S' if len(big) > 1 else ''}\nat " + ", ".join(
                         f"{c['chainage_m']:.0f}" for c in sorted(big, key=lambda c: c["chainage_m"])) + " m" if big else "no alarm"])
        print(tile, rows[-1], "plant groups", sorted((c["voxels"] for c in mine), reverse=True)[:5])
    a = ax["table"]
    a.axis("off")
    tb = a.table(rows, colLabels=["", "Gauge\n(median)", "Gauge check", "Cant\n(median)", "Largest twist", "Twist check",
                                  "Plants near\nthe track"], loc="center", cellLoc="left", bbox=[-0.06, -0.05, 1.06, 1.05],
                  colWidths=[0.1, 0.17, 0.17, 0.12, 0.14, 0.17, 0.13])
    tb.auto_set_font_size(False)
    for (r, c), cell in tb.get_celld().items():
        cell.visible_edges = "B"
        cell.set_edgecolor(GRID)
        txt = cell.get_text()
        txt.set(fontsize=9.5, color=INK2 if r == 0 else INK)
        if r and (c == 0 or "ALARM" in txt.get_text() or txt.get_text() == "not checked"):
            txt.set_fontweight("bold")
        if "ALARM" in txt.get_text():
            txt.set_color(ALARM)
    for k, title, t in (("gauge", "Gauge: difference from the track median (mm)", rules["T_gauge"]),
                        ("cant", "Cant: right rail minus left rail (mm)", None),
                        ("twist", "Twist: change of cant over 3 m (mm/m)", rules["T_twist"])):
        p = ax[k]
        p.set_title(title + (f", alarm limit ±{t}" if t else ""), loc="left", fontsize=10.5, fontweight="bold", color=INK)
        if t:
            for y in (t, -t):
                p.axhline(y, color=INK2, lw=1.2, ls=(0, (5, 3)))
            top = max(2 * t, float(np.nanmax([np.nanmax(np.abs(signal(df, tr, k))) for tr in (1, 2)])) * 1.05)
            p.set_ylim(-top, top)
        p.grid(axis="y", color=GRID, lw=0.7)
    ax["gauge"].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9, labelcolor=INK2)
    s = ax["strip"]
    s.set_yticks([1, 2], ["track 1", "track 2"])
    s.set_ylim(2.5, 0.5)
    s.set_title("Gauge check possible (colour) or not checked (grey)", loc="left", fontsize=9, color=INK2, pad=3)
    for k in ("gauge", "strip", "cant", "twist"):
        ax[k].set_xlim(0, len(km) * geo.SLICE_M)
        ax[k].spines[:].set_visible(False)
        ax[k].tick_params(length=0, labelsize=8.5, colors=INK2)
    ax["twist"].set_xlabel("position along the track (m)", fontsize=9, color=INK2)
    ax["notes"].axis("off")
    ax["notes"].text(-0.06, 0.8, "\n".join([
        "How to read this page",
        f"•  Gauge alarm: more than {rules['T_gauge']} mm from the track median for {rules['N_gauge']} slices in a row. "
        f"Twist alarm: more than {rules['T_twist']} mm/m for {rules['N_twist']}.",
        "•  The gauge and twist limits were chosen to give no alarm on sncf_09 and sncf_11, so “no alarm” there is expected.",
        "•  Not checked means that too few good values are next to each other. It does not mean that the track is good.",
        f"•  Plants: groups of {MIN_CLUSTER} or more voxels up to {CLEAR_HALF_M} m from the track centre and {CLEAR_TOP_M} m high. "
        "A simplified shape.",
        "•  Gauge is only accurate to about ±10–20 mm per slice. There was no reference survey."]),
        va="top", fontsize=8.6, color=INK, linespacing=1.65)
    fig.savefig(RESULTS_DIR / "figures" / f"inspection_{tile}.png")
    plt.close(fig)


if __name__ == "__main__":
    r = json.loads(RULES.read_text())
    for t in r["slices"]:
        report(t, r)
