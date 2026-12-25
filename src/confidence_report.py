"""Tables, figure and text for src/confidence.py --step report."""

from __future__ import annotations

import numpy as np
import pandas as pd

from confidence import BINS, REVIEW_SHARE
from cross_country import BUILDING_ID, OUT, cached
from pointio import RESULTS_DIR
from rfcommon import class_names
from robustness_report import table

NAMES = class_names()
K, MID = len(NAMES), (np.arange(BINS) + 0.5) / BINS
EYE = np.eye(K, dtype=bool)


def hist(name: str, key: str = "hist") -> np.ndarray:
    return np.array(cached(f"confidence_{name}")[key]).reshape(BINS, K + 1, K)


def tiles() -> dict[str, list[str]]:
    all_ = sorted(f.stem[11:] for f in (OUT / "metrics").glob("confidence_*.json"))
    return {"France": [t for t in all_ if t.startswith("sncf")], "Hungary": [t for t in all_ if t.startswith("hmls")]}


def review_bin(h: np.ndarray) -> int:
    """First bin that is NOT reviewed: the bins below it hold about 10 % of the voxels."""
    share = np.cumsum(h.sum(axis=(1, 2))) / h.sum()
    return int(np.argmin(np.abs(share - REVIEW_SHARE))) + 1


def auroc(right: np.ndarray, wrong: np.ndarray) -> float:
    """Chance that a wrong voxel has a lower confidence than a right one (0.5 = useless, 1 = perfect)."""
    below = np.cumsum(wrong) - wrong
    return float((right * (below + wrong / 2)).sum() / (right.sum() * wrong.sum()))


def summary(h: np.ndarray, t: int) -> dict:
    h = h[:, :K]  # without Building
    n, right = h.sum(axis=(1, 2)), h[:, EYE].sum(axis=1)
    wrong = n - right
    return {"accuracy %": 100 * right.sum() / n.sum(), "mean confidence %": 100 * (n * MID).sum() / n.sum(),
            "marked for review %": 100 * n[:t].sum() / n.sum(), "errors caught %": 100 * wrong[:t].sum() / wrong.sum(),
            "accuracy of the rest %": 100 * right[t:].sum() / n[t:].sum(), "AUROC": auroc(right, wrong)}


def tables() -> dict:
    T = tiles()
    H = {c: sum(hist(t) for t in ts) for c, ts in T.items()}
    t = review_bin(H["France"][:, :K])
    main = pd.DataFrame([{"scans": n, **summary(h, t)} for n, h in
                         [*((f"**{c}**", h) for c, h in H.items()), *((x, hist(x)) for ts in T.values() for x in ts)]])
    rows = []
    for i, n in enumerate(NAMES):
        r = {"true class": n}
        for c in H:
            h = H[c][:, i]
            wrong = h.sum(axis=1) - h[:, i]
            r |= {f"{c}: wrong %": 100 * wrong.sum() / h.sum(), f"{c}: marked %": 100 * h[:t].sum() / h.sum(),
                  f"{c}: errors caught %": 100 * wrong[:t].sum() / max(wrong.sum(), 1)}
        rows.append(r)
    special = []
    for n, h in (("Building (hmls_24)", hist("hmls_24")[:, BUILDING_ID]),
                 ("second track in hmls_20 (true rail)", hist("hmls_20", "short_track").sum(axis=1)),
                 ("Fence in Hungary", H["Hungary"][:, NAMES.index("Fence")])):
        c = h.sum(axis=1)
        special.append({"part": n, "voxels": int(c.sum()), "mean confidence %": 100 * (c * MID).sum() / c.sum(),
                        "marked for review %": 100 * c[:t].sum() / c.sum()})
    return {"H": H, "t": t, "main": main, "classes": pd.DataFrame(rows), "special": pd.DataFrame(special)}


def figure(main: pd.DataFrame, special: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = main[~main["scans"].str.startswith("**")]
    rows = [(r["scans"], r["marked for review %"], "#257de0" if r["scans"].startswith("sncf") else "#f47230")
            for _, r in m.iterrows()]
    rows += [(n, v, "#f47230") for n, v in zip(
        ("Hungary: fence", "Hungary: missed second track", "Hungary: buildings (unknown class)"),
        special["marked for review %"].iloc[[2, 1, 0]])]
    y = np.arange(len(rows))[::-1] - np.r_[np.zeros(len(m)), np.full(3, 0.6)]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160)
    ax.barh(y, [r[1] for r in rows], 0.62, color=[r[2] for r in rows])
    for yi, r in zip(y, rows):
        ax.text(r[1] + 1, yi, f"{r[1]:.0f} %", va="center", fontsize=9, color="#191919")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9.5, color="#191919")
    ax.set_xlim(0, 105)
    ax.tick_params(length=0)
    ax.tick_params(axis="x", colors="#666666", labelsize=9)
    ax.set_xlabel("share of voxels below the confidence limit (%). The limit was set on the French tiles.", fontsize=9,
                  color="#666666")
    ax.grid(axis="x", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_title("Less sure in Hungary, and least sure in the difficult parts", loc="left", x=-0.2, fontsize=12,
                 fontweight="bold", color="#191919", pad=26)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for c, n in
                       (("#257de0", "France (validation)"), ("#f47230", "Hungary"))], loc="lower left",
              bbox_to_anchor=(-0.01, 0.99), ncol=2, frameon=False, fontsize=9.5, labelcolor="#666666", handlelength=1,
              handleheight=1)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "confidence_review.png")
    plt.close(fig)


def band(h: np.ndarray, lo: float, hi: float) -> float:
    s = slice(round(lo * BINS), round(hi * BINS))
    return 100 * h[s, :K][:, EYE].sum() / h[s, :K].sum()


def write_report() -> None:
    d = tables()
    figure(d["main"], d["special"])
    m, sp, t = d["main"].set_index("scans"), d["special"].set_index("part"), d["t"] / BINS
    F, HU = m.loc["**France**"], m.loc["**Hungary**"]
    hu = m[m.index.str.startswith("hmls")]
    b, tr = sp.loc["Building (hmls_24)"], sp.loc["second track in hmls_20 (true rail)"]
    text = f"""# Does the model know when it is wrong?

Generated by `src/confidence.py --step report`. Frozen model, French validation tiles and Hungarian tiles, 5 cm voxels.
Nothing was trained or tuned. The French test split was not read.

**Confidence** is the share of the forest's vote for the winning class, before smoothing. **Warning rule** (fixed before
any result): mark a voxel for review if its confidence is below {t:.2f}. This limit marks about 10 % of the French voxels. The
same limit is used in Hungary.

## Result

- **Yes, to a useful degree.** The rule marks {F["marked for review %"]:.0f} % of the voxels in France and
  {HU["marked for review %"]:.0f} % in Hungary. All six Hungarian tiles ({hu["marked for review %"].min():.0f}-{hu["marked for review %"].max():.0f} %) are far above
  the two French ones.
- **It catches most errors.** In Hungary it marks {HU["errors caught %"]:.0f} % of all wrong voxels. A random choice of the same size
  would catch {HU["marked for review %"]:.0f} %.
- **It reacts to an unknown class.** The model cannot predict Building. It marks {b["marked for review %"]:.0f} % of the Building voxels.
- **It also marks {tr["marked for review %"]:.0f} % of the second track in hmls_20**, which the model mostly misses.
- **It is not a safety guarantee.** In Hungary, {100 - HU["errors caught %"]:.0f} % of the errors have a high confidence and are not marked. The
  unmarked voxels are {HU["accuracy of the rest %"]:.1f} % correct, against {F["accuracy of the rest %"]:.1f} % in France.

![Share of voxels marked for review](figures/confidence_review.png)

## France against Hungary

{table(d["main"], 2)}

- "Errors caught" is the share of the wrong voxels that the rule marks.
- "AUROC" is the chance that a wrong voxel has a lower confidence than a correct one (0.5 = no use, 1 = perfect).
- Accuracy counts every voxel the same, so Ground and Vegetation dominate it. It is not the mIoU.

## Where the model fails

{table(d["special"], 1)}

## Per true class

{table(d["classes"], 1)}

## Limits

- **The same confidence means less in Hungary.** Voxels with a confidence just above the limit (0.80-0.85) are {band(d["H"]["France"], 0.8, 0.85):.0f} % correct in France
  and {band(d["H"]["Hungary"], 0.8, 0.85):.0f} % in Hungary. So the value is a warning sign, not a probability.
- The French comparison has only two tiles. They were also used to choose the model.
- The unknown class was tested with one class in one tile.
- The rule uses the forest before smoothing. The final labels are smoothed, so some marked voxels are correct in the end.
"""
    (RESULTS_DIR / "confidence.md").write_text(text)
    print("results/confidence.md written")
