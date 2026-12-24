"""Report for the density-augmentation follow-up (called by src/density_aug.py --step report).

Reads only the small JSON files of the finished runs. Writes
results/density_aug.md and results/density_aug*.csv. The frozen model's numbers
are the stored ones from Experiment 3 (same degraded scans).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from density_aug import EVAL, INFO, LEVELS
from pointio import RESULTS_DIR
from rfcommon import class_names, miou_present, per_class_metrics
from robustness import CONTROL
from robustness_report import KEY, LABEL, MIN_N, cm_sum, rmse, slices, table
from synthetic import cached, tiles

MODELS = {"final": "frozen (+A+C)", "density": "density-trained", "ratios": "count ratios (+A+B+C)"}


def load_runs() -> dict:
    runs = {}
    for name in EVAL:
        for t in tiles():
            old, new = cached(name, t), cached(f"density_{name}", t)
            if old is None or new is None:
                raise SystemExit(f"missing run: {name}/{t}")
            runs.setdefault(name, {})[t] = {**old, "cm_density": new["cm_density"],
                                            "slices_density": new["slices_density"]}
    return runs


def results(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = slices(runs, CONTROL, "final", "true")
    rows, cls = [], []
    for name in runs:
        labels = slices(runs, name, "final", "true")
        for m, lab in MODELS.items():
            cm = cm_sum(runs, name, m)
            pc = per_class_metrics(cm, class_names())
            cls += [{"density": LABEL[name], "model": lab, **r} for r in pc.to_dict("records")]
            rail = pc.set_index("class").loc["Rail"]
            p = slices(runs, name, m, "pred")
            row = {"density": LABEL[name], "model": lab, "mIoU": miou_present(cm), "Rail IoU": rail["IoU"],
                   "Rail precision": rail["precision"], "Rail recall": rail["recall"]}
            row |= {t: miou_present(np.array(r[f"cm_{m}"])) for t, r in runs[name].items()}
            for q in ("cant", "gauge"):
                col = f"{q}_mm"
                err = (p[col] - ref[col]).dropna()
                row |= {f"valid {q} %": 100 * p[col].count() / len(ref),
                        f"labels: valid {q} %": 100 * labels[col].count() / len(ref),
                        f"{q} RMSE vs clean": rmse(err) if len(err) >= MIN_N else np.nan}
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(cls)


def extra_slices(runs: dict) -> dict:
    """At 10 % density: why does the model give more valid slices than the labelled rail, and how good are they?"""
    ref = slices(runs, CONTROL, "final", "true")["cant_mm"].astype(float)
    p, t = slices(runs, "keep10", "density", "pred"), slices(runs, "keep10", "density", "true")
    err, err_labels = p["cant_mm"].astype(float) - ref, (t["cant_mm"].astype(float) - ref).dropna()
    extra = err[t["cant_mm"].isna()].dropna()
    pred = cm_sum(runs, "keep10", "density")[:, class_names().index("Rail")]
    return {"n_extra": len(extra), "rmse_extra": rmse(extra), "n_labels": len(err_labels),
            "rmse_labels": rmse(err_labels), "pts_pred": p["n_left"].median(), "pts_true": t["n_left"].median(),
            "ground_pct": 100 * pred[class_names().index("Ground")] / pred.sum()}


def write_report() -> None:
    runs = load_runs()
    res, cls = results(runs)
    info = json.loads(INFO.read_text())
    x = extra_slices(runs)
    res.to_csv(RESULTS_DIR / "density_aug.csv", index=False)
    cls.to_csv(RESULTS_DIR / "density_aug_per_class.csv", index=False)

    v = res.set_index(["density", "model"])
    old, new, ratio = MODELS["final"], MODELS["density"], MODELS["ratios"]
    d100, d10 = LABEL[CONTROL], LABEL["keep10"]

    def g(density: str, model: str, col: str) -> float:
        return float(v.loc[(density, model), col])

    head = pd.DataFrame([{"density": LABEL[n], **{f"{c}, {short}": g(LABEL[n], m, c)
                          for c in ("mIoU", "Rail IoU") for short, m in (("frozen", old), ("density-trained", new))}}
                         for n in runs])
    valid = pd.DataFrame([{"density": LABEL[n], **{f"{q}, {short}": g(LABEL[n], m, f"valid {q} %")
                           for q in ("cant", "gauge") for short, m in (("frozen", old), ("density-trained", new))},
                           **{f"{q}, labelled rail": g(LABEL[n], old, f"labels: valid {q} %")
                              for q in ("cant", "gauge")}} for n in runs])
    shares = pd.DataFrame([{"level": lv, "range %": f"{100 * lo:.0f}-{100 * hi:.0f}",
                            **{t: 100 * s for t, s in info["shares"][lv].items()}} for lv, (lo, hi) in LEVELS.items()])
    low_tile, low = min(info["shares"]["thin_c"].items(), key=lambda x: x[1])
    iou = {n: cls[cls["model"] == lab].pivot(index="class", columns="density", values="IoU").loc[
        class_names(), [LABEL[k] for k in runs]].dropna(how="all").reset_index() for n, lab in MODELS.items()}
    n_slices = len(slices(runs, CONTROL, "final", "true"))

    text = f"""# Follow-up to Experiment 3: training on thinned scans

Generated by `src/density_aug.py --step report`. Validation tiles only ({", ".join(tiles())}). The test split was not
read. The frozen model (+A+C) is not replaced. All segmentation metrics are on 5 cm voxels.

**Question:** the frozen model fails when only 10 % of the points are left. Does it help to show the forest thinned
scans during training?

## Result

- **10 % of points:** mIoU {g(d10, old, "mIoU"):.3f} (frozen) and {g(d10, new, "mIoU"):.3f} (density-trained). Rail IoU
  {g(d10, old, "Rail IoU"):.3f} and {g(d10, new, "Rail IoU"):.3f}.
- **All points:** mIoU {g(d100, old, "mIoU"):.3f} (frozen) and {g(d100, new, "mIoU"):.3f} (density-trained). Rail IoU
  {g(d100, old, "Rail IoU"):.3f} and {g(d100, new, "Rail IoU"):.3f}. At 25 % the Rail IoU is {g(LABEL["keep25"], old, "Rail IoU"):.3f} and {g(LABEL["keep25"], new, "Rail IoU"):.3f}.
- **Comparison, count-ratio model of Experiment 3** (no thinned training data): mIoU {g(d10, ratio, "mIoU"):.3f} at
  10 % and {g(d100, ratio, "mIoU"):.3f} with all points. Its Rail IoU at 10 % is {g(d10, ratio, "Rail IoU"):.3f}.
- **The 10 % test is not an unseen density.** See the next section.
- **Track geometry at 10 % is limited by the data.** Even the labelled rail gives a valid cant in only
  {g(d10, old, "labels: valid cant %"):.0f} % of the slices.

{table(head, 3)}

## Read this first: 10 % is not an unseen density

One training scan, {low_tile}, kept {100 * low:.1f} % of its points. This is almost the same density as the 10 % test.
The 10 % result therefore shows how the model works at a density it was trained on. It does not show that the model
works at a new density. The validation tiles themselves were not used for training.

Share of points kept in each thinned training scan (%):

{table(shares, 1)}

## Track geometry

Share of the {n_slices} slices (0.5 m of one track) with a valid value (%). The `labelled rail` columns use the true rail
points of the same thinned scan. They show what the scan allows when the segmentation has no errors.

{table(valid, 1)}

At 10 % density the labelled rail gives a valid cant in {g(d10, old, "labels: valid cant %"):.1f} % of the slices and a
valid gauge in {g(d10, old, "labels: valid gauge %"):.1f} %. The method needs 20 points per rail in each 0.5 m slice, and
most slices do not have them (median {x["pts_true"]:.0f} labelled points on the left rail).

**The {g(d10, new, "valid cant %"):.1f} % of the density-trained model is not a better measurement.** Its Rail precision is
{g(d10, new, "Rail precision"):.2f}: {x["ground_pct"]:.0f} % of the voxels that it calls Rail are Ground. These extra points lift more slices over the
20-point limit (median {x["pts_pred"]:.0f} points on the left rail). More slices pass, but the error stays at the level of the
labelled rail:

- cant RMSE {x["rmse_extra"]:.1f} mm in the {x["n_extra"]} slices where the labelled rail gives no cant;
- cant RMSE {x["rmse_labels"]:.1f} mm for the labelled rail itself, in its {x["n_labels"]} valid slices;
- cant RMSE {g(d100, new, "cant RMSE vs clean"):.1f} mm for this model with all points.

The gauge RMSE at 10 % is {g(d10, new, "gauge RMSE vs clean"):.0f} mm, so the gauge is not usable at this density.

## All metrics

`sncf_*` = mIoU of one tile. RMSE is in mm, against the labelled rail in the clean scan ('–' = fewer than {MIN_N} slices).

{table(res.drop(columns=["labels: valid cant %", "labels: valid gauge %"]), 3)}

**IoU per class, frozen model**

{table(iou["final"], 3)}

**IoU per class, density-trained model**

{table(iou["density"], 3)}

## Setup

- Each training tile has 3 randomly thinned copies. The kept share is random within the ranges above.
- The features (+A), forest settings, smoothing and number of training rows per class ({info["n_train"]:,} rows in
  total) are the same as for the frozen model. Only the density of the training scans changes.
- Each density level gives up to a quarter of the rows of each class. Original rows fill the gaps in the rare classes.
- The degraded validation scans are the same as in Experiment 3. Nothing was tuned.

## Limits

- Two validation tiles from one scanner. The numbers show a trend, not a confidence interval.
- One training run with one random seed. Small differences can be chance.
- Random thinning is not a real sparse scanner, which has scan lines and a density that falls with distance.
- Rare classes (Signalling, Installation) move the mIoU a lot. Read the per-class tables.
"""
    (RESULTS_DIR / "density_aug.md").write_text(text)
    print(table(head, 3))
    print(table(valid, 1))
