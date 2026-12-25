"""Report of the cross-country test (called by src/cross_country.py --step report).

Reads the JSON files of the finished tiles, and hmls_20 for the second track. Writes
results/cross_country.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cross_country import MIN_PCA_RATIO, MODELS, OUT, RARE_VOXELS, RUNS, cached
from curved_track import TRACK_BAND_M, Ruler, errors, main_track
from pointio import RESULTS_DIR
from rfcommon import class_names, miou_present, per_class_metrics
from robustness_report import table
from synthetic import cached as french_run
from synthetic import tiles as french_tiles

LABEL = {"frozen": "frozen (+A+C)", "density": "density-trained", "ratios": "count ratios (+A+B+C)",
         "frozen_raw": "frozen, raw intensity", "frozen_matched": "frozen, matched intensity"}


def miou_common(cm: np.ndarray, keep: np.ndarray) -> float:
    iou = per_class_metrics(cm, class_names())["IoU"].to_numpy()
    return float(np.mean(iou[keep]))


def rail_iou(cm: np.ndarray) -> float:
    return float(per_class_metrics(cm, class_names())["IoU"][class_names().index("Rail")])


def french_cm(model: str) -> np.ndarray:
    run, key = {"frozen": ("control", "cm_final"), "density": ("density_control", "cm_density"),
                "ratios": ("control", "cm_ratios")}[model]
    return sum(np.array(french_run(run, t)[key]) for t in french_tiles())


def load() -> dict[str, dict]:
    out = {f.stem[5:]: cached(f.stem) for f in sorted((OUT / "metrics").glob("tile_*.json"))}
    if len(out) != 6 or not cached("france"):
        raise SystemExit(f"Run is not complete: {sorted(out)}")
    return out


def build() -> dict:
    T, names = load(), class_names()
    cm = {t: {m: np.array(r["predict"]["cm"][m]) for m in RUNS} for t, r in T.items()}
    flagged = [t for t, r in T.items() if r["predict"]["pca_ratio"] < MIN_PCA_RATIO]
    groups = {"all 6 tiles": list(T), "direction certain": [t for t in T if t not in flagged],
              "direction uncertain": flagged}
    pooled = {g: {m: sum(cm[t][m] for t in ts) for m in RUNS} for g, ts in groups.items() if ts}
    slices = pd.concat([pd.DataFrame(r["geometry"]["slices"]) for r in T.values()])
    support = pooled["all 6 tiles"]["frozen"].sum(axis=1)
    return {"T": T, "names": names, "cm": cm, "flagged": flagged, "groups": groups, "pooled": pooled, "slices": slices,
            "support": support, "common": support >= RARE_VOXELS, "france": cached("france")}


def tables(d: dict) -> dict[str, pd.DataFrame]:
    T, names, cm, common = d["T"], d["names"], d["cm"], d["common"]
    fr = {m: french_cm(m) for m in MODELS}
    six = np.array([n not in ("Signalling", "Installation") for n in names])
    out = {}
    out["headline"] = pd.DataFrame([
        {"model": LABEL[m], "Hungary mIoU": miou_present(d["pooled"]["all 6 tiles"][m]),
         "France mIoU": miou_present(fr[m]),
         "Hungary, 6 classes": miou_common(d["pooled"]["all 6 tiles"][m], six),
         "France, 6 classes": miou_common(fr[m], six),
         "Hungary Rail IoU": per_class_metrics(d["pooled"]["all 6 tiles"][m], names)["IoU"][names.index("Rail")],
         "France Rail IoU": per_class_metrics(fr[m], names)["IoU"][names.index("Rail")]} for m in MODELS])
    rows = []
    for t in T:
        s = cm[t]["frozen"].sum(axis=1)
        rows.append({"tile": t, "direction": "uncertain" if t in d["flagged"] else "certain",
                     **{LABEL[m]: miou_present(cm[t][m]) for m in MODELS},
                     **{f"{LABEL[m]}, no rare": miou_common(cm[t][m], s >= RARE_VOXELS) for m in MODELS},
                     "Rail IoU, frozen": rail_iou(cm[t]["frozen"]), "Rail IoU, density-trained": rail_iou(cm[t]["density"]),
                     "Rail IoU, count ratios": rail_iou(cm[t]["ratios"]), "rare in this tile": ", ".join(n for n, c in zip(names, s) if 0 < c < RARE_VOXELS) or "none",
                     "missing": ", ".join(n for n, c in zip(names, s) if c == 0) or "none"})
    for g, p in d["pooled"].items():
        if g != "all 6 tiles" and not d["flagged"]:
            continue  # the same as all tiles
        rows.append({"tile": f"**pooled, {g}**", "direction": "", **{LABEL[m]: miou_present(p[m]) for m in MODELS},
                     **{f"{LABEL[m]}, no rare": miou_common(p[m], p[m].sum(axis=1) >= RARE_VOXELS) for m in MODELS},
                     **{f"Rail IoU, {k}": rail_iou(p[m]) for k, m in
                        (("frozen", "frozen"), ("density-trained", "density"), ("count ratios", "ratios"))},
                     "rare in this tile": "", "missing": ""})
    out["tiles"] = pd.DataFrame(rows)
    pc = {m: per_class_metrics(d["pooled"]["all 6 tiles"][m], names) for m in RUNS}
    pf = {m: per_class_metrics(fr[m], names) for m in MODELS}
    out["classes"] = pd.DataFrame([
        {"class": n + ("" if common[i] else " (rare)"), "true voxels": int(d["support"][i]),
         **{f"{LABEL[m]}": pc[m]["IoU"][i] for m in MODELS},
         **{f"France, {LABEL[m]}": pf[m]["IoU"][i] for m in MODELS}} for i, n in enumerate(names)])
    out["rail"] = pd.DataFrame([
        {"model": LABEL[m], "precision": pc[m]["precision"][2], "recall": pc[m]["recall"][2],
         "France precision": pf[m]["precision"][2], "France recall": pf[m]["recall"][2],
         "Ground→Rail voxels": sum(r["predict"]["near_rail"][m][0] for r in T.values()),
         "within 10 cm of a rail %": 100 * sum(r["predict"]["near_rail"][m][1] for r in T.values())
         / max(sum(r["predict"]["near_rail"][m][0] for r in T.values()), 1)} for m in MODELS])
    out["intensity"] = pd.DataFrame([
        {"version": LABEL[m], "mIoU": miou_present(d["pooled"]["all 6 tiles"][m]), "Rail IoU": pc[m]["IoU"][2]}
        for m in ("frozen", "frozen_raw", "frozen_matched")])
    dens = [{"tile": t, "country": "Hungary", "spacing (mm)": r["spacing"]["all"], "spacing on rail (mm)": r["spacing"]["rail"],
             "neighbours in 0.5 m": r["predict"]["neighbours_0.5m"]["all"],
             "neighbours in 0.5 m, rail": r["predict"]["neighbours_0.5m"]["rail"]} for t, r in T.items()]
    dens += [{"tile": t, "country": "France", "spacing (mm)": r["spacing"]["all"], "spacing on rail (mm)": r["spacing"]["rail"],
              "neighbours in 0.5 m": r["all"], "neighbours in 0.5 m, rail": r["rail"]} for t, r in d["france"].items()]
    out["density"] = pd.DataFrame(dens)
    out["direction"] = pd.DataFrame([
        {"tile": t, "PCA ratio": r["predict"]["pca_ratio"], "flag": "uncertain" if t in d["flagged"] else "certain",
         "angle error (deg)": r["predict"]["track_angle_error_deg"],
         "curve radius (m)": f"{r['geometry']['info']['radius_m']:,.0f}",
         } for t, r in T.items()])
    geo = []
    s = d["slices"]
    for t in [*T, "all"]:
        x = s if t == "all" else s[s["tile"] == t]
        if not len(x[x["set"] == "true"]):
            continue
        for m in MODELS:
            e = errors(x, m)
            geo.append({"tile": t, "model": LABEL[m],
                        **{k: (int(v) if k.endswith(" n") else v) for k, v in e.items()}})
    out["geometry"] = pd.DataFrame(geo)
    b = {m: np.sum([r["predict"]["building_as"][m] for r in T.values()], axis=0) for m in MODELS}
    out["building"] = pd.DataFrame([{"model": LABEL[m], **{n: 100 * c / max(b[m].sum(), 1) for n, c in zip(names, b[m])}}
                                    for m in MODELS])
    return out


def second_track(tile: str = "hmls_20") -> pd.DataFrame:
    """Rail recall and two features on the long and the short track of hmls_20 (why rails are missed)."""
    with np.load(OUT / "hmls" / f"{tile}.npz") as a:
        rail = a["label"] == class_names().index("Rail")
        xyz, f, n = a["xyz"][rail].astype(np.float64), a["features"][rail], [str(x) for x in a["feature_names"]]
    s, u = Ruler(xyz[:, :2])(xyz[:, :2])
    band = np.abs(u - main_track(u)) < TRACK_BAND_M
    long = band if np.ptp(s[band]) > np.ptp(s[~band]) else ~band
    rows = []
    with np.load(OUT / "predictions" / f"{tile}.npz") as p:
        for name, m in (("long track", long), ("short second track", ~long)):
            rows.append({"track": name, "length (m)": float(np.ptp(s[m])), "true rail voxels": int(m.sum()),
                         **{f"recall %, {LABEL[k]}": 100 * float((p[k][rail][m] == 2).mean()) for k in MODELS},
                         "height above ground (cm)": 100 * float(np.median(f[m, n.index("height_above_ground")])),
                         "intensity": float(np.median(f[m, n.index("intensity")]))})
    return pd.DataFrame(rows)


def swap_table() -> pd.DataFrame:
    """Result of src/second_track.py: rail recall after one group of features is swapped between the tracks."""
    x = cached("second_track")
    if not x:
        raise SystemExit("Run src/second_track.py first")
    return pd.DataFrame([{"features swapped": "none" if g == "unchanged" else g,
                          **{f"{side} track, {LABEL[m]}": x[m]["recall"][side][g] for side in ("short", "long") for m in MODELS}}
                         for g in x["frozen"]["recall"]["short"]])


def figure(classes: pd.DataFrame) -> None:
    """IoU for each class, France against Hungary (frozen model). Summary numbers only, no points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = classes.sort_values(f"France, {LABEL['frozen']}").reset_index(drop=True)
    ink, ink2, y = "#191919", "#666666", np.arange(len(c))
    fig, ax = plt.subplots(figsize=(8, 5.4), dpi=160)
    for off, col, colour, name in ((0.2, f"France, {LABEL['frozen']}", "#257de0", "France (validation)"),
                                   (-0.2, LABEL["frozen"], "#f47230", "Hungary")):
        ax.barh(y + off, c[col], 0.36, color=colour, label=name)
        for yi, v in zip(y + off, c[col]):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", color=ink, fontsize=8.5)
    ax.set_yticks(y, c["class"], color=ink, fontsize=10)
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", colors=ink2, labelsize=9)
    ax.set_xlabel("IoU (1 = perfect)", color=ink2, fontsize=9)
    ax.grid(axis="x", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_title("Trained in France, tested in Hungary: every class drops, Fence the most", loc="left",
                 color=ink, fontsize=12, fontweight="bold", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=9.5, labelcolor=ink2,
              handlelength=1, handleheight=1)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "cross_country_iou.png")
    plt.close(fig)


def write_report() -> None:
    d = build()
    t, second = tables(d), second_track()
    figure(t["classes"])
    swap = swap_table()
    w = swap.set_index("features swapped")[f"short track, {LABEL['frozen']}"]
    h, g, a = t["headline"].set_index("model"), t["geometry"], t["direction"].set_index("tile")
    c, it = t["classes"].set_index("class"), t["intensity"].set_index("version")
    ga = g[g["tile"] == "all"].set_index("model")
    F, D, R = (LABEL[m] for m in MODELS)
    cm = d["pooled"]["all 6 tiles"]["frozen"]
    share = 100 * cm / cm.sum(axis=1, keepdims=True)
    ix = {n: i for i, n in enumerate(d["names"])}
    fence = {k: v["frozen"][ix["Fence"]].sum() for k, v in d["cm"].items()}
    ti = t["tiles"].iloc[:len(d["T"])]
    better = {k: int((ti[f"Rail IoU, {k}"] > ti["Rail IoU, frozen"]).sum()) for k in ("density-trained", "count ratios")}
    dens = t["density"]
    med = dens.groupby("country")[["spacing (mm)", "spacing on rail (mm)", "neighbours in 0.5 m, rail"]].median()
    HU, FR = med.loc["Hungary"], med.loc["France"]
    rl = t["rail"].set_index("model")
    build_n = sum(r["predict"]["building_voxels"] for r in d["T"].values())
    btile = ", ".join(k for k, r in d["T"].items() if r["predict"]["building_voxels"])
    lab = g[(g["model"] == F) & (g["tile"] != "all")].set_index("tile")["gauge median labels"]
    flag = (f"The tiles {', '.join(d['flagged'])} are flagged." if d["flagged"] else
            "**No tile is below the limit, so no tile is flagged** and there is no separate score.")
    text = f"""# Cross-country test: trained in France, tested in Hungary

Generated by `src/cross_country.py --step report`. Six Hungarian tiles (another scanner, another country). Nothing was
trained or tuned on them. The French numbers are from the validation tiles (sncf_09, sncf_11). The French test split was
not read. All segmentation metrics are on 5 cm voxels.

## Result

- **The segmentation does not transfer well.** The mIoU of the frozen model is {h.loc[F, "Hungary mIoU"]:.3f} in Hungary
  and {h.loc[F, "France mIoU"]:.3f} in France.
- **The three models have almost the same mIoU** ({h.loc[F, "Hungary mIoU"]:.3f}, {h.loc[D, "Hungary mIoU"]:.3f},
  {h.loc[R, "Hungary mIoU"]:.3f}). Differences of this size are not meaningful with six tiles and one training run.
- **Rail is different.** Rail IoU is {h.loc[F, "Hungary Rail IoU"]:.3f} (frozen), {h.loc[D, "Hungary Rail IoU"]:.3f}
  (density-trained) and {h.loc[R, "Hungary Rail IoU"]:.3f} (count ratios). The density-trained model is better than the
  frozen model on {better["density-trained"]} of 6 tiles, the count-ratio model on {better["count ratios"]} of 6.
- **Gauge and cant agree well with the labelled rail** on the main track: gauge RMSE {ga.loc[F, "gauge RMSE"]:.1f} mm and
  cant RMSE {ga.loc[F, "cant RMSE"]:.1f} mm (frozen model). Read the limits in the geometry section.

{table(t["headline"], 3)}

"6 classes" leaves out Signalling and Installation, which already fail in France. This column was added after the results
were seen. It is extra information, not the headline.

## Does this support the Experiment 3 hypothesis?

Experiment 3 thinned the French scans. The frozen model failed at 10 % of the points because it uses raw neighbour counts.
The hypothesis: models that depend less on raw counts transfer better to another scanner.

**Supported for Rail only, not for the mIoU.** The frozen model labels {rl.loc[F, "Ground→Rail voxels"]:,.0f} Ground voxels as
Rail, the density-trained model {rl.loc[D, "Ground→Rail voxels"]:,.0f} and the count-ratio model
{rl.loc[R, "Ground→Rail voxels"]:,.0f}. But both are worse on Poles, and all three share the largest errors (Fence, and Ground
against Vegetation). So point density is not the main reason for the drop.

Hungary is also a mild density test. Rail voxels have {HU["neighbours in 0.5 m, rail"]:.0f} neighbours within 0.5 m, against
{FR["neighbours in 0.5 m, rail"]:.0f} in France (medians over tiles). In Experiment 3 the frozen model still worked with 25 % of the
points.

{table(t["rail"], 3)}

## Results per tile

{table(t["tiles"], 3)}

- mIoU is over the classes present in the tile. "Rare" means fewer than {RARE_VOXELS:,} true voxels; "no rare" leaves these
  classes out.
- The pooled mIoU is lower than the tile values because it includes all 8 classes. No class is rare in the pooled data, so
  its two columns are equal.

## Results per class (all tiles together)

![IoU per class, France against Hungary](figures/cross_country_iou.png)

{table(t["classes"], 3)}

- **Fence:** {share[ix["Fence"], ix["Installation"]]:.0f} % of the true Fence voxels are predicted as Installation and
  {share[ix["Fence"], ix["Vegetation"]]:.0f} % as Vegetation (frozen model). {100 * fence["hmls_20"] / sum(fence.values()):.0f} % of all
  Fence voxels are in one tile, hmls_20, so this number describes mostly one fence.
- **Ground:** {share[ix["Ground"], ix["Vegetation"]]:.0f} % is predicted as Vegetation.
- **Signalling:** {share[ix["Signalling"], ix["Poles"]]:.0f} % is predicted as Poles. Installation also fails. France has too few
  examples of both.

### Missed rails: the second track in hmls_20

{table(second, 1)}

The models find the long track but miss most of the short one. The missed voxels are predicted as Ground. The short track
is lower and gives brighter laser returns.

**Why? A swap test** (`src/second_track.py`). One group of features of the short track is replaced by values of the long
track. Then the unchanged model predicts again. The table shows the rail recall in %. The reverse swap is on the right.
This test has no smoothing, so its recall without a swap is a little different from the table above.

{table(swap, 1)}

- **Height and local shape matter most, about equally.** For the frozen model, the recall of the short track rises from
  {w["none"]:.0f} % to {w["height"]:.0f} % with the height features of the long track, and to {w["shape"]:.0f} % with its shape features.
- Intensity matters less, colour does not help, and neighbour counts help only the frozen model.
- A rail that lies low in the ballast probably changes both height and shape. The swap shows what the model uses, not the
  physical reason. It is one tile and one track.

### Building (no French class)

{build_n:,} Building voxels, all in {btile}, are left out of the scores because the models cannot predict this class. The
table shows what they are predicted as (%).

{table(t["building"], 1)}

## Point density

{table(dens, 1)}

"Spacing" is the median distance from a raw point to its nearest neighbour. On the rail it is smaller in Hungary
({HU["spacing on rail (mm)"]:.0f} mm, France {FR["spacing on rail (mm)"]:.0f} mm), but a rail voxel has fewer filled voxels around it.
A probable reason is that the points are close together along each scan line, with larger gaps between the lines. The
median spacing alone does not describe the coverage.

## Track direction

The pipeline estimates the track direction from the shape of the tile. Rule, fixed after hmls_12 and before the other
tiles: a tile is "direction uncertain" if its PCA ratio (length / width of the point cloud) is below {MIN_PCA_RATIO}. {flag}

{table(t["direction"], 2)}

**The rule missed one tile.** In hmls_04 the estimated direction is {a.loc["hmls_04", "angle error (deg)"]:.0f}° wrong, but its ratio is
{a.loc["hmls_04", "PCA ratio"]:.2f}. The limit was not changed after this result. The angle error is a check against the labelled rail. In
hmls_20 it includes the second track, which bends away.

## Gauge and cant: predicted against labelled rail

Bias and RMSE in mm. "Valid %" is the share of 0.5 m slices with a usable value.

{table(g, 2)}

- Hungary also uses standard gauge (1,435 mm). The labelled rail gives {lab.min():,.0f}-{lab.max():,.0f} mm.
- Most tiles are on a curve with a radius of about 1,200 m. The cant of about 45-65 mm there is real track design, not an
  error. The rails are first straightened with a smooth curve (`src/curved_track.py`); the measuring code is unchanged.
- **Limits:** The curve and the position of the main track come from the labels. So this tests how good the predicted rail
  points are, not a full measuring system. Only the main track is measured; the second track in hmls_20 is not. There is no
  survey to compare with. The RMSE is the difference from the labels, not the true accuracy.

## Intensity units (frozen model)

Two tiles store intensity as 0-65535, the others as 0-255. The headline divides the 16-bit tiles by 257, so all tiles use
0-255. This was fixed before the first score.

{table(t["intensity"], 3)}

Hungarian intensity values are still about 8 times higher than the French values. Matching them to the French distribution
makes Rail worse ({it.loc[LABEL["frozen_matched"], "Rail IoU"]:.3f}), so the headline version stays.

## Fixed before or after seeing data

- Before the first score: the pipeline, the intensity units, Building left out.
- After hmls_12, before the other five tiles: the direction limit, the limit for rare classes, the three models.
- During the run, before the scores of the five tiles were seen: main track only. The measuring code found no rail pair in
  hmls_20, not even in the labels.
- After all results: the "6 classes" columns, the tests of the second track, and the explanations.

## Data and licence

Hungarian tiles: Cserép, M. (2022), *Hungarian MLS point clouds of railroad environment and annotated ground truth data*,
Mendeley Data, [doi:10.17632/ccxpzhx9dj.1](https://doi.org/10.17632/ccxpzhx9dj.1), with the Rail3D labels of Kharroubi et al. (2024),
[doi:10.3390/infrastructures9040071](https://doi.org/10.3390/infrastructures9040071). Licence CC BY-NC 3.0: non-commercial use only. This
project uses them for study only. The repository contains no Hungarian points, only these summary numbers.
"""
    (RESULTS_DIR / "cross_country.md").write_text(text)
    print("results/cross_country.md written")
