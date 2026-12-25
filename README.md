# Railway LiDAR: from point cloud to track gauge

[![tests](https://github.com/big8uck/railway-lidar-inspection/actions/workflows/tests.yml/badge.svg)](https://github.com/big8uck/railway-lidar-inspection/actions/workflows/tests.yml)

Labels every point of a railway laser scan (rail, wires, poles, vegetation and more), then
**measures the track** from the points labelled as rail. It uses hand-made geometric features
and a Random Forest, and runs on a laptop with 8 GB of RAM and no GPU.

![Segmentation of a 40 m section of test tile sncf_08](results/figures/hero_segmentation_sncf_08.png)

**Why it matters:** wrong gauge (the distance between the rails) or too much twist can derail a
train. Measurements from a scan can help to target inspections.

## Results at a glance

| Question | Answer |
|---|---|
| How good is the segmentation? | Test mIoU **0.75** (baseline 0.65). Poles 0.85, wires 0.96, rail 0.74 |
| Can it measure the track? | Gauge from predicted rail points agrees with labelled rail points to **2.5 mm RMSE** (cant 1.6 mm) |
| Does it work on sparser scans? | Yes, down to 25 % of the points. It fails at 10 % |
| Does it find track faults? | All 5 injected gauge and twist faults on one tile. A second tile has no working gauge alarm |
| Is deep learning better? | **Not overall.** A point transformer has mIoU 0.72 against 0.74 (validation), but it is a little better on rail |
| Does it work in another country? | **Not well.** mIoU falls from 0.74 to 0.49 on Hungarian scans |
| Does the model know when it is wrong? | **Mostly.** Low confidence marks 72 % of the errors in Hungary |

mIoU is the mean overlap between prediction and truth over the classes present (1 = perfect), measured on
5 cm voxels. The 2.5 mm is
agreement with the labels. The absolute gauge accuracy is only about ±1-2 cm per 0.5 m slice.

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Preprocess | Thin the scan to one point per 5 cm voxel | [preprocess.py](src/preprocess.py) |
| 2. Features | 26 numbers per voxel: local shape, height, density, colour, intensity, track alignment | [features.py](src/features.py), [features_rail.py](src/features_rail.py) |
| 3. Classify | Random Forest (200 trees), then smoothing within 10 cm | [improve_rf.py](src/improve_rf.py), [select_final.py](src/select_final.py) |
| 4. Measure | Go back to the raw rail points. Compute gauge, cant and twist every 0.5 m | [geometry.py](src/geometry.py) |

**Data:** 7 French tiles of 100 m from [Rail3D](https://github.com/akharroubi/Rail3D), 66.5 M points:
3 for training, 2 for validation, 2 for testing.

**Choices that keep the scores honest**

- **Split by tile, not by point.** Neighbouring points are almost identical, so a random split would leak.
- **All decisions on validation.** The final model was frozen, then run on the test tiles once.
  The baseline had one earlier test run.
- **Bad measurements are rejected.** Slices with an implausibly wide rail head give no gauge.

## Segmentation

| Test class | Baseline IoU | Final IoU |
|---|---|---|
| Ground | 0.82 | 0.85 |
| Vegetation | 0.95 | 0.96 |
| Rail | 0.73 | 0.74 |
| Poles | 0.59 | 0.85 |
| Wires | 0.90 | 0.96 |
| Fence | 0.57 | 0.88 |
| Installation | 0.00 | 0.01 |
| **Mean** | **0.65** | **0.75** |

- **Rail errors are at the rail edge.** The model finds 99 % of the rail. 97 % of the ground it wrongly
  calls rail lies within 10 cm of a true rail.
- **Installation fails.** It has only 837 test voxels. The test tiles contain no signalling.

Details: [baseline](results/rf_baseline.md) · [improvements](results/rf_improvements.md) · [final test](results/final_test.md)

## Random Forest against deep learning

A reduced Point Transformer V3 was trained from zero on the same three tiles (40 epochs, 4 hours on a free T4 GPU).
Both models are scored by the same code on the validation tiles. The test tiles were not used.

| Validation | Random Forest | Point transformer |
|---|---|---|
| mIoU | **0.739** | 0.724 |
| Rail IoU | 0.78 | **0.80** |
| Fence IoU | **0.96** | 0.81 |
| Signalling IoU | 0.19 | **0.39** |
| Gauge RMSE against labelled rail | 3.3 mm | **2.7 mm** |

With so little data, the hand-made features are as good as the network overall. This is one training run and two
tiles, so small differences can be chance. The Random Forest stays the final model.

Details: [comparison](results/dl_comparison.md) · [training notebook](colab/dl_segmentation.ipynb)

## Track geometry

![Gauge, cant and twist along test tile sncf_08](results/figures/geometry_sncf_08.png)

- **Predicted and labelled rail agree** on the test tiles: gauge 2.5 mm, cant 1.6 mm and twist 0.66 mm/m RMSE.
- **One track measures 5-17 mm narrower than the other in every tile.** The labelled points show the same,
  so the model is not the cause. Stray scanner points explain part of it. The rest needs a reference survey.

- **The measuring code is tested on an artificial track** with known values. It returns the gauge within 2 mm, the
  cant within 1 mm and the twist within 0.3 mm/m, also on a curve. If the scan has no points on the side of the rail
  head, the gauge reads about 7 mm too wide.

Details: [geometry](results/geometry.md) · [tests](tests/test_geometry.py)

## Stress tests

**Sparser and noisier scans** (validation tiles, frozen model)

| Scan | mIoU | Rail IoU | Slices with a valid gauge |
|---|---|---|---|
| Original | 0.74 | 0.78 | 54 % |
| 25 % of points | 0.71 | 0.76 | 63 % |
| 10 % of points | 0.58 | 0.30 | 0 % |
| 10 mm noise | 0.74 | 0.78 | 34 % |

A second model, trained on thinned scans, reaches 0.72 at 10 % but only 0.71 on original scans.

**Injected faults** (tile sncf_09): all 3 gauge faults (10-30 mm) and both twist faults were found. All 5 plants
inside the clearance envelope raised an alarm, and the 5 just outside did not. The faults are synthetic, and the
gauge false-alarm rate is uncertain.

![Injected gauge and twist faults with the alarms](results/figures/defects_track.png)

Details: [robustness](results/robustness.md) · [thinned training](results/density_aug.md) · [faults](results/defects.md)

## Inspection report

One page per tile, as a track engineer could receive it: [sncf_09](results/figures/inspection_sncf_09.png) and
[sncf_11](results/figures/inspection_sncf_11.png). Track with too few good gauge values is shown as "not checked", never
as good. On sncf_11 the page reports plants at two places. The labels confirm both, but they also show four very low
plant groups (up to 14 cm) that the model misses.

## France to Hungary

The French models ran on six Hungarian tiles from another scanner, with no training or tuning there.

![IoU per class, France against Hungary](results/figures/cross_country_iou.png)

- **Every class drops.** Fence falls the most, but 81 % of its voxels are in one tile.
- **Relying less on raw point density helps rail only.** Two alternative models raise Hungarian Rail IoU
  from 0.66 to 0.77 and 0.79. The mIoU stays at 0.48-0.49.
- **A low second track is mostly missed** (16 % found). Swapping features shows that its height and local
  shape mislead the model.

**Can it warn the user?** Voxels with a low confidence are marked for review. The limit was set in France, where it
marks 10 %. In Hungary it marks 21 % of the voxels, and these contain 72 % of the errors. It also marks 95 % of the
buildings, a class that the model has never seen. But 28 % of the errors still look certain, so this is a warning and
not a guarantee.

![Share of voxels marked for review](results/figures/confidence_review.png)

Details: [cross-country test](results/cross_country.md) · [confidence](results/confidence.md)

## Limits and next steps

- **More varied training data:** several countries and scanners, and more signalling and installation.
- **A reference survey** to check the absolute gauge.
- **Deep learning with more data:** the network had only three training tiles and no pre-training.

## Reproduce

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Test the measuring code (a few seconds, no data needed):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Download the SNCF tiles from Rail3D. Put `train/`, `validation/` and `test/` in the project root.

<details>
<summary>All commands, in order</summary>

```bash
.venv/bin/python src/inspect_data.py                    # 1. data report
.venv/bin/python src/preprocess.py                      # 2. 5 cm voxels
.venv/bin/python src/features.py                        # 3. 21 features (~45 min)
.venv/bin/python src/sanity_checks.py                   #    feature plots (train only)
.venv/bin/python src/train_rf.py                        # 4. baseline, tuned on validation
.venv/bin/python src/features_rail.py                   #    5 rail features
.venv/bin/python src/improve_rf.py                      #    improvements (validation)
.venv/bin/python src/select_final.py                    # 5. freeze the final model
.venv/bin/python src/features_rail.py --splits test
.venv/bin/python src/evaluate.py                        #    one-time test evaluation
.venv/bin/python src/geometry.py                        # 6. gauge, cant, twist
.venv/bin/python src/render.py                          #    figures
.venv/bin/python src/defects.py --step rules            # 7. alarm limits (run this first)
.venv/bin/python src/robustness.py --step prepare
.venv/bin/python src/robustness.py --step rest          #    degraded scans (~75 min)
.venv/bin/python src/defects.py --step run              #    injected faults (~70 min)
.venv/bin/python src/robustness.py --step report
.venv/bin/python src/defects.py --step report
.venv/bin/python src/inspection_report.py               #    one-page inspection reports
.venv/bin/python src/density_aug.py --step train        # 8. thinned training scans
.venv/bin/python src/density_aug.py --step eval
.venv/bin/python src/density_aug.py --step report
.venv/bin/python src/cross_country.py --step run        # 9. Hungarian tiles in hmls/ (~60 min)
.venv/bin/python src/second_track.py                    #    feature-swap test
.venv/bin/python src/cross_country.py --step report
.venv/bin/python src/confidence.py --step run           #    does the model know when it is wrong?
.venv/bin/python src/confidence.py --step report
.venv/bin/python src/export_colab.py                    # 10. files for the GPU notebook (colab/)
.venv/bin/python src/evaluate_dl.py                     #    needs colab_data/dl_predictions/
```

Peak memory is at most 2.3 GB per tile. The processed French arrays need about 3.5 GB of disk. The final test
report also reads baseline results written by an earlier version of `src/evaluate.py` (commit `317c909`). To
rebuild them, run that version after `train_rf.py`.

</details>

## Data, credit and licence

- **French tiles:** Rail3D, SNCF subset, from [SNCF Réseau](https://ressources.data.sncf.com/explore/dataset/nuage-points-3d),
  Open Database License (ODbL).
- **Hungarian tiles:** Cserép, M. (2022), *Hungarian MLS point clouds of railroad environment and annotated ground
  truth data*, Mendeley Data, [doi:10.17632/ccxpzhx9dj.1](https://doi.org/10.17632/ccxpzhx9dj.1), with Rail3D labels.
  CC BY-NC 3.0 (non-commercial), used for testing only.
- **Please cite Rail3D:** Kharroubi, A., Ballouch, Z., Hajji, R., Yarroudh, A., Billen, R. (2024). *Multi-Context Point
  Cloud Dataset and Machine Learning for Railway Semantic Segmentation.* Infrastructures 9(4), 71.
  [doi:10.3390/infrastructures9040071](https://doi.org/10.3390/infrastructures9040071)
- **This repository** contains no point clouds. Code: [MIT](LICENSE). Files in `results/` are derived from the ODbL
  data, except the cross-country and confidence reports and figures (also Hungarian data).
- **Network code:** the notebook installs the `point-transformer-v3` package (Pointcept team, CC BY-NC 4.0).
- **AI assistance:** Developed with Claude Code as a coding assistant; problem framing, experiment design and
  evaluation decisions are my own.
