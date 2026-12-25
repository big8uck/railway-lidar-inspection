# Rail3D point-cloud segmentation and track geometry

This project labels a railway LiDAR scan point by point into 8 classes: ground,
vegetation, rail, poles, wires, signalling, fence and installation. It then
measures the track (gauge, cant, twist) from the points labelled as rail. The
data is the French (SNCF) part of [Rail3D](https://github.com/akharroubi/Rail3D):
7 tiles of 100 m with 66.5 M points in total. It uses hand-made geometric
features and a Random Forest, and runs on a laptop (Apple Silicon, 8 GB RAM, no GPU).

**Why it matters:** wrong gauge or excessive twist can derail a train, and measuring
them from a LiDAR scan could help target inspections and reduce manual work on the track.

## Highlights

- **Segmentation:** test mIoU rose from **0.65 to 0.75** with track-aligned rail
  features and light spatial smoothing (poles 0.59 → 0.85, fence 0.57 → 0.88,
  wires 0.90 → 0.96). The final model was evaluated on test once.
- **Measuring the track:** gauge measured from *predicted* rail points differs from
  gauge measured from *labelled* rail points by **2.5 mm RMSE** (cant 1.6 mm,
  twist 0.66 mm/m). The segmentation is good enough to measure the track.
- **Sanity-checking the output:** flagged a physically implausible gauge (one track
  measures 5-17 mm narrower than the other in every tile) and traced it to the scan
  data, not the model: the labelled points show it too. Stray scanner points explain
  part of it; finding the full cause needs a reference survey.

![Random Forest segmentation of a 40 m section of test tile sncf_08](results/figures/hero_segmentation_sncf_08.png)

## Key decisions

- **Split by tile, not by point.** Neighbouring points are almost identical, so a random
  point split would leak training data into the test set and inflate the scores.
- **Test used once for the final model.** All choices were made on validation and the
  configuration was frozen before the run. The baseline had one earlier test run.
- **Rail-edge errors located, not just counted.** 97 % of the Ground → Rail false
  positives lie within 10 cm of a true rail, so the limit is the 5 cm voxel size and the
  label boundary, not confusion with sleepers.
- **Physical plausibility checks.** Gauge is compared with the 1435 mm standard and the
  rail head with its nominal 72 mm width. Slices with a head wider than 90 mm are rejected.

## Approach

1. **Preprocess** (`src/preprocess.py`): subtract one global offset, then downsample
   to 5 cm voxels (mean position, majority label). Split by tile: train 05, 06 and 10;
   validation 09 and 11; test 04 and 08.
2. **Features** (`src/features.py`, `src/features_rail.py`): 21 per-voxel features
   (eigenvalue shape at 0.10/0.25/0.50 m, neighbour counts, height above local ground,
   z range, RGB, intensity) and 5 rail features (track alignment, height above the
   lowest/median point in a vertical cylinder, local z spread).
3. **Model** (`src/train_rf.py`, `src/improve_rf.py`, `src/select_final.py`): a Random
   Forest (200 trees, class-balanced training sample), then majority-label smoothing
   within 0.10 m. All choices were made on validation, and the configuration was
   frozen before the test run (`src/evaluate.py`).
4. **Track geometry** (`src/geometry.py`): map rail voxels back to the raw points.
   Find the 4 rails and pair them into 2 tracks. In 0.5 m slices, measure the rail top
   and the inner edge of the rail head. Compute gauge, cant and twist (3 m base).

## Segmentation results

All metrics are on 5 cm voxels, not raw points. mIoU is the mean IoU over the classes
present in the split's ground truth. Test has no Signalling voxels, so its mean uses
7 classes. If Signalling counts as 0, the final test mIoU is 0.656 (baseline 0.570).

| model | validation mIoU | test mIoU |
|---|---|---|
| Baseline RF (21 features) | 0.664 | 0.651 |
| + rail features (+A) | 0.731 | – |
| **Final: + rail features + smoothing r = 0.10 m** | **0.739** | **0.750** |

| test class | voxels | IoU baseline | IoU final |
|---|---|---|---|
| Ground | 2,012,771 | 0.821 | 0.846 |
| Vegetation | 8,003,244 | 0.947 | 0.959 |
| Rail | 101,648 | 0.725 | 0.740 |
| Poles | 53,398 | 0.588 | 0.853 |
| Wires | 117,644 | 0.904 | 0.962 |
| Fence | 10,802 | 0.570 | 0.877 |
| Installation | 837 | 0.004 | 0.012 |

- **Rail precision stays at about 0.74** (recall 0.99). About 35k Ground voxels are
  predicted as Rail, and 97 % of them lie within 10 cm of a true rail voxel. They sit
  at the rail edge, where the label boundary is narrower than a 5 cm voxel can resolve.
- **Installation fails.** Test has only 837 Installation voxels, and the model confuses
  them with Poles and Vegetation. Signalling occurs in one training tile only.

<img src="results/figures/final_confusion_test.png" width="560" alt="Test confusion matrix of the final model">

More figures: [ground-truth corridor in three views](results/figures/corridor_3view_sncf_08.png),
[truth / prediction / errors for a test tile](results/figures/final_topdown_errors_sncf_08.png).
Details: [rf_baseline.md](results/rf_baseline.md), [rf_improvements.md](results/rf_improvements.md),
[final_test.md](results/final_test.md).

## Track geometry

Each tile is measured three times with the same code: from the raw points labelled
Rail (reference), from the raw points inside voxels that the model predicts as Rail,
and from the raw points inside voxels whose true label is Rail. The model never sees
a label. Development was on validation. Test was run for reporting only.

**Predicted rail vs labelled rail** (per 0.5 m slice, predicted − labelled):

| split | gauge bias | gauge RMSE | cant bias | cant RMSE | twist RMSE |
|---|---|---|---|---|---|
| validation | −1.3 mm | 3.3 mm | −0.3 mm | 1.6 mm | 0.62 mm/m |
| **test** | **−1.0 mm** | **2.5 mm** | **+0.1 mm** | **1.6 mm** | **0.66 mm/m** |

The 2.5 mm RMSE is the agreement between predicted and labelled rail points, not the
absolute accuracy of the gauge, which is about ±1-2 cm per slice.

The extra Ground voxels that the model calls Rail lie 12-15 cm below the rail top. The
gauge is measured 0-30 mm below the top, so it ignores them.

**Per track** (labelled rail, medians over 0.5 m slices). "From centres" is a second
estimate: the spacing between the rail-head centres minus a nominal 72 mm head.

| split | tile | track | gauge (inner faces) | gauge (from centres) | cant |
|---|---|---|---|---|---|
| validation | sncf_09 | 1 | 1431.7 | 1428.9 | +0.3 |
| validation | sncf_09 | 2 | 1437.0 | 1439.1 | −3.1 |
| validation | sncf_11 | 1 | 1421.4 | 1427.5 | +1.5 |
| validation | sncf_11 | 2 | 1436.1 | 1440.1 | +0.5 |
| test | sncf_04 | 1 | 1421.5 | 1418.6 | +1.1 |
| test | sncf_04 | 2 | 1437.1 | 1435.1 | 0.0 |
| test | sncf_08 | 1 | 1424.8 | 1428.2 | +0.6 |
| test | sncf_08 | 2 | 1433.4 | 1436.5 | −1.9 |

![Gauge, cant and twist along test tile sncf_08, labelled vs predicted rail](results/figures/geometry_sncf_08.png)

- **Cant is near 0**, as expected on straight track (medians −3 to +1.5 mm).
- **Track 2 measures 1433-1440 mm in every tile**, which is close to the standard
  1435 mm.
- **Track 1 measures low in three of four tiles** (1419-1429 mm). Some stray scanner
  points ("mixed pixels" at the rail-head edge) fall on the inner side of the head.
  They widen the measured head (up to ~107 mm instead of ~72 mm) and pull the gauge
  face inwards. A quality check rejects slices where the head is wider than 90 mm.
  The rail-centre estimate recovers part of the shortfall but not all. Track 1 still
  measures 5-17 mm narrower than track 2 by both methods. The labelled points show
  the same result, so the model does not cause it. The data cannot separate a truly
  narrow track from a scanner-geometry effect: that needs a reference survey or the
  scanner path.
- **The gauge-face definition matters.** The inner edge of the head is the innermost
  points, minus a small share treated as noise. Changing that share moves the median
  test gauge by about 19 mm: 1416 mm (0 %), 1422 mm (2 %), **1427 mm (5 %, used)**,
  1435 mm (10 %). The 5 % value was chosen on validation, because it gives a measured
  head width of about 70 mm (a 60E1 head is 72 mm). The gauge value was not used to
  choose it. Differences (predicted vs labelled, along the track) are much more
  reliable than absolute values.

Expect about ±1-2 cm per slice at 2.4 cm point spacing, not the millimetre accuracy
of a track recording car. Full report: [results/geometry.md](results/geometry.md).

## Robustness and defect tests

Both tests change the **raw** validation points and then run the unchanged pipeline with
the frozen model. Nothing was tuned, and the test split was not used.

**Sparser and noisier scans** (sncf_09 and sncf_11). "Measurable" = share of 0.5 m slices
that give a valid value.

| scan | mIoU | Rail IoU | cant measurable | gauge measurable |
|---|---|---|---|---|
| clean | 0.739 | 0.78 | 100 % | 54 % |
| 50 % of points | 0.745 | 0.77 | 100 % | 58 % |
| 25 % of points | 0.706 | 0.76 | 99 % | 63 % |
| 10 % of points | 0.580 | 0.30 | 0 % | 0 % |
| 10 mm noise | 0.737 | 0.78 | 100 % | 34 % |
| 20 mm noise | 0.700 | 0.61 | 100 % | 6 % |
| 25 % + 10 mm noise | 0.705 | 0.75 | 99 % | 49 % |

- **The segmentation holds down to 25 % of the points and fails at 10 %.** The raw
  neighbour counts are the likely cause: they shift with density. A comparison model with
  count *ratios* scores lower on the clean scan (0.715) but reaches 0.688 at 10 %.
- **The gauge is more fragile than the segmentation.** 10 mm of noise leaves the mIoU
  unchanged but widens the measured rail head, so quality control rejects more slices.
- **The gauge error grows before the segmentation fails.** Against the clean labelled
  rail, the RMSE is 10 mm at 25 % of the points and at 10 mm noise. It is about as large
  with perfect labels, so the scan is the limit there, not the model.

**Training on thinned scans.** A second model was trained on randomly thinned copies of the
training tiles, with the same features and settings. It repairs most of the failure at
10 %, but it is slightly worse on full scans, so the frozen model stays the final one.
Each cell shows frozen → density-trained:

| points kept | mIoU | Rail IoU | cant measurable | gauge measurable |
|---|---|---|---|---|
| 100 % | 0.739 → 0.707 | 0.78 → 0.76 | 100 → 100 % | 54 → 54 % |
| 50 % | 0.745 → 0.724 | 0.77 → 0.75 | 100 → 100 % | 58 → 58 % |
| 25 % | 0.706 → 0.727 | 0.76 → 0.73 | 99 → 100 % | 63 → 63 % |
| 10 % | 0.580 → 0.717 | 0.30 → 0.67 | 0 → 45 % | 0 → 31 % |

The extra measurable slices at 10 % are not better geometry. There, 31 % of the voxels
that the new model calls Rail are Ground, and these points help slices pass the
minimum point count. The gauge RMSE is 23 mm, so the gauge is not usable at 10 %. One
training scan kept 9.6 % of its points, so 10 % is not an unseen density. This is one
training run and two validation tiles: small differences can be chance.

**Injected faults** (sncf_09). The rail was moved, or balls of vegetation points were added.

| fault | alarm raised |
|---|---|
| gauge widened by 10, 20 and 30 mm over 10 m | 3 of 3 |
| rail lowered by 10 and 20 mm (twist) | 2 of 2 |
| vegetation inside the clearance envelope | 5 of 5 |
| vegetation just outside the envelope | 0 of 5 (correct) |

![Injected gauge and twist faults with the alarms](results/figures/defects_track.png)

These are easy, synthetic faults, and the result has clear limits:

- **The gauge false-alarm rate is uncertain.** The 5 mm threshold was set to give no alarm
  on the clean validation tiles. In practice it rests on sncf_09 only, because sncf_11 has
  too few valid gauge slices after quality control.
- **sncf_11 has no working gauge alarm.** For the same reason, even a 30 mm fault gives no
  alarm there. Such track must be reported as "not measured", not as good.
- **10 mm is close to the detection limit.** With the fault placed at every possible
  position on sncf_09, 91-97 % of the 10 mm gauge faults and all faults of 15 mm or more
  are found.
- **The clearance envelope is simplified:** a rectangle, not a real structure gauge.

Full reports: [robustness.md](results/robustness.md),
[density_aug.md](results/density_aug.md), [defects.md](results/defects.md).

## Cross-country test: Hungary

The models trained on the French tiles were tested on six Hungarian Rail3D tiles (another
scanner, another country). Nothing was trained or tuned on Hungary. The French columns
are from the validation tiles.

| model | mIoU Hungary | mIoU France | Rail IoU Hungary | Rail IoU France |
|---|---|---|---|---|
| frozen | 0.485 | 0.739 | 0.66 | 0.78 |
| trained on thinned scans | 0.489 | 0.707 | 0.79 | 0.76 |
| count ratios, no raw counts | 0.481 | 0.715 | 0.77 | 0.77 |

- **The segmentation does not transfer well.** Fence falls from 0.96 to 0.23 (81 % of its
  voxels are in one tile), and poles from 0.84 to 0.55.
- **Less use of raw point density helps Rail, but not the mIoU.** Both alternative models
  have a better Rail IoU than the frozen model on all six tiles.
- **Track geometry agrees with the labelled rail** on the main track: gauge RMSE 0.7 mm,
  cant RMSE 0.8 mm, also on curves. The labels set the curve and the track position, so
  this tests the predicted rail points and not a full measuring system.
- **Two failures:** the models find only 16-32 % of a low second track in hmls_20. In
  hmls_04 the track direction is 15° wrong, and the check made for this did not flag it.

Full report: [cross_country.md](results/cross_country.md).

## Limitations and next steps

- **Deep learning model.** Train a point-based network (e.g. KPConv or a sparse 3D
  CNN) on a cloud GPU and compare it with the Random Forest on the same split.
- **Transfer to other networks.** The model loses about a third of its mIoU in Hungary.
  Training data from more than one country and scanner is the next thing to try.
- **More tiles for rare classes.** Signalling (one training tile) and Installation
  (837 test voxels) are too rare to learn or to measure reliably.
- **Raw-point evaluation.** Metrics are on 5 cm voxels. Map the predictions back to
  every raw point and report IoU there.
- **Geometry.** Check the gauge against a reference survey. Use the scanner path to
  model the edge effects.

## How to reproduce

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
# Download the SNCF tiles from Rail3D. Put train/, validation/ and test/ in the
# project root or in data/, or set RAIL3D_DATA_DIR. The raw files are only read.
.venv/bin/python src/inspect_data.py                    # 1. data report
.venv/bin/python src/preprocess.py                      # 2. 5 cm voxels, offset, blocks
.venv/bin/python src/features.py                        # 3. 21 features (~45 min)
.venv/bin/python src/sanity_checks.py                   #    feature plots (train only)
.venv/bin/python src/train_rf.py                        # 4. baseline RF, tuning on validation
.venv/bin/python src/features_rail.py                   # 4b. rail features (train + validation)
.venv/bin/python src/improve_rf.py                      # 4b. +A, +A+B, smoothing (validation)
.venv/bin/python src/select_final.py                    # 5a. +A vs +A+C, freeze the config
.venv/bin/python src/features_rail.py --splits test     # 5b. rail features for test
.venv/bin/python src/evaluate.py                        # 5c. one-time test evaluation
.venv/bin/python src/geometry.py                        # 6. gauge, cant, twist
.venv/bin/python src/render.py                          #    presentation figures
.venv/bin/python src/defects.py --step rules            # 7. alarm thresholds (run this first)
.venv/bin/python src/robustness.py --step prepare       #    comparison model, control run
.venv/bin/python src/robustness.py --step rest          #    degraded scans (~75 min)
.venv/bin/python src/defects.py --step run              #    injected faults (~70 min)
.venv/bin/python src/robustness.py --step report
.venv/bin/python src/defects.py --step report
.venv/bin/python src/density_aug.py --step train        # 8. thinned training scans, fit
.venv/bin/python src/density_aug.py --step eval         #    thinned validation scans
.venv/bin/python src/density_aug.py --step report
.venv/bin/python src/cross_country.py --step run        # 9. Hungarian tiles in hmls/ (~60 min)
.venv/bin/python src/cross_country.py --step report
```

The Step 5 report compares against the baseline predictions and
`results/rf_confusion_counts.npz`. The Step 4 version of `src/evaluate.py` wrote them
(commit `317c909`). To rebuild them from scratch, run that version after `train_rf.py`.
Peak memory is ≤ 2.3 GB per tile. The processed arrays need about 3.5 GB of disk.

## Data, credit and licence

- **Data:** Rail3D, SNCF subset. The point clouds come from SNCF Réseau
  ([data.sncf.com](https://ressources.data.sncf.com/explore/dataset/nuage-points-3d))
  and are published under the **Open Database License (ODbL)**. The annotated version
  is from the Rail3D project. The data is not included in this repository.
- **Please cite Rail3D:** Kharroubi, A., Ballouch, Z., Hajji, R., Yarroudh, A.,
  Billen, R. (2024). *Multi-Context Point Cloud Dataset and Machine Learning for
  Railway Semantic Segmentation.* Infrastructures 9(4), 71.
  [doi:10.3390/infrastructures9040071](https://doi.org/10.3390/infrastructures9040071)
- **Hungarian test tiles:** Cserép, M. (2022). *Hungarian MLS point clouds of railroad
  environment and annotated ground truth data.* Mendeley Data.
  [doi:10.17632/ccxpzhx9dj.1](https://doi.org/10.17632/ccxpzhx9dj.1). Labels from Rail3D.
  Licence **CC BY-NC 3.0** (non-commercial). Used for testing only. The repository contains
  only summary numbers, no points.
- **Code:** MIT licence (see [LICENSE](LICENSE)). The figures and tables in `results/`
  are derived from the ODbL data, except `cross_country.md` (Hungarian data).
- **AI assistance:** Developed with Claude Code as a coding assistant; problem framing,
  experiment design and evaluation decisions are my own.
