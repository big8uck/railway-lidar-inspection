# Rail3D point-cloud segmentation

This project labels every point of a railway LiDAR scan as one of 8 classes:
ground, vegetation, rail, poles, wires, signalling, fence or installation. It
uses hand-made geometric features and a Random Forest, and runs on a laptop
(Apple Silicon, 8 GB RAM, no GPU).

- **Data:** [Rail3D](https://github.com/akharroubi/Rail3D), French (SNCF) subset
  (ODbL licence). The data has 7 consecutive 100 m tiles of a double-track
  line, with about 9-11 M points per tile. The split is by tile: train 05, 06
  and 10; validation 09 and 11; test 04 and 08.
- **Pipeline:** 5 cm voxel downsampling → 21 per-voxel features (eigenvalue
  shape at 0.10/0.25/0.50 m, neighbour counts, height above local ground,
  z range, RGB, intensity) → 5 rail features (track alignment, height above
  the lowest/median point in a vertical cylinder, local z spread) → Random
  Forest (200 trees, class-balanced training sample) → majority-label
  smoothing within 0.10 m.
- **Rule:** I made all design and tuning decisions on validation. I froze the
  final configuration before the test run, and evaluated it on test once.

## Results

All metrics are on 5 cm voxels, not raw points. mIoU is the mean IoU over the
classes present in the split's ground truth. The test split has no
Signalling voxels, so its mean uses 7 classes.

| model | validation mIoU | test mIoU |
|---|---|---|
| Baseline RF (21 features) | 0.664 | 0.651 |
| + rail features (+A) | 0.731 | – |
| **Final: + rail features + smoothing r = 0.10 m (+A+C)** | **0.739** | **0.750** |

If the absent Signalling class counts as IoU = 0, the final test mIoU is
0.656 (baseline 0.570).

### Test IoU per class

| class | test voxels | baseline | final |
|---|---|---|---|
| Ground | 2,012,771 | 0.821 | 0.846 |
| Vegetation | 8,003,244 | 0.947 | 0.959 |
| Rail | 101,648 | 0.725 | 0.740 |
| Poles | 53,398 | 0.588 | 0.853 |
| Wires | 117,644 | 0.904 | 0.962 |
| Fence | 10,802 | 0.570 | 0.877 |
| Installation | 837 | 0.004 | 0.012 |

### What worked and what did not

- **Rail features** gave the biggest gain. Poles, fence and wires improved the
  most, because the vertical-cylinder features separate tall thin objects
  from the vegetation around them.
- **Smoothing** within 0.10 m gave a small extra gain (+0.007 on validation).
  Larger radii erased parts of the thin rails.
- **Rail precision stays at about 0.74** (recall 0.99). About 35k Ground voxels
  are predicted as Rail, and 97 % of them lie within 10 cm of a true rail
  voxel. These errors sit at the rail edge, where the label boundary is
  narrower than a 5 cm voxel can resolve. Sleepers are not the cause.
- **Installation fails** (IoU 0.01). The test split has only 837 Installation
  voxels, and the model confuses them with Poles and Vegetation. Signalling
  occurs in one training tile only, and its validation IoU is 0.19.
- **Transfer risk:** neighbour counts depend on the distance to the scanner,
  and RGB depends on the lighting. Both help here (removing the counts costs
  0.06 mIoU), but they may not transfer to another scanner or country.

Details: [results/rf_baseline.md](results/rf_baseline.md),
[results/rf_improvements.md](results/rf_improvements.md),
[results/final_test.md](results/final_test.md).

![Test tile sncf_08: truth, prediction, errors](results/figures/final_topdown_errors_sncf_08.png)

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# put train/, validation/, test/ in the project root, in data/, or set $RAIL3D_DATA_DIR
.venv/bin/python src/inspect_data.py     # Step 1: data report
.venv/bin/python src/preprocess.py       # Step 2: 5 cm voxels, blocks
.venv/bin/python src/features.py         # Step 3: 21 features (~45 min)
.venv/bin/python src/train_rf.py         # Step 4: baseline RF, tuning on validation
.venv/bin/python src/features_rail.py    # Step 4b: rail features (train + validation)
.venv/bin/python src/improve_rf.py       # Step 4b: +A, +A+B, smoothing (validation)
.venv/bin/python src/select_final.py     # Step 5a: +A vs +A+C, freeze the config
.venv/bin/python src/features_rail.py --splits test
.venv/bin/python src/evaluate.py         # Step 5: one-time test evaluation
```

Note: the Step 5 report compares against the baseline predictions and
`results/rf_confusion_counts.npz`. The Step 4 version of `src/evaluate.py`
wrote them (commit `b3268ba`). To rebuild them from scratch, run that
version after `train_rf.py`.
