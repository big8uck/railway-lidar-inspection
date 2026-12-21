"""Shared pieces for Step 4: data loading, sampling, metrics.

Plain-language notes
- IoU (intersection over union) for a class: of all points that are this
  class in the truth OR in the prediction, the share that is this class in
  BOTH. IoU = TP / (TP + FP + FN). mIoU is the mean over classes, so a rare
  class counts as much as Vegetation. Accuracy would be dominated by
  Vegetation (~80 % of voxels).
- Precision: of the points predicted as the class, how many are right.
  Recall: of the true points of the class, how many were found.
- All metrics here are on 5 cm voxels, not raw points.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pointio import PROCESSED_DIR, RESULTS_DIR

SEED = 42
RGB_FEATURES = ("red", "green", "blue")
SAMPLE_PATH = PROCESSED_DIR / "rf_train_sample.npz"
MODEL_DIR = PROCESSED_DIR / "models"
PRED_DIR = PROCESSED_DIR / "predictions"
EXTRA_DIR = PROCESSED_DIR / "features_extra"


def load_extra(path: Path) -> tuple[np.ndarray, list[str]]:
    """Step 4b rail features for one processed file (same row order)."""
    with np.load(EXTRA_DIR / path.parent.name / path.name) as d:
        return d["features"], [str(s) for s in d["feature_names"]]


def class_names() -> list[str]:
    m = json.loads((RESULTS_DIR / "class_mapping.json").read_text())["id_to_name"]
    return [m[str(i)] for i in range(len(m))]


def split_files(split: str) -> list[Path]:
    return sorted(p for p in (PROCESSED_DIR / split).glob("*.npz") if not p.name.endswith(".tmp.npz"))


def feature_names() -> list[str]:
    with np.load(split_files("train")[0]) as d:
        return [str(s) for s in d["feature_names"]]


def count_features(names: list[str]) -> list[str]:
    return [n for n in names if n.startswith("n_neighbours")]


def column_indices(names: list[str], drop: list[str] | tuple[str, ...]) -> list[int]:
    missing = set(drop) - set(names)
    if missing:
        raise KeyError(f"unknown features: {missing}")
    return [i for i, n in enumerate(names) if n not in drop]


def load_xy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """All features (float32) and labels (uint8) of one processed file."""
    with np.load(path) as d:
        return d["features"], d["label"]


# --------------------------------------------------------------------------- #
# Class-balanced training sample (TRAIN split only)
# --------------------------------------------------------------------------- #
def build_balanced_sample(per_class: int, seed: int = SEED) -> dict[str, np.ndarray]:
    """Up to per_class points per class from all train files; all points for rarer classes.

    Two passes keep memory low: first read only the labels to choose rows,
    then read each file's features once and keep the chosen rows.
    """
    files = split_files("train")
    labels, file_id = [], []
    for i, f in enumerate(files):
        with np.load(f) as d:
            lab = d["label"]
        labels.append(lab)
        file_id.append(np.full(len(lab), i, dtype=np.int16))
    y_all = np.concatenate(labels)
    f_all = np.concatenate(file_id)
    row_all = np.concatenate([np.arange(len(lab)) for lab in labels])
    del labels, file_id

    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(y_all):
        idx = np.flatnonzero(y_all == c)
        chosen.append(idx if len(idx) <= per_class else rng.choice(idx, per_class, replace=False))
    chosen = np.sort(np.concatenate(chosen))

    X_parts, y_parts, f_parts, r_parts = [], [], [], []
    for i, f in enumerate(files):
        rows = row_all[chosen[f_all[chosen] == i]]
        X, y = load_xy(f)
        X_parts.append(X[rows])
        y_parts.append(y[rows])
        f_parts.append(np.full(len(rows), i, dtype=np.int16))
        r_parts.append(rows.astype(np.int64))
        del X, y
    # Shuffle so the order of files/classes carries no information.
    X = np.concatenate(X_parts)
    y = np.concatenate(y_parts)
    src = np.concatenate(f_parts)
    row = np.concatenate(r_parts)
    perm = rng.permutation(len(y))
    # file_id + row locate each sample voxel, so extra features can be joined later.
    return {"X": X[perm], "y": y[perm], "file_id": src[perm], "row": row[perm],
            "files": np.array([f.name for f in files]), "per_class": np.int64(per_class),
            "seed": np.int64(seed), "feature_names": np.array(feature_names())}


def load_sample(per_class: int, rebuild: bool = False) -> dict[str, np.ndarray]:
    if SAMPLE_PATH.exists() and not rebuild:
        with np.load(SAMPLE_PATH) as d:
            s = {k: d[k] for k in d.files}
        current = [f.name for f in split_files("train")]
        if int(s["per_class"]) == per_class and list(s["files"]) == current and "row" in s:
            return s
    s = build_balanced_sample(per_class)
    np.savez_compressed(SAMPLE_PATH, **s)
    return s


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    """k x k counts; rows = truth, columns = prediction."""
    return np.bincount(y_true.astype(np.int64) * k + y_pred, minlength=k * k).reshape(k, k)


def per_class_metrics(cm: np.ndarray, names: list[str]) -> pd.DataFrame:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
    return pd.DataFrame({"class": names, "support": cm.sum(axis=1).astype(int),
                         "predicted": cm.sum(axis=0).astype(int),
                         "IoU": iou, "precision": prec, "recall": rec})


def miou(cm: np.ndarray, exclude: tuple[int, ...] = ()) -> float:
    """Mean IoU over classes; a class with no truth AND no prediction is skipped.

    A class with no truth but some (wrong) predictions gets IoU 0 and IS
    counted, unless it is listed in `exclude`.
    """
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1) - tp
    keep = denom > 0
    keep[list(exclude)] = False
    return float(np.mean(tp[keep] / denom[keep]))


def miou_present(cm: np.ndarray) -> float:
    """HEADLINE metric: mean IoU over classes present in the ground truth.

    Classes absent from the split's truth are left out, even if predicted.
    """
    tp = np.diag(cm).astype(float)
    present = cm.sum(axis=1) > 0
    denom = cm.sum(axis=0) + cm.sum(axis=1) - tp
    return float(np.mean(tp[present] / denom[present]))


def miou_score(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    return miou(confusion(y_true, y_pred, k))
