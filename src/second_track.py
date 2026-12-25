"""Why do the models miss the short second track in hmls_20? A feature-swap test.

Usage: .venv/bin/python src/second_track.py    (then src/cross_country.py --step report)

For each group of features, the values of the missed (short) track are replaced by
values of the found (long) track, and the unchanged model predicts again. If the
recall rises a lot, this group explains the misses. The reverse swap (long track
gets values of the short track) must then lower the recall. Values of one group
always come from the same donor voxel, so they fit together. No smoothing here,
because swapped voxels have no neighbourhood. Diagnosis only: nothing is tuned.
"""

from __future__ import annotations

import numpy as np

import rfcommon
from cross_country import EXTRA, MODELS, OUT, load_model, store
from curved_track import TRACK_BAND_M, Ruler, main_track
from improve_rf import split_matrix
from rfcommon import class_names
from runinfo import run_isolated
from train_rf import predict_file

TILE = "hmls_20"
GROUPS = {"height": ("height", "z_"), "intensity": ("intensity",), "colour": ("red", "green", "blue"),
          "neighbour counts": ("n_neighbours", "count_ratio", "ratio"),
          "shape": ("linearity", "planarity", "sphericity", "verticality", "track_align")}


def split_tracks(xyz: np.ndarray) -> np.ndarray:
    """True for the rail voxels of the long track."""
    s, u = Ruler(xyz[:, :2])(xyz[:, :2])
    band = np.abs(u - main_track(u)) < TRACK_BAND_M
    return band if np.ptp(s[band]) > np.ptp(s[~band]) else ~band


def swap_job(model: str) -> dict:
    rfcommon.EXTRA_DIR = EXTRA
    npz, rail_id = OUT / "hmls" / f"{TILE}.npz", class_names().index("Rail")
    with np.load(npz) as d:
        rail = d["label"] == rail_id
        long = split_tracks(d["xyz"][rail].astype(np.float64))
    b = load_model(model)
    X, _, names = split_matrix(npz, b["config"])
    X = X[rail]
    if names != b["features"]:
        raise RuntimeError("feature mismatch")
    cols = {g: [i for i, n in enumerate(names) if n.startswith(p)] for g, p in GROUPS.items()}
    if sorted(sum(cols.values(), [])) != list(range(len(names))):
        raise RuntimeError(f"feature groups do not cover {names}")
    rng, out = np.random.default_rng(0), {}
    for side, me, donor in (("short", ~long, long), ("long", long, ~long)):
        A = X[me]
        D = X[donor][rng.integers(0, donor.sum(), len(A))]
        recall = lambda M: 100 * float((predict_file(b["model"], M) == rail_id).mean())
        out[side] = {"unchanged": recall(A)}
        for g, c in cols.items():
            M = A.copy()
            M[:, c] = D[:, c]
            out[side][g] = recall(M)
    return {"recall": out, "groups": {g: [names[i] for i in c] for g, c in cols.items()}}


if __name__ == "__main__":
    r = {m: run_isolated(swap_job, (m,)) for m in MODELS}
    store("second_track", r)
    for m in MODELS:
        print(m, {k: {g: round(v, 1) for g, v in x.items()} for k, x in r[m]["recall"].items()})
    print(r["ratios"]["groups"])
