"""Export the 5 cm voxel tiles of TRAIN and VALIDATION for the deep-learning notebook on Colab.

Usage:
    .venv/bin/python src/export_colab.py

Writes colab_data/<split>/<tile>.npz (git-ignored) and colab_data/meta.json. The
test split is never read. The row order is exactly the order of the processed
files, so a prediction made on Colab can be compared voxel by voxel here.

Fields: xyz float32 (global offset already subtracted), rgb uint8, intensity
float16 (a voxel holds the MEAN of its raw intensities, so it is not an integer),
label uint8 (0..7), block_id uint8.

Plain-language note: `xyz_crc32` is a short fingerprint of the coordinates. The
notebook copies it into its prediction files. src/evaluate_dl.py compares it, so
predictions in the wrong order or from another tile are refused.
"""

from __future__ import annotations

import json
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np

from pointio import PROJECT_ROOT, RESULTS_DIR
from rfcommon import class_names, split_files

OUT_DIR = PROJECT_ROOT / "colab_data"
SPLITS = ("train", "validation")  # never test


def xyz_crc32(xyz: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(xyz, dtype="<f4").tobytes())


def export_tile(src: Path, out: Path) -> dict:
    with np.load(src) as d:
        xyz, rgb, inten = d["xyz"], d["rgb"], d["intensity"]
        label, block = d["label"], d["block_id"]
        if str(d["split"]) not in SPLITS:
            raise RuntimeError(f"{src} is not a train or validation tile")
    arrays = {"xyz": xyz.astype(np.float32), "rgb": np.rint(rgb).astype(np.uint8),
              "intensity": inten.astype(np.float16), "label": label.astype(np.uint8),
              "block_id": block.astype(np.uint8)}
    crc = xyz_crc32(arrays["xyz"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays, xyz_crc32=np.uint32(crc))
    tmp.replace(out)
    with np.load(out) as d:  # read back: same rows, same labels
        if xyz_crc32(d["xyz"]) != crc or not np.array_equal(d["label"], label):
            raise RuntimeError(f"{out} does not match {src}")
    return {"voxels": len(label), "xyz_crc32": crc, "bytes": out.stat().st_size,
            "class_counts": np.bincount(label, minlength=len(class_names())).tolist()}


def main() -> int:
    if shutil.disk_usage(PROJECT_ROOT).free < 3e9:
        raise SystemExit("Less than 3 GB of free disk space. Stopped before writing.")
    meta = {"class_names": class_names(), "voxel_size_m": 0.05, "tiles": {s: {} for s in SPLITS},
            "offset_xyz": json.loads((RESULTS_DIR / "offset.json").read_text())["offset_xyz"]}
    for split in SPLITS:
        for f in split_files(split):
            r = export_tile(f, OUT_DIR / split / f.name)
            meta["tiles"][split][f.stem] = r
            print(f"  {split}/{f.name}: {r['voxels']:,} voxels, {r['bytes'] / 1e6:.0f} MB", flush=True)
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    total = sum(r["bytes"] for s in SPLITS for r in meta["tiles"][s].values())
    print(f"Total {total / 1e6:.0f} MB in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
