"""Step 5a: final configuration = +A or +A+C (r = 0.10 m), chosen on VALIDATION.

+A+C = the +A predictions, then the spatial majority smoothing of Step 4b
(each voxel takes the most common predicted label within 0.10 m). Step 4b
only tried smoothing on +A+B. The test split is never read here.

Writes the choice into results/rf_best.json (with "frozen": true) and adds a
section to results/rf_improvements.md.

Usage:
    .venv/bin/python src/select_final.py
"""

from __future__ import annotations

import json
import shutil
import sys

import numpy as np

from improve_rf import smooth_job
from pointio import RESULTS_DIR
from rfcommon import PRED_DIR, class_names, confusion, miou_present, per_class_metrics, split_files
from runinfo import run_isolated

RADIUS = 0.10
MARK = "## Final choice: +A or +A+C"


def plus_a_cm(k: int) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    for f in split_files("validation"):
        with np.load(f) as d, np.load(PRED_DIR / "validation_plusA" / f.name) as p:
            cm += confusion(d["label"], p["pred"], k)
    return cm


def main() -> int:
    names = class_names()
    k = len(names)
    best = json.loads((RESULTS_DIR / "rf_best.json").read_text())
    if best.get("frozen"):
        print(f"Already frozen: {best['configuration']}. Nothing to do.")
        return 0
    if best["configuration"] != "+A":
        raise SystemExit(f"Expected the Step 4b best to be +A, found {best['configuration']}")

    cm_a = plus_a_cm(k)
    sm = run_isolated(smooth_job, ("plusA", (RADIUS,)))
    cm_c = np.array(sm[f"{RADIUS:.2f}"]["cm"])
    m_a, m_c = miou_present(cm_a), miou_present(cm_c)
    pick_c = m_c > m_a
    choice = f"+A+C (r = {RADIUS:.2f} m)" if pick_c else "+A"
    print(f"+A {m_a:.4f}  +A+C {m_c:.4f}  -> {choice}")
    if not pick_c:  # keep only the predictions of the chosen configuration
        shutil.rmtree(PRED_DIR / f"validation_plusA_smooth{RADIUS:.2f}", ignore_errors=True)

    g, r = names.index("Ground"), names.index("Rail")
    reason = (f"Higher validation mIoU over present classes ({max(m_a, m_c):.4f} vs {min(m_a, m_c):.4f}). "
              "Test was not used.")
    best.update({"configuration": choice, "smoothing_radius_m": RADIUS if pick_c else None,
                 "val_mIoU_present": max(m_a, m_c), "val_mIoU_plusA": m_a, "val_mIoU_plusA_C": m_c,
                 "choice_reason": reason, "frozen": True})
    (RESULTS_DIR / "rf_best.json").write_text(json.dumps(best, indent=2) + "\n")

    iou = {n: per_class_metrics(cm, names).set_index("class")["IoU"] for n, cm in (("+A", cm_a), ("+A+C", cm_c))}
    lines = ["| configuration | val mIoU | " + " | ".join(names) + " | Ground→Rail FP |",
             "|---" * (len(names) + 3) + "|"]
    for n, cm in (("+A", cm_a), (f"+A+C (r = {RADIUS:.2f} m)", cm_c)):
        key = "+A" if n == "+A" else "+A+C"
        lines.append(f"| {n} | {miou_present(cm):.4f} | " + " | ".join(f"{iou[key][c]:.4f}" for c in names)
                     + f" | {int(cm[g, r]):,} |")
    md = (RESULTS_DIR / "rf_improvements.md").read_text()
    md = md.split(MARK)[0].rstrip() + "\n\n" + "\n".join([
        MARK, "", "Added by `src/select_final.py`. Smoothing (C) at r = 0.10 m on the +A predictions, "
        "validation only.", "", *lines, "",
        f"**Final configuration (frozen): {choice}.** {reason}", ""])
    (RESULTS_DIR / "rf_improvements.md").write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
