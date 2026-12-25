"""Tests of the track measuring code on an artificial track with known gauge, cant and twist.

Run: .venv/bin/python -m unittest discover -s tests -v

No scan data is needed. Each rail is a 72 mm wide head with points on its top and on
its two sides, like a scanned rail, plus 1 mm of random noise. The tests ask: does the code
give back the values that were built in? They do not show how accurate a real scan is.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import geometry as geo  # noqa: E402
from curved_track import measure_sets  # noqa: E402

LENGTH_M, HEAD_M = 40.0, 0.072
GAUGE_TOL_MM, CANT_TOL_MM, TWIST_TOL_MM_M = 2.0, 1.0, 0.3  # fixed before the first run


def make_track(gauge_mm=1435.0, cant_mm=0.0, points_per_m=800, side_share=0.4, noise_mm=1.0, seed=0):
    """Points (s, u, h) in metres. gauge_mm and cant_mm are numbers or functions of the position s."""
    rng = np.random.default_rng(seed)
    n, parts = int(LENGTH_M * points_per_m), []
    for side in (-1, 1):  # left rail, right rail
        s = rng.uniform(0, LENGTH_M, n)
        gauge, cant = (v(s) if callable(v) else np.full(n, v) for v in (gauge_mm, cant_mm))
        across, depth = rng.uniform(0, HEAD_M, n), np.zeros(n)  # across: 0 = inner side of the head
        on_side = rng.random(n) < side_share
        across[on_side] = rng.choice([0.0, HEAD_M], on_side.sum())
        depth[on_side] = rng.uniform(0, 0.03, on_side.sum())
        u, h = side * (gauge / 2000 + across), side * cant / 2000 - depth
        parts.append(np.column_stack([s, u + rng.normal(0, noise_mm / 1000, n), h + rng.normal(0, noise_mm / 1000, n)]))
    return np.vstack(parts)


def measure(p):
    rows, info = geo.measure(p[:, 0], p[:, 1], p[:, 2], 0.0, int(LENGTH_M / geo.SLICE_M))
    df = pd.DataFrame(rows).assign(split="-", tile="artificial", set="true")
    return geo.add_twist(df), info


class KnownTrack(unittest.TestCase):
    def test_gauge(self):
        for gauge in (1425, 1435, 1450):
            with self.subTest(gauge=gauge):
                df, info = measure(make_track(gauge_mm=gauge))
                self.assertEqual(info["tracks"], 1)
                self.assertAlmostEqual(df["gauge_mm"].median(), gauge, delta=GAUGE_TOL_MM)

    def test_cant_and_its_sign(self):
        for cant in (-30, 0, 30):  # positive = right rail higher
            with self.subTest(cant=cant):
                df, _ = measure(make_track(cant_mm=cant))
                self.assertAlmostEqual(df["cant_mm"].median(), cant, delta=CANT_TOL_MM)

    def test_twist(self):
        df, _ = measure(make_track(cant_mm=lambda s: 2.0 * s))  # cant grows by 2 mm in each metre
        self.assertAlmostEqual(df["twist_mm_per_m"].median(), 2.0, delta=TWIST_TOL_MM_M)

    def test_gauge_widening_is_found_at_the_right_place(self):
        df, _ = measure(make_track(gauge_mm=lambda s: 1435.0 + 10 * ((s > 15) & (s < 25))))
        wide = df["chainage_m"].between(15.5, 24.5)
        good = ~df["chainage_m"].between(14.5, 25.5)
        self.assertAlmostEqual(df.loc[wide, "gauge_mm"].median() - df.loc[good, "gauge_mm"].median(), 10, delta=1)

    def test_small_direction_error_does_not_matter(self):
        p, a = make_track(cant_mm=20), np.radians(0.5)
        s, u = p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a), p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a)
        df, _ = measure(np.column_stack([s, u, p[:, 2]]))
        self.assertAlmostEqual(df["gauge_mm"].median(), 1435, delta=GAUGE_TOL_MM)
        self.assertAlmostEqual(df["cant_mm"].median(), 20, delta=CANT_TOL_MM)

    def test_curved_track(self):
        p, radius = make_track(cant_mm=45), 1200.0
        angle = p[:, 0] / radius
        xyz = np.column_stack([(radius - p[:, 1]) * np.sin(angle), radius - (radius - p[:, 1]) * np.cos(angle), p[:, 2]])
        df, info = measure_sets(xyz, {"true": np.ones(len(xyz), bool)}, "artificial")
        self.assertAlmostEqual(info["radius_m"], radius, delta=60)
        self.assertAlmostEqual(df["gauge_mm"].median(), 1435, delta=GAUGE_TOL_MM)
        self.assertAlmostEqual(df["cant_mm"].median(), 45, delta=CANT_TOL_MM)


class BadData(unittest.TestCase):
    def test_wide_rail_head_is_rejected(self):
        """Many stray points on the inner side: no gauge, but the cant is still measured."""
        p, rng = make_track(), np.random.default_rng(1)
        stray = p[p[:, 1] < 0][::5].copy()
        stray[:, 1] = -1.435 / 2 + rng.uniform(0.03, 0.045, len(stray))
        stray[:, 2] = rng.uniform(-0.02, 0, len(stray))
        df, _ = measure(np.vstack([p, stray]))
        self.assertLess(df["gauge_mm"].notna().mean(), 0.05)
        self.assertGreater(df["cant_mm"].notna().mean(), 0.95)

    def test_few_points_give_no_value(self):
        df, _ = measure(make_track(points_per_m=20))  # about 10 points per rail and slice
        self.assertLess(df["gauge_mm"].notna().mean(), 0.05)
        self.assertLess(df["cant_mm"].notna().mean(), 0.05)

    def test_known_limit_no_points_on_the_side_of_the_head(self):
        """If the scanner sees only the top, trimming 5 % of a 72 mm head at each rail reads about 7 mm too wide."""
        df, _ = measure(make_track(side_share=0.0))
        self.assertAlmostEqual(df["gauge_mm"].median() - 1435, 2 * 0.05 * 72, delta=2)


if __name__ == "__main__":
    unittest.main()
