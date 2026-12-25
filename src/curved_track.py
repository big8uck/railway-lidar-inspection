"""Gauge and cant on curved track: straighten the rails, then use geometry.measure unchanged.

geometry.measure expects nearly straight rails (the French tiles). Here a smooth
curve is fitted to the rail points first. Each point then gets two new
coordinates: the distance along the curve (chainage) and the distance at a right
angle to it. In these coordinates parallel curved rails are straight lines.

Plain-language note: the curve is chosen so that the sideways distances pile up in
a few narrow peaks (one for each rail). It is only a ruler. It comes from the
LABELLED rail and is the same for all models, so slice 57 is the same half metre
of track in every comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import geometry as geo

TRACK_BAND_M = 1.5  # half width of the band around the centre of the main track


class Ruler:
    """Curve v = a1 t + a2 t^2 + a3 t^3 (t = position / half length), in the main direction of the rails."""

    def __init__(self, xy: np.ndarray, seed: int = 0):
        self.origin = np.median(xy, axis=0)
        c = xy - self.origin
        _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 200_000)], full_matrices=False)
        d = vt[0] if vt[0][0] >= 0 else -vt[0]
        self.axes = np.array([d, [-d[1], d[0]]])
        p = c @ self.axes.T
        self.mid, self.half = (p[:, 0].max() + p[:, 0].min()) / 2, np.ptp(p[:, 0]) / 2
        p = p[np.random.default_rng(seed).choice(len(p), min(len(p), 8000), replace=False)]
        best = min(((self._cost((a1, a2, 0.0), p, 0.10), a1, a2)
                    for a1 in np.arange(-1.5, 1.51, 0.15) for a2 in np.arange(-3, 3.01, 0.1)))
        self.a = np.array([best[1], best[2], 0.0])
        for width in (0.06, 0.03, 0.02):
            start = np.vstack([self.a, self.a + np.diag([0.1, 0.1, 0.1])])
            self.a = minimize(self._cost, self.a, (p, width), method="Nelder-Mead",
                              options={"initial_simplex": start, "xatol": 1e-4, "fatol": 1e-7}).x

    @staticmethod
    def _curve(a, t):
        return ((a[2] * t + a[1]) * t + a[0]) * t, (3 * a[2] * t + 2 * a[1]) * t + a[0]

    def _project(self, a, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Foot point on the curve (as t) and signed distance at a right angle."""
        x, y = p[:, 0] - self.mid, p[:, 1]
        t = x / self.half
        for _ in range(4):
            f, df = self._curve(a, t)
            slope = df / self.half
            t = t + ((x - t * self.half) + (y - f) * slope) / (1 + slope ** 2) / self.half
        f, df = self._curve(a, t)
        slope = df / self.half
        return t, ((y - f) - slope * (x - t * self.half)) / np.sqrt(1 + slope ** 2)

    def _cost(self, a, p: np.ndarray, width: float) -> float:
        n = self._project(a, p)[1]
        i = (n - n.min()) / width
        lo = np.floor(i).astype(int)
        h = np.bincount(lo, 1 - (i - lo), lo.max() + 2) + np.bincount(lo + 1, i - lo, lo.max() + 2)
        return -float((h ** 2).sum()) / len(p) ** 2

    def __call__(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t, n = self._project(self.a, (xy - self.origin) @ self.axes.T)
        grid = np.linspace(-1.3, 1.3, 5001)
        step = np.hypot(self.half, self._curve(self.a, grid)[1]) * (grid[1] - grid[0])
        return np.interp(t, grid, np.cumsum(step) - np.cumsum(step)[2500]), n

    @property
    def radius_m(self) -> float:
        """Curve radius in the middle of the tile."""
        return float(self.half ** 2 / max(abs(2 * self.a[1]), 1e-9))


def main_track(u: np.ndarray) -> float:
    """Sideways position of the main track: the strongest pair of parallel labelled rails, 1.4-1.6 m apart."""
    step = 0.02
    h = np.convolve(np.histogram(u, np.arange(u.min() - 0.1, u.max() + 0.12, step))[0], np.ones(5), mode="same")
    best = max((float((pair := np.minimum(h[:-g], h[g:])).max()), int(pair.argmax()), g)
               for g in range(round(1.4 / step), round(1.6 / step) + 1) if g < len(h))
    return float(u.min() - 0.1 + step * (best[1] + 0.5 + best[2] / 2))


def measure_sets(xyz: np.ndarray, masks: dict[str, np.ndarray], tile: str) -> tuple[pd.DataFrame, dict]:
    """Slices for each rail set. masks must contain "true" (labelled rail).

    Only the main track is measured. A second track that bends away is not parallel
    to it, and geometry.measure needs parallel rails (this happens in hmls_20).
    """
    ruler = Ruler(xyz[masks["true"], :2])
    s_true, u_true = ruler(xyz[masks["true"], :2])
    centre = main_track(u_true)
    s0 = float(np.floor(s_true.min()))
    n = int(np.ceil((s_true.max() - s0) / geo.SLICE_M))
    in_band = np.abs(u_true - centre) < TRACK_BAND_M
    rows, info, centres = [], {"radius_m": ruler.radius_m, "main_track_share": float(in_band.mean())}, {}
    for name in ["true", *(m for m in masks if m != "true")]:
        s, u = ruler(xyz[masks[name], :2])
        keep = np.abs(u - centre) < TRACK_BAND_M
        if keep.sum() < 1000:  # almost no rail found: no slices for this set
            info[name] = {"rails": 0, "tracks": 0}
            continue
        r, info[name] = geo.measure(s[keep], u[keep], xyz[masks[name], 2][keep], s0, n)
        if name == "true":
            centres = {x["track"]: x["track_u_m"] for x in r}
        for x in r:  # use the track numbers of the labelled rail; drop pairs that are not a labelled track
            near = [k for k, c in centres.items() if abs(c - x["track_u_m"]) < 0.3]
            if near:
                rows.append({"split": "-", "tile": tile, "set": name, **x, "track": near[0]})
    return geo.add_twist(pd.DataFrame(rows)), info


def errors(df: pd.DataFrame, name: str) -> dict:
    """Predicted minus labelled rail, on slices that are valid in both. Shares are of all labelled slices."""
    d = df.set_index(["tile", "track", "slice"])
    p, t = d[d["set"] == name], d[d["set"] == "true"]
    out = {}
    for q in ("gauge", "cant"):
        a, b = p[f"{q}_mm"].astype(float), t[f"{q}_mm"].astype(float)
        e = (a - b).dropna()
        out |= {f"{q} n": len(e), f"{q} bias": float(e.mean()), f"{q} RMSE": float(np.sqrt((e ** 2).mean())),
                f"{q} valid %": 100 * a.count() / max(len(t), 1), f"{q} valid % labels": 100 * b.count() / max(len(t), 1),
                f"{q} median labels": float(b.median())}
    return out
