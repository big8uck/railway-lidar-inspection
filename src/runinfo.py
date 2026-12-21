"""Run one job per file in a fresh child process, and measure it.

Why a child process: when a process frees a big numpy array, macOS does not
always give the memory back, so peak memory grows file after file. A new
process per file starts clean, and its own peak memory ("max resident set
size") is exactly the peak for that file.
"""

from __future__ import annotations

import multiprocessing as mp
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes.
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def _measured(fn: Callable[..., dict], args: tuple) -> dict:
    t0 = time.perf_counter()
    out = fn(*args) or {}
    out["seconds"] = time.perf_counter() - t0
    out["peak_mem_mb"] = _peak_rss_mb()
    return out


def run_isolated(fn: Callable[..., dict], args: tuple) -> dict[str, Any]:
    """Run fn(*args) in a new process; return its dict plus seconds and peak_mem_mb.

    fn must be a top-level function (so the child can import it).
    """
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as ex:
        return ex.submit(_measured, fn, args).result()
