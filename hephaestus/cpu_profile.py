#cpu_profile.py  Opt-in machine profile: how many threads heph may use on this box
# `heph profile auto|<pct>` times one MGCG solve at a few thread counts, saves a json, run/batch read it.

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

AUTO_PCT = 80          # leave ~20% for the OS and whatever else is open
FLAT_TOL = 0.05        # more threads that buy < 5% are not worth taking
PROFILE_VERSION = 1


def profile_path() -> Path:
    """~/.hephaestus/cpu_profile.json, or HEPHAESTUS_PROFILE if set (tests use that)."""
    env = os.environ.get("HEPHAESTUS_PROFILE")
    if env:
        return Path(env)
    return Path.home() / ".hephaestus" / "cpu_profile.json"


def logical_cpus() -> int:
    """threads this process may actually run on (respects affinity / container limits where python can see them)."""
    if hasattr(os, "process_cpu_count"):
        n = os.process_cpu_count()
        if n:
            return int(n)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return int(os.cpu_count() or 1)


def budget_for_pct(n_logical: int, pct: float) -> int:
    if not (0 < pct <= 100):
        raise ValueError(f"cpu percentage must be in (0, 100], got {pct}")
    return max(1, int(n_logical * pct / 100.0))


def _thread_counts(budget: int) -> list[int]:
    ts, t = [], 1
    while t < budget:
        ts.append(t)
        t *= 2
    ts.append(budget)
    return ts


def _time_solves(thread_counts: list[int], reps: int = 2) -> dict[int, float]:
    """same small cantilever solve at each thread count, best of reps. fails loud without the C kernel."""
    from hephaestus.core.grid import VoxelGrid
    from hephaestus.modules.structural.fea import fixed_dofs_for_face
    from hephaestus.modules.structural.mgcg import MGCGSolver, _compile_and_load_lib

    lib = _compile_and_load_lib()
    if lib is None or not hasattr(lib, "c3d8_set_threads"):
        raise RuntimeError("C99 MGCG kernel unavailable (no compiler?) - run `heph doctor`, nothing to profile")
    if not lib.c3d8_has_openmp():
        raise RuntimeError("C kernel built without OpenMP - threads won't do anything, profile is pointless")

    grid = VoxelGrid(96, 32, 32, 1.0)  # ~98k elems, ~320k dofs: big enough that threads matter
    mg = MGCGSolver(grid, 0.33, fixed_dofs_for_face(grid, "x_min"))
    mg.prepare(np.ones(grid.n_elem))
    f = np.zeros(grid.n_dof)
    f[3 * grid.face_nodes("x_max") + 2] = -1.0

    times: dict[int, float] = {}
    try:
        for t in thread_counts:
            lib.c3d8_set_threads(int(t))
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                if mg.solve_one(f) is None:
                    raise RuntimeError(f"profile solve did not converge at {t} threads")
                best = min(best, time.perf_counter() - t0)
            times[int(t)] = best
    finally:
        lib.c3d8_set_threads(logical_cpus())
    return times


def make_profile(pct: float | None = None) -> dict[str, Any]:
    """pct None = auto (80%). returns + saves the profile."""
    use_pct = float(AUTO_PCT if pct is None else pct)
    n_logical = logical_cpus()
    budget = budget_for_pct(n_logical, use_pct)

    times = _time_solves(_thread_counts(budget))
    best = min(times.values())
    # per_job_max = fewest threads within FLAT_TOL of the best time. past that one job just burns cores.
    per_job_max = min(t for t, s in times.items() if s <= best * (1.0 + FLAT_TOL))

    prof = {
        "version": PROFILE_VERSION,
        "mode": "auto" if pct is None else "pct",
        "cpu_pct": use_pct,
        "logical_cpus": n_logical,
        "total_threads": budget,
        "per_job_max": per_job_max,
        "solve_s_by_threads": {str(t): round(s, 4) for t, s in times.items()},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    p = profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    prof["path"] = str(p)
    return prof


def load_profile() -> dict[str, Any] | None:
    """None if no profile = old behaviour. broken file screams, doesn't get ignored."""
    p = profile_path()
    if not p.is_file():
        return None
    try:
        prof = json.loads(p.read_text(encoding="utf-8"))
        int(prof["total_threads"]), int(prof["per_job_max"])
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"cpu profile {p} is broken ({exc}); rerun `heph profile auto` or delete it") from exc
    return prof


def clear_profile() -> bool:
    p = profile_path()
    if p.is_file():
        p.unlink()
        return True
    return False
