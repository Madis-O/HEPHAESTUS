#coarse_to_fine.py  two-stage coarse-to-fine SIMP baseline & pluggable upsampler pipeline
# solves at 2*h coarse resolution first, upsamples onto the fine grid, and finishes with a short polish.

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.structural.simp import OptimizationError, SimpResult, run_simp
from hephaestus.surrogate.grid_ops import upsample_field_trilinear
from hephaestus.surrogate.infer import make_onnx_upsampler, resolve_model_path


@dataclass(frozen=True)
class CoarseToFineReport:
    mode: str
    coarse_grid: str
    fine_grid: str
    coarse_voxel_mm: float
    fine_voxel_mm: float
    coarse_iters: int
    polish_iters: int
    coarse_time_s: float
    upsample_time_s: float
    polish_time_s: float
    total_time_s: float
    coarse_greyness_mnd_pct: float
    surrogate_path: str = ""


def build_coarse_spec(fine_spec: Spec, factor: int = 2) -> Spec:
    """Create a 2x coarsened structural Spec with cleanly divisible element counts."""
    if fine_spec.physics != "structural":
        raise OptimizationError("coarse-to-fine currently supports structural specs only")
    if factor < 2:
        raise ValueError(f"coarsening factor must be >= 2, got {factor}")

    ds = fine_spec.design_space
    bad_dims = [
        f"{name}={n}"
        for name, n in (("nx", ds.nx), ("ny", ds.ny), ("nz", ds.nz))
        if n < 2 * factor or n % factor != 0
    ]
    if bad_dims:
        raise OptimizationError(
            f"coarse-to-fine requires grid counts >= {2 * factor} and divisible by {factor}; got {', '.join(bad_dims)}"
        )

    coarse_ds = dataclasses.replace(
        ds,
        voxel_mm=ds.voxel_mm * factor,
        nx=ds.nx // factor,
        ny=ds.ny // factor,
        nz=ds.nz // factor,
    )
    coarse_opt = dataclasses.replace(fine_spec.optimize, reinforce_max_rounds=0)
    return dataclasses.replace(fine_spec, design_space=coarse_ds, optimize=coarse_opt)


def run_coarse_to_fine_simp(
    spec: Spec,
    polish_iters: int = 15,
    coarse_iters: int | None = None,
    coarse_max_beta: float = 8.0,
    polish_beta: float = 16.0,
    upsampler: Callable[[SimpResult, VoxelGrid, Spec, VoxelGrid], np.ndarray] | None = None,
    mode_name: str = "trilinear",
    save_rho: bool = True,
    surrogate_model: str | Path | None = None,
    precomputed_coarse: tuple[SimpResult, float] | None = None,
    surrogate_provider: str = "cpu",
    surrogate_threads: int | None = None,
) -> tuple[SimpResult, CoarseToFineReport]:
    """Run coarse 2*h SIMP -> upsample (trilinear, ONNX surrogate, or callable) -> fine warm-started polish."""
    if polish_iters < 1:
        raise ValueError(f"polish_iters must be >= 1, got {polish_iters}")
    if coarse_iters is not None and coarse_iters < 1:
        raise ValueError(f"coarse_iters must be >= 1, got {coarse_iters}")

    if upsampler is None and surrogate_model is not None:
        resolved = resolve_model_path(surrogate_model)
        upsampler = make_onnx_upsampler(
            resolved, provider=surrogate_provider, num_threads=surrogate_threads
        )
        if mode_name == "trilinear":
            mode_name = f"onnx:{resolved.stem}"

    t_start = time.perf_counter()
    coarse_spec = build_coarse_spec(spec, factor=2)
    c_ds = coarse_spec.design_space
    f_ds = spec.design_space
    coarse_grid = VoxelGrid(c_ds.nx, c_ds.ny, c_ds.nz, c_ds.voxel_mm)
    fine_grid = VoxelGrid(f_ds.nx, f_ds.ny, f_ds.nz, f_ds.voxel_mm)

    opt = spec.optimize
    beta0 = float(opt.beta_schedule[0])
    p_final = float(opt.penalty_schedule[-1])
    coarse_stages: list[tuple[float, float]] = [(float(p), beta0) for p in opt.penalty_schedule]
    for b in opt.beta_schedule[1:]:
        if float(b) <= coarse_max_beta:
            coarse_stages.append((p_final, float(b)))

    if precomputed_coarse is not None:
        coarse_res, coarse_time_s = precomputed_coarse
    else:
        t_c = time.perf_counter()
        coarse_res = run_simp(
            coarse_spec,
            stages_override=coarse_stages,
            max_iters_override=coarse_iters,
            save_rho=False,
            max_greyness_pct=100.0,
        )
        coarse_time_s = time.perf_counter() - t_c

    t_u = time.perf_counter()
    if upsampler is None:
        rho_fine_0 = upsample_field_trilinear(
            coarse_res.rho_phys,
            (c_ds.nx, c_ds.ny, c_ds.nz),
            (f_ds.nx, f_ds.ny, f_ds.nz),
        )
        surrogate_path = "trilinear"
    else:
        rho_fine_0 = upsampler(coarse_res, coarse_grid, spec, fine_grid)
        surrogate_path = str(getattr(upsampler, "last_path", "")) or mode_name
    upsample_time_s = time.perf_counter() - t_u

    t_p = time.perf_counter()
    fine_res = run_simp(
        spec,
        warm_start_rho=rho_fine_0,
        stages_override=[(p_final, float(polish_beta))],
        max_iters_override=polish_iters,
        save_rho=save_rho,
    )
    polish_time_s = time.perf_counter() - t_p
    total_time_s = coarse_time_s + upsample_time_s + polish_time_s
    fine_res = dataclasses.replace(fine_res, runtime_s=total_time_s)

    report = CoarseToFineReport(
        mode=mode_name,
        coarse_grid=f"{c_ds.nx}x{c_ds.ny}x{c_ds.nz}",
        fine_grid=f"{f_ds.nx}x{f_ds.ny}x{f_ds.nz}",
        coarse_voxel_mm=c_ds.voxel_mm,
        fine_voxel_mm=f_ds.voxel_mm,
        coarse_iters=coarse_res.total_iters,
        polish_iters=fine_res.total_iters,
        coarse_time_s=coarse_time_s,
        upsample_time_s=upsample_time_s,
        polish_time_s=polish_time_s,
        total_time_s=total_time_s,
        coarse_greyness_mnd_pct=coarse_res.greyness_mnd_pct,
        surrogate_path=surrogate_path,
    )
    return fine_res, report
