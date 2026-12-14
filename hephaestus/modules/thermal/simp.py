#simp.py  3D steady-state thermal conduction topology optimization (OC + SIMP)
# grows branching conductive trees from heat loads to cold sinks with AM 45-deg overhang & symmetry support.

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.ndimage import label

from hephaestus.core.am_filter import am_overhang_adjoint, am_overhang_filter, audit_overhang_45deg
from hephaestus.core.filter import (
    DensityFilter,
    discreteness_mnd,
    heaviside_project,
    symmetrize_field,
)
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.thermal.fea import ThermalFEASolver, build_heat_vector


class ThermalOptimizationError(RuntimeError):
    """raised when thermal passive masks conflict, heat path disconnects, or field stays grey."""


@dataclass(frozen=True)
class ThermalSimpResult:
    rho_phys: np.ndarray
    initial_compliance: float
    final_compliance: float
    initial_max_temp_c: float
    final_max_temp_c: float
    sink_temp_c: float
    total_power_w: float
    thermal_resistance_k_per_w: float
    volume_fraction: float
    greyness_mnd_pct: float
    conductance_efficiency: float
    n_components: int
    pruned_dust_voxels: int
    unsupported_overhangs: int | None
    total_iters: int
    runtime_s: float
    r_min_mm: float


def _build_thermal_masks(
    grid: VoxelGrid, spec: Spec
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """return (passive_solid, passive_void, sink_elems, heat_elems)."""
    sink_elems = grid.boundary_elements(spec.boundary)

    heat_elem_list: list[np.ndarray] = []
    for hl in spec.heat_loads:
        if hl.kind == "surface":
            assert hl.face is not None
            nodes, _ = grid.region_nodes_and_weights(hl.face, hl.region, hl.box_min_mm, hl.box_max_mm)
            face_elems = grid.face_elements(hl.face)
            hits = np.isin(grid.elem_nodes[face_elems], nodes).sum(axis=1)
            sel = face_elems[hits >= 4]
            if len(sel) == 0:
                sel = face_elems[hits >= 1]
            heat_elem_list.append(sel)
    heat_elems = (
        np.unique(np.concatenate(heat_elem_list))
        if heat_elem_list
        else np.empty(0, dtype=np.int64)
    )

    passive_solid = np.zeros(grid.n_elem, dtype=bool)
    passive_solid[sink_elems] = True
    passive_solid[heat_elems] = True
    for prim in spec.keep_in:
        passive_solid |= grid.region_elements(prim)

    passive_void = np.zeros(grid.n_elem, dtype=bool)
    if spec.design_space.stl_envelope is not None:
        passive_void |= ~grid.envelope_elements(spec.design_space.stl_envelope)
    for prim in spec.keep_out:
        passive_void |= grid.region_elements(prim)

    overlap = passive_solid & passive_void
    if np.any(overlap):
        raise ThermalOptimizationError(
            f"{int(np.sum(overlap))} voxels marked both keep_in/sink/heat and keep_out/outside envelope"
        )
    return passive_solid, passive_void, sink_elems, heat_elems


def _project_field(
    dens_filter: DensityFilter,
    grid: VoxelGrid,
    rho: np.ndarray,
    beta: float,
    eta: float,
    passive_void: np.ndarray,
    am_overhang_axis: str | None,
) -> tuple[np.ndarray, np.ndarray, object | None]:
    rho_tilde = dens_filter.apply(rho)
    rho_proj, dproj = heaviside_project(rho_tilde, beta, eta)
    oh_cache = None
    if am_overhang_axis is not None:
        rho_phys, oh_cache = am_overhang_filter(rho_proj, grid, am_overhang_axis)
    else:
        rho_phys = rho_proj
    if np.any(passive_void):
        rho_phys[passive_void] = 0.0
    return rho_phys, dproj, oh_cache


def _pullback(
    dens_filter: DensityFilter,
    grid: VoxelGrid,
    dproj: np.ndarray,
    oh_cache: object | None,
    df_dxi: np.ndarray,
    passive_void: np.ndarray,
    symmetry: tuple[str, ...],
) -> np.ndarray:
    vec = df_dxi.copy()
    if np.any(passive_void):
        vec[passive_void] = 0.0
    if oh_cache is not None:
        vec = am_overhang_adjoint(vec, oh_cache)  # type: ignore[arg-type]
    return symmetrize_field(dens_filter.chain_rule(dproj, vec), grid, symmetry)


def _check_thermal_connectivity(
    rho_phys: np.ndarray,
    grid: VoxelGrid,
    sink_elems: np.ndarray,
    heat_elems: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    solid = rho_phys >= 0.5
    solid_3d = np.reshape(solid, (grid.nx, grid.ny, grid.nz), order="F")
    labeled_3d, n_comp = label(solid_3d)
    labeled = labeled_3d.reshape(-1, order="F")

    sink_labels = {int(lbl) for lbl in labeled[sink_elems] if lbl > 0}
    if not sink_labels:
        raise ThermalOptimizationError("zero solid voxels touch the Dirichlet thermal sink")

    if len(heat_elems) > 0:
        heat_labels = {int(lbl) for lbl in labeled[heat_elems]}
        if 0 in heat_labels or not heat_labels.issubset(sink_labels):
            raise ThermalOptimizationError(
                "heated surface region is disconnected from thermal sink in solid topology"
            )

    detached = (labeled > 0) & (~np.isin(labeled, list(sink_labels)))
    n_detached = int(np.sum(detached))
    n_solid = int(np.sum(solid))
    detached_frac = n_detached / max(n_solid, 1)
    if detached_frac >= 0.02:
        raise ThermalOptimizationError(
            f"{n_detached} solid voxels ({detached_frac * 100:.2f}%) disconnected from thermal sink"
        )

    if n_detached > 0:
        rho_phys = rho_phys.copy()
        rho_phys[detached] = 0.0
    return rho_phys, int(n_comp), n_detached


def run_thermal_simp(spec: Spec, eta: float = 0.5) -> ThermalSimpResult:
    """run ramped 3D SIMP thermal compliance minimization."""
    t0 = time.perf_counter()
    if spec.physics != "thermal":
        raise ValueError(f"run_thermal_simp requires thermal spec, got {spec.physics!r}")
    if spec.material.k_w_per_m_k is None:
        raise ThermalOptimizationError("material.k_w_per_m_k must be set for thermal optimization")

    ds = spec.design_space
    opt = spec.optimize
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    fea = ThermalFEASolver(grid)
    sink_nodes = grid.boundary_nodes(spec.boundary)
    sink_temp = spec.boundary.sink_temp_c

    dens_filter = DensityFilter(grid, opt.min_thickness_mm)
    passive_solid, passive_void, sink_elems, heat_elems = _build_thermal_masks(grid, spec)
    passive_vf = float(np.mean(passive_solid))
    void_vf = float(np.mean(passive_void))
    if passive_vf >= opt.volume_fraction:
        raise ThermalOptimizationError(
            f"passive solid voxels use {passive_vf:.3f} >= target volume_fraction {opt.volume_fraction:.3f}"
        )
    if 1.0 - void_vf <= opt.volume_fraction:
        raise ThermalOptimizationError(
            f"keep_out voids leave only {1.0 - void_vf:.3f} <= target volume_fraction {opt.volume_fraction:.3f}"
        )

    q_vec = build_heat_vector(grid, spec.heat_loads, passive_void=passive_void)
    total_power = float(sum(hl.power_w for hl in spec.heat_loads))

    k0 = spec.material.k_w_per_m_k / 1000.0
    k_min = opt.k_min_ratio * k0

    k_full = np.where(passive_void, k_min, k0)
    full_res = fea.solve(k_full, q_vec, sink_nodes, sink_temp_c=sink_temp, solver="auto", rtol=1e-7)
    initial_comp = full_res.thermal_compliance
    initial_max_t = full_res.max_temp_c

    rho = np.full(grid.n_elem, opt.volume_fraction, dtype=np.float64)
    rho[passive_solid] = 1.0
    rho[passive_void] = 0.0
    rho = symmetrize_field(rho, grid, opt.symmetry)
    rho[passive_solid] = 1.0
    rho[passive_void] = 0.0

    beta0 = opt.beta_schedule[0]
    p_final = opt.penalty_schedule[-1]
    stages: list[tuple[float, float]] = [(float(p), float(beta0)) for p in opt.penalty_schedule]
    for b in opt.beta_schedule[1:]:
        stages.append((float(p_final), float(b)))

    dv_drho_phys = np.full(grid.n_elem, 1.0 / grid.n_elem, dtype=np.float64)
    dv_drho_phys[passive_void] = 0.0
    total_iters = 0

    for p, beta in stages:
        eff_move = min(opt.move_limit, 0.2 / max(1.0, float(np.sqrt(beta / 4.0))))
        damping = 0.5 if beta < 8.0 else 0.35
        c_prev: float | None = None

        for stage_it in range(1, opt.max_iters_per_stage + 1):
            total_iters += 1
            rho_phys, dproj, oh_cache = _project_field(
                dens_filter, grid, rho, beta, eta, passive_void, opt.am_overhang_axis
            )
            k_elem = k_min + (rho_phys**p) * (k0 - k_min)
            res = fea.solve(k_elem, q_vec, sink_nodes, sink_temp_c=sink_temp, solver="auto", rtol=1e-6)
            c = res.thermal_compliance

            dc_dxi = -p * (rho_phys ** (p - 1.0)) * (k0 - k_min) * res.elem_ce
            dc_drho = _pullback(dens_filter, grid, dproj, oh_cache, dc_dxi, passive_void, opt.symmetry)
            dv_drho = _pullback(dens_filter, grid, dproj, oh_cache, dv_drho_phys, passive_void, opt.symmetry)

            lo_box = np.maximum(0.0, rho - eff_move)
            hi_box = np.minimum(1.0, rho + eff_move)
            dv_safe = np.maximum(dv_drho, 1e-30)
            neg_dc = np.maximum(-dc_drho, 0.0)

            lam_lo = 0.0
            lam_hi = 1e6
            for _ in range(20):
                b_hi = np.maximum(neg_dc / (lam_hi * dv_safe), 1e-12)
                cand = np.clip(rho * (b_hi**damping), lo_box, hi_box)
                cand = symmetrize_field(cand, grid, opt.symmetry)
                cand[passive_solid] = 1.0
                cand[passive_void] = 0.0
                phys, _, _ = _project_field(
                    dens_filter, grid, cand, beta, eta, passive_void, opt.am_overhang_axis
                )
                if float(np.mean(phys)) <= opt.volume_fraction:
                    break
                lam_hi *= 10.0

            rho_next = rho
            for _ in range(45):
                lam_mid = 0.5 * (lam_lo + lam_hi)
                b_mid = np.maximum(neg_dc / (max(lam_mid, 1e-30) * dv_safe), 1e-12)
                cand = np.clip(rho * (b_mid**damping), lo_box, hi_box)
                cand = symmetrize_field(cand, grid, opt.symmetry)
                cand[passive_solid] = 1.0
                cand[passive_void] = 0.0
                phys, _, _ = _project_field(
                    dens_filter, grid, cand, beta, eta, passive_void, opt.am_overhang_axis
                )
                if float(np.mean(phys)) > opt.volume_fraction:
                    lam_lo = lam_mid
                else:
                    lam_hi = lam_mid
                rho_next = cand
                if (lam_hi - lam_lo) / max(lam_hi + lam_lo, 1e-12) < 1e-7:
                    break

            last_change = float(np.max(np.abs(rho_next - rho)))
            rho = rho_next
            rel_c = abs(c - c_prev) / max(abs(c), 1e-30) if c_prev is not None else 1.0
            c_prev = c
            if (stage_it >= 6 and last_change < opt.tol) or (
                stage_it >= 10 and rel_c < 2e-4 and last_change < 0.04
            ):
                break

    p_end = float(opt.penalty_schedule[-1])
    beta_end = float(opt.beta_schedule[-1])
    rho_phys, _, _ = _project_field(
        dens_filter, grid, rho, beta_end, eta, passive_void, opt.am_overhang_axis
    )
    rho_phys, n_comp, pruned_dust = _check_thermal_connectivity(
        rho_phys, grid, sink_elems, heat_elems
    )

    unsupported_oh: int | None = None
    if opt.am_overhang_axis is not None:
        unsupported_oh, _ = audit_overhang_45deg(rho_phys, grid, opt.am_overhang_axis)
        if unsupported_oh > 0:
            raise ThermalOptimizationError(
                f"thermal AM 45-deg overhang audit failed: {unsupported_oh} unsupported voxels on {opt.am_overhang_axis}"
            )

    k_final = k_min + (rho_phys**p_end) * (k0 - k_min)
    final_res = fea.solve(k_final, q_vec, sink_nodes, sink_temp_c=sink_temp, solver="auto", rtol=1e-7)
    final_comp = final_res.thermal_compliance

    vf_actual = float(np.mean(rho_phys))
    m_nd = discreteness_mnd(rho_phys)
    if abs(vf_actual - opt.volume_fraction) > 0.02:
        raise ThermalOptimizationError(
            f"thermal volume fraction drifted: got {vf_actual:.4f}, target {opt.volume_fraction:.4f}"
        )
    if m_nd > 5.0:
        raise ThermalOptimizationError(
            f"thermal design stayed grey (M_nd = {m_nd:.2f}% > 5.0%) — bump beta_schedule"
        )

    r_th = final_res.delta_t_c / total_power
    cond_eff = (initial_comp / final_comp) / vf_actual

    return ThermalSimpResult(
        rho_phys=rho_phys,
        initial_compliance=initial_comp,
        final_compliance=final_comp,
        initial_max_temp_c=initial_max_t,
        final_max_temp_c=final_res.max_temp_c,
        sink_temp_c=sink_temp,
        total_power_w=total_power,
        thermal_resistance_k_per_w=r_th,
        volume_fraction=vf_actual,
        greyness_mnd_pct=m_nd,
        conductance_efficiency=cond_eff,
        n_components=n_comp,
        pruned_dust_voxels=pruned_dust,
        unsupported_overhangs=unsupported_oh,
        total_iters=total_iters,
        runtime_s=time.perf_counter() - t0,
        r_min_mm=dens_filter.r_min_mm,
    )
