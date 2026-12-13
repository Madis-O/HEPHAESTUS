#simp.py  3D SIMP topology optimiser with continuation + OC (MMA seam ready)
# handles independent multi-load cases, keep-in/keep-out regions, and 6-connected solid checks.

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.ndimage import label

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.structural.am_filter import (
    OverhangCache,
    am_overhang_adjoint,
    am_overhang_filter,
    audit_overhang_45deg,
)
from hephaestus.modules.structural.element import compute_gauss_stresses
from hephaestus.modules.structural.fea import (
    FEASolver,
    PreconditionerCache,
    build_load_vectors,
    fixed_dofs_for_face,
)
from hephaestus.modules.structural.filter import DensityFilter, heaviside_project


class OptimizationError(RuntimeError):
    """raised when passive constraints conflict, load disconnects, or the design stays grey."""


@dataclass(frozen=True)
class SimpResult:
    rho_phys: np.ndarray
    initial_compliance: float
    final_compliance: float
    volume_fraction: float
    greyness_mnd_pct: float
    tip_disp_mm: float
    max_solid_vm_mpa: float
    safety_factor: float
    stiffness_efficiency: float
    n_components: int
    pruned_dust_voxels: int
    unsupported_overhangs: int | None
    total_iters: int
    runtime_s: float
    r_min_mm: float


def _symmetrize(arr_flat: np.ndarray, grid: VoxelGrid, axes: tuple[str, ...]) -> np.ndarray:
    if not axes:
        return arr_flat
    arr = np.reshape(arr_flat, (grid.nx, grid.ny, grid.nz), order="F").copy()
    ax_idx = {"x": 0, "y": 1, "z": 2}
    for ax in axes:
        i = ax_idx[ax]
        arr = 0.5 * (arr + np.flip(arr, axis=i))
    return np.ascontiguousarray(arr.reshape(-1, order="F"))


def _project_field(
    dens_filter: DensityFilter,
    grid: VoxelGrid,
    rho: np.ndarray,
    beta: float,
    eta: float,
    passive_void: np.ndarray,
    am_overhang_axis: str | None = None,
) -> tuple[np.ndarray, np.ndarray, OverhangCache | None]:
    rho_tilde = dens_filter.apply(rho)
    rho_proj, dproj = heaviside_project(rho_tilde, beta, eta)
    oh_cache: OverhangCache | None = None
    if am_overhang_axis is not None:
        rho_phys, oh_cache = am_overhang_filter(rho_proj, grid, am_overhang_axis)
    else:
        rho_phys = rho_proj
    if np.any(passive_void):
        rho_phys[passive_void] = 0.0
    return rho_phys, dproj, oh_cache


class OCOptimizer:
    """Optimality Criteria updater (drop-in seam so MMA can replace it for multi-constraint later)."""

    def step(
        self,
        rho: np.ndarray,
        dc_drho: np.ndarray,
        dv_drho: np.ndarray,
        dens_filter: DensityFilter,
        grid: VoxelGrid,
        beta: float,
        eta: float,
        vol_frac: float,
        passive_solid: np.ndarray,
        passive_void: np.ndarray,
        move_limit: float,
        damping: float,
        symmetry: tuple[str, ...] = (),
        am_overhang_axis: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        lo_box = np.maximum(0.0, rho - move_limit)
        hi_box = np.minimum(1.0, rho + move_limit)
        dv_safe = np.maximum(dv_drho, 1e-30)
        neg_dc = np.maximum(-dc_drho, 0.0)

        lam_lo = 0.0
        lam_hi = 1e6
        phys = rho
        for _ in range(20):
            b_hi = np.maximum(neg_dc / (lam_hi * dv_safe), 1e-12)
            cand = np.clip(rho * (b_hi**damping), lo_box, hi_box)
            cand = _symmetrize(cand, grid, symmetry)
            cand[passive_solid] = 1.0
            cand[passive_void] = 0.0
            phys, _, _ = _project_field(
                dens_filter, grid, cand, beta, eta, passive_void, am_overhang_axis
            )
            if float(np.mean(phys)) <= vol_frac:
                break
            lam_hi *= 10.0

        rho_new = rho
        phys_new = phys
        for _ in range(45):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            b_mid = np.maximum(neg_dc / (max(lam_mid, 1e-30) * dv_safe), 1e-12)
            cand = np.clip(rho * (b_mid**damping), lo_box, hi_box)
            cand = _symmetrize(cand, grid, symmetry)
            cand[passive_solid] = 1.0
            cand[passive_void] = 0.0
            phys, _, _ = _project_field(
                dens_filter, grid, cand, beta, eta, passive_void, am_overhang_axis
            )
            if float(np.mean(phys)) > vol_frac:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
            rho_new = cand
            phys_new = phys
            if (lam_hi - lam_lo) / max(lam_hi + lam_lo, 1e-12) < 1e-7:
                break

        return rho_new, phys_new


def _build_passive_masks(
    grid: VoxelGrid, spec: Spec
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """return (passive_solid, passive_void, clamp_elems, load_elems)."""
    clamp_elems = grid.face_elements(spec.boundary.fixed_face)

    load_nodes: set[int] = set()
    for lc in spec.loads:
        nodes, _ = grid.region_nodes_and_weights(lc.face, lc.region)
        load_nodes.update(int(n) for n in nodes)
    load_elems = np.flatnonzero(np.isin(grid.elem_nodes, list(load_nodes)).any(axis=1))

    passive_solid = np.zeros(grid.n_elem, dtype=bool)
    passive_solid[clamp_elems] = True
    passive_solid[load_elems] = True
    for prim in spec.keep_in:
        passive_solid |= grid.region_elements(prim)

    passive_void = np.zeros(grid.n_elem, dtype=bool)
    for prim in spec.keep_out:
        passive_void |= grid.region_elements(prim)

    overlap = passive_solid & passive_void
    if np.any(overlap):
        raise OptimizationError(
            f"{int(np.sum(overlap))} voxels are marked both keep_in/support and keep_out"
        )

    return passive_solid, passive_void, clamp_elems, load_elems


def discreteness_mnd(rho_phys: np.ndarray) -> float:
    """Sigmund's greyness metric M_nd (%): 0.0% = pure solid/void, 100% = all 0.5 grey."""
    return float(100.0 * np.mean(4.0 * rho_phys * (1.0 - rho_phys)))


def _check_connectivity_and_prune(
    rho_phys: np.ndarray,
    grid: VoxelGrid,
    clamp_elems: np.ndarray,
    load_elems: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """verify load path reaches the clamp in 6-connected solid voxels; prune tiny dust."""
    solid = rho_phys >= 0.5
    solid_3d = np.reshape(solid, (grid.nx, grid.ny, grid.nz), order="F")
    labeled_3d, n_comp = label(solid_3d)
    labeled = labeled_3d.reshape(-1, order="F")

    clamp_labels = {int(lbl) for lbl in labeled[clamp_elems] if lbl > 0}
    if not clamp_labels:
        raise OptimizationError("zero solid voxels on clamped face — structure detached")

    load_labels = {int(lbl) for lbl in labeled[load_elems]}
    if 0 in load_labels or not load_labels.issubset(clamp_labels):
        raise OptimizationError(
            "load application region is disconnected from clamped face in solid topology"
        )

    detached = (labeled > 0) & (~np.isin(labeled, list(clamp_labels)))
    n_detached = int(np.sum(detached))
    n_solid = int(np.sum(solid))
    detached_frac = n_detached / max(n_solid, 1)
    if detached_frac >= 0.005:
        raise OptimizationError(
            f"{n_detached} solid voxels ({detached_frac * 100:.2f}%) disconnected from main load path"
        )

    if n_detached > 0:
        rho_phys = rho_phys.copy()
        rho_phys[detached] = 0.0
    return rho_phys, int(n_comp), n_detached


def run_simp(
    spec: Spec,
    optimizer: OCOptimizer | None = None,
    eta: float = 0.5,
) -> SimpResult:
    """run ramped 3D SIMP topology optimisation with independent multi-load cases."""
    t0 = time.perf_counter()
    ds = spec.design_space
    opt_cfg = spec.optimize
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    fea = FEASolver(grid, spec.material.nu)
    fixed_dofs = fixed_dofs_for_face(grid, spec.boundary.fixed_face)

    load_pairs = build_load_vectors(grid, spec.loads)
    load_vectors = [fk for _, fk in load_pairs]
    load_weights = [lc.weight for lc in spec.loads]

    dens_filter = DensityFilter(grid, opt_cfg.min_thickness_mm)
    passive_solid, passive_void, clamp_elems, load_elems = _build_passive_masks(grid, spec)
    passive_vf = float(np.mean(passive_solid))
    void_vf = float(np.mean(passive_void))
    if passive_vf >= opt_cfg.volume_fraction:
        raise OptimizationError(
            f"passive solid voxels use {passive_vf:.3f} >= target volume_fraction "
            f"{opt_cfg.volume_fraction:.3f}"
        )
    if 1.0 - void_vf <= opt_cfg.volume_fraction:
        raise OptimizationError(
            f"keep_out voids leave only {1.0 - void_vf:.3f} <= target volume_fraction "
            f"{opt_cfg.volume_fraction:.3f}"
        )

    E0 = spec.material.E_mpa
    E_min = 1e-9 * E0

    # baseline compliance of the full design domain (respecting keep_out voids)
    E_full = np.where(passive_void, E_min, E0)
    full_results = fea.solve_many(E_full, load_vectors, fixed_dofs, solver="auto")
    initial_compliance = float(sum(w * r.compliance for w, r in zip(load_weights, full_results)))

    rho = np.full(grid.n_elem, opt_cfg.volume_fraction, dtype=np.float64)
    rho[passive_solid] = 1.0
    rho[passive_void] = 0.0

    beta0 = opt_cfg.beta_schedule[0]
    p_final = opt_cfg.penalty_schedule[-1]
    stages: list[tuple[float, float]] = [(float(p), float(beta0)) for p in opt_cfg.penalty_schedule]
    for b in opt_cfg.beta_schedule[1:]:
        stages.append((float(p_final), float(b)))

    oc = OCOptimizer() if optimizer is None else optimizer
    precond_cache = PreconditionerCache()
    u_prev_list: list[np.ndarray] | None = None
    total_iters = 0
    dv_drho_phys = np.full(grid.n_elem, 1.0 / grid.n_elem, dtype=np.float64)
    dv_drho_phys[passive_void] = 0.0

    for p, beta in stages:
        eff_move = min(opt_cfg.move_limit, 0.2 / max(1.0, float(np.sqrt(beta / 4.0))))
        damping = 0.5 if beta < 8.0 else 0.35
        precond_cache.reset()
        c_prev: float | None = None
        last_change = 1.0

        for stage_it in range(1, opt_cfg.max_iters_per_stage + 1):
            total_iters += 1
            rho_phys, dproj, oh_cache = _project_field(
                dens_filter, grid, rho, beta, eta, passive_void, opt_cfg.am_overhang_axis
            )

            E_elem = E_min + (rho_phys**p) * (E0 - E_min)
            if last_change >= 0.04:
                precond_cache.reset()

            results = fea.solve_many(
                E_elem=E_elem,
                load_vectors=load_vectors,
                fixed_dofs=fixed_dofs,
                solver="auto",
                u0_list=u_prev_list,
                rtol=1e-6,
                precond_cache=precond_cache,
            )
            u_prev_list = [r.u for r in results]

            c = float(sum(w * r.compliance for w, r in zip(load_weights, results)))
            weighted_ce = np.zeros(grid.n_elem, dtype=np.float64)
            for w, r in zip(load_weights, results):
                weighted_ce += w * r.elem_ce

            dc_dxi = -p * (rho_phys ** (p - 1.0)) * (E0 - E_min) * weighted_ce
            dv_dxi = dv_drho_phys.copy()
            if np.any(passive_void):
                dc_dxi[passive_void] = 0.0
                dv_dxi[passive_void] = 0.0

            if oh_cache is not None:
                dc_dproj = am_overhang_adjoint(dc_dxi, oh_cache)
                dv_dproj = am_overhang_adjoint(dv_dxi, oh_cache)
            else:
                dc_dproj = dc_dxi
                dv_dproj = dv_dxi

            dc_drho = _symmetrize(dens_filter.chain_rule(dproj, dc_dproj), grid, opt_cfg.symmetry)
            dv_drho = _symmetrize(dens_filter.chain_rule(dproj, dv_dproj), grid, opt_cfg.symmetry)

            rho_next, rho_phys = oc.step(
                rho=rho,
                dc_drho=dc_drho,
                dv_drho=dv_drho,
                dens_filter=dens_filter,
                grid=grid,
                beta=beta,
                eta=eta,
                vol_frac=opt_cfg.volume_fraction,
                passive_solid=passive_solid,
                passive_void=passive_void,
                move_limit=eff_move,
                damping=damping,
                symmetry=opt_cfg.symmetry,
                am_overhang_axis=opt_cfg.am_overhang_axis,
            )

            last_change = float(np.max(np.abs(rho_next - rho)))
            rho = rho_next

            rel_c_change = abs(c - c_prev) / max(c, 1e-30) if c_prev is not None else 1.0
            c_prev = c
            if (stage_it >= 6 and last_change < opt_cfg.tol) or (
                stage_it >= 10 and rel_c_change < 2e-4 and last_change < 0.04
            ):
                break

    p_end = float(opt_cfg.penalty_schedule[-1])
    beta_end = float(opt_cfg.beta_schedule[-1])
    rho_phys, _, _ = _project_field(
        dens_filter, grid, rho, beta_end, eta, passive_void, opt_cfg.am_overhang_axis
    )
    rho_phys, n_comp, pruned_dust = _check_connectivity_and_prune(
        rho_phys, grid, clamp_elems, load_elems
    )

    unsupported_oh: int | None = None
    if opt_cfg.am_overhang_axis is not None:
        unsupported_oh, _ = audit_overhang_45deg(rho_phys, grid, opt_cfg.am_overhang_axis)
        if unsupported_oh > 0:
            raise OptimizationError(
                f"AM 45-deg overhang audit failed: {unsupported_oh} unsupported voxels on {opt_cfg.am_overhang_axis}"
            )

    E_final = E_min + (rho_phys**p_end) * (E0 - E_min)
    final_results = fea.solve_many(
        E_final, load_vectors, fixed_dofs, solver="auto", u0_list=u_prev_list, rtol=1e-7
    )
    final_compliance = float(sum(w * r.compliance for w, r in zip(load_weights, final_results)))

    vf_actual = float(np.mean(rho_phys))
    m_nd = discreteness_mnd(rho_phys)

    if abs(vf_actual - opt_cfg.volume_fraction) > 0.02:
        raise OptimizationError(
            f"volume fraction drifted: got {vf_actual:.4f}, target {opt_cfg.volume_fraction:.4f}"
        )
    if m_nd > 5.0:
        raise OptimizationError(
            f"design stayed grey (M_nd = {m_nd:.2f}% > 5.0%) — bump beta_schedule or max_iters"
        )

    # worst-case tip displacement (along each load's primary axis) and worst-case solid vM
    worst_disp_abs = 0.0
    worst_disp_signed = 0.0
    max_solid_vm = 0.0
    solid_mask = rho_phys >= 0.5

    for (lc, _), res in zip(load_pairs, final_results):
        tip_nodes = grid.face_nodes(lc.face)
        axis = int(np.argmax(np.abs(lc.force_n)))
        disp = float(np.mean(res.u[3 * tip_nodes + axis]))
        if abs(disp) >= worst_disp_abs:
            worst_disp_abs = abs(disp)
            worst_disp_signed = disp

        _, _, gp_vm = compute_gauss_stresses(grid, res.u, E_final, spec.material.nu)
        if np.any(solid_mask):
            max_solid_vm = max(max_solid_vm, float(np.max(gp_vm[solid_mask])))

    sf = spec.material.yield_mpa / max_solid_vm if max_solid_vm > 0.0 else float("inf")
    eff = (initial_compliance / final_compliance) / vf_actual

    return SimpResult(
        rho_phys=rho_phys,
        initial_compliance=initial_compliance,
        final_compliance=final_compliance,
        volume_fraction=vf_actual,
        greyness_mnd_pct=m_nd,
        tip_disp_mm=worst_disp_signed,
        max_solid_vm_mpa=max_solid_vm,
        safety_factor=sf,
        stiffness_efficiency=eff,
        n_components=n_comp,
        pruned_dust_voxels=pruned_dust,
        unsupported_overhangs=unsupported_oh,
        total_iters=total_iters,
        runtime_s=time.perf_counter() - t0,
        r_min_mm=dens_filter.r_min_mm,
    )
