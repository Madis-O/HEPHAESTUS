#simp.py  3D SIMP topology optimiser with continuation + OC (MMA seam ready)
# ramps penalty p and projection beta so designs converge solid-or-gone without grey fuzz.

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.structural.element import compute_gauss_stresses
from hephaestus.modules.structural.fea import FEASolver, build_load_vector, fixed_dofs_for_face
from hephaestus.modules.structural.filter import DensityFilter, heaviside_project


class OptimizationError(RuntimeError):
    """raised when passive solid zones exceed volume budget or the design stays grey/drifted."""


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
    total_iters: int
    runtime_s: float
    r_min_mm: float


class OCOptimizer:
    """Optimality Criteria updater (drop-in seam so MMA can replace it for multi-constraint later)."""

    def step(
        self,
        rho: np.ndarray,
        dc_drho: np.ndarray,
        dv_drho: np.ndarray,
        dens_filter: DensityFilter,
        beta: float,
        eta: float,
        vol_frac: float,
        passive_solid: np.ndarray,
        move_limit: float,
        damping: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        lo_box = np.maximum(0.0, rho - move_limit)
        hi_box = np.minimum(1.0, rho + move_limit)
        dv_safe = np.maximum(dv_drho, 1e-30)
        neg_dc = np.maximum(-dc_drho, 0.0)

        lam_lo = 0.0
        lam_hi = 1e6
        # expand upper bracket if needed so mean(rho_phys) <= vol_frac
        for _ in range(20):
            b_hi = np.maximum(neg_dc / (lam_hi * dv_safe), 1e-12)
            cand = np.clip(rho * (b_hi**damping), lo_box, hi_box)
            cand[passive_solid] = 1.0
            phys, _ = heaviside_project(dens_filter.apply(cand), beta, eta)
            if float(np.mean(phys)) <= vol_frac:
                break
            lam_hi *= 10.0

        rho_new = rho
        phys_new = phys
        for _ in range(45):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            b_mid = np.maximum(neg_dc / (max(lam_mid, 1e-30) * dv_safe), 1e-12)
            cand = np.clip(rho * (b_mid**damping), lo_box, hi_box)
            cand[passive_solid] = 1.0
            phys, _ = heaviside_project(dens_filter.apply(cand), beta, eta)
            if float(np.mean(phys)) > vol_frac:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
            rho_new = cand
            phys_new = phys
            if (lam_hi - lam_lo) / max(lam_hi + lam_lo, 1e-12) < 1e-7:
                break

        return rho_new, phys_new


def _passive_solid_mask(grid: VoxelGrid, spec: Spec) -> np.ndarray:
    """lock clamp-face and load-node voxels solid so the optimiser can't chew off its supports."""
    mask = np.zeros(grid.n_elem, dtype=bool)
    mask[grid.face_elements(spec.boundary.fixed_face)] = True

    load_nodes: set[int] = set()
    for lc in spec.loads:
        nodes, _ = grid.region_nodes_and_weights(lc.face, lc.region)
        load_nodes.update(int(n) for n in nodes)

    touches_load = np.isin(grid.elem_nodes, list(load_nodes)).any(axis=1)
    mask[touches_load] = True
    return mask


def discreteness_mnd(rho_phys: np.ndarray) -> float:
    """Sigmund's greyness metric M_nd (%): 0.0% = pure solid/void, 100% = all 0.5 grey."""
    return float(100.0 * np.mean(4.0 * rho_phys * (1.0 - rho_phys)))


def run_simp(
    spec: Spec,
    optimizer: OCOptimizer | None = None,
    eta: float = 0.5,
) -> SimpResult:
    """run ramped 3D SIMP topology optimisation and verify final solid design."""
    t0 = time.perf_counter()
    ds = spec.design_space
    opt_cfg = spec.optimize
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    fea = FEASolver(grid, spec.material.nu)
    fixed_dofs = fixed_dofs_for_face(grid, spec.boundary.fixed_face)
    f = build_load_vector(grid, spec.loads)

    dens_filter = DensityFilter(grid, opt_cfg.min_thickness_mm)
    passive_solid = _passive_solid_mask(grid, spec)
    passive_vf = float(np.mean(passive_solid))
    if passive_vf >= opt_cfg.volume_fraction:
        raise OptimizationError(
            f"passive clamp+load voxels alone use {passive_vf:.3f} >= target volume_fraction "
            f"{opt_cfg.volume_fraction:.3f}"
        )

    E0 = spec.material.E_mpa
    E_min = 1e-9 * E0

    # start from uniform feasible density (passive solid locked to 1.0)
    rho = np.full(grid.n_elem, opt_cfg.volume_fraction, dtype=np.float64)
    rho[passive_solid] = 1.0

    # baseline compliance of the starting solid-ish uniform guess vs full solid domain
    full_res = fea.solve(np.full(grid.n_elem, E0, dtype=np.float64), f, fixed_dofs, solver="auto")
    initial_compliance = full_res.compliance

    # continuation schedule: ramp penalty p at beta0 first, then ramp projection beta at final p
    beta0 = opt_cfg.beta_schedule[0]
    p_final = opt_cfg.penalty_schedule[-1]
    stages: list[tuple[float, float]] = [(float(p), float(beta0)) for p in opt_cfg.penalty_schedule]
    for b in opt_cfg.beta_schedule[1:]:
        stages.append((float(p_final), float(b)))

    oc = OCOptimizer() if optimizer is None else optimizer
    u_prev: np.ndarray | None = None
    total_iters = 0
    dv_drho_phys = np.full(grid.n_elem, 1.0 / grid.n_elem, dtype=np.float64)

    rho_tilde = dens_filter.apply(rho)
    rho_phys, dproj = heaviside_project(rho_tilde, beta0, eta)

    for p, beta in stages:
        # tighten move limit + damping gently as beta sharpens so OC doesn't thrash
        eff_move = min(opt_cfg.move_limit, 0.2 / max(1.0, float(np.sqrt(beta / 4.0))))
        damping = 0.5 if beta < 8.0 else 0.35

        for stage_it in range(1, opt_cfg.max_iters_per_stage + 1):
            total_iters += 1
            rho_tilde = dens_filter.apply(rho)
            rho_phys, dproj = heaviside_project(rho_tilde, beta, eta)

            E_elem = E_min + (rho_phys**p) * (E0 - E_min)
            res = fea.solve(E_elem, f, fixed_dofs, solver="auto", u0=u_prev)
            u_prev = res.u

            dc_drho_phys = -p * (rho_phys ** (p - 1.0)) * (E0 - E_min) * res.elem_ce
            dc_drho = dens_filter.chain_rule(dproj, dc_drho_phys)
            dv_drho = dens_filter.chain_rule(dproj, dv_drho_phys)

            rho_next, rho_phys = oc.step(
                rho=rho,
                dc_drho=dc_drho,
                dv_drho=dv_drho,
                dens_filter=dens_filter,
                beta=beta,
                eta=eta,
                vol_frac=opt_cfg.volume_fraction,
                passive_solid=passive_solid,
                move_limit=eff_move,
                damping=damping,
            )

            change = float(np.max(np.abs(rho_next - rho)))
            rho = rho_next
            if stage_it >= 6 and change < opt_cfg.tol:
                break

    # final clean FEA solve on converged physical densities
    p_end = float(opt_cfg.penalty_schedule[-1])
    beta_end = float(opt_cfg.beta_schedule[-1])
    rho_phys, _ = heaviside_project(dens_filter.apply(rho), beta_end, eta)
    E_final = E_min + (rho_phys**p_end) * (E0 - E_min)
    final_res = fea.solve(E_final, f, fixed_dofs, solver="auto", u0=u_prev)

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

    tip_face = spec.loads[0].face
    tip_nodes = grid.face_nodes(tip_face)
    f_total = np.sum([lc.force_n for lc in spec.loads], axis=0)
    axis = int(np.argmax(np.abs(f_total)))
    tip_disp = float(np.mean(final_res.u[3 * tip_nodes + axis]))

    _, _, gp_vm = compute_gauss_stresses(grid, final_res.u, E_final, spec.material.nu)
    solid_mask = rho_phys >= 0.5
    max_solid_vm = float(np.max(gp_vm[solid_mask])) if np.any(solid_mask) else 0.0
    sf = spec.material.yield_mpa / max_solid_vm if max_solid_vm > 0.0 else float("inf")

    return SimpResult(
        rho_phys=rho_phys,
        initial_compliance=initial_compliance,
        final_compliance=final_res.compliance,
        volume_fraction=vf_actual,
        greyness_mnd_pct=m_nd,
        tip_disp_mm=tip_disp,
        max_solid_vm_mpa=max_solid_vm,
        safety_factor=sf,
        total_iters=total_iters,
        runtime_s=time.perf_counter() - t0,
        r_min_mm=dens_filter.r_min_mm,
    )
