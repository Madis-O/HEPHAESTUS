#simp.py  3D SIMP topology optimiser with OC and stress-constrained MMA
# supports compliance minimization, min-mass under von Mises yield, multi-load, and AM overhangs.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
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
    fixed_dofs_for_spec,
)
from hephaestus.modules.structural.filter import DensityFilter, heaviside_project
from hephaestus.modules.structural.mma import MMAOptimizer
from hephaestus.modules.structural.reinforce import reinforce_solid_hotspots
from hephaestus.modules.structural.stress import pnorm_stress_and_adjoint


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
    interior_peak_vm_mpa: float
    safety_factor: float
    stiffness_efficiency: float
    optimizer_used: str
    allowable_stress_mpa: float | None
    n_components: int
    pruned_dust_voxels: int
    unsupported_overhangs: int | None
    total_iters: int
    runtime_s: float
    r_min_mm: float
    reinforce_rounds: int = 0
    reinforce_voxels_added: int = 0
    reinforce_voxels_swapped: int = 0
    pre_reinforce_vm_mpa: float | None = None
    elem_ce: np.ndarray | None = None
    iter_compliances: tuple[float, ...] = ()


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
    passive_solid: np.ndarray | None = None,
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
    # force keep_in/bc solids AFTER the filter too, or a wide filter blurs a thin ring next to a hole down to grey
    if passive_solid is not None and np.any(passive_solid):
        rho_phys[passive_solid] = 1.0
    return rho_phys, dproj, oh_cache


def _pullback_sensitivity(
    dens_filter: DensityFilter,
    grid: VoxelGrid,
    dproj: np.ndarray,
    oh_cache: OverhangCache | None,
    df_dxi: np.ndarray,
    passive_void: np.ndarray,
    symmetry: tuple[str, ...],
    passive_solid: np.ndarray | None = None,
) -> np.ndarray:
    vec = df_dxi.copy()
    if np.any(passive_void):
        vec[passive_void] = 0.0
    if passive_solid is not None:
        vec[passive_solid] = 0.0  # pinned at 1 after projection, so no sensitivity through them
    if oh_cache is not None:
        vec = am_overhang_adjoint(vec, oh_cache)
    return _symmetrize(dens_filter.chain_rule(dproj, vec), grid, symmetry)


class OCOptimizer:
    """Optimality Criteria updater for pure compliance + volume fraction."""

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
                dens_filter, grid, cand, beta, eta, passive_void, am_overhang_axis, passive_solid=passive_solid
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
                dens_filter, grid, cand, beta, eta, passive_void, am_overhang_axis, passive_solid=passive_solid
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """return (passive_solid, passive_void, clamp_elems, load_elems, stress_mask)."""
    solid_bnds = [b for b in spec.all_boundaries() if b.is_solid_clamp]
    if solid_bnds:
        clamp_elems = np.unique(np.concatenate([grid.boundary_elements(b) for b in solid_bnds]))
    else:
        clamp_elems = grid.boundary_elements(spec.boundary)

    load_nodes: set[int] = set()
    for lc in spec.loads:
        nodes, _ = grid.load_nodes(lc)
        load_nodes.update(int(n) for n in nodes)
    load_elems = np.flatnonzero(np.isin(grid.elem_nodes, list(load_nodes)).any(axis=1))

    passive_solid = np.zeros(grid.n_elem, dtype=bool)
    if solid_bnds:
        passive_solid[clamp_elems] = True
    passive_solid[load_elems] = True
    for prim in spec.keep_in:
        passive_solid |= grid.region_elements(prim)

    passive_void = np.zeros(grid.n_elem, dtype=bool)
    if spec.design_space.stl_envelope is not None:
        passive_void |= ~grid.envelope_elements(spec.design_space.stl_envelope)
    for prim in spec.keep_out:
        passive_void |= grid.region_elements(prim)

    # a bore's 1-ring reaches into the hole itself, those stay void (only bores, face loads/clamps still scream)
    if any(lc.region == "bore" for lc in spec.loads):
        passive_solid &= ~(passive_void & np.isin(np.arange(grid.n_elem), load_elems))
        load_elems = load_elems[~passive_void[load_elems]]  # or the island check calls the hole "detached"
    if any(b.region == "bore" for b in solid_bnds):
        bore_elems = np.unique(np.concatenate([grid.boundary_elements(b) for b in solid_bnds if b.region == "bore"]))
        passive_solid &= ~(passive_void & np.isin(np.arange(grid.n_elem), bore_elems))
        clamp_elems = clamp_elems[~passive_void[clamp_elems]]
    elif not solid_bnds:
        clamp_elems = clamp_elems[~passive_void[clamp_elems]]
    overlap = passive_solid & passive_void
    if np.any(overlap):
        raise OptimizationError(
            f"{int(np.sum(overlap))} voxels are marked both keep_in/support and keep_out"
        )

    # stress evaluation excludes void cutouts and the exact clamped/loaded elements themselves
    # (no wide 1-ring buffer so MMA can't sneak a hot thin neck just outside the BC elements)
    is_bc = np.isin(np.arange(grid.n_elem), clamp_elems) | np.isin(np.arange(grid.n_elem), load_elems)
    stress_mask = (~passive_void) & (~is_bc)
    if not np.any(stress_mask):
        stress_mask = ~passive_void

    return passive_solid, passive_void, clamp_elems, load_elems, stress_mask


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
    # allow pruning <2% binarization dust specks (symmetric 1-voxel pairs add up fast on ~740-elem parts)
    if detached_frac >= 0.02:
        raise OptimizationError(
            f"{n_detached} solid voxels ({detached_frac * 100:.2f}%) disconnected from main load path"
        )

    if n_detached > 0:
        rho_phys = rho_phys.copy()
        rho_phys[detached] = 0.0
    return rho_phys, int(n_comp), n_detached


def _prune_tiny_am_overhang_dust(
    rho_phys: np.ndarray, grid: VoxelGrid, build_axis: str, passive_solid: np.ndarray
) -> np.ndarray:
    """Drop isolated non-passive solid voxels unsupported on 45-deg build layers."""
    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_idx = axis_map[build_axis[1]]
    flip_dir = build_axis[0] == "-"

    def to_lay(arr_flat: np.ndarray) -> np.ndarray:
        arr_3d = np.reshape(arr_flat, (grid.nx, grid.ny, grid.nz), order="F")
        lay = np.moveaxis(arr_3d, axis_idx, 0)
        return lay[::-1, :, :] if flip_dir else lay

    def to_flat(lay: np.ndarray) -> np.ndarray:
        unflipped = lay[::-1, :, :] if flip_dir else lay
        return np.ascontiguousarray(np.moveaxis(unflipped, 0, axis_idx).reshape(-1, order="F"))

    solid = to_lay(rho_phys >= 0.5).copy()
    ps_lay = to_lay(passive_solid)
    for k in range(1, solid.shape[0]):
        pad = np.pad(solid[k - 1], 1, mode="constant", constant_values=False)
        supported = (
            pad[1:-1, 1:-1]
            | pad[:-2, 1:-1]
            | pad[2:, 1:-1]
            | pad[1:-1, :-2]
            | pad[1:-1, 2:]
        )
        drop = solid[k] & (~supported) & (~ps_lay[k])
        if np.any(drop):
            solid[k, drop] = False
    drop_flat = (rho_phys >= 0.5) & (~to_flat(solid)) & (~passive_solid)
    if np.any(drop_flat):
        rho_out = rho_phys.copy()
        rho_out[drop_flat] = 0.0
        return rho_out
    return rho_phys


def run_simp(
    spec: Spec,
    optimizer: OCOptimizer | None = None,
    eta: float = 0.5,
    warm_start_rho: np.ndarray | None = None,
    stages_override: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
    max_iters_override: int | None = None,
    save_rho: bool = True,
    max_greyness_pct: float = 5.0,
) -> SimpResult:
    """run ramped 3D SIMP topology optimisation (OC or stress-constrained MMA)."""
    t0 = time.perf_counter()
    ds = spec.design_space
    opt_cfg = spec.optimize
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    fea = FEASolver(grid, spec.material.nu)
    fixed_dofs = fixed_dofs_for_spec(grid, spec)

    load_pairs = build_load_vectors(grid, spec.loads)
    load_vectors = [fk for _, fk in load_pairs]
    load_weights = [lc.weight for lc, _ in load_pairs]

    dens_filter = DensityFilter(grid, opt_cfg.min_thickness_mm)
    passive_solid, passive_void, clamp_elems, load_elems, stress_mask = _build_passive_masks(
        grid, spec
    )
    passive_vf = float(np.mean(passive_solid))
    void_vf = float(np.mean(passive_void))

    if opt_cfg.objective in ("min_compliance", "min_stress"):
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

    E_full = np.where(passive_void, E_min, E0)
    full_results = fea.solve_many(E_full, load_vectors, fixed_dofs, solver="auto")
    if opt_cfg.normalize_loads:
        # compliance goes with F^2, raw sum lets the 6.5 kN case drown the 550 N one. each case counts by its own start
        for (lc, _), r in zip(load_pairs, full_results):
            print(f"[simp] load {lc.name}: c0 {r.compliance:.4e} (solid)", file=sys.stderr, flush=True)
        load_weights = [w / max(r.compliance, 1e-30) for w, r in zip(load_weights, full_results)]
    initial_compliance = float(sum(w * r.compliance for w, r in zip(load_weights, full_results)))

    if warm_start_rho is not None:
        rho = np.asarray(warm_start_rho, dtype=np.float64).copy()
        if rho.shape != (grid.n_elem,) or not np.all(np.isfinite(rho)):
            raise ValueError(
                f"warm_start_rho must be finite with shape ({grid.n_elem},), got {rho.shape}"
            )
        np.clip(rho, 0.0, 1.0, out=rho)
    else:
        init_vf = 0.85 if opt_cfg.objective == "min_mass" else opt_cfg.volume_fraction
        rho = np.full(grid.n_elem, init_vf, dtype=np.float64)
    rho[passive_solid] = 1.0
    rho[passive_void] = 0.0
    rho = _symmetrize(rho, grid, opt_cfg.symmetry)
    rho[passive_solid] = 1.0
    rho[passive_void] = 0.0

    if stages_override is not None:
        if not stages_override:
            raise ValueError("stages_override cannot be empty")
        stages = []
        for p_s, b_s in stages_override:
            pf, bf = float(p_s), float(b_s)
            if pf < 1.0 or bf < 1.0:
                raise ValueError(f"stages_override entries must have p >= 1 and beta >= 1, got {(pf, bf)}")
            stages.append((pf, bf))
    else:
        beta0 = opt_cfg.beta_schedule[0]
        p_final = opt_cfg.penalty_schedule[-1]
        stages = [(float(p), float(beta0)) for p in opt_cfg.penalty_schedule]
        for b in opt_cfg.beta_schedule[1:]:
            stages.append((float(p_final), float(b)))

    max_stage_iters = opt_cfg.max_iters_per_stage if max_iters_override is None else int(max_iters_override)
    if max_stage_iters < 1:
        raise ValueError(f"max_iters_override must be >= 1, got {max_stage_iters}")

    use_mma = (optimizer is None) and (opt_cfg.optimizer == "mma")
    allowable = opt_cfg.allowable_stress_mpa
    n_loads = len(load_vectors)

    mma: MMAOptimizer | None = None
    c_norm: np.ndarray | None = None
    xmin = np.zeros(grid.n_elem, dtype=np.float64)
    xmax = np.ones(grid.n_elem, dtype=np.float64)
    xmin[passive_solid] = 1.0
    xmax[passive_void] = 0.0

    if use_mma:
        if opt_cfg.objective == "min_stress":
            n_con = 1
        elif opt_cfg.objective == "min_compliance":
            n_con = 1 + (n_loads if allowable is not None else 0)
        else:
            n_con = n_loads
        mma = MMAOptimizer(
            n_vars=grid.n_elem,
            n_constraints=max(n_con, 1),
            move_limit=opt_cfg.move_limit,
        )
        if allowable is not None and opt_cfg.objective != "min_stress":
            c_norm = np.ones(n_loads, dtype=np.float64)
    else:
        oc = OCOptimizer() if optimizer is None else optimizer

    precond_cache = PreconditionerCache()
    u_prev_list: list[np.ndarray] | None = None
    total_iters = 0
    iter_c_history: list[float] = []
    dv_drho_phys = np.full(grid.n_elem, 1.0 / grid.n_elem, dtype=np.float64)
    dv_drho_phys[passive_void] = 0.0

    f0_scale: float | None = None
    s0_scale: float | None = None

    # robust projection (wang/lazarov/sigmund 2011, 1 fe solve version): fe + compliance on the eroded design,
    # volume on the dilated one, the intermediate (eta 0.5) is the actual part. kills strings thinner than ~R
    robust = opt_cfg.robust_eta is not None
    if robust and not (use_mma and opt_cfg.objective == "min_compliance"):
        raise OptimizationError("robust_eta only works with optimizer = mma + objective = min_compliance for now")
    if robust and opt_cfg.am_overhang_axis is not None:
        raise OptimizationError("robust_eta + am overhang filter isn't wired up, pick one")
    eta_e, eta_i, eta_d = opt_cfg.robust_eta if robust else (eta, eta, eta)
    vd_star = opt_cfg.volume_fraction  # dilated volume target, nudged so the intermediate lands on volume_fraction
    last_beta = stages[-1][1]

    for p, beta in stages:
        eff_move = min(opt_cfg.move_limit, 0.2 / max(1.0, float(np.sqrt(beta / 4.0))))
        if use_mma and (beta >= 8.0 or opt_cfg.objective == "min_stress"):
            eff_move = min(eff_move, 0.08 if beta >= 16.0 else 0.12)
        if opt_cfg.objective == "min_mass":
            eff_move = min(eff_move, 0.06 if beta >= 16.0 else 0.10)
        damping = 0.5 if beta < 8.0 else 0.35
        if use_mma and opt_cfg.objective == "min_compliance":
            # projection makes the step blow up ~beta/2 near 0.5, so shrink the box and tighten asymptotes as beta grows
            eff_move = min(opt_cfg.move_limit, 0.2 if beta <= 1.0 else 0.1 if beta <= 4.0 else 0.05)
            tight = beta >= 8.0
            mma.asyinit, mma.asyincr, mma.asydecr = (0.2, 1.05, 0.65) if tight else (0.5, 1.2, 0.7)
        precond_cache.reset()
        if mma is not None:
            mma.reset_history()
        c_prev: float | None = None
        last_change = 1.0

        for stage_it in range(1, max_stage_iters + 1):
            total_iters += 1
            t_it = time.perf_counter()
            rho_phys, dproj, oh_cache = _project_field(
                dens_filter, grid, rho, beta, eta_i, passive_void, opt_cfg.am_overhang_axis, passive_solid=passive_solid
            )
            rho_fe, dproj_fe, rho_vol, dproj_vol = rho_phys, dproj, rho_phys, dproj
            if robust:
                rho_fe, dproj_fe, _ = _project_field(
                    dens_filter, grid, rho, beta, eta_e, passive_void, None, passive_solid=passive_solid
                )
                rho_vol, dproj_vol, _ = _project_field(
                    dens_filter, grid, rho, beta, eta_d, passive_void, None, passive_solid=passive_solid
                )
                # every 20 its re-aim the dilated target, frozen in the last stage so mma can finish clean
                if total_iters % 20 == 0 and beta < last_beta:
                    vd_star = min(1.0, opt_cfg.volume_fraction * float(np.mean(rho_vol)) / max(float(np.mean(rho_phys)), 1e-12))

            E_elem = E_min + (rho_fe**p) * (E0 - E_min)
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
            iter_c_history.append(c)
            weighted_ce = np.zeros(grid.n_elem, dtype=np.float64)
            for w, r in zip(load_weights, results):
                weighted_ce += w * r.elem_ce

            dc_dxi = -p * (rho_fe ** (p - 1.0)) * (E0 - E_min) * weighted_ce
            dc_drho = _pullback_sensitivity(
                dens_filter, grid, dproj_fe, oh_cache, dc_dxi, passive_void, opt_cfg.symmetry, passive_solid=passive_solid
            )
            dv_drho = _pullback_sensitivity(
                dens_filter, grid, dproj_vol, oh_cache, dv_drho_phys, passive_void, opt_cfg.symmetry, passive_solid=passive_solid
            )

            if use_mma and mma is not None:
                if f0_scale is None:
                    f0_scale = max(c, 1e-12)
                con_vals: list[float] = []
                con_grads: list[np.ndarray] = []

                if opt_cfg.objective == "min_stress":
                    s_tot = 0.0
                    ds_tot = np.zeros(grid.n_elem, dtype=np.float64)
                    for w, r in zip(load_weights, results):
                        se = pnorm_stress_and_adjoint(
                            grid=grid,
                            fea=fea,
                            u=r.u,
                            rho_phys=rho_phys,
                            E_elem=E_elem,
                            E0=E0,
                            E_min=E_min,
                            p_simp=p,
                            fixed_dofs=fixed_dofs,
                            stress_mask=stress_mask,
                            p_norm=opt_cfg.stress_p_norm,
                            q_relax=opt_cfg.stress_q_relax,
                        )
                        ds_drho = _pullback_sensitivity(
                            dens_filter,
                            grid,
                            dproj,
                            oh_cache,
                            se.dsigma_drho_phys,
                            passive_void,
                            opt_cfg.symmetry, passive_solid=passive_solid
                        )
                        s_tot += w * se.sigma_pnorm
                        ds_tot += w * ds_drho
                    if s0_scale is None:
                        s0_scale = max(s_tot, 1e-12)
                    w_comp = 0.05
                    comp_scale = max(initial_compliance, 1e-12)
                    obj_val = s_tot / s0_scale + w_comp * (c / comp_scale)
                    df0 = ds_tot / s0_scale + w_comp * (dc_drho / comp_scale)
                    con_vals.append(float(np.mean(rho_phys)) / opt_cfg.volume_fraction - 1.0)
                    con_grads.append(dv_drho / opt_cfg.volume_fraction)
                else:
                    if opt_cfg.objective == "min_compliance":
                        df0 = dc_drho / f0_scale
                        obj_val = c / f0_scale
                        con_vals.append(float(np.mean(rho_vol)) / vd_star - 1.0)
                        con_grads.append(dv_drho / vd_star)
                    else:
                        # tiny normalized compliance term keeps load-path gradients alive while stress is slack
                        w_comp = 0.05
                        comp_scale = max(initial_compliance, 1e-12)
                        df0 = dv_drho + w_comp * (dc_drho / comp_scale)
                        obj_val = float(np.mean(rho_phys)) + w_comp * (c / comp_scale)

                    if allowable is not None and c_norm is not None:
                        for k, r in enumerate(results):
                            se = pnorm_stress_and_adjoint(
                                grid=grid,
                                fea=fea,
                                u=r.u,
                                rho_phys=rho_phys,
                                E_elem=E_elem,
                                E0=E0,
                                E_min=E_min,
                                p_simp=p,
                                fixed_dofs=fixed_dofs,
                                stress_mask=stress_mask,
                                p_norm=opt_cfg.stress_p_norm,
                                q_relax=opt_cfg.stress_q_relax,
                            )
                            c_raw = se.max_relaxed_vm / max(se.sigma_pnorm, 1e-12)
                            if total_iters == 1:
                                c_norm[k] = float(np.clip(c_raw, 0.4, 1.5))
                            else:
                                c_norm[k] = float(np.clip(0.5 * c_raw + 0.5 * c_norm[k], 0.4, 1.5))

                            ds_drho = _pullback_sensitivity(
                                dens_filter,
                                grid,
                                dproj,
                                oh_cache,
                                se.dsigma_drho_phys,
                                passive_void,
                                opt_cfg.symmetry, passive_solid=passive_solid
                            )
                            con_vals.append((c_norm[k] * se.sigma_pnorm) / allowable - 1.0)
                            con_grads.append((c_norm[k] / allowable) * ds_drho)

                rho_next = mma.update(
                    xval=rho,
                    xmin=xmin,
                    xmax=xmax,
                    df0dx=df0,
                    fval=np.asarray(con_vals, dtype=np.float64),
                    dfdx=np.vstack(con_grads),
                    move_limit=eff_move,
                )
                rho_next = _symmetrize(rho_next, grid, opt_cfg.symmetry)
                rho_next[passive_solid] = 1.0
                rho_next[passive_void] = 0.0
            else:
                rho_next, _ = oc.step(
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

            cur_metric = obj_val if use_mma else c
            rel_c_change = abs(cur_metric - c_prev) / max(abs(cur_metric), 1e-30) if c_prev is not None else 1.0
            c_prev = cur_metric
            # stderr, not stdout: mcp talks over stdout and --json prints there
            print(
                f"[simp] it {total_iters:4d}  p {p:g} beta {beta:g}  c {c:.4e}  change {last_change:.3f}  "
                f"vol {float(np.mean(rho_phys)):.3f}  {results[0].solver_used}  {time.perf_counter() - t_it:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            # from beta 8 on the step is tiny anyway (move 0.05, H' ~0 in the bulk), so "barely moving" lies.
            # make it sit 15 its and drop the 0.04 shortcut there, it kicked us out while the skin was still creeping
            sharp = beta >= 8.0
            if stage_it >= (15 if sharp else 6) and last_change < opt_cfg.tol:
                print(f"[simp] stage p {p:g} beta {beta:g} done: change < tol after {stage_it} its", file=sys.stderr, flush=True)
                break
            if not sharp and stage_it >= 10 and rel_c_change < 2e-4 and last_change < 0.04:
                print(f"[simp] stage p {p:g} beta {beta:g} done: objective flat after {stage_it} its", file=sys.stderr, flush=True)
                break

    if fea.mgcg_fallbacks:
        print(
            f"[simp] mgcg fell back to amg {fea.mgcg_fallbacks}x over {total_iters} iterations",
            file=sys.stderr,
            flush=True,
        )
    p_end, beta_end = stages[-1]
    rho_phys, _, _ = _project_field(
        dens_filter, grid, rho, beta_end, eta_i, passive_void, opt_cfg.am_overhang_axis, passive_solid=passive_solid
    )
    if save_rho:
        # dump the design before any check can kill it, lost 2 hours of finished thigh to a late abort once
        rho_path = Path(spec.export.stl_path).with_name(Path(spec.export.stl_path).stem + "_rho.npy")
        rho_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(rho_path, rho_phys)
        print(f"[simp] design saved -> {rho_path}", file=sys.stderr, flush=True)
    rho_phys, n_comp, pruned_dust = _check_connectivity_and_prune(
        rho_phys, grid, clamp_elems, load_elems
    )

    rf_rounds = 0
    rf_added = 0
    rf_swapped = 0
    pre_rf_vm: float | None = None
    if opt_cfg.reinforce_max_rounds > 0:
        rf = reinforce_solid_hotspots(
            spec=spec,
            grid=grid,
            rho_phys=rho_phys,
            passive_solid=passive_solid,
            passive_void=passive_void,
            clamp_elems=clamp_elems,
            load_elems=load_elems,
            stress_mask=stress_mask,
            ke_unit=fea.ke_unit,
            fixed_nodes=np.unique(fixed_dofs // 3),
            load_vectors=load_vectors,
            fixed_dofs=fixed_dofs,
        )
        rho_phys = rf.rho_phys
        rf_rounds = rf.rounds_run
        rf_added = rf.voxels_added
        rf_swapped = rf.voxels_swapped
        pre_rf_vm = rf.initial_solid_vm_mpa
        rho_phys, n_comp, pruned_more = _check_connectivity_and_prune(
            rho_phys, grid, clamp_elems, load_elems
        )
        pruned_dust += pruned_more

    unsupported_oh: int | None = None
    if opt_cfg.am_overhang_axis is not None:
        unsupported_oh, _ = audit_overhang_45deg(rho_phys, grid, opt_cfg.am_overhang_axis)
        dust_limit = max(2, int(0.005 * max(int(np.sum(rho_phys >= 0.5)), 1)))
        if 0 < unsupported_oh <= dust_limit:
            rho_phys = _prune_tiny_am_overhang_dust(
                rho_phys, grid, opt_cfg.am_overhang_axis, passive_solid
            )
            rho_phys, n_comp, pruned_more = _check_connectivity_and_prune(
                rho_phys, grid, clamp_elems, load_elems
            )
            pruned_dust += pruned_more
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
    final_weighted_ce = np.zeros(grid.n_elem, dtype=np.float64)
    for w, r in zip(load_weights, final_results):
        final_weighted_ce += w * r.elem_ce

    vf_actual = float(np.mean(rho_phys))
    m_nd = discreteness_mnd(rho_phys)

    if opt_cfg.objective in ("min_compliance", "min_stress"):
        if abs(vf_actual - opt_cfg.volume_fraction) > 0.02:
            raise OptimizationError(
                f"volume fraction drifted: got {vf_actual:.4f}, target {opt_cfg.volume_fraction:.4f}"
            )
    else:
        if vf_actual <= 0.02 or vf_actual >= 0.98:
            raise OptimizationError(f"min_mass produced degenerate volume fraction {vf_actual:.4f}")

    if m_nd > max_greyness_pct:
        raise OptimizationError(
            f"design stayed grey (M_nd = {m_nd:.2f}% > {max_greyness_pct:.1f}%) — bump beta_schedule or max_iters"
        )

    worst_disp_abs = 0.0
    worst_disp_signed = 0.0
    max_solid_vm = 0.0
    interior_peak_vm = 0.0
    solid_mask = rho_phys >= 0.5
    int_solid_mask = solid_mask & stress_mask

    for (lc, _), res in zip(load_pairs, final_results):
        tip_nodes, _ = grid.load_nodes(lc)
        axis = int(np.argmax(np.abs(lc.force_n)))
        disp = float(np.mean(res.u[3 * tip_nodes + axis]))
        if abs(disp) >= worst_disp_abs:
            worst_disp_abs = abs(disp)
            worst_disp_signed = disp

        _, _, gp_vm = compute_gauss_stresses(grid, res.u, E_final, spec.material.nu)
        if np.any(solid_mask):
            max_solid_vm = max(max_solid_vm, float(np.max(gp_vm[solid_mask])))
        if np.any(int_solid_mask):
            interior_peak_vm = max(interior_peak_vm, float(np.max(gp_vm[int_solid_mask])))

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
        interior_peak_vm_mpa=interior_peak_vm,
        safety_factor=sf,
        stiffness_efficiency=eff,
        optimizer_used="mma" if use_mma else "oc",
        allowable_stress_mpa=allowable,
        n_components=n_comp,
        pruned_dust_voxels=pruned_dust,
        unsupported_overhangs=unsupported_oh,
        total_iters=total_iters,
        runtime_s=time.perf_counter() - t0,
        r_min_mm=dens_filter.r_min_mm,
        reinforce_rounds=rf_rounds,
        reinforce_voxels_added=rf_added,
        reinforce_voxels_swapped=rf_swapped,
        pre_reinforce_vm_mpa=pre_rf_vm,
        elem_ce=final_weighted_ce,
        iter_compliances=tuple(iter_c_history),
    )
