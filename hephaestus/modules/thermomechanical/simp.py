#simp.py  coupled steady-state thermo-mechanical topology optimization (MMA + exact coupled adjoint)
# optimizes structural stiffness + heat conduction simultaneously including thermal expansion feedback.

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
from hephaestus.modules.structural.fea import (
    FEASolver,
    PreconditionerCache,
    build_load_vectors,
    fixed_dofs_for_boundary,
)
from hephaestus.modules.structural.mma import MMAOptimizer
from hephaestus.modules.thermal.fea import ThermalFEASolver, build_heat_vector
from hephaestus.modules.thermomechanical.coupling import (
    assemble_thermal_load,
    compute_thermoelastic_stresses,
    thermal_load_matrix_unit,
)


class TMOptimizationError(RuntimeError):
    """raised when thermo-mechanical constraints conflict, disconnect, or stay grey."""


@dataclass(frozen=True)
class TMSimpResult:
    rho_phys: np.ndarray
    initial_struct_comp: float
    final_struct_comp: float
    initial_therm_comp: float
    final_therm_comp: float
    final_max_temp_c: float
    sink_temp_c: float
    thermal_resistance_k_per_w: float
    max_solid_vm_mpa: float
    interior_peak_vm_mpa: float
    safety_factor: float
    volume_fraction: float
    greyness_mnd_pct: float
    n_components: int
    pruned_dust_voxels: int
    unsupported_overhangs: int | None
    total_iters: int
    runtime_s: float
    r_min_mm: float


def coupled_compliance_and_adjoint(
    grid: VoxelGrid,
    s_fea: FEASolver,
    t_fea: ThermalFEASolver,
    m_th_unit: np.ndarray,
    rho_phys: np.ndarray,
    E0: float,
    E_min: float,
    k0: float,
    k_min: float,
    alpha_cte: float,
    p_simp: float,
    fixed_dofs: np.ndarray,
    sink_nodes: np.ndarray,
    sink_temp_c: float,
    f_mech: np.ndarray,
    q_vec: np.ndarray,
    u0: np.ndarray | None = None,
    precond_cache: PreconditionerCache | None = None,
    rtol: float = 1e-6,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """evaluate coupled forward fields and exact coupled sensitivities (dC_s/drho, dC_th/drho)."""
    rp_p = rho_phys**p_simp
    rp_pm1 = p_simp * (rho_phys ** (p_simp - 1.0))
    E_elem = E_min + rp_p * (E0 - E_min)
    k_elem = k_min + rp_p * (k0 - k_min)

    th_res = t_fea.solve(k_elem, q_vec, sink_nodes, sink_temp_c=sink_temp_c, solver="auto", rtol=rtol)
    dT = th_res.T - sink_temp_c
    c_th = th_res.thermal_compliance
    dc_th = -rp_pm1 * (k0 - k_min) * th_res.elem_ce

    f_th = assemble_thermal_load(grid, E_elem, alpha_cte, dT, m_th_unit)
    f_tot = f_mech + f_th
    st_res = s_fea.solve_many(
        E_elem=E_elem,
        load_vectors=[f_tot],
        fixed_dofs=fixed_dofs,
        solver="auto",
        u0_list=None if u0 is None else [u0],
        rtol=rtol,
        precond_cache=precond_cache,
    )[0]
    u = st_res.u
    c_s = st_res.compliance

    # adjoint thermal multiplier mu: K_th^T mu = 2 * (df_th / dT)^T u
    u_elem = u[grid.elem_dofs]  # (n_elem, 24)
    dT_elem = dT[grid.elem_nodes]  # (n_elem, 8)
    rhs_elem = 2.0 * (E_elem * float(alpha_cte))[:, None] * (u_elem @ m_th_unit)  # (n_elem, 8)
    rhs_th_adj = np.zeros(grid.n_nodes, dtype=np.float64)
    np.add.at(rhs_th_adj, grid.elem_nodes, rhs_elem)

    # solve K_th_ff * mu_f = rhs_f cleanly via ThermalFEASolver (shift sink_temp=0 -> mu[sink]=0)
    free_mask = np.ones(grid.n_nodes, dtype=bool)
    free_mask[sink_nodes] = False
    if float(np.linalg.norm(rhs_th_adj[free_mask])) > 1e-30:
        from scipy.sparse import linalg as spla

        K_th = t_fea.assemble(k_elem)
        free_nodes = np.flatnonzero(free_mask)
        K_ff = K_th[free_nodes, :][:, free_nodes]
        if len(free_nodes) <= t_fea.DIRECT_DOF_CUTOFF:
            mu_f = spla.splu(K_ff.tocsc()).solve(rhs_th_adj[free_nodes])
        else:
            import pyamg

            M = pyamg.ruge_stuben_solver(K_ff).aspreconditioner(cycle="V")
            mu_f, _ = spla.cg(K_ff, rhs_th_adj[free_nodes], rtol=1e-7, atol=0.0, maxiter=500, M=M)
        mu = np.zeros(grid.n_nodes, dtype=np.float64)
        mu[free_nodes] = mu_f
    else:
        mu = np.zeros(grid.n_nodes, dtype=np.float64)

    # exact coupled sensitivity: stiffness + explicit thermal load + implicit thermal conduction
    u_m_dt = np.einsum("ei,ij,ej->e", u_elem, m_th_unit, dT_elem)
    mu_elem = mu[grid.elem_nodes]
    mu_ke_dt = np.einsum("ei,ij,ej->e", mu_elem, t_fea.ke_unit, dT_elem)

    dc_s = (
        -rp_pm1 * (E0 - E_min) * st_res.elem_ce
        + 2.0 * rp_pm1 * (E0 - E_min) * float(alpha_cte) * u_m_dt
        - rp_pm1 * (k0 - k_min) * mu_ke_dt
    )
    return c_s, c_th, dc_s, dc_th, u, dT, E_elem, st_res.u


def _build_tm_masks(
    grid: VoxelGrid, spec: Spec
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    clamp_elems = grid.boundary_elements(spec.boundary)
    req_nodes: set[int] = set()
    for lc in spec.loads:
        nodes, _ = grid.region_nodes_and_weights(lc.face, lc.region, lc.box_min_mm, lc.box_max_mm)
        req_nodes.update(int(n) for n in nodes)
    load_elems = np.flatnonzero(np.isin(grid.elem_nodes, list(req_nodes)).any(axis=1))

    heat_elems_list: list[np.ndarray] = []
    for hl in spec.heat_loads:
        if hl.kind == "surface":
            assert hl.face is not None
            nodes, _ = grid.region_nodes_and_weights(hl.face, hl.region, hl.box_min_mm, hl.box_max_mm)
            face_elems = grid.face_elements(hl.face)
            hits = np.isin(grid.elem_nodes[face_elems], nodes).sum(axis=1)
            sel = face_elems[hits >= 4]
            if len(sel) == 0:
                sel = face_elems[hits >= 1]
            heat_elems_list.append(sel)
    heat_elems = np.unique(np.concatenate(heat_elems_list)) if heat_elems_list else np.empty(0, dtype=np.int64)

    passive_solid = np.zeros(grid.n_elem, dtype=bool)
    passive_solid[clamp_elems] = True
    passive_solid[load_elems] = True
    passive_solid[heat_elems] = True
    for prim in spec.keep_in:
        passive_solid |= grid.region_elements(prim)

    passive_void = np.zeros(grid.n_elem, dtype=bool)
    if spec.design_space.stl_envelope is not None:
        passive_void |= ~grid.envelope_elements(spec.design_space.stl_envelope)
    for prim in spec.keep_out:
        passive_void |= grid.region_elements(prim)

    if np.any(passive_solid & passive_void):
        raise TMOptimizationError("keep_in/boundary/load overlaps keep_out/outside envelope")

    required_elems = np.unique(np.concatenate([load_elems, heat_elems]))
    is_bc = np.isin(np.arange(grid.n_elem), clamp_elems) | np.isin(np.arange(grid.n_elem), required_elems)
    stress_mask = (~passive_void) & (~is_bc)
    if not np.any(stress_mask):
        stress_mask = ~passive_void
    return passive_solid, passive_void, clamp_elems, required_elems, stress_mask


def run_tm_simp(spec: Spec, eta: float = 0.5) -> TMSimpResult:
    """run coupled steady-state thermo-mechanical topology optimization via MMA."""
    t0 = time.perf_counter()
    if spec.physics != "thermomechanical":
        raise ValueError(f"run_tm_simp requires thermomechanical spec, got {spec.physics!r}")
    if spec.material.k_w_per_m_k is None or spec.material.alpha_cte is None:
        raise TMOptimizationError("material.k_w_per_m_k and material.alpha_cte must be set")

    ds = spec.design_space
    opt = spec.optimize
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    s_fea = FEASolver(grid, spec.material.nu)
    t_fea = ThermalFEASolver(grid)
    m_th = thermal_load_matrix_unit(grid.dx, grid.dy, grid.dz, spec.material.nu)

    fixed_dofs = fixed_dofs_for_boundary(grid, spec.boundary)
    sink_nodes = grid.boundary_nodes(spec.boundary)
    sink_temp = spec.boundary.sink_temp_c

    load_pairs = build_load_vectors(grid, spec.loads)
    f_mech = np.zeros(grid.n_dof, dtype=np.float64)
    total_w = sum(lc.weight for lc, _ in load_pairs)
    for lc, fk in load_pairs:
        f_mech += (lc.weight / total_w) * fk

    dens_filter = DensityFilter(grid, opt.min_thickness_mm)
    passive_solid, passive_void, clamp_elems, req_elems, stress_mask = _build_tm_masks(grid, spec)
    q_vec = build_heat_vector(grid, spec.heat_loads, passive_void=passive_void)
    total_power = float(sum(hl.power_w for hl in spec.heat_loads))

    E0 = spec.material.E_mpa
    E_min = 1e-9 * E0
    k0 = spec.material.k_w_per_m_k / 1000.0
    k_min = opt.k_min_ratio * k0
    alpha_cte = spec.material.alpha_cte

    rho_full = np.where(passive_void, 0.0, 1.0)
    c_s0, c_th0, _, _, _, _, _, _ = coupled_compliance_and_adjoint(
        grid, s_fea, t_fea, m_th, rho_full, E0, E_min, k0, k_min, alpha_cte,
        1.0, fixed_dofs, sink_nodes, sink_temp, f_mech, q_vec, rtol=1e-7,
    )

    rho = np.full(grid.n_elem, opt.volume_fraction, dtype=np.float64)
    rho[passive_solid] = 1.0
    rho[passive_void] = 0.0
    rho = symmetrize_field(rho, grid, opt.symmetry)
    rho[passive_solid] = 1.0
    rho[passive_void] = 0.0

    mma = MMAOptimizer(n_vars=grid.n_elem, n_constraints=1, move_limit=opt.move_limit)
    xmin = np.zeros(grid.n_elem, dtype=np.float64)
    xmax = np.ones(grid.n_elem, dtype=np.float64)
    xmin[passive_solid] = 1.0
    xmax[passive_void] = 0.0

    beta0 = opt.beta_schedule[0]
    p_final = opt.penalty_schedule[-1]
    stages: list[tuple[float, float]] = [(float(p), float(beta0)) for p in opt.penalty_schedule]
    for b in opt.beta_schedule[1:]:
        stages.append((float(p_final), float(b)))

    dv_drho_phys = np.full(grid.n_elem, 1.0 / grid.n_elem, dtype=np.float64)
    dv_drho_phys[passive_void] = 0.0
    w_th = opt.thermal_weight
    w_s = 1.0 - w_th
    total_iters = 0
    u_prev: np.ndarray | None = None
    precond_cache = PreconditionerCache()

    for p, beta in stages:
        eff_move = min(opt.move_limit, 0.2 / max(1.0, float(np.sqrt(beta / 4.0))))
        if beta >= 8.0:
            eff_move = min(eff_move, 0.08 if beta >= 16.0 else 0.12)
        precond_cache.reset()
        mma.reset_history()
        obj_prev: float | None = None
        last_change = 1.0

        for stage_it in range(1, opt.max_iters_per_stage + 1):
            total_iters += 1
            rho_tilde = dens_filter.apply(rho)
            rho_proj, dproj = heaviside_project(rho_tilde, beta, eta)
            oh_cache = None
            if opt.am_overhang_axis is not None:
                rho_phys, oh_cache = am_overhang_filter(rho_proj, grid, opt.am_overhang_axis)
            else:
                rho_phys = rho_proj
            if np.any(passive_void):
                rho_phys[passive_void] = 0.0

            if last_change >= 0.04:
                precond_cache.reset()

            c_s, c_th, dc_s, dc_th, u_prev, _, _, _ = coupled_compliance_and_adjoint(
                grid, s_fea, t_fea, m_th, rho_phys, E0, E_min, k0, k_min, alpha_cte,
                p, fixed_dofs, sink_nodes, sink_temp, f_mech, q_vec, u0=u_prev, precond_cache=precond_cache,
            )

            obj_val = w_s * (c_s / max(c_s0, 1e-12)) + w_th * (c_th / max(c_th0, 1e-12))
            dobj_dxi = w_s * (dc_s / max(c_s0, 1e-12)) + w_th * (dc_th / max(c_th0, 1e-12))
            if np.any(passive_void):
                dobj_dxi[passive_void] = 0.0
            if oh_cache is not None:
                dobj_dxi = am_overhang_adjoint(dobj_dxi, oh_cache)
            df0 = symmetrize_field(dens_filter.chain_rule(dproj, dobj_dxi), grid, opt.symmetry)

            dv_vec = dv_drho_phys.copy()
            if oh_cache is not None:
                dv_vec = am_overhang_adjoint(dv_vec, oh_cache)
            dv_drho = symmetrize_field(dens_filter.chain_rule(dproj, dv_vec), grid, opt.symmetry)

            con_val = np.array([float(np.mean(rho_phys)) / opt.volume_fraction - 1.0], dtype=np.float64)
            con_grad = (dv_drho / opt.volume_fraction)[None, :]

            rho_next = mma.update(rho, xmin, xmax, df0, con_val, con_grad, move_limit=eff_move)
            rho_next = symmetrize_field(rho_next, grid, opt.symmetry)
            rho_next[passive_solid] = 1.0
            rho_next[passive_void] = 0.0

            last_change = float(np.max(np.abs(rho_next - rho)))
            rho = rho_next
            rel_obj = abs(obj_val - obj_prev) / max(abs(obj_val), 1e-30) if obj_prev is not None else 1.0
            obj_prev = obj_val
            if (stage_it >= 6 and last_change < opt.tol) or (
                stage_it >= 10 and rel_obj < 2e-4 and last_change < 0.04
            ):
                break

    beta_end = float(opt.beta_schedule[-1])
    rho_proj, _ = heaviside_project(dens_filter.apply(rho), beta_end, eta)
    if opt.am_overhang_axis is not None:
        rho_phys, _ = am_overhang_filter(rho_proj, grid, opt.am_overhang_axis)
    else:
        rho_phys = rho_proj
    if np.any(passive_void):
        rho_phys[passive_void] = 0.0

    solid_3d = np.reshape(rho_phys >= 0.5, (grid.nx, grid.ny, grid.nz), order="F")
    labeled_3d, n_comp = label(solid_3d)
    labeled = labeled_3d.reshape(-1, order="F")
    clamp_labels = {int(lbl) for lbl in labeled[clamp_elems] if lbl > 0}
    if not clamp_labels:
        raise TMOptimizationError("zero solid voxels on clamped/sink face")
    req_labels = {int(lbl) for lbl in labeled[req_elems]}
    if 0 in req_labels or not req_labels.issubset(clamp_labels):
        raise TMOptimizationError("mechanical or thermal load region disconnected from anchor/sink")
    detached = (labeled > 0) & (~np.isin(labeled, list(clamp_labels)))
    n_det = int(np.sum(detached))
    if n_det / max(int(np.sum(rho_phys >= 0.5)), 1) >= 0.02:
        raise TMOptimizationError(f"{n_det} solid voxels disconnected from main thermo-mechanical path")
    if n_det > 0:
        rho_phys = rho_phys.copy()
        rho_phys[detached] = 0.0

    unsupported_oh: int | None = None
    if opt.am_overhang_axis is not None:
        unsupported_oh, _ = audit_overhang_45deg(rho_phys, grid, opt.am_overhang_axis)
        if unsupported_oh > 0:
            raise TMOptimizationError(f"AM overhang audit failed: {unsupported_oh} bad voxels")

    c_s, c_th, _, _, u_fin, dT_fin, E_fin, _ = coupled_compliance_and_adjoint(
        grid, s_fea, t_fea, m_th, rho_phys, E0, E_min, k0, k_min, alpha_cte,
        p_final, fixed_dofs, sink_nodes, sink_temp, f_mech, q_vec, u0=u_prev, rtol=1e-7,
    )
    _, _, gp_vm = compute_thermoelastic_stresses(grid, u_fin, dT_fin, E_fin, spec.material.nu, alpha_cte)
    solid_mask = rho_phys >= 0.5
    max_vm = float(np.max(gp_vm[solid_mask]))
    int_mask = solid_mask & stress_mask
    int_vm = float(np.max(gp_vm[int_mask])) if np.any(int_mask) else max_vm
    sf = spec.material.yield_mpa / max_vm if max_vm > 0.0 else float("inf")
    max_temp = float(sink_temp + np.max(dT_fin))
    r_th = float(np.max(dT_fin)) / total_power

    vf_actual = float(np.mean(rho_phys))
    m_nd = discreteness_mnd(rho_phys)
    if abs(vf_actual - opt.volume_fraction) > 0.02:
        raise TMOptimizationError(f"volume fraction drifted: {vf_actual:.4f} vs {opt.volume_fraction:.4f}")
    if m_nd > 5.0:
        raise TMOptimizationError(f"design stayed grey (M_nd = {m_nd:.2f}% > 5.0%)")

    return TMSimpResult(
        rho_phys=rho_phys,
        initial_struct_comp=c_s0,
        final_struct_comp=c_s,
        initial_therm_comp=c_th0,
        final_therm_comp=c_th,
        final_max_temp_c=max_temp,
        sink_temp_c=sink_temp,
        thermal_resistance_k_per_w=r_th,
        max_solid_vm_mpa=max_vm,
        interior_peak_vm_mpa=int_vm,
        safety_factor=sf,
        volume_fraction=vf_actual,
        greyness_mnd_pct=m_nd,
        n_components=int(n_comp),
        pruned_dust_voxels=n_det,
        unsupported_overhangs=unsupported_oh,
        total_iters=total_iters,
        runtime_s=time.perf_counter() - t0,
        r_min_mm=dens_filter.r_min_mm,
    )
