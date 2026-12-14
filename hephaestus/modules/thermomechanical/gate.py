#gate.py  hard coupled thermo-mechanical validation gate vs patch tests and CalculiX
# verifies exact stress-free free expansion, clamped thermal stress, and DC3D8->C3D8 CalculiX parity.

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.structural.fea import (
    FEASolver,
    build_load_vector,
    fixed_dofs_for_boundary,
)
from hephaestus.modules.thermal.fea import ThermalFEASolver, build_heat_vector
from hephaestus.modules.thermomechanical.calculix import run_ccx_thermomechanical
from hephaestus.modules.thermomechanical.coupling import (
    assemble_thermal_load,
    compute_thermoelastic_stresses,
    thermal_load_matrix_unit,
)


class TMValidationGateError(RuntimeError):
    """raised when coupled thermo-mechanical patch tests or CalculiX parity fail."""


@dataclass(frozen=True)
class TMGateReport:
    passed: bool
    disp_err_pct: float
    vm_rel_err_pct: float
    max_temp_err_pct: float
    free_expansion_err_pct: float
    clamped_stress_err_pct: float
    heph_max_temp_c: float
    ccx_max_temp_c: float
    heph_max_vm_mpa: float
    ccx_max_vm_mpa: float
    runtime_s: float


def _check_analytical_patch_tests(E_mpa: float, nu: float, alpha_cte: float) -> tuple[float, float]:
    """verify (1) unconstrained thermal expansion gives zero stress and (2) uniaxial clamp gives -E*alpha*dT."""
    grid = VoxelGrid(4, 2, 2, dx=4.0)
    fea = FEASolver(grid, nu)
    m_th = thermal_load_matrix_unit(grid.dx, grid.dy, grid.dz, nu)
    E_elem = np.full(grid.n_elem, E_mpa, dtype=np.float64)
    dT_val = 100.0
    dT = np.full(grid.n_nodes, dT_val, dtype=np.float64)
    f_th = assemble_thermal_load(grid, E_elem, alpha_cte, dT, m_th)

    # 1) Minimal 6-DOF isostatic rigid-body elimination -> exact free expansion
    c = grid.node_coords
    n0 = int(grid.node_id(0, 0, 0))
    nx1 = int(grid.node_id(grid.nx, 0, 0))
    ny1 = int(grid.node_id(0, grid.ny, 0))
    iso_dofs = np.array([3 * n0, 3 * n0 + 1, 3 * n0 + 2, 3 * nx1 + 1, 3 * nx1 + 2, 3 * ny1 + 2], dtype=np.int64)
    _ = c
    u_free = fea.solve_many(
        E_elem, [f_th], iso_dofs, solver="direct", require_positive_compliance=False
    )[0].u
    u_x_tip = float(np.mean(u_free[3 * grid.face_nodes("x_max")]))
    u_exact = alpha_cte * dT_val * grid.lx
    free_err_pct = abs(u_x_tip - u_exact) / u_exact * 100.0
    _, _, gp_vm_free = compute_thermoelastic_stresses(grid, u_free, dT, E_elem, nu, alpha_cte)
    if float(np.max(gp_vm_free)) > 1e-6:
        raise TMValidationGateError(
            f"free thermal expansion left spurious von Mises stress {float(np.max(gp_vm_free)):.3e} MPa"
        )

    # 2) Uniaxial clamp in X on both ends (lateral y/z free except 3 rigid modes) -> sxx = -E * alpha * dT
    fix_list = list(3 * grid.face_nodes("x_min")) + list(3 * grid.face_nodes("x_max"))
    fix_list.extend([3 * n0 + 1, 3 * n0 + 2, 3 * ny1 + 2])
    clamp_dofs = np.unique(np.asarray(fix_list, dtype=np.int64))
    u_clamp = fea.solve_many(
        E_elem, [f_th], clamp_dofs, solver="direct", require_positive_compliance=False
    )[0].u
    _, gp_s, _ = compute_thermoelastic_stresses(grid, u_clamp, dT, E_elem, nu, alpha_cte)
    sxx_mean = float(np.mean(gp_s[:, :, 0]))
    sxx_exact = -E_mpa * alpha_cte * dT_val
    clamp_err_pct = abs(sxx_mean - sxx_exact) / abs(sxx_exact) * 100.0
    return free_err_pct, clamp_err_pct


def run_tm_validation_gate(spec: Spec) -> TMGateReport:
    """run analytical thermo-elastic patch tests + full-mesh CalculiX coupled gate."""
    t0 = time.perf_counter()
    if spec.material.k_w_per_m_k is None or spec.material.alpha_cte is None:
        raise TMValidationGateError("thermomechanical gate requires material.k_w_per_m_k and material.alpha_cte")

    ds = spec.design_space
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    E0 = spec.material.E_mpa
    nu = spec.material.nu
    alpha = spec.material.alpha_cte
    k_si = spec.material.k_w_per_m_k
    k_mm = k_si / 1000.0

    free_err, clamp_err = _check_analytical_patch_tests(E0, nu, alpha)
    if free_err > 1e-4 or clamp_err > 1e-4:
        raise TMValidationGateError(
            f"thermo-elastic patch test failed: free={free_err:.3e}%, clamp={clamp_err:.3e}%"
        )

    sink_nodes = grid.boundary_nodes(spec.boundary)
    sink_temp = spec.boundary.sink_temp_c
    q_vec = build_heat_vector(grid, spec.heat_loads)
    t_fea = ThermalFEASolver(grid)
    th_res = t_fea.solve(np.full(grid.n_elem, k_mm), q_vec, sink_nodes, sink_temp_c=sink_temp, solver="auto")
    dT = th_res.T - sink_temp

    E_elem = np.full(grid.n_elem, E0, dtype=np.float64)
    m_th = thermal_load_matrix_unit(grid.dx, grid.dy, grid.dz, nu)
    f_mech = build_load_vector(grid, spec.loads)
    f_th = assemble_thermal_load(grid, E_elem, alpha, dT, m_th)
    fix_dofs = fixed_dofs_for_boundary(grid, spec.boundary)

    s_fea = FEASolver(grid, nu)
    st_res = s_fea.solve(E_elem, f_mech + f_th, fix_dofs, solver="auto")
    _, _, gp_vm = compute_thermoelastic_stresses(grid, st_res.u, dT, E_elem, nu, alpha)

    lc0 = spec.loads[0]
    tip_nodes, _ = grid.region_nodes_and_weights(lc0.face, lc0.region, lc0.box_min_mm, lc0.box_max_mm)
    ccx_res = run_ccx_thermomechanical(
        grid=grid,
        E_mpa=E0,
        nu=nu,
        alpha_cte=alpha,
        k_w_per_m_k=k_si,
        fixed_nodes_0=sink_nodes,
        sink_nodes_0=sink_nodes,
        sink_temp_c=sink_temp,
        f_mech_global=f_mech,
        q_global=q_vec,
        tip_nodes_0=tip_nodes,
    )

    temp_err_pct = abs(th_res.delta_t_c - ccx_res.delta_t_c) / max(abs(ccx_res.delta_t_c), 1e-9) * 100.0
    axis = int(np.argmax(np.abs(lc0.force_n)))
    heph_tip = float(np.mean(st_res.u[3 * tip_nodes + axis]))
    ccx_tip = float(np.mean(ccx_res.tip_disp[:, axis]))
    disp_err_pct = abs(heph_tip - ccx_tip) / max(abs(ccx_tip), 1e-12) * 100.0

    # interior stress parity excluding clamped & loaded boundary faces
    bnd_elems = set(int(e) for e in grid.boundary_elements(spec.boundary))
    bnd_elems.update(int(e) for e in grid.face_elements(lc0.face))
    int_mask = np.ones(grid.n_elem, dtype=bool)
    for e in bnd_elems:
        int_mask[e] = False
    if not np.any(int_mask):
        int_mask[:] = True

    vm_rel_err_pct = float(
        np.linalg.norm(gp_vm[int_mask] - ccx_res.gp_vm[int_mask])
        / max(np.linalg.norm(ccx_res.gp_vm[int_mask]), 1e-9)
        * 100.0
    )

    if temp_err_pct > 1.0 or disp_err_pct > 2.0 or vm_rel_err_pct > 5.0:
        raise TMValidationGateError(
            f"coupled CalculiX parity failed: dT_err={temp_err_pct:.3f}%, "
            f"disp_err={disp_err_pct:.3f}%, vm_err={vm_rel_err_pct:.3f}%"
        )

    return TMGateReport(
        passed=True,
        disp_err_pct=disp_err_pct,
        vm_rel_err_pct=vm_rel_err_pct,
        max_temp_err_pct=temp_err_pct,
        free_expansion_err_pct=free_err,
        clamped_stress_err_pct=clamp_err,
        heph_max_temp_c=th_res.max_temp_c,
        ccx_max_temp_c=ccx_res.max_temp_c,
        heph_max_vm_mpa=float(np.max(gp_vm)),
        ccx_max_vm_mpa=ccx_res.max_vm_mpa,
        runtime_s=time.perf_counter() - t0,
    )
