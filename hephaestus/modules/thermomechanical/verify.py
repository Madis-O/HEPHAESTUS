#verify.py  independent post-optimization CalculiX DC3D8->C3D8 verification on solid-only geometry
# strips voids and compares pure-solid temperature, tip deflection, and thermo-elastic von Mises stress.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.structural.fea import (
    FEASolver,
    build_load_vectors,
    fixed_dofs_for_boundary,
)
from hephaestus.modules.thermal.fea import ThermalFEASolver, build_heat_vector
from hephaestus.modules.thermomechanical.calculix import run_ccx_thermomechanical
from hephaestus.modules.thermomechanical.coupling import assemble_thermal_load, thermal_load_matrix_unit
from hephaestus.modules.thermomechanical.simp import TMSimpResult


class TMVerifyError(RuntimeError):
    """raised when pure-solid CalculiX thermo-mechanical verify drifts past tolerance."""


@dataclass(frozen=True)
class TMVerifyReport:
    n_solid_elems: int
    heph_max_temp_c: float
    ccx_max_temp_c: float
    temp_gap_pct: float
    heph_tip_disp_mm: float
    ccx_tip_disp_mm: float
    disp_gap_pct: float
    ccx_max_vm_mpa: float
    ccx_safety_factor: float
    ccx_runtime_s: float


def verify_tm_with_calculix(
    spec: Spec,
    grid: VoxelGrid,
    simp_res: TMSimpResult,
    max_gap_pct: float = 10.0,
) -> TMVerifyReport:
    """run sequential CalculiX DC3D8 -> C3D8 on solid voxels (>= 0.5) and fail loud on drift."""
    if spec.material.k_w_per_m_k is None or spec.material.alpha_cte is None:
        raise TMVerifyError("material.k_w_per_m_k and material.alpha_cte missing")

    solid_mask = simp_res.rho_phys >= 0.5
    if not np.any(solid_mask):
        raise TMVerifyError("zero solid voxels in thermo-mechanical result")

    E0 = spec.material.E_mpa
    nu = spec.material.nu
    alpha = spec.material.alpha_cte
    k_si = spec.material.k_w_per_m_k
    k_mm = k_si / 1000.0
    k_min = spec.optimize.k_min_ratio * k_mm
    p_end = float(spec.optimize.penalty_schedule[-1])

    sink_nodes = grid.boundary_nodes(spec.boundary)
    sink_temp = spec.boundary.sink_temp_c
    has_vol = any(hl.kind == "volumetric" for hl in spec.heat_loads)
    q_vec = build_heat_vector(grid, spec.heat_loads, passive_void=(~solid_mask if has_vol else None))

    load_pairs = build_load_vectors(grid, spec.loads)
    f_mech = np.zeros(grid.n_dof, dtype=np.float64)
    w_tot = sum(lc.weight for lc, _ in load_pairs)
    for lc, fk in load_pairs:
        f_mech += (lc.weight / w_tot) * fk

    k_elem = k_min + (simp_res.rho_phys**p_end) * (k_mm - k_min)
    E_elem = 1e-9 * E0 + (simp_res.rho_phys**p_end) * (E0 * (1.0 - 1e-9))
    dT = ThermalFEASolver(grid).solve(k_elem, q_vec, sink_nodes, sink_temp_c=sink_temp, rtol=1e-7).T - sink_temp
    m_th = thermal_load_matrix_unit(grid.dx, grid.dy, grid.dz, nu)
    f_th = assemble_thermal_load(grid, E_elem, alpha, dT, m_th)
    u_heph = FEASolver(grid, nu).solve(
        E_elem, f_mech + f_th, fixed_dofs_for_boundary(grid, spec.boundary), rtol=1e-7
    ).u

    lc0 = spec.loads[0]
    tip_nodes, _ = grid.region_nodes_and_weights(lc0.face, lc0.region, lc0.box_min_mm, lc0.box_max_mm)
    active_nodes = np.unique(grid.elem_nodes[solid_mask])
    active_tip = tip_nodes[np.isin(tip_nodes, active_nodes)]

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
        tip_nodes_0=active_tip,
        active_elem_mask=solid_mask,
    )

    heph_dt = simp_res.final_max_temp_c - sink_temp
    temp_gap = abs(heph_dt - ccx_res.delta_t_c) / max(abs(ccx_res.delta_t_c), 1e-9) * 100.0
    axis = int(np.argmax(np.abs(lc0.force_n)))
    heph_tip = float(np.mean(u_heph[3 * active_tip + axis]))
    ccx_tip = float(np.mean(ccx_res.tip_disp[:, axis]))
    disp_gap = abs(heph_tip - ccx_tip) / max(abs(ccx_tip), 1e-12) * 100.0

    if temp_gap > max_gap_pct or disp_gap > max_gap_pct:
        raise TMVerifyError(
            f"solid-only CalculiX verify drifted: temp_gap={temp_gap:.2f}%, disp_gap={disp_gap:.2f}%"
        )

    sf = spec.material.yield_mpa / ccx_res.max_vm_mpa if ccx_res.max_vm_mpa > 0.0 else float("inf")
    return TMVerifyReport(
        n_solid_elems=int(np.sum(solid_mask)),
        heph_max_temp_c=simp_res.final_max_temp_c,
        ccx_max_temp_c=ccx_res.max_temp_c,
        temp_gap_pct=temp_gap,
        heph_tip_disp_mm=heph_tip,
        ccx_tip_disp_mm=ccx_tip,
        disp_gap_pct=disp_gap,
        ccx_max_vm_mpa=ccx_res.max_vm_mpa,
        ccx_safety_factor=sf,
        ccx_runtime_s=ccx_res.runtime_s,
    )
