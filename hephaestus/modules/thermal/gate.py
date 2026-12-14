#gate.py  hard thermal physics validation gate vs CalculiX (DC3D8) and 1D Fourier law
# blocks thermal optimization until our DC3D8 temperatures match CalculiX <= 1% and 1D Fourier is exact.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import HeatLoad, Spec
from hephaestus.modules.thermal.calculix import run_ccx_thermal
from hephaestus.modules.thermal.fea import ThermalFEASolver, build_heat_vector


class ThermalValidationGateError(RuntimeError):
    """raised when thermal DC3D8 solver drifts from CalculiX or 1D Fourier conduction."""


@dataclass(frozen=True)
class ThermalGateReport:
    passed: bool
    max_temp_err_pct: float
    temp_rel_l2_err_pct: float
    heph_max_temp_c: float
    ccx_max_temp_c: float
    fourier_1d_err_pct: float
    amg_parity_err: float
    heph_runtime_s: float
    ccx_runtime_s: float


def _check_fourier_1d() -> float:
    grid = VoxelGrid(10, 2, 2, dx=4.0)
    k_si = 167.0
    k_mm = k_si / 1000.0
    k_elem = np.full(grid.n_elem, k_mm, dtype=np.float64)
    power_w = 100.0
    sink_temp = 25.0
    q_vec = build_heat_vector(
        grid, [HeatLoad(name="end_flux", kind="surface", power_w=power_w, face="x_max", region="full_face")]
    )
    sink_nodes = grid.face_nodes("x_min")
    res = ThermalFEASolver(grid).solve(k_elem, q_vec, sink_nodes, sink_temp_c=sink_temp, solver="direct")

    tip_nodes = grid.face_nodes("x_max")
    dt_heph = float(np.mean(res.T[tip_nodes] - sink_temp))
    dt_exact = power_w * grid.lx / (k_mm * (grid.ly * grid.lz))
    return abs(dt_heph - dt_exact) / dt_exact * 100.0


def run_thermal_validation_gate(spec: Spec) -> ThermalGateReport:
    """run thermal gate on full grid vs CalculiX DC3D8, AMG parity, and 1D Fourier exactness."""
    if spec.material.k_w_per_m_k is None:
        raise ThermalValidationGateError("material.k_w_per_m_k must be set for thermal physics")

    ds = spec.design_space
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    k_si = spec.material.k_w_per_m_k
    k_mm = k_si / 1000.0
    k_elem = np.full(grid.n_elem, k_mm, dtype=np.float64)

    sink_nodes = grid.boundary_nodes(spec.boundary)
    sink_temp = spec.boundary.sink_temp_c
    q_vec = build_heat_vector(grid, spec.heat_loads)

    t_fea = ThermalFEASolver(grid)
    res_dir = t_fea.solve(k_elem, q_vec, sink_nodes, sink_temp_c=sink_temp, solver="direct")
    res_amg = t_fea.solve(k_elem, q_vec, sink_nodes, sink_temp_c=sink_temp, solver="amg")
    amg_parity = float(
        np.linalg.norm(res_dir.T - res_amg.T) / max(np.linalg.norm(res_dir.T - sink_temp), 1e-12)
    )
    if amg_parity > 1e-5:
        raise ThermalValidationGateError(
            f"thermal AMG-CG diverged from direct LU by {amg_parity:.2e} (> 1e-5)"
        )

    ccx_res = run_ccx_thermal(grid, k_si, sink_nodes, sink_temp, q_vec)
    max_temp_err_pct = abs(res_dir.delta_t_c - ccx_res.delta_t_c) / max(abs(ccx_res.delta_t_c), 1e-9) * 100.0
    l2_err_pct = float(
        np.linalg.norm(res_dir.T - ccx_res.T) / max(np.linalg.norm(ccx_res.T - sink_temp), 1e-9) * 100.0
    )

    if max_temp_err_pct > 1.0:
        raise ThermalValidationGateError(
            f"thermal peak dT error {max_temp_err_pct:.4f}% exceeds 1.0% gate vs CalculiX DC3D8"
        )
    if l2_err_pct > 1.0:
        raise ThermalValidationGateError(
            f"thermal field L2 error {l2_err_pct:.4f}% exceeds 1.0% gate vs CalculiX DC3D8"
        )

    fourier_err = _check_fourier_1d()
    if fourier_err > 1e-4:
        raise ThermalValidationGateError(
            f"1D Fourier conduction error {fourier_err:.4e}% exceeds 1e-4% gate"
        )

    return ThermalGateReport(
        passed=True,
        max_temp_err_pct=max_temp_err_pct,
        temp_rel_l2_err_pct=l2_err_pct,
        heph_max_temp_c=res_dir.max_temp_c,
        ccx_max_temp_c=ccx_res.max_temp_c,
        fourier_1d_err_pct=fourier_err,
        amg_parity_err=amg_parity,
        heph_runtime_s=res_dir.solve_time_s,
        ccx_runtime_s=ccx_res.runtime_s,
    )
