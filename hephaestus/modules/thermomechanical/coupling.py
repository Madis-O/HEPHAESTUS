#coupling.py  consistent C3D8 thermo-elastic load matrix M_th (24x8) and thermal stress recovery
# exact 2x2x2 Gauss integration of E*alpha*(B^T D m N) dV and sigma = E D (eps - alpha*dT*m).

from __future__ import annotations

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural.element import (
    elasticity_matrix_unit,
    gauss_points,
    shape_functions,
    shape_gradients_and_B,
    von_mises,
)

_THERMAL_MASK = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def thermal_load_matrix_unit(dx: float, dy: float, dz: float, nu: float) -> np.ndarray:
    """24x8 matrix mapping nodal dT_e to unit-modulus thermal load: f_th_e = (E_e * alpha) * (M_th @ dT_e)."""
    D_unit = elasticity_matrix_unit(nu)
    Dm = D_unit @ _THERMAL_MASK  # (6,)
    b_all, det_j = shape_gradients_and_B(dx, dy, dz)  # (8, 6, 24)
    gps = gauss_points()
    m_th = np.zeros((24, 8), dtype=np.float64)
    for g in range(8):
        N_g = shape_functions(float(gps[g, 0]), float(gps[g, 1]), float(gps[g, 2]))
        bt_dm = b_all[g].T @ Dm  # (24,)
        m_th += np.outer(bt_dm, N_g) * det_j
    return m_th


def assemble_thermal_load(
    grid: VoxelGrid,
    E_elem: np.ndarray,
    alpha_cte: float,
    dT: np.ndarray,
    m_th_unit: np.ndarray,
) -> np.ndarray:
    """assemble global consistent nodal thermal expansion force vector f_th (shape (n_dof,))."""
    dT_elem = dT[grid.elem_nodes]  # (n_elem, 8)
    f_th_elem = (E_elem * float(alpha_cte))[:, None] * (dT_elem @ m_th_unit.T)  # (n_elem, 24)
    f_th = np.zeros(grid.n_dof, dtype=np.float64)
    np.add.at(f_th, grid.elem_dofs, f_th_elem)
    return f_th


def compute_thermoelastic_stresses(
    grid: VoxelGrid,
    u: np.ndarray,
    dT: np.ndarray,
    E_elem: np.ndarray,
    nu: float,
    alpha_cte: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """compute physical coords, Voigt thermo-elastic stress, and von Mises at all 8 Gauss points."""
    D_unit = elasticity_matrix_unit(nu)
    b_all, _ = shape_gradients_and_B(grid.dx, grid.dy, grid.dz)
    gps = gauss_points()
    N_gp = np.array([shape_functions(float(g[0]), float(g[1]), float(g[2])) for g in gps])  # (8, 8)

    u_elem = u[grid.elem_dofs]  # (n_elem, 24)
    dT_elem = dT[grid.elem_nodes]  # (n_elem, 8)
    eps_tot = np.einsum("gik,ek->egi", b_all, u_elem)  # (n_elem, 8, 6)
    dT_gp = np.einsum("ga,ea->eg", N_gp, dT_elem)  # (n_elem, 8)
    eps_mech = eps_tot - (float(alpha_cte) * dT_gp)[:, :, None] * _THERMAL_MASK[None, None, :]

    gp_stress = np.einsum("ij,egj->egi", D_unit, eps_mech) * E_elem[:, None, None]
    gp_vm = von_mises(gp_stress)

    elem_xyz = grid.node_coords[grid.elem_nodes]  # (n_elem, 8, 3)
    gp_coords = np.einsum("ga,ead->egd", N_gp, elem_xyz)
    return gp_coords, gp_stress, gp_vm
