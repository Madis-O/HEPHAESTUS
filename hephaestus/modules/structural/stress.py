#stress.py  differentiable P-norm von Mises stress + exact adjoint sensitivity
# lets SIMP+MMA cap peak stresses around corners/bores instead of blind stiffness-only chasing.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural.element import _NODE_SIGNS, elasticity_matrix_unit
from hephaestus.modules.structural.fea import FEASolver

# Voigt von Mises matrix V in [sxx, syy, szz, sxy, syz, sxz] order: vm^2 = s^T V s
_V_MAT = np.array(
    [
        [1.0, -0.5, -0.5, 0.0, 0.0, 0.0],
        [-0.5, 1.0, -0.5, 0.0, 0.0, 0.0],
        [-0.5, -0.5, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class StressEval:
    sigma_pnorm: float
    max_relaxed_vm: float
    dsigma_drho_phys: np.ndarray


def centroid_B_matrix(dx: float, dy: float, dz: float) -> np.ndarray:
    """6x24 strain-displacement matrix B0 evaluated at C3D8 element center (0, 0, 0)."""
    dN_dx = _NODE_SIGNS[:, 0] / (4.0 * dx)
    dN_dy = _NODE_SIGNS[:, 1] / (4.0 * dy)
    dN_dz = _NODE_SIGNS[:, 2] / (4.0 * dz)

    B0 = np.zeros((6, 24), dtype=np.float64)
    for a in range(8):
        c0 = 3 * a
        nx, ny, nz = dN_dx[a], dN_dy[a], dN_dz[a]
        B0[0, c0 + 0] = nx
        B0[1, c0 + 1] = ny
        B0[2, c0 + 2] = nz
        B0[3, c0 + 0] = ny
        B0[3, c0 + 1] = nx
        B0[4, c0 + 1] = nz
        B0[4, c0 + 2] = ny
        B0[5, c0 + 0] = nz
        B0[5, c0 + 2] = nx
    return B0


def pnorm_stress_and_adjoint(
    grid: VoxelGrid,
    fea: FEASolver,
    u: np.ndarray,
    rho_phys: np.ndarray,
    E_elem: np.ndarray,
    E0: float,
    E_min: float,
    p_simp: float,
    fixed_dofs: np.ndarray,
    stress_mask: np.ndarray,
    p_norm: float = 8.0,
    q_relax: float = 0.5,
) -> StressEval:
    """compute q-relaxed centroid P-norm von Mises stress and exact adjoint d(sigma_pn)/d(rho_phys)."""
    if not np.any(stress_mask):
        raise ValueError("stress_mask is empty — no elements left to evaluate stress on")

    D_unit = elasticity_matrix_unit(fea.nu)
    B0 = centroid_B_matrix(grid.dx, grid.dy, grid.dz)
    S0 = E0 * (D_unit @ B0)  # (6, 24): solid-modulus centroid stress per unit disp

    u_elem = u[grid.elem_dofs]  # (n_elem, 24)
    sigma_hat = u_elem @ S0.T   # (n_elem, 6)
    vm2 = np.sum((sigma_hat @ _V_MAT) * sigma_hat, axis=1)
    vm_hat = np.sqrt(np.maximum(vm2, 0.0) + 1e-12)

    rho_safe = np.maximum(rho_phys, 1e-6)
    s_tilde = np.zeros(grid.n_elem, dtype=np.float64)
    s_tilde[stress_mask] = (rho_safe[stress_mask] ** q_relax) * vm_hat[stress_mask]

    s_max = float(np.max(s_tilde[stress_mask]))
    if s_max <= 0.0:
        return StressEval(0.0, 0.0, np.zeros(grid.n_elem, dtype=np.float64))

    # shifted P-norm prevents overflow when p_norm is large
    scaled = s_tilde[stress_mask] / s_max
    sum_p = float(np.sum(scaled**p_norm))
    sigma_pn = s_max * (sum_p ** (1.0 / p_norm))

    w_e = np.zeros(grid.n_elem, dtype=np.float64)
    w_e[stress_mask] = (s_tilde[stress_mask] / sigma_pn) ** (p_norm - 1.0)

    # explicit derivative through (rho^q) * vm_hat
    ds_explicit = np.zeros(grid.n_elem, dtype=np.float64)
    active = stress_mask & (rho_phys > 1e-6)
    ds_explicit[active] = (
        w_e[active] * q_relax * (rho_safe[active] ** (q_relax - 1.0)) * vm_hat[active]
    )

    # adjoint RHS f_adj = +(d sigma_pn / d u)^T
    dvm_dsigma = (sigma_hat @ _V_MAT) / vm_hat[:, None]  # (n_elem, 6)
    scale_u = w_e * (rho_safe**q_relax)
    fe_adj = scale_u[:, None] * (dvm_dsigma @ S0)       # (n_elem, 24)

    f_adj = np.zeros(grid.n_dof, dtype=np.float64)
    np.add.at(f_adj, grid.elem_dofs[stress_mask], fe_adj[stress_mask])

    lam = fea.solve_rhs(E_elem, f_adj, fixed_dofs, solver="auto", rtol=1e-7)

    # implicit derivative: -lam^T (dK/drho) u = -p*(E0 - E_min)*rho^(p-1) * lam_e^T Ke_unit u_e
    lam_elem = lam[grid.elem_dofs]
    lam_ke_u = np.einsum("ei,ei->e", lam_elem @ fea.ke_unit, u_elem)
    ds_implicit = -p_simp * (E0 - E_min) * (rho_phys ** (p_simp - 1.0)) * lam_ke_u

    return StressEval(
        sigma_pnorm=sigma_pn,
        max_relaxed_vm=s_max,
        dsigma_drho_phys=ds_explicit + ds_implicit,
    )
