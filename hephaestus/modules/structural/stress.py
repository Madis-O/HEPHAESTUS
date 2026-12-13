#stress.py  differentiable 8-Gauss-point P-norm von Mises stress + exact adjoint
# evaluates all 8 C3D8 Gauss points per voxel so sharp-corner bending peaks can't hide from the centroid.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural.element import elasticity_matrix_unit, shape_gradients_and_B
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
    """compute q-relaxed 8-Gauss-point P-norm von Mises stress and exact adjoint d(sigma_pn)/d(rho_phys)."""
    if not np.any(stress_mask):
        raise ValueError("stress_mask is empty — no elements left to evaluate stress on")

    D_unit = elasticity_matrix_unit(fea.nu)
    b_all, _ = shape_gradients_and_B(grid.dx, grid.dy, grid.dz)  # (8, 6, 24)
    # S_all[g] = E0 * D_unit @ B[g] -> solid-modulus stress at Gauss point g
    s_all = E0 * np.einsum("ij,gjk->gik", D_unit, b_all)  # (8, 6, 24)

    u_elem = u[grid.elem_dofs]  # (n_elem, 24)
    sigma_hat = np.einsum("gik,ek->egi", s_all, u_elem)  # (n_elem, 8, 6)
    vm2 = np.einsum("egi,ij,egj->eg", sigma_hat, _V_MAT, sigma_hat)
    vm_hat = np.sqrt(np.maximum(vm2, 0.0) + 1e-12)  # (n_elem, 8)

    rho_safe = np.maximum(rho_phys, 1e-6)
    rq = rho_safe**q_relax  # (n_elem,)

    s_tilde = np.zeros((grid.n_elem, 8), dtype=np.float64)
    s_tilde[stress_mask] = rq[stress_mask, None] * vm_hat[stress_mask]

    s_vals = s_tilde[stress_mask]
    s_max = float(np.max(s_vals))
    if s_max <= 0.0:
        return StressEval(0.0, 0.0, np.zeros(grid.n_elem, dtype=np.float64))

    # shifted P-norm across all active Gauss points
    scaled = s_vals / s_max
    sum_p = float(np.sum(scaled**p_norm))
    sigma_pn = s_max * (sum_p ** (1.0 / p_norm))

    w_eg = np.zeros((grid.n_elem, 8), dtype=np.float64)
    w_eg[stress_mask] = (s_vals / sigma_pn) ** (p_norm - 1.0)

    # explicit derivative through (rho^q) * vm_hat summed over the 8 Gauss points
    ds_explicit = np.zeros(grid.n_elem, dtype=np.float64)
    active = stress_mask & (rho_phys > 1e-6)
    ds_explicit[active] = (
        q_relax
        * (rho_safe[active] ** (q_relax - 1.0))
        * np.sum(w_eg[active] * vm_hat[active], axis=1)
    )

    # adjoint RHS f_adj = +(d sigma_pn / d u)^T summed across all 8 Gauss points
    dvm_dsigma = np.einsum("egi,ij->egj", sigma_hat, _V_MAT) / vm_hat[:, :, None]  # (n_elem, 8, 6)
    weighted_dvm = (w_eg * rq[:, None])[:, :, None] * dvm_dsigma  # (n_elem, 8, 6)
    fe_adj = np.einsum("egi,gik->ek", weighted_dvm, s_all)  # (n_elem, 24)

    f_adj = np.zeros(grid.n_dof, dtype=np.float64)
    np.add.at(f_adj, grid.elem_dofs[stress_mask], fe_adj[stress_mask])

    lam = fea.solve_rhs(E_elem, f_adj, fixed_dofs, solver="auto", rtol=1e-7)

    # implicit derivative: -lam^T (dK/drho) u
    lam_elem = lam[grid.elem_dofs]
    lam_ke_u = np.einsum("ei,ei->e", lam_elem @ fea.ke_unit, u_elem)
    ds_implicit = -p_simp * (E0 - E_min) * (rho_phys ** (p_simp - 1.0)) * lam_ke_u

    return StressEval(
        sigma_pnorm=sigma_pn,
        max_relaxed_vm=s_max,
        dsigma_drho_phys=ds_explicit + ds_implicit,
    )
