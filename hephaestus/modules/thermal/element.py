#element.py  DC3D8 8-node linear hex thermal conduction element math
# 2x2x2 Gauss quadrature conductivity matrix Ke (8x8) and Gauss-point heat flux recovery.

from __future__ import annotations

import numpy as np

from hephaestus.core.grid import VoxelGrid

_NODE_SIGNS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=np.float64,
)

_GP = 1.0 / np.sqrt(3.0)
_GAUSS_PTS = np.array(
    [
        [-_GP, -_GP, -_GP],
        [+_GP, -_GP, -_GP],
        [-_GP, +_GP, -_GP],
        [+_GP, +_GP, -_GP],
        [-_GP, -_GP, +_GP],
        [+_GP, -_GP, +_GP],
        [-_GP, +_GP, +_GP],
        [+_GP, +_GP, +_GP],
    ],
    dtype=np.float64,
)


def shape_grad_matrix(dx: float, dy: float, dz: float) -> tuple[np.ndarray, float]:
    """return (b_therm_all (8, 3, 8), det_j) evaluating grad(T) = B_T @ T_e at all 8 Gauss points."""
    det_j = 0.125 * dx * dy * dz
    inv_jx = 2.0 / dx
    inv_jy = 2.0 / dy
    inv_jz = 2.0 / dz

    sx = _NODE_SIGNS[:, 0]
    sy = _NODE_SIGNS[:, 1]
    sz = _NODE_SIGNS[:, 2]

    b_all = np.zeros((8, 3, 8), dtype=np.float64)
    for g, (xi, eta, zeta) in enumerate(_GAUSS_PTS):
        dN_dx = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) * inv_jx
        dN_dy = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta) * inv_jy
        dN_dz = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz * inv_jz
        b_all[g, 0, :] = dN_dx
        b_all[g, 1, :] = dN_dy
        b_all[g, 2, :] = dN_dz
    return b_all, det_j


def conductivity_matrix_unit(dx: float, dy: float, dz: float) -> np.ndarray:
    """8x8 DC3D8 element conductivity matrix Ke at thermal conductivity k = 1.0."""
    b_all, det_j = shape_grad_matrix(dx, dy, dz)
    ke = np.zeros((8, 8), dtype=np.float64)
    for g in range(8):
        B = b_all[g]
        ke += (B.T @ B) * det_j
    return 0.5 * (ke + ke.T)


def compute_gauss_heat_flux(
    grid: VoxelGrid, T: np.ndarray, k_elem: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """compute physical coords, Fourier heat flux q = -k * grad(T) [W/mm^2], and |q| at 8 GPs."""
    b_all, _ = shape_grad_matrix(grid.dx, grid.dy, grid.dz)  # (8, 3, 8)
    T_elem = T[grid.elem_nodes]  # (n_elem, 8)
    grad_T = np.einsum("gik,ek->egi", b_all, T_elem)  # (n_elem, 8, 3)
    gp_flux = -k_elem[:, None, None] * grad_T
    gp_flux_mag = np.linalg.norm(gp_flux, axis=2)

    sx = _NODE_SIGNS[:, 0]
    sy = _NODE_SIGNS[:, 1]
    sz = _NODE_SIGNS[:, 2]
    N_gp = np.array(
        [0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta) for xi, eta, zeta in _GAUSS_PTS]
    )
    elem_xyz = grid.node_coords[grid.elem_nodes]
    gp_coords = np.einsum("ga,ead->egd", N_gp, elem_xyz)
    return gp_coords, gp_flux, gp_flux_mag
