#element.py  C3D8 8-node linear hex brick element math
# 2x2x2 Gauss quadrature stiffness, B-matrices, and Gauss-point von Mises stress.

from __future__ import annotations

import numpy as np

from hephaestus.core.grid import VoxelGrid

# natural coords of the 8 C3D8 corners in Abaqus/CalculiX local node order:
# bottom face CCW (-z), then top face CCW (+z)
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

# 2x2x2 Gauss-Legendre integration points at +-1/sqrt(3)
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


def gauss_points() -> np.ndarray:
    """return (8, 3) natural coordinates (xi, eta, zeta) of the 2x2x2 Gauss points."""
    return _GAUSS_PTS.copy()


def shape_functions(xi: float, eta: float, zeta: float) -> np.ndarray:
    """evaluate the 8 trilinear brick shape functions N_i(xi, eta, zeta)."""
    sx = _NODE_SIGNS[:, 0]
    sy = _NODE_SIGNS[:, 1]
    sz = _NODE_SIGNS[:, 2]
    return 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta)


def elasticity_matrix_unit(nu: float) -> np.ndarray:
    """6x6 isotropic Hooke matrix D at E = 1.0 in Voigt order [xx, yy, zz, xy, yz, xz]."""
    if nu < 0.0 or nu >= 0.5:
        raise ValueError(f"nu must be in [0.0, 0.5), got {nu}")
    c = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu))
    lam = 1.0 - nu
    shear = 0.5 * (1.0 - 2.0 * nu)
    return c * np.array(
        [
            [lam, nu, nu, 0.0, 0.0, 0.0],
            [nu, lam, nu, 0.0, 0.0, 0.0],
            [nu, nu, lam, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, shear, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, shear, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, shear],
        ],
        dtype=np.float64,
    )


def shape_gradients_and_B(dx: float, dy: float, dz: float) -> tuple[np.ndarray, float]:
    """compute (8, 6, 24) strain-displacement B matrices at the 8 Gauss points and detJ.

    because every voxel is an axis-aligned brick of size (dx, dy, dz),
    the Jacobian is constant diagonal diag(dx/2, dy/2, dz/2) everywhere.
    """
    det_j = 0.125 * dx * dy * dz
    inv_jx = 2.0 / dx
    inv_jy = 2.0 / dy
    inv_jz = 2.0 / dz

    sx = _NODE_SIGNS[:, 0]
    sy = _NODE_SIGNS[:, 1]
    sz = _NODE_SIGNS[:, 2]

    b_all = np.zeros((8, 6, 24), dtype=np.float64)
    for g, (xi, eta, zeta) in enumerate(_GAUSS_PTS):
        dN_dxi = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta)
        dN_deta = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta)
        dN_dzeta = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz

        dN_dx = dN_dxi * inv_jx
        dN_dy = dN_deta * inv_jy
        dN_dz = dN_dzeta * inv_jz

        B = b_all[g]
        for a in range(8):
            c0 = 3 * a
            nx, ny, nz = dN_dx[a], dN_dy[a], dN_dz[a]
            # Voigt strain: [exx, eyy, ezz, gamma_xy, gamma_yz, gamma_xz]
            B[0, c0 + 0] = nx
            B[1, c0 + 1] = ny
            B[2, c0 + 2] = nz
            B[3, c0 + 0] = ny
            B[3, c0 + 1] = nx
            B[4, c0 + 1] = nz
            B[4, c0 + 2] = ny
            B[5, c0 + 0] = nz
            B[5, c0 + 2] = nx
    return b_all, det_j


def stiffness_matrix_unit(dx: float, dy: float, dz: float, nu: float) -> np.ndarray:
    """24x24 C3D8 element stiffness matrix Ke at E = 1.0.

    all voxels share the exact same shape, so we integrate Ke once and just scale by E_e.
    """
    D = elasticity_matrix_unit(nu)
    b_all, det_j = shape_gradients_and_B(dx, dy, dz)
    ke = np.zeros((24, 24), dtype=np.float64)
    for g in range(8):
        B = b_all[g]
        # weight at each 2x2x2 Gauss point is 1.0 * 1.0 * 1.0 = 1.0
        ke += (B.T @ D @ B) * det_j
    return 0.5 * (ke + ke.T)


def von_mises(stress: np.ndarray) -> np.ndarray:
    """von Mises scalar stress from Voigt [sxx, syy, szz, sxy, syz, sxz] along last axis."""
    sxx = stress[..., 0]
    syy = stress[..., 1]
    szz = stress[..., 2]
    sxy = stress[..., 3]
    syz = stress[..., 4]
    sxz = stress[..., 5]
    vm2 = 0.5 * (
        (sxx - syy) ** 2
        + (syy - szz) ** 2
        + (szz - sxx) ** 2
        + 6.0 * (sxy**2 + syz**2 + sxz**2)
    )
    return np.sqrt(np.maximum(vm2, 0.0))


def compute_gauss_stresses(
    grid: VoxelGrid, u: np.ndarray, E_elem: np.ndarray, nu: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """compute physical (x,y,z), Voigt stress, and von Mises at all 8 Gauss points per element.

    returns:
        gp_coords: (n_elem, 8, 3)
        gp_stress: (n_elem, 8, 6)
        gp_vm:     (n_elem, 8)
    """
    D_unit = elasticity_matrix_unit(nu)
    b_all, _ = shape_gradients_and_B(grid.dx, grid.dy, grid.dz)
    # DB_all: (8, 6, 24) so stress = E_e * DB @ u_e
    db_all = np.einsum("ij,gjk->gik", D_unit, b_all)

    u_elem = u[grid.elem_dofs]  # (n_elem, 24)
    # strain/stress at E=1: (n_elem, 8, 6)
    stress_unit = np.einsum("gik,ek->egi", db_all, u_elem)
    gp_stress = stress_unit * E_elem[:, None, None]
    gp_vm = von_mises(gp_stress)

    # physical Gauss point coordinates via shape functions on elem corner coords
    N_gp = np.array([shape_functions(xi, eta, zeta) for xi, eta, zeta in _GAUSS_PTS])  # (8, 8)
    elem_xyz = grid.node_coords[grid.elem_nodes]  # (n_elem, 8, 3)
    gp_coords = np.einsum("ga,ead->egd", N_gp, elem_xyz)

    return gp_coords, gp_stress, gp_vm
