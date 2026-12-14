#galerkin.py  Galerkin coarse levels for the MGCG solver (K_coarse = P^T K P)
# averaging E onto coarse cells smears thin struts into grey mush and mgcg stops converging on real designs.
# this builds the coarse stiffness from the fine one through the same trilinear P the C kernel uses.

from __future__ import annotations

import numpy as np
from scipy import sparse

# C3D8 local node order, same as grid.elem_nodes (bottom ccw, top ccw)
_LOCAL = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))


def child_blocks(ke_unit: np.ndarray, stride: tuple[int, int, int]) -> np.ndarray:
    """Q^T Ke Q for every child cell inside one coarse cell. (n_child, 576), child a fastest then b then c."""
    sx, sy, sz = stride
    out = []
    for c in range(sz):
        for b in range(sy):
            for a in range(sx):
                Q = np.zeros((24, 24))
                for i, (li, lj, lk) in enumerate(_LOCAL):          # fine node of this child
                    t = ((a + li) / sx, (b + lj) / sy, (c + lk) / sz)
                    for j, (ci, cj, ck) in enumerate(_LOCAL):      # coarse node it interpolates from
                        w = (t[0] if ci else 1 - t[0]) * (t[1] if cj else 1 - t[1]) * (t[2] if ck else 1 - t[2])
                        for d in range(3):
                            Q[3 * i + d, 3 * j + d] = w
                out.append((Q.T @ ke_unit @ Q).ravel())
    return np.asarray(out)


def level1_matrix(e_fine, fine_dims, stride, blocks, coarse_rows, coarse_cols, n_coarse_dof):
    """exact P^T K0 P straight from fine E, never assembles the fine K (that's what eats the RAM)."""
    nx, ny, nz = fine_dims
    sx, sy, sz = stride
    e_blk = np.reshape(e_fine, (sx, nx // sx, sy, ny // sy, sz, nz // sz), order="F")
    n_ce = (nx // sx) * (ny // sy) * (nz // sz)
    e_child = np.transpose(e_blk, (1, 3, 5, 0, 2, 4)).reshape((n_ce, sx * sy * sz), order="F")
    vals = (e_child @ blocks).ravel()
    K = sparse.coo_matrix((vals, (coarse_rows, coarse_cols)), shape=(n_coarse_dof, n_coarse_dof)).tocsr()
    K.sum_duplicates()
    return K


def _p1d(n_fine: int, s: int) -> sparse.csr_matrix:
    """1D node prolongation, stride 1 = identity, stride 2 = even copies, odd halves (same as c3d8_prolong_add)"""
    if s == 1:
        return sparse.identity(n_fine + 1, format="csr")
    rows, cols, vals = [], [], []
    for i in range(n_fine + 1):
        if i % 2 == 0:
            rows.append(i); cols.append(i // 2); vals.append(1.0)
        else:
            rows += [i, i]; cols += [i // 2, i // 2 + 1]; vals += [0.5, 0.5]
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_fine + 1, n_fine // 2 + 1))


def prolongation(fine_dims: tuple[int, int, int], stride: tuple[int, int, int]) -> sparse.csr_matrix:
    """dof-level P, node id = x + nnx*(y + nny*z) and dof = 3*node + d"""
    px, py, pz = (_p1d(n, s) for n, s in zip(fine_dims, stride))
    p_node = sparse.kron(pz, sparse.kron(py, px, format="csr"), format="csr")
    return sparse.kron(p_node, sparse.identity(3, format="csr"), format="csr")


def with_bcs(K: sparse.csr_matrix, free_mask: np.ndarray) -> sparse.csr_matrix:
    """zero clamped rows/cols, 1 on their diagonal so the level stays SPD and block-aligned"""
    free = free_mask.astype(np.float64)
    D = sparse.diags(free)
    return (D @ K @ D + sparse.diags(1.0 - free)).tocsr()
