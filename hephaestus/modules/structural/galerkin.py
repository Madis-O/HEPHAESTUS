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


def build_level1_map(
    coarse_rows: np.ndarray, coarse_cols: np.ndarray, n_coarse_dof: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Precompute sorted CSR structure and COO->CSR slot map for repeated level1_matrix calls."""
    n_dof = int(n_coarse_dof)
    keys = coarse_rows.astype(np.int64) * n_dof + coarse_cols.astype(np.int64)
    uniq_keys, map_idx = np.unique(keys, return_inverse=True)
    u_rows = (uniq_keys // n_dof).astype(np.int32)
    u_cols = (uniq_keys % n_dof).astype(np.int32)
    indptr = np.empty(n_dof + 1, dtype=np.int32)
    indptr[0] = 0
    counts = np.bincount(u_rows, minlength=n_dof).astype(np.int32, copy=False)
    np.cumsum(counts, out=indptr[1:])
    return indptr, u_cols, np.ascontiguousarray(map_idx, dtype=np.int32), int(uniq_keys.size)


def level1_matrix(
    e_fine,
    fine_dims,
    stride,
    blocks,
    coarse_rows,
    coarse_cols,
    n_coarse_dof,
    level1_map: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None,
):
    """exact P^T K0 P straight from fine E, never assembles the fine K (that's what eats the RAM)."""
    nx, ny, nz = fine_dims
    sx, sy, sz = stride
    e_blk = np.reshape(e_fine, (sx, nx // sx, sy, ny // sy, sz, nz // sz), order="F")
    n_ce = (nx // sx) * (ny // sy) * (nz // sz)
    e_child = np.transpose(e_blk, (1, 3, 5, 0, 2, 4)).reshape((n_ce, sx * sy * sz), order="F")
    vals = (e_child @ blocks).ravel()
    if level1_map is not None:
        indptr, indices, map_idx, nnz = level1_map
        data = np.bincount(map_idx, weights=vals, minlength=nnz)
        K = sparse.csr_matrix((data, indices, indptr), shape=(n_coarse_dof, n_coarse_dof), copy=False)
        K.has_canonical_format = True
        return K
    K = sparse.coo_matrix((vals, (coarse_rows, coarse_cols)), shape=(n_coarse_dof, n_coarse_dof)).tocsr()
    K.sum_duplicates()
    return K


def _p1d(n_fine: int, s: int) -> sparse.csr_matrix:
    """1D node prolongation, stride 1 = identity, stride 2 = ceil(n/2) supporting both even and odd grids."""
    if s == 1:
        return sparse.identity(n_fine + 1, format="csr")
    n_coarse = (n_fine + 1) // 2
    rows, cols, vals = [], [], []
    for i in range(n_fine + 1):
        if i % 2 == 0:
            rows.append(i); cols.append(i // 2); vals.append(1.0)
        elif i == n_fine:
            rows.append(i); cols.append(n_coarse); vals.append(1.0)
        else:
            rows += [i, i]; cols += [i // 2, i // 2 + 1]; vals += [0.5, 0.5]
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_fine + 1, n_coarse + 1))


def prolongation(fine_dims: tuple[int, int, int], stride: tuple[int, int, int]) -> sparse.csr_matrix:
    """dof-level P, node id = x + nnx*(y + nny*z) and dof = 3*node + d"""
    px, py, pz = (_p1d(n, s) for n, s in zip(fine_dims, stride))
    p_node = sparse.kron(pz, sparse.kron(py, px, format="csr"), format="csr")
    return sparse.kron(p_node, sparse.identity(3, format="csr"), format="csr")


def build_bc_mask(
    K: sparse.csr_matrix, free_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Precompute (zero_idx, diag_idx, indptr, indices, all_clamped_on_diag) for repeated with_bcs calls."""
    free = np.asarray(free_mask, dtype=np.bool_)
    n_dof = int(K.shape[0])
    rows = np.repeat(np.arange(n_dof, dtype=K.indices.dtype), np.diff(K.indptr))
    cols = K.indices
    clamped = ~free
    zero_idx = np.flatnonzero(clamped[rows] | clamped[cols]).astype(np.int32, copy=False)
    diag_idx = np.flatnonzero((rows == cols) & clamped[rows]).astype(np.int32, copy=False)
    all_on_diag = int(diag_idx.size) == int(np.sum(clamped))
    return zero_idx, diag_idx, K.indptr, K.indices, all_on_diag


def with_bcs(
    K: sparse.csr_matrix,
    free_mask: np.ndarray,
    bc_mask: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None = None,
) -> sparse.csr_matrix:
    """zero clamped rows/cols, 1 on their diagonal so the level stays SPD and block-aligned"""
    if not K.has_canonical_format:
        K = K.copy()
        K.sum_duplicates()
        K.sort_indices()
    if bc_mask is not None:
        zero_idx, diag_idx, c_indptr, c_indices, all_on_diag = bc_mask
        same_struct = (K.indptr is c_indptr and K.indices is c_indices) or (
            K.nnz == c_indices.size
            and np.array_equal(K.indptr, c_indptr)
            and np.array_equal(K.indices, c_indices)
        )
        if all_on_diag and same_struct:
            data = K.data.copy()
            data[zero_idx] = 0.0
            data[diag_idx] = 1.0
            out = sparse.csr_matrix((data, K.indices, K.indptr), shape=K.shape, copy=False)
            out.has_canonical_format = True
            return out
    free = np.asarray(free_mask, dtype=np.bool_)
    n_dof = int(K.shape[0])
    rows = np.repeat(np.arange(n_dof, dtype=K.indices.dtype), np.diff(K.indptr))
    cols = K.indices
    data = K.data.copy()
    clamped = ~free
    data[clamped[rows] | clamped[cols]] = 0.0
    clamped_diag = (rows == cols) & clamped[rows]
    n_clamped = int(np.sum(clamped))
    if int(np.sum(clamped_diag)) == n_clamped:
        data[clamped_diag] = 1.0
        out = sparse.csr_matrix((data, K.indices, K.indptr), shape=K.shape, copy=False)
        out.has_canonical_format = True
        return out
    out = sparse.csr_matrix((data, K.indices, K.indptr), shape=K.shape, copy=False)
    return (out + sparse.diags(clamped.astype(np.float64))).tocsr()
