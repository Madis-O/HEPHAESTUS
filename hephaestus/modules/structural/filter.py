#filter.py  cone density filter + smooth Heaviside tanh projection
# kills 3D checkerboards, sets min feature size, and kills grey fuzz via exact chain-rule sensitivities.

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from hephaestus.core.grid import VoxelGrid


class DensityFilter:
    """row-normalized linear cone filter H built fast via KD-tree."""

    def __init__(self, grid: VoxelGrid, min_thickness_mm: float):
        h_min = min(grid.dx, grid.dy, grid.dz)
        # at least 1.5 voxels kills 3D checkerboards even if the user asks for tiny min_thickness
        self.r_min_mm = max(1.5 * h_min, 0.5 * float(min_thickness_mm))

        centers = grid.elem_centers
        n = grid.n_elem
        tree = cKDTree(centers)
        pairs = tree.query_pairs(self.r_min_mm, output_type="ndarray")

        if len(pairs) > 0:
            i_idx = pairs[:, 0]
            j_idx = pairs[:, 1]
            dists = np.linalg.norm(centers[i_idx] - centers[j_idx], axis=1)
            w_off = np.maximum(0.0, self.r_min_mm - dists)

            diag_idx = np.arange(n, dtype=np.int64)
            w_diag = np.full(n, self.r_min_mm, dtype=np.float64)

            rows = np.concatenate((diag_idx, i_idx, j_idx))
            cols = np.concatenate((diag_idx, j_idx, i_idx))
            vals = np.concatenate((w_diag, w_off, w_off))
        else:
            diag_idx = np.arange(n, dtype=np.int64)
            rows = diag_idx
            cols = diag_idx
            vals = np.full(n, self.r_min_mm, dtype=np.float64)

        W = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        row_sums = np.asarray(W.sum(axis=1)).ravel()
        self.H = sparse.diags(1.0 / row_sums) @ W

    def apply(self, rho: np.ndarray) -> np.ndarray:
        return self.H @ rho

    def chain_rule(self, dproj: np.ndarray, df_drho_phys: np.ndarray) -> np.ndarray:
        """pull physical-space sensitivities back through projection and filter: H^T @ (df * dproj)."""
        return self.H.T @ (df_drho_phys * dproj)


def heaviside_project(
    rho_tilde: np.ndarray, beta: float, eta: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """smooth tanh projection pushing intermediate densities toward 0 or 1.

    returns (rho_phys, d_rho_phys / d_rho_tilde).
    """
    t_eta = np.tanh(beta * eta)
    denom = t_eta + np.tanh(beta * (1.0 - eta))
    shifted = np.tanh(beta * (rho_tilde - eta))
    rho_phys = (t_eta + shifted) / denom
    dproj = (beta * (1.0 - shifted * shifted)) / denom
    return rho_phys, dproj
