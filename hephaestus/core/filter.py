#filter.py  cone density filter, smooth Heaviside tanh projection, symmetry, and M_nd
# physics-agnostic geometry ops shared by structural, thermal, and future multi-physics modules.

from __future__ import annotations

import math

import numpy as np
from scipy.fft import irfftn, next_fast_len, rfftn
from scipy.ndimage import convolve as nd_convolve

from hephaestus.core.grid import VoxelGrid


class DensityFilter:
    """row-normalized linear cone filter via matrix-free 3D convolution (spatial or FFT)."""

    _SPATIAL_KERNEL_LIMIT = 512

    def __init__(self, grid: VoxelGrid, min_thickness_mm: float):
        h_min = min(grid.dx, grid.dy, grid.dz)
        # at least 1.5 voxels kills 3D checkerboards even if the user asks for tiny min_thickness
        self.r_min_mm = max(1.5 * h_min, 0.5 * float(min_thickness_mm))

        rx = int(math.floor(self.r_min_mm / grid.dx + 1e-12))
        ry = int(math.floor(self.r_min_mm / grid.dy + 1e-12))
        rz = int(math.floor(self.r_min_mm / grid.dz + 1e-12))

        ox, oy, oz = np.meshgrid(
            np.arange(-rx, rx + 1, dtype=np.float64) * grid.dx,
            np.arange(-ry, ry + 1, dtype=np.float64) * grid.dy,
            np.arange(-rz, rz + 1, dtype=np.float64) * grid.dz,
            indexing="ij",
        )
        kernel = np.maximum(0.0, self.r_min_mm - np.sqrt(ox * ox + oy * oy + oz * oz))

        self._shape = (grid.nx, grid.ny, grid.nz)
        self._use_fft = kernel.size > self._SPATIAL_KERNEL_LIMIT
        if not self._use_fft:
            self._kernel = kernel
            self._fft_shape = ()
            self._slice = ()
            self._kernel_fft = None
        else:
            s_full = (
                grid.nx + kernel.shape[0] - 1,
                grid.ny + kernel.shape[1] - 1,
                grid.nz + kernel.shape[2] - 1,
            )
            self._fft_shape = tuple(next_fast_len(s, real=True) for s in s_full)
            self._slice = (
                slice(rx, rx + grid.nx),
                slice(ry, ry + grid.ny),
                slice(rz, rz + grid.nz),
            )
            self._kernel = None
            self._kernel_fft = rfftn(kernel, s=self._fft_shape)

        self._inv_row_sums = 1.0 / self._convolve(np.ones(self._shape, dtype=np.float64))

    def _convolve(self, arr_3d: np.ndarray) -> np.ndarray:
        if not self._use_fft:
            return nd_convolve(arr_3d, self._kernel, mode="constant", cval=0.0)
        return irfftn(rfftn(arr_3d, s=self._fft_shape) * self._kernel_fft, s=self._fft_shape)[
            self._slice
        ]

    def apply(self, rho: np.ndarray) -> np.ndarray:
        arr_3d = np.reshape(rho, self._shape, order="F")
        out_3d = self._convolve(arr_3d) * self._inv_row_sums
        return np.ascontiguousarray(out_3d.reshape(-1, order="F"))

    def chain_rule(self, dproj: np.ndarray, df_drho_phys: np.ndarray) -> np.ndarray:
        """pull physical-space sensitivities back through projection and filter: H^T @ (df * dproj)."""
        scaled_3d = np.reshape(df_drho_phys * dproj, self._shape, order="F") * self._inv_row_sums
        out_3d = self._convolve(scaled_3d)
        return np.ascontiguousarray(out_3d.reshape(-1, order="F"))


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


def symmetrize_field(arr_flat: np.ndarray, grid: VoxelGrid, axes: tuple[str, ...]) -> np.ndarray:
    """average a voxel field across any subset of mirror axes ('x', 'y', 'z')."""
    if not axes:
        return arr_flat
    arr = np.reshape(arr_flat, (grid.nx, grid.ny, grid.nz), order="F").copy()
    ax_idx = {"x": 0, "y": 1, "z": 2}
    for ax in axes:
        i = ax_idx[ax]
        arr = 0.5 * (arr + np.flip(arr, axis=i))
    return np.ascontiguousarray(arr.reshape(-1, order="F"))


def discreteness_mnd(rho_phys: np.ndarray) -> float:
    """Sigmund's greyness metric M_nd (%): 0.0% = pure solid/void, 100% = all 0.5 grey."""
    return float(100.0 * np.mean(4.0 * rho_phys * (1.0 - rho_phys)))
