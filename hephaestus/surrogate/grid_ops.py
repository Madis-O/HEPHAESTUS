#grid_ops.py  axis-order helpers, cell-centered trilinear upsampling, and scale-invariant physics normalization
# keeps Fortran-order (nx, ny, nz) voxel fields cleanly aligned with C-order (D, H, W) tensor grids.

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates


def flat_to_3d(arr_flat: np.ndarray, dims: tuple[int, int, int]) -> np.ndarray:
    """Reshape a flat Fortran-order voxel field into (nx, ny, nz)."""
    nx, ny, nz = (int(dims[0]), int(dims[1]), int(dims[2]))
    expected = nx * ny * nz
    arr = np.asarray(arr_flat, dtype=np.float64)
    if arr.shape != (expected,):
        raise ValueError(f"expected flat field of length {expected} for {dims}, got shape {arr.shape}")
    return np.reshape(arr, (nx, ny, nz), order="F")


def grid_3d_to_flat(arr_3d: np.ndarray) -> np.ndarray:
    """Flatten a 3D (nx, ny, nz) field into contiguous Fortran-order element indexing."""
    arr = np.asarray(arr_3d, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D array, got shape {arr.shape}")
    return np.ascontiguousarray(arr.reshape(-1, order="F"))


def flat_to_channel_first(arr_flat: np.ndarray, dims: tuple[int, int, int]) -> np.ndarray:
    """Convert flat Fortran-order (nx, ny, nz) field into C-contiguous (nz, ny, nx) tensor order."""
    arr_3d = flat_to_3d(arr_flat, dims)
    return np.ascontiguousarray(arr_3d.transpose(2, 1, 0))


def channel_first_to_flat(arr_dhw: np.ndarray) -> np.ndarray:
    """Convert C-order (nz, ny, nx) tensor slice back into flat Fortran-order element indexing."""
    arr = np.asarray(arr_dhw, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D (D, H, W) array, got shape {arr.shape}")
    return grid_3d_to_flat(arr.transpose(2, 1, 0))


def upsample_field_trilinear(
    arr_coarse_flat: np.ndarray,
    coarse_dims: tuple[int, int, int],
    fine_dims: tuple[int, int, int],
) -> np.ndarray:
    """Cell-centered trilinear interpolation from coarse_dims to fine_dims (matches align_corners=False)."""
    coarse_3d = flat_to_3d(arr_coarse_flat, coarse_dims)
    coords = []
    for nc, nf in zip(coarse_dims, fine_dims):
        if nf < 1 or nc < 1:
            raise ValueError(f"grid dimensions must be >= 1, got coarse={coarse_dims}, fine={fine_dims}")
        c = (np.arange(nf, dtype=np.float64) + 0.5) * (nc / nf) - 0.5
        coords.append(np.clip(c, 0.0, float(nc - 1)))

    gx, gy, gz = np.meshgrid(coords[0], coords[1], coords[2], indexing="ij")
    fine_3d = map_coordinates(coarse_3d, [gx, gy, gz], order=1, mode="nearest", prefilter=False)
    return grid_3d_to_flat(fine_3d)


def normalize_strain_energy(
    elem_ce: np.ndarray,
    solid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize per-element strain energy into [0, 1] invariant to modulus E, force scale, and load count."""
    ce = np.maximum(np.asarray(elem_ce, dtype=np.float64), 0.0)
    if ce.ndim != 1:
        raise ValueError(f"elem_ce must be 1D, got shape {ce.shape}")

    if solid_mask is not None:
        mask = np.asarray(solid_mask, dtype=bool)
        if mask.shape != ce.shape:
            raise ValueError(f"solid_mask shape {mask.shape} != elem_ce shape {ce.shape}")
        ref_vals = ce[mask & (ce > 0.0)]
    else:
        mask = None
        ref_vals = ce[ce > 0.0]

    if ref_vals.size == 0:
        ref_vals = ce[ce > 0.0]
    if ref_vals.size == 0:
        return np.zeros_like(ce, dtype=np.float64)

    med = float(np.median(ref_vals))
    logged = np.log1p(ce / max(med, 1e-30))
    scale_vals = logged[mask] if (mask is not None and np.any(mask)) else logged
    hi = float(np.percentile(scale_vals, 99.5))
    if hi <= 1e-12:
        hi = float(np.max(logged))
    if hi <= 1e-12:
        return np.zeros_like(ce, dtype=np.float64)
    return np.clip(logged / hi, 0.0, 1.0)
