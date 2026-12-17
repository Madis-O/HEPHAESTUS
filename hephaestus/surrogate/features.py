#features.py  pure-NumPy 6-channel 3D tensor feature builder & sliding-tile helpers
# converts Fortran-order coarse SIMP physics outputs + fine passive masks into C-order (6, D, H, W) tensors.

from __future__ import annotations

import numpy as np

from hephaestus.surrogate.grid_ops import flat_to_channel_first, upsample_field_trilinear

NUM_INPUT_CHANNELS = 6
R_MIN_VOXELS_SCALE = 4.0
DEFAULT_TILE_SIZE = 32


def build_fine_input_tensor(
    rho_c: np.ndarray,
    ce_c_norm: np.ndarray,
    coarse_dims: tuple[int, int, int],
    fine_dims: tuple[int, int, int],
    passive_void: np.ndarray,
    passive_solid: np.ndarray,
    volume_fraction: float,
    r_min_voxels: float,
) -> np.ndarray:
    """Build contiguous float32 (6, D, H, W) input tensor on the fine grid ((D,H,W) = (nz,ny,nx))."""
    c_dims = (int(coarse_dims[0]), int(coarse_dims[1]), int(coarse_dims[2]))
    f_dims = (int(fine_dims[0]), int(fine_dims[1]), int(fine_dims[2]))
    nz, ny, nx = f_dims[2], f_dims[1], f_dims[0]

    rho_up = np.clip(upsample_field_trilinear(rho_c, c_dims, f_dims), 0.0, 1.0)
    ce_up = np.clip(upsample_field_trilinear(ce_c_norm, c_dims, f_dims), 0.0, 1.0)
    pv = np.asarray(passive_void, dtype=np.float32)
    ps = np.asarray(passive_solid, dtype=np.float32)

    out = np.empty((NUM_INPUT_CHANNELS, nz, ny, nx), dtype=np.float32)
    out[0] = flat_to_channel_first(rho_up, f_dims).astype(np.float32, copy=False)
    out[1] = flat_to_channel_first(ce_up, f_dims).astype(np.float32, copy=False)
    out[2] = flat_to_channel_first(pv, f_dims).astype(np.float32, copy=False)
    out[3] = flat_to_channel_first(ps, f_dims).astype(np.float32, copy=False)
    out[4].fill(np.float32(volume_fraction))
    out[5].fill(np.float32(np.clip(float(r_min_voxels) / R_MIN_VOXELS_SCALE, 0.0, 2.0)))
    return np.ascontiguousarray(out, dtype=np.float32)


def pad_tensor_to_min_size(
    x_cdhw: np.ndarray,
    min_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Pad (6, D, H, W) on the high-index side of any axis smaller than min_shape using exterior void."""
    x = np.asarray(x_cdhw, dtype=np.float32)
    if x.ndim != 4 or x.shape[0] != NUM_INPUT_CHANNELS:
        raise ValueError(f"expected tensor shape ({NUM_INPUT_CHANNELS}, D, H, W), got {x.shape}")

    orig_dhw = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
    min_dhw = (int(min_shape[0]), int(min_shape[1]), int(min_shape[2]))
    pad_dhw = (
        max(orig_dhw[0], min_dhw[0]),
        max(orig_dhw[1], min_dhw[1]),
        max(orig_dhw[2], min_dhw[2]),
    )
    if pad_dhw == orig_dhw:
        return np.ascontiguousarray(x, dtype=np.float32), np.ones(orig_dhw, dtype=bool), orig_dhw

    out = np.zeros((NUM_INPUT_CHANNELS, pad_dhw[0], pad_dhw[1], pad_dhw[2]), dtype=np.float32)
    out[2].fill(1.0)  # exterior padding is passive_void
    out[4].fill(float(x[4, 0, 0, 0]))
    out[5].fill(float(x[5, 0, 0, 0]))
    out[:, : orig_dhw[0], : orig_dhw[1], : orig_dhw[2]] = x

    valid_mask = np.zeros(pad_dhw, dtype=bool)
    valid_mask[: orig_dhw[0], : orig_dhw[1], : orig_dhw[2]] = True
    return out, valid_mask, orig_dhw


def make_tile_starts(dim: int, tile: int, stride: int) -> list[int]:
    """Deterministic sliding-window start indices covering [0, dim) with final tile at dim - tile."""
    d, t, s = int(dim), int(tile), int(stride)
    if d < 1 or t < 1 or s < 1:
        raise ValueError(f"dim, tile, and stride must be >= 1, got dim={d}, tile={t}, stride={s}")
    if d <= t:
        return [0]
    starts = list(range(0, d - t + 1, s))
    if starts[-1] != d - t:
        starts.append(d - t)
    return starts


def make_cosine_blend_window(tile_size: int = DEFAULT_TILE_SIZE, min_weight: float = 0.05) -> np.ndarray:
    """Separable 3D raised-cosine window clamped to >= min_weight for seamless tile stitching."""
    t = int(tile_size)
    if t < 1:
        raise ValueError(f"tile_size must be >= 1, got {t}")
    mw = float(min_weight)
    if mw <= 0.0:
        raise ValueError(f"min_weight must be > 0, got {mw}")
    idx = np.arange(t, dtype=np.float64)
    w1d = 0.5 - 0.5 * np.cos(2.0 * np.pi * (idx + 0.5) / float(t))
    w3d = w1d[:, None, None] * w1d[None, :, None] * w1d[None, None, :]
    return np.ascontiguousarray(np.maximum(w3d, mw), dtype=np.float32)
