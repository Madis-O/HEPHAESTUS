#am_filter.py  Langelaar-style 3D 45-degree additive manufacturing overhang filter + adjoint
# blocks unprintable downward-facing overhangs layer-by-layer and pulls exact gradients back.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hephaestus.core.grid import VoxelGrid

_AXIS_MAP = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class OverhangCache:
    grid: VoxelGrid
    axis_idx: int
    flip_dir: bool
    alpha: float
    n_layers: int
    s_foot: list[np.ndarray]
    weights: list[np.ndarray]
    s_max_vals: list[np.ndarray]
    dsmin_da: list[np.ndarray]
    dsmin_db: list[np.ndarray]


def _to_layered(arr_flat: np.ndarray, grid: VoxelGrid, axis_idx: int, flip_dir: bool) -> np.ndarray:
    arr_3d = np.reshape(arr_flat, (grid.nx, grid.ny, grid.nz), order="F")
    lay = np.moveaxis(arr_3d, axis_idx, 0)
    if flip_dir:
        lay = lay[::-1, :, :]
    return lay


def _to_flat(lay: np.ndarray, grid: VoxelGrid, axis_idx: int, flip_dir: bool) -> np.ndarray:
    if flip_dir:
        lay = lay[::-1, :, :]
    arr_3d = np.moveaxis(lay, 0, axis_idx)
    return np.ascontiguousarray(arr_3d.reshape(-1, order="F"))


def _parse_build_axis(build_axis: str) -> tuple[int, bool]:
    if len(build_axis) != 2 or build_axis[0] not in "+-" or build_axis[1] not in _AXIS_MAP:
        raise ValueError(f"invalid build_axis {build_axis!r} (expected +x/-x/+y/-y/+z/-z)")
    return _AXIS_MAP[build_axis[1]], (build_axis[0] == "-")


def am_overhang_filter(
    rho_in: np.ndarray,
    grid: VoxelGrid,
    build_axis: str,
    alpha: float = 20.0,
    eps_min: float = 1e-7,
) -> tuple[np.ndarray, OverhangCache]:
    """forward layer-by-layer 45-degree printable density filter (layer 0 = build plate)."""
    axis_idx, flip_dir = _parse_build_axis(build_axis)
    rho_lay = _to_layered(rho_in, grid, axis_idx, flip_dir)
    n_layers = rho_lay.shape[0]
    xi = np.empty_like(rho_lay)
    xi[0] = rho_lay[0]

    s_foot_list: list[np.ndarray] = [np.empty(0)]
    w_list: list[np.ndarray] = [np.empty(0)]
    s_vals_list: list[np.ndarray] = [np.empty(0)]
    da_list: list[np.ndarray] = [np.empty(0)]
    db_list: list[np.ndarray] = [np.empty(0)]

    for k in range(1, n_layers):
        prev = xi[k - 1]
        pad = np.pad(prev, 1, mode="constant", constant_values=0.0)
        # 5-voxel 45-deg supporting pyramid directly underneath each voxel on layer k
        s_foot = np.stack(
            (
                pad[1:-1, 1:-1],  # directly below
                pad[:-2, 1:-1],   # -u
                pad[2:, 1:-1],    # +u
                pad[1:-1, :-2],   # -v
                pad[1:-1, 2:],    # +v
            ),
            axis=0,
        )

        # Boltzmann softmax avoids p-norm > 1.0 overshoot and never overflows float64
        m = np.max(s_foot, axis=0, keepdims=True)
        exp_s = np.exp(alpha * (s_foot - m))
        w = exp_s / np.sum(exp_s, axis=0, keepdims=True)
        S = np.sum(w * s_foot, axis=0)

        # strict conservative smooth min (< min(a, S)) so 0.499 support can never push xi >= 0.5
        a = rho_lay[k]
        diff = a - S
        root = np.sqrt(diff * diff + eps_min)
        xi_raw = 0.5 * (a + S - root)
        active = (xi_raw > 0.0) & (xi_raw < 1.0)
        xi[k] = np.clip(xi_raw, 0.0, 1.0)

        s_foot_list.append(s_foot)
        w_list.append(w)
        s_vals_list.append(S)
        da_list.append(np.where(active, 0.5 * (1.0 - diff / root), 0.0))
        db_list.append(np.where(active, 0.5 * (1.0 + diff / root), 0.0))

    cache = OverhangCache(
        grid=grid,
        axis_idx=axis_idx,
        flip_dir=flip_dir,
        alpha=alpha,
        n_layers=n_layers,
        s_foot=s_foot_list,
        weights=w_list,
        s_max_vals=s_vals_list,
        dsmin_da=da_list,
        dsmin_db=db_list,
    )
    return _to_flat(xi, grid, axis_idx, flip_dir), cache


def am_overhang_adjoint(df_dxi: np.ndarray, cache: OverhangCache) -> np.ndarray:
    """exact reverse-mode adjoint pulling sensitivities back from printable xi to rho_in."""
    adj = _to_layered(df_dxi, cache.grid, cache.axis_idx, cache.flip_dir).copy()
    df_drho = np.empty_like(adj)
    alpha = cache.alpha

    for k in range(cache.n_layers - 1, 0, -1):
        lam = adj[k]
        df_drho[k] = lam * cache.dsmin_da[k]
        adj_S = lam * cache.dsmin_db[k]

        dS_ds = cache.weights[k] * (1.0 + alpha * (cache.s_foot[k] - cache.s_max_vals[k][None, :, :]))
        contrib = adj_S[None, :, :] * dS_ds

        prev_adj = adj[k - 1]
        prev_adj += contrib[0]
        prev_adj[:-1, :] += contrib[1, 1:, :]
        prev_adj[1:, :] += contrib[2, :-1, :]
        prev_adj[:, :-1] += contrib[3, :, 1:]
        prev_adj[:, 1:] += contrib[4, :, :-1]

    df_drho[0] = adj[0]
    return _to_flat(df_drho, cache.grid, cache.axis_idx, cache.flip_dir)


def audit_overhang_45deg(
    rho_phys: np.ndarray, grid: VoxelGrid, build_axis: str
) -> tuple[int, int]:
    """count solid voxels above layer 0 that lack a 45-degree solid support underneath."""
    axis_idx, flip_dir = _parse_build_axis(build_axis)
    solid = _to_layered(rho_phys >= 0.5, grid, axis_idx, flip_dir)
    n_layers = solid.shape[0]
    unsupported = 0
    total_above = int(np.sum(solid[1:]))

    for k in range(1, n_layers):
        pad = np.pad(solid[k - 1], 1, mode="constant", constant_values=False)
        supported = (
            pad[1:-1, 1:-1]
            | pad[:-2, 1:-1]
            | pad[2:, 1:-1]
            | pad[1:-1, :-2]
            | pad[1:-1, 2:]
        )
        unsupported += int(np.sum(solid[k] & (~supported)))

    return unsupported, total_above
