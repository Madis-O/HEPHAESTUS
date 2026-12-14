#voxelize.py  binary & ASCII STL loader and fast vectorized 3D ray-parity voxelizer
# turns any closed CAD STL envelope or keep-out/keep-in mesh directly into a VoxelGrid boolean mask.

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from hephaestus.core.grid import VoxelGrid

_STL_BIN_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)


def load_stl_triangles(path: str | Path) -> np.ndarray:
    """load binary or ASCII STL into float64 triangle array of shape (n_tri, 3, 3)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"STL file not found: {p}")

    data = p.read_bytes()
    if len(data) >= 84:
        n_tri = int(struct.unpack("<I", data[80:84])[0])
        if n_tri > 0 and 84 + 50 * n_tri == len(data):
            recs = np.frombuffer(data[84:], dtype=_STL_BIN_DTYPE, count=n_tri)
            tris = np.stack((recs["v0"], recs["v1"], recs["v2"]), axis=1).astype(np.float64)
            if np.any(~np.isfinite(tris)):
                raise ValueError(f"STL {p} contains NaN/Inf vertex coordinates")
            return tris

    text = data.decode("utf-8", errors="replace")
    verts: list[tuple[float, float, float]] = []
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) < 4:
                raise ValueError(f"malformed ASCII STL vertex line in {p}: {raw!r}")
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))

    if len(verts) == 0 or len(verts) % 3 != 0:
        raise ValueError(f"invalid or empty STL {p}: parsed {len(verts)} vertex records")

    tris = np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)
    if np.any(~np.isfinite(tris)):
        raise ValueError(f"STL {p} contains NaN/Inf vertex coordinates")
    return tris


def voxelize_stl_to_grid(stl_path: str | Path, grid: VoxelGrid) -> np.ndarray:
    """voxelize a closed triangle mesh onto grid element centers via +Z ray parity."""
    tris = load_stl_triangles(stl_path)

    # tiny deterministic offset keeps rays off exact vertex/edge seams on axis-aligned boxes
    jx = 1.234567e-5 * grid.dx
    jy = 2.345678e-5 * grid.dy
    rx = (np.arange(grid.nx, dtype=np.float64) + 0.5) * grid.dx + jx
    ry = (np.arange(grid.ny, dtype=np.float64) + 0.5) * grid.dy + jy
    cz = (np.arange(grid.nz, dtype=np.float64) + 0.5) * grid.dz

    parity = np.zeros((grid.nx, grid.ny, grid.nz), dtype=bool)

    for tri in tris:
        v0, v1, v2 = tri[0], tri[1], tri[2]
        tx_lo = min(v0[0], v1[0], v2[0])
        tx_hi = max(v0[0], v1[0], v2[0])
        ty_lo = min(v0[1], v1[1], v2[1])
        ty_hi = max(v0[1], v1[1], v2[1])

        ix0 = int(np.searchsorted(rx, tx_lo, side="left"))
        ix1 = int(np.searchsorted(rx, tx_hi, side="right"))
        iy0 = int(np.searchsorted(ry, ty_lo, side="left"))
        iy1 = int(np.searchsorted(ry, ty_hi, side="right"))
        if ix0 >= ix1 or iy0 >= iy1:
            continue

        e0x, e0y = v1[0] - v0[0], v1[1] - v0[1]
        e1x, e1y = v2[0] - v0[0], v2[1] - v0[1]
        det = e0x * e1y - e0y * e1x
        if abs(det) <= 1e-18:
            continue

        inv_det = 1.0 / det
        px = rx[ix0:ix1, None] - v0[0]
        py = ry[None, iy0:iy1] - v0[1]
        u = (px * e1y - py * e1x) * inv_det
        v = (e0x * py - e0y * px) * inv_det
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        if not np.any(hit):
            continue

        z_hit = v0[2] + u * (v1[2] - v0[2]) + v * (v2[2] - v0[2])
        parity[ix0:ix1, iy0:iy1, :] ^= hit[:, :, None] & (cz[None, None, :] < z_hit[:, :, None])

    mask = np.ascontiguousarray(parity.reshape(-1, order="F"))
    if not np.any(mask):
        raise ValueError(f"STL {stl_path} has 0 voxel centers inside design_space")
    return mask
