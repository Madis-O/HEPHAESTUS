#stl.py  watertight STL extraction + independent fail-loud mesh auditor
# uses zero-padded Lewiner Marching Cubes, bisects iso-level for volume match, and verifies manifoldness.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from skimage import measure

from hephaestus.core.grid import VoxelGrid


class MeshAuditError(RuntimeError):
    """raised if an exported mesh leaks, has non-manifold edges, bad winding, or drifts in volume."""


@dataclass(frozen=True)
class STLAudit:
    n_verts: int
    n_faces: int
    boundary_edges: int
    non_manifold_edges: int
    flipped_edges: int
    voxel_volume_mm3: float
    mesh_volume_mm3: float
    volume_drift_pct: float
    iso_level: float
    stl_path: Path


def _topology_counts(verts: np.ndarray, faces: np.ndarray) -> tuple[int, int, int]:
    """return (boundary_edges, non_manifold_edges, flipped_edges) for an indexed triangle mesh."""
    e_a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    e_b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    u_lo = np.minimum(e_a, e_b)
    u_hi = np.maximum(e_a, e_b)
    sign = np.where(e_a < e_b, 1, -1)

    n_v = int(len(verts))
    edge_keys = u_lo.astype(np.int64) * n_v + u_hi.astype(np.int64)
    _, inv, counts = np.unique(edge_keys, return_inverse=True, return_counts=True)

    boundary_edges = int(np.sum(counts == 1))
    non_manifold_edges = int(np.sum(counts > 2))

    wind_sum = np.zeros(len(counts), dtype=np.int64)
    np.add.at(wind_sum, inv, sign)
    flipped_edges = int(np.sum(wind_sum != 0))
    return boundary_edges, non_manifold_edges, flipped_edges


def _signed_volume_and_areas(verts: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray]:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    # 1/6 sum(v0 . (v1 x v2)) — exact divergence theorem volume for closed meshes
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    return vol, areas


def audit_mesh_watertight(
    verts: np.ndarray,
    faces: np.ndarray,
    target_volume_mm3: float,
    max_volume_drift_pct: float,
    iso_level: float,
    stl_path: Path,
) -> STLAudit:
    """independent pure-NumPy verifier: fails loud on any open edge, pinch edge, bad winding, or drift."""
    if len(verts) < 4 or len(faces) < 4:
        raise MeshAuditError(f"mesh is empty/trivial ({len(verts)} verts, {len(faces)} faces)")
    if np.any(~np.isfinite(verts)):
        raise MeshAuditError("mesh contains NaN or Inf vertices")

    if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])):
        raise MeshAuditError("mesh contains degenerate triangles with repeated vertex indices")

    signed_vol, areas = _signed_volume_and_areas(verts, faces)
    if np.any(areas <= 1e-12):
        bad = int(np.sum(areas <= 1e-12))
        raise MeshAuditError(f"mesh has {bad} zero-area sliver triangles")
    if signed_vol <= 0.0:
        raise MeshAuditError(f"mesh signed volume must be > 0 (outward winding), got {signed_vol:.4f}")

    boundary_edges, non_manifold_edges, flipped_edges = _topology_counts(verts, faces)
    drift_pct = abs(signed_vol - target_volume_mm3) / target_volume_mm3 * 100.0

    if boundary_edges > 0 or non_manifold_edges > 0 or flipped_edges > 0:
        raise MeshAuditError(
            f"mesh NOT watertight: boundary_edges={boundary_edges}, "
            f"non_manifold_edges={non_manifold_edges}, flipped_edges={flipped_edges}"
        )
    if drift_pct > max_volume_drift_pct:
        raise MeshAuditError(
            f"STL volume drifted {drift_pct:.2f}% from voxels "
            f"(mesh={signed_vol:.2f} mm^3 vs voxel={target_volume_mm3:.2f} mm^3, "
            f"limit={max_volume_drift_pct:.2f}%)"
        )

    return STLAudit(
        n_verts=len(verts),
        n_faces=len(faces),
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        flipped_edges=flipped_edges,
        voxel_volume_mm3=target_volume_mm3,
        mesh_volume_mm3=signed_vol,
        volume_drift_pct=drift_pct,
        iso_level=iso_level,
        stl_path=stl_path,
    )


def _marching_cubes_volume(
    padded: np.ndarray, level: float, spacing: tuple[float, float, float], shift: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    verts, faces, _, _ = measure.marching_cubes(
        padded, level=float(level), spacing=spacing, method="lewiner"
    )
    # zero-padding adds 1 voxel on the negative side; shift by -0.5*h so [0, L]x[0, H]x[0, B] lines up
    verts = verts + (-0.5 * np.array(spacing, dtype=np.float64) if shift is None else shift)
    faces = np.asarray(faces, dtype=np.int64)

    vol, _ = _signed_volume_and_areas(verts, faces)
    if vol < 0.0:
        faces = faces[:, [0, 2, 1]]
        vol = -vol
    return verts, faces, vol


def extract_watertight_mesh(
    rho_phys: np.ndarray, grid: VoxelGrid, upsample: int = 1
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """extract closed manifold surface via zero-padded Lewiner MC, bisecting level for volume match."""
    vol_3d = np.reshape(rho_phys, (grid.nx, grid.ny, grid.nz), order="F")
    # 1-voxel zero halo seals clamp/load faces that touch the outer domain box
    padded = np.pad(vol_3d, pad_width=1, mode="constant", constant_values=0.0)
    h = np.array((grid.dx, grid.dy, grid.dz), dtype=np.float64)
    spacing = tuple(h)
    shift = None
    if upsample > 1:
        # same trick as MCFD gen/mesh.py: upsample, blur ~1 fine cell, voxel stairs turn into round skin.
        # fine sample k sits at padded index (k+0.5)/up - 0.5, so in mm that's k*h/up + (0.5/up - 1)*h
        padded = ndimage.zoom(padded, upsample, order=1, grid_mode=True, mode="nearest")
        padded = ndimage.gaussian_filter(padded, 0.6 * upsample)
        spacing = tuple(h / upsample)
        shift = (0.5 / upsample - 1.0) * h
    target_vol = float(np.sum(rho_phys) * grid.elem_volume)

    lo, hi = 0.05, 0.95
    best_tau = 0.5
    best_verts, best_faces, best_vol = _marching_cubes_volume(padded, best_tau, spacing, shift)
    best_err = abs(best_vol - target_vol)

    for _ in range(14):
        mid = 0.5 * (lo + hi)
        try:
            verts, faces, vol = _marching_cubes_volume(padded, mid, spacing, shift)
        except (ValueError, RuntimeError):
            hi = mid
            continue
        err = abs(vol - target_vol)
        if err < best_err:
            best_verts, best_faces, best_vol, best_tau, best_err = verts, faces, vol, mid, err
        # higher iso threshold -> smaller solid volume
        if vol > target_vol:
            lo = mid
        else:
            hi = mid

    return best_verts, best_faces, best_tau, target_vol


def _restore_volume_along_normals(
    v: np.ndarray,
    faces: np.ndarray,
    locked_mask: np.ndarray,
    target_vol: float,
) -> np.ndarray:
    """shift only unlocked smooth surface vertices along outward normals to hit exact voxel volume."""
    free_mask = ~locked_mask
    if not np.any(free_mask):
        return v
    pts = v.copy()
    for _ in range(4):
        cur_vol, areas = _signed_volume_and_areas(pts, faces)
        err = target_vol - cur_vol
        if abs(err) / max(target_vol, 1e-12) < 1e-4:
            break
        v0 = pts[faces[:, 0]]
        v1 = pts[faces[:, 1]]
        v2 = pts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)  # outward area*2 normal
        vn = np.zeros_like(pts)
        for k in (0, 1, 2):
            np.add.at(vn, faces[:, k], fn)
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn_unit = vn / np.maximum(vn_len, 1e-30)

        # tributary area attached to free vertices
        vert_area = np.zeros(len(pts), dtype=np.float64)
        for k in (0, 1, 2):
            np.add.at(vert_area, faces[:, k], areas / 3.0)
        free_area = float(np.sum(vert_area[free_mask]))
        if free_area <= 1e-12:
            break
        step = err / free_area
        pts[free_mask] += step * vn_unit[free_mask]
    return pts


def taubin_smooth_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    grid: VoxelGrid,
    iters: int = 8,
    lam: float = 0.5,
    mu: float = -0.53,
    lock_domain_faces: bool = True,
    target_volume_mm3: float | None = None,
) -> np.ndarray:
    """volume-preserving Taubin (lambda/mu) smoothing that keeps clamp & load domain faces flat."""
    if iters <= 0:
        return verts.copy()

    n_v = int(len(verts))
    e_a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    e_b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    u_lo = np.minimum(e_a, e_b)
    u_hi = np.maximum(e_a, e_b)
    edges = np.unique(np.column_stack((u_lo, u_hi)), axis=0)

    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    ones = np.ones(len(rows), dtype=np.float64)
    adj = sparse.coo_matrix((ones, (rows, cols)), shape=(n_v, n_v)).tocsr()
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    avg_op = sparse.diags(1.0 / deg) @ adj

    v = verts.copy()
    if lock_domain_faces:
        tol = 1e-3 * min(grid.dx, grid.dy, grid.dz)
        x_lo = verts[:, 0] <= tol
        x_hi = verts[:, 0] >= grid.lx - tol
        y_lo = verts[:, 1] <= tol
        y_hi = verts[:, 1] >= grid.ly - tol
        z_lo = verts[:, 2] <= tol
        z_hi = verts[:, 2] >= grid.lz - tol
        locked = x_lo | x_hi | y_lo | y_hi | z_lo | z_hi

        def _lock_planes(pts: np.ndarray) -> None:
            pts[x_lo, 0] = 0.0
            pts[x_hi, 0] = grid.lx
            pts[y_lo, 1] = 0.0
            pts[y_hi, 1] = grid.ly
            pts[z_lo, 2] = 0.0
            pts[z_hi, 2] = grid.lz
    else:
        locked = np.zeros(n_v, dtype=bool)

        def _lock_planes(pts: np.ndarray) -> None:
            _ = pts

    for _ in range(iters):
        v = v + lam * (avg_op @ v - v)
        _lock_planes(v)
        v = v + mu * (avg_op @ v - v)
        _lock_planes(v)

    if target_volume_mm3 is not None:
        v = _restore_volume_along_normals(v, faces, locked, float(target_volume_mm3))
        _lock_planes(v)

    return v


def write_binary_stl(path: str | Path, verts: np.ndarray, faces: np.ndarray) -> Path:
    """write a clean binary STL file and return its path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-30)

    stl_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    records = np.empty(len(faces), dtype=stl_dtype)
    records["normal"] = normals.astype(np.float32)
    records["v0"] = v0.astype(np.float32)
    records["v1"] = v1.astype(np.float32)
    records["v2"] = v2.astype(np.float32)
    records["attr"] = 0

    header = b"HEPHAESTUS v0.1 watertight binary STL".ljust(80, b"\x00")[:80]
    count = np.uint32(len(faces)).tobytes()
    with out.open("wb") as fh:
        fh.write(header)
        fh.write(count)
        fh.write(records.tobytes())
    return out


def export_watertight_stl(
    rho_phys: np.ndarray,
    grid: VoxelGrid,
    stl_path: str | Path,
    max_volume_drift_pct: float = 2.0,
    smooth_iters: int = 0,
    upsample: int = 1,
) -> STLAudit:
    """extract, optionally smooth, strictly audit, and write binary STL — refuses bad geometry."""
    verts, faces, tau, target_vol = extract_watertight_mesh(rho_phys, grid, upsample)
    if smooth_iters > 0:
        verts = taubin_smooth_mesh(
            verts, faces, grid, iters=smooth_iters, target_volume_mm3=target_vol
        )
    out = Path(stl_path)
    audit = audit_mesh_watertight(
        verts=verts,
        faces=faces,
        target_volume_mm3=target_vol,
        max_volume_drift_pct=max_volume_drift_pct,
        iso_level=tau,
        stl_path=out,
    )
    write_binary_stl(out, verts, faces)
    return audit


_STL_RECORD_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)


def read_binary_stl(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """read a binary STL and weld coincident vertices into an indexed (verts, faces) mesh."""
    p = Path(path)
    if not p.is_file():
        raise MeshAuditError(f"STL file not found: {p}")
    raw = p.read_bytes()
    if len(raw) < 84:
        raise MeshAuditError(f"STL file too small ({len(raw)} bytes < 84): {p}")

    n_faces = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
    expected_bytes = 84 + 50 * n_faces
    if len(raw) != expected_bytes:
        raise MeshAuditError(
            f"binary STL size mismatch in {p}: got {len(raw)} bytes, expected {expected_bytes} "
            f"for {n_faces} tris (ASCII STL or truncated file?)"
        )
    if n_faces < 4:
        raise MeshAuditError(f"STL has only {n_faces} triangles")

    records = np.frombuffer(raw[84:], dtype=_STL_RECORD_DTYPE)
    tri_verts = np.stack((records["v0"], records["v1"], records["v2"]), axis=1)  # (n_faces, 3, 3)
    flat_pts = tri_verts.reshape(-1, 3).astype(np.float64)
    if np.any(~np.isfinite(flat_pts)):
        raise MeshAuditError("STL contains NaN or Inf vertex coordinates")

    # weld shared float32 triangle corners into unique indexed vertices
    verts, inv = np.unique(tri_verts.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inv.reshape(n_faces, 3).astype(np.int64)
    return verts.astype(np.float64), faces


def audit_stl_file(path: str | Path) -> dict[str, object]:
    """audit any binary STL on disk for leaks, non-manifold edges, winding, and volume."""
    p = Path(path)
    verts, faces = read_binary_stl(p)
    signed_vol, areas = _signed_volume_and_areas(verts, faces)
    degen_tris = int(
        np.sum(
            (faces[:, 0] == faces[:, 1])
            | (faces[:, 1] == faces[:, 2])
            | (faces[:, 2] == faces[:, 0])
            | (areas <= 1e-12)
        )
    )
    boundary, non_manifold, flipped = _topology_counts(verts, faces)
    watertight = (
        boundary == 0
        and non_manifold == 0
        and flipped == 0
        and degen_tris == 0
        and signed_vol > 0.0
    )
    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    size = bmax - bmin
    return {
        "stl_path": str(p),
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "degenerate_tris": degen_tris,
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "flipped_edges": flipped,
        "watertight": bool(watertight),
        "volume_mm3": round(float(signed_vol), 4),
        "bbox_min_mm": [round(float(x), 4) for x in bmin],
        "bbox_max_mm": [round(float(x), 4) for x in bmax],
        "size_mm": [round(float(x), 4) for x in size],
    }
