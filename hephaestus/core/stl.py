#stl.py  watertight STL extraction + independent fail-loud mesh auditor
# uses zero-padded Lewiner Marching Cubes, bisects iso-level for volume match, and verifies manifoldness.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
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

    # build all 3 directed half-edges per triangle
    e_a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    e_b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    u_lo = np.minimum(e_a, e_b)
    u_hi = np.maximum(e_a, e_b)
    sign = np.where(e_a < e_b, 1, -1)

    # pack undirected edge pair (lo, hi) into unique 64-bit keys
    n_v = int(len(verts))
    edge_keys = u_lo.astype(np.int64) * n_v + u_hi.astype(np.int64)
    _, inv, counts = np.unique(edge_keys, return_inverse=True, return_counts=True)

    boundary_edges = int(np.sum(counts == 1))
    non_manifold_edges = int(np.sum(counts > 2))

    # every manifold edge shared by 2 consistently wound tris must traverse +1 and -1 -> sum == 0
    wind_sum = np.zeros(len(counts), dtype=np.int64)
    np.add.at(wind_sum, inv, sign)
    flipped_edges = int(np.sum(wind_sum != 0))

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
    padded: np.ndarray, level: float, spacing: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, float]:
    verts, faces, _, _ = measure.marching_cubes(
        padded, level=float(level), spacing=spacing, method="lewiner"
    )
    # zero-padding adds 1 voxel on the negative side; shift by -0.5*h so [0, L]x[0, H]x[0, B] lines up
    verts = verts - 0.5 * np.array(spacing, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    vol, _ = _signed_volume_and_areas(verts, faces)
    if vol < 0.0:
        faces = faces[:, [0, 2, 1]]
        vol = -vol
    return verts, faces, vol


def extract_watertight_mesh(
    rho_phys: np.ndarray, grid: VoxelGrid
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """extract closed manifold surface via zero-padded Lewiner MC, bisecting level for volume match."""
    vol_3d = np.reshape(rho_phys, (grid.nx, grid.ny, grid.nz), order="F")
    # 1-voxel zero halo seals clamp/load faces that touch the outer domain box
    padded = np.pad(vol_3d, pad_width=1, mode="constant", constant_values=0.0)
    spacing = (grid.dx, grid.dy, grid.dz)
    target_vol = float(np.sum(rho_phys) * grid.elem_volume)

    lo, hi = 0.05, 0.95
    best_tau = 0.5
    best_verts, best_faces, best_vol = _marching_cubes_volume(padded, best_tau, spacing)
    best_err = abs(best_vol - target_vol)

    for _ in range(14):
        mid = 0.5 * (lo + hi)
        try:
            verts, faces, vol = _marching_cubes_volume(padded, mid, spacing)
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
) -> STLAudit:
    """extract, strictly audit, and write binary STL — refuses to write bad geometry."""
    verts, faces, tau, target_vol = extract_watertight_mesh(rho_phys, grid)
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
