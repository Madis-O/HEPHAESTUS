#grid.py  structured 3D hex voxel mesh
# maps (ix, iy, iz) coords to CalculiX C3D8 node/element IDs so zero remapping is needed.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hephaestus.core.spec import Boundary, RegionPrimitive


class VoxelGrid:
    """regular cartesian brick grid using exact Abaqus/CalculiX C3D8 local node ordering."""

    def __init__(self, nx: int, ny: int, nz: int, dx: float, dy: float | None = None, dz: float | None = None):
        if nx < 1 or ny < 1 or nz < 1:
            raise ValueError(f"grid counts must be >= 1, got ({nx}, {ny}, {nz})")
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.dx = float(dx)
        self.dy = float(dx if dy is None else dy)
        self.dz = float(dx if dz is None else dz)
        if self.dx <= 0.0 or self.dy <= 0.0 or self.dz <= 0.0:
            raise ValueError(f"voxel sizes must be > 0, got ({self.dx}, {self.dy}, {self.dz})")

        self.lx = self.nx * self.dx
        self.ly = self.ny * self.dy
        self.lz = self.nz * self.dz

        self.n_nodes = (self.nx + 1) * (self.ny + 1) * (self.nz + 1)
        self.n_elem = self.nx * self.ny * self.nz
        self.n_dof = 3 * self.n_nodes
        self.elem_volume = self.dx * self.dy * self.dz

        # x fastest, then y, then z (matches Fortran order on (nx, ny, nz))
        iz, iy, ix = np.meshgrid(
            np.arange(self.nz + 1, dtype=np.int64),
            np.arange(self.ny + 1, dtype=np.int64),
            np.arange(self.nx + 1, dtype=np.int64),
            indexing="ij",
        )
        self.node_ijk = np.column_stack((ix.ravel(), iy.ravel(), iz.ravel()))
        self.node_coords = np.column_stack(
            (
                self.node_ijk[:, 0] * self.dx,
                self.node_ijk[:, 1] * self.dy,
                self.node_ijk[:, 2] * self.dz,
            )
        ).astype(np.float64)

        ez, ey, ex = np.meshgrid(
            np.arange(self.nz, dtype=np.int64),
            np.arange(self.ny, dtype=np.int64),
            np.arange(self.nx, dtype=np.int64),
            indexing="ij",
        )
        self.elem_ijk = np.column_stack((ex.ravel(), ey.ravel(), ez.ravel()))
        self.elem_centers = np.column_stack(
            (
                (self.elem_ijk[:, 0] + 0.5) * self.dx,
                (self.elem_ijk[:, 1] + 0.5) * self.dy,
                (self.elem_ijk[:, 2] + 0.5) * self.dz,
            )
        ).astype(np.float64)

        # exact C3D8 vertex order: bottom face CCW (z0), then top face CCW (z1)
        # keeping this identical to CalculiX means .inp export is literally +1 on node IDs.
        ex_v = self.elem_ijk[:, 0]
        ey_v = self.elem_ijk[:, 1]
        ez_v = self.elem_ijk[:, 2]
        self.elem_nodes = np.column_stack(
            (
                self.node_id(ex_v, ey_v, ez_v),
                self.node_id(ex_v + 1, ey_v, ez_v),
                self.node_id(ex_v + 1, ey_v + 1, ez_v),
                self.node_id(ex_v, ey_v + 1, ez_v),
                self.node_id(ex_v, ey_v, ez_v + 1),
                self.node_id(ex_v + 1, ey_v, ez_v + 1),
                self.node_id(ex_v + 1, ey_v + 1, ez_v + 1),
                self.node_id(ex_v, ey_v + 1, ez_v + 1),
            )
        )

        # 24 DOFs per element: [u1x, u1y, u1z, u2x, u2y, u2z, ...]
        dofs = np.empty((self.n_elem, 24), dtype=np.int64)
        for k in range(8):
            nid = self.elem_nodes[:, k]
            dofs[:, 3 * k + 0] = 3 * nid
            dofs[:, 3 * k + 1] = 3 * nid + 1
            dofs[:, 3 * k + 2] = 3 * nid + 2
        self.elem_dofs = dofs

    def node_id(self, ix: np.ndarray | int, iy: np.ndarray | int, iz: np.ndarray | int):
        return ix + (self.nx + 1) * (iy + (self.ny + 1) * iz)

    def elem_id(self, ex: np.ndarray | int, ey: np.ndarray | int, ez: np.ndarray | int):
        return ex + self.nx * (ey + self.ny * ez)

    def face_nodes(self, face: str) -> np.ndarray:
        """return 0-based node IDs sitting on a given outer box face."""
        ijk = self.node_ijk
        mask = {
            "x_min": ijk[:, 0] == 0,
            "x_max": ijk[:, 0] == self.nx,
            "y_min": ijk[:, 1] == 0,
            "y_max": ijk[:, 1] == self.ny,
            "z_min": ijk[:, 2] == 0,
            "z_max": ijk[:, 2] == self.nz,
        }.get(face)
        if mask is None:
            raise ValueError(f"unknown face {face!r}")
        return np.flatnonzero(mask)

    def face_elements(self, face: str) -> np.ndarray:
        """return 0-based element IDs touching a given outer box face."""
        ijk = self.elem_ijk
        mask = {
            "x_min": ijk[:, 0] == 0,
            "x_max": ijk[:, 0] == self.nx - 1,
            "y_min": ijk[:, 1] == 0,
            "y_max": ijk[:, 1] == self.ny - 1,
            "z_min": ijk[:, 2] == 0,
            "z_max": ijk[:, 2] == self.nz - 1,
        }.get(face)
        if mask is None:
            raise ValueError(f"unknown face {face!r}")
        return np.flatnonzero(mask)

    def boundary_nodes(self, boundary: Boundary) -> np.ndarray:
        """return 0-based node IDs for a boundary (bore or outer face/box/ring)."""
        if boundary.region == "bore":
            return self._bore_nodes(
                boundary.center_mm, boundary.axis, boundary.radius_mm, boundary.spans_mm, "boundary bore"
            )
        nodes = self.face_nodes(boundary.fixed_face)
        if boundary.box_min_mm is not None and boundary.box_max_mm is not None:
            coords = self.node_coords[nodes]
            lo = np.asarray(boundary.box_min_mm, dtype=np.float64) - 1e-6
            hi = np.asarray(boundary.box_max_mm, dtype=np.float64) + 1e-6
            keep = np.all((coords >= lo) & (coords <= hi), axis=1)
            nodes = nodes[keep]
            if len(nodes) == 0:
                raise ValueError(
                    f"no nodes selected for boundary face={boundary.fixed_face!r} inside box"
                )
        if boundary.ring_center_mm is not None and boundary.ring_r_mm is not None:
            r = self._radial_mm(self.node_coords[nodes], boundary.ring_center_mm, boundary.ring_axis)
            r_in, r_out = boundary.ring_r_mm
            nodes = nodes[(r >= r_in - 1e-6) & (r <= r_out + 1e-6)]
            if len(nodes) == 0:
                raise ValueError(f"bolt ring on {boundary.fixed_face!r} caught zero nodes, ring too thin for the voxels?")
        return nodes

    @staticmethod
    def _radial_mm(coords: np.ndarray, center, axis: str) -> np.ndarray:
        """distance from the axis line through center"""
        d = coords - np.asarray(center, dtype=np.float64)
        d[:, "xyz".index(axis)] = 0.0
        return np.linalg.norm(d, axis=1)

    def _bore_nodes(
        self, center_mm, axis: str, radius_mm: float, spans_mm, label: str
    ) -> np.ndarray:
        """nodes on a pin bore surface (radius .. radius + 0.75 voxel), filtered by spans_mm if given."""
        coords = self.node_coords
        r = self._radial_mm(coords, center_mm, axis)
        h = min(self.dx, self.dy, self.dz)
        keep = (r >= radius_mm - 1e-6) & (r <= radius_mm + 0.75 * h)
        if spans_mm:
            a = coords[:, "xyz".index(axis)]
            keep &= np.any([(a >= lo - 1e-6) & (a <= hi + 1e-6) for lo, hi in spans_mm], axis=0)
        nodes = np.flatnonzero(keep)
        if len(nodes) == 0:
            raise ValueError(f"{label} caught zero nodes, check center/radius/spans")
        return nodes

    def bore_nodes(self, lc) -> np.ndarray:
        """nodes on a pin bore surface (radius .. radius + 0.75 voxel), only inside spans_mm along the axis if given.
        outside-only so every node touches the seat ring, a node floating in the hole would take the load alone"""
        return self._bore_nodes(
            lc.center_mm, lc.axis, lc.radius_mm, lc.spans_mm, f"bore load {lc.name!r}"
        )

    def load_nodes(self, lc) -> tuple[np.ndarray, np.ndarray]:
        """(node_ids, weights) for any load case, face regions and bores. one door so nobody forgets bores"""
        if lc.region == "bore":
            nodes = self.bore_nodes(lc)
            return nodes, np.full(len(nodes), 1.0 / len(nodes))
        return self.region_nodes_and_weights(lc.face, lc.region, lc.box_min_mm, lc.box_max_mm)

    def boundary_elements(self, boundary: Boundary) -> np.ndarray:
        """return 0-based element IDs anchored to the clamped boundary nodes."""
        if boundary.region == "bore":
            bnodes = self.boundary_nodes(boundary)
            return np.flatnonzero(np.isin(self.elem_nodes, bnodes).any(axis=1))
        if boundary.box_min_mm is None and boundary.ring_center_mm is None:
            return self.face_elements(boundary.fixed_face)
        bnodes = self.boundary_nodes(boundary)
        # require an element face (4 nodes) inside the clamped patch on fixed_face
        face_elems = self.face_elements(boundary.fixed_face)
        hit_counts = np.isin(self.elem_nodes[face_elems], bnodes).sum(axis=1)
        sel = face_elems[hit_counts >= 4]
        if len(sel) == 0:
            sel = face_elems[hit_counts >= 1]
        return sel

    def region_nodes_and_weights(
        self,
        face: str,
        region: str,
        box_min_mm: tuple[float, float, float] | None = None,
        box_max_mm: tuple[float, float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """return (node_ids, normalized_weights) for distributing a total load over a face region."""
        nodes = self.face_nodes(face)
        if box_min_mm is not None and box_max_mm is not None:
            coords = self.node_coords[nodes]
            lo = np.asarray(box_min_mm, dtype=np.float64) - 1e-6
            hi = np.asarray(box_max_mm, dtype=np.float64) + 1e-6
            keep = np.all((coords >= lo) & (coords <= hi), axis=1)
            nodes = nodes[keep]
            if len(nodes) == 0:
                raise ValueError(f"no nodes selected for face={face!r} inside load box")
            weights = np.ones(len(nodes), dtype=np.float64)
            return nodes, weights / np.sum(weights)

        ijk = self.node_ijk[nodes]

        # pick the two in-plane axes (u, v) and their grid max indices
        axis = face[0]
        if axis == "x":
            u, v = ijk[:, 1], ijk[:, 2]
            u_max, v_max = self.ny, self.nz
        elif axis == "y":
            u, v = ijk[:, 0], ijk[:, 2]
            u_max, v_max = self.nx, self.nz
        else:
            u, v = ijk[:, 0], ijk[:, 1]
            u_max, v_max = self.nx, self.ny

        if region == "full_face":
            # bilinear quad tributary weights: interior=1, edge=0.5, corner=0.25
            # matches uniform surface traction without spiking corners.
            wu = np.where((u == 0) | (u == u_max), 0.5, 1.0)
            wv = np.where((v == 0) | (v == v_max), 0.5, 1.0)
            weights = wu * wv
        elif region == "bottom_edge":
            sel = nodes[u == 0]
            weights = np.ones(len(sel), dtype=np.float64)
            nodes = sel
        elif region == "mid_line":
            target_u = u_max // 2
            sel = nodes[u == target_u]
            weights = np.ones(len(sel), dtype=np.float64)
            nodes = sel
        else:
            raise ValueError(f"unknown load region {region!r}")

        if len(nodes) == 0:
            raise ValueError(f"no nodes selected for face={face!r}, region={region!r}")
        return nodes, weights / np.sum(weights)

    def region_elements(self, prim: RegionPrimitive) -> np.ndarray:
        """return boolean mask (n_elem,) of elements whose centers lie inside a box or cylinder."""
        c = self.elem_centers
        if prim.shape == "box":
            lo = np.asarray(prim.min_mm, dtype=np.float64)
            hi = np.asarray(prim.max_mm, dtype=np.float64)
            return np.all((c >= lo) & (c <= hi), axis=1)
        if prim.shape == "cylinder":
            ax = {"x": 0, "y": 1, "z": 2}[prim.axis]
            other = [i for i in range(3) if i != ax]
            ctr = np.asarray(prim.center_mm, dtype=np.float64)
            d_axial = np.abs(c[:, ax] - ctr[ax])
            d_rad2 = (c[:, other[0]] - ctr[other[0]]) ** 2 + (c[:, other[1]] - ctr[other[1]]) ** 2
            return (d_axial <= 0.5 * prim.length_mm) & (d_rad2 <= prim.radius_mm**2) & (d_rad2 >= prim.inner_radius_mm**2)
        if prim.shape == "stl":
            from hephaestus.core.voxelize import voxelize_stl_to_grid

            assert prim.stl_path is not None
            return voxelize_stl_to_grid(prim.stl_path, self)
        raise ValueError(f"unknown region shape {prim.shape!r}")

    def envelope_elements(self, stl_path: Path) -> np.ndarray:
        """return boolean mask (n_elem,) of elements inside an arbitrary CAD STL design envelope."""
        from hephaestus.core.voxelize import voxelize_stl_to_grid

        return voxelize_stl_to_grid(stl_path, self)
