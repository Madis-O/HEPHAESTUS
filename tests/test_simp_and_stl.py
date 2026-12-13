#test_simp_and_stl.py  tests for density filter, Heaviside derivative, and watertight STL audit
# proves sensitivities match finite differences and that leaky/drifted meshes fail loud.

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.stl import (
    MeshAuditError,
    audit_mesh_watertight,
    export_watertight_stl,
    extract_watertight_mesh,
)
from hephaestus.modules.structural.filter import DensityFilter, heaviside_project


class SimpAndStlTests(unittest.TestCase):
    def test_density_filter_preserves_constant_field(self) -> None:
        grid = VoxelGrid(6, 4, 3, dx=4.0)
        flt = DensityFilter(grid, min_thickness_mm=8.0)
        ones = np.ones(grid.n_elem, dtype=np.float64)
        np.testing.assert_allclose(flt.apply(ones), ones, rtol=1e-12)

    def test_heaviside_derivative_matches_finite_difference(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.uniform(0.05, 0.95, size=50)
        beta = 8.0
        _, dproj = heaviside_project(x, beta=beta, eta=0.5)
        eps = 1e-6
        y_plus, _ = heaviside_project(x + eps, beta=beta, eta=0.5)
        y_minus, _ = heaviside_project(x - eps, beta=beta, eta=0.5)
        fd = (y_plus - y_minus) / (2.0 * eps)
        np.testing.assert_allclose(dproj, fd, rtol=1e-6, atol=1e-8)

    def test_watertight_stl_export_and_binary_size(self) -> None:
        grid = VoxelGrid(8, 6, 4, dx=4.0)
        rho = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.float64)
        rho[:, :2, :] = 1.0
        rho[:2, :, :] = 1.0
        rho_flat = rho.reshape(-1, order="F")

        with tempfile.TemporaryDirectory() as tmp:
            out_stl = Path(tmp) / "l_bracket.stl"
            audit = export_watertight_stl(rho_flat, grid, out_stl, max_volume_drift_pct=2.0)
            self.assertEqual(audit.boundary_edges, 0)
            self.assertEqual(audit.non_manifold_edges, 0)
            self.assertEqual(audit.flipped_edges, 0)
            self.assertLessEqual(audit.volume_drift_pct, 2.0)
            self.assertTrue(out_stl.is_file())
            self.assertEqual(out_stl.stat().st_size, 84 + 50 * audit.n_faces)

    def test_audit_fails_loud_on_leaky_mesh_and_volume_drift(self) -> None:
        grid = VoxelGrid(6, 4, 4, dx=4.0)
        rho = np.ones(grid.n_elem, dtype=np.float64)
        verts, faces, tau, target_vol = extract_watertight_mesh(rho, grid)

        # drop 1 triangle -> leaves 3 open boundary edges -> must fail loud
        with self.assertRaises(MeshAuditError):
            audit_mesh_watertight(
                verts=verts,
                faces=faces[:-1],
                target_volume_mm3=target_vol,
                max_volume_drift_pct=5.0,
                iso_level=tau,
                stl_path=Path("dummy.stl"),
            )

        # impossible volume drift limit -> must fail loud
        with self.assertRaises(MeshAuditError):
            audit_mesh_watertight(
                verts=verts,
                faces=faces,
                target_volume_mm3=target_vol * 2.0,
                max_volume_drift_pct=2.0,
                iso_level=tau,
                stl_path=Path("dummy.stl"),
            )


if __name__ == "__main__":
    unittest.main()
