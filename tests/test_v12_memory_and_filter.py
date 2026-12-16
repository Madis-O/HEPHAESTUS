#test_v12_memory_and_filter.py  tests for matrix-free 3D FFT DensityFilter parity and lazy FEASolver setup
# verifies exact numerical equivalence (< 1e-12) against KD-tree sparse H and lazy COO/RBM allocation.

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from hephaestus.core.filter import DensityFilter
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Boundary, load_spec
from hephaestus.modules.structural.fea import FEASolver, fixed_dofs_for_boundary, fixed_dofs_for_face
from hephaestus.modules.structural.mgcg import mgcg_status
from hephaestus.modules.structural.simp import run_simp


def _reference_kdtree_H(grid: VoxelGrid, min_thickness_mm: float) -> sparse.csr_matrix:
    """Explicit KD-tree sparse matrix reference matching the original DensityFilter."""
    h_min = min(grid.dx, grid.dy, grid.dz)
    r_min_mm = max(1.5 * h_min, 0.5 * float(min_thickness_mm))
    centers = grid.elem_centers
    n = grid.n_elem
    pairs = cKDTree(centers).query_pairs(r_min_mm, output_type="ndarray")

    if len(pairs) > 0:
        i_idx = pairs[:, 0]
        j_idx = pairs[:, 1]
        dists = np.linalg.norm(centers[i_idx] - centers[j_idx], axis=1)
        w_off = np.maximum(0.0, r_min_mm - dists)
        diag_idx = np.arange(n, dtype=np.int64)
        w_diag = np.full(n, r_min_mm, dtype=np.float64)
        rows = np.concatenate((diag_idx, i_idx, j_idx))
        cols = np.concatenate((diag_idx, j_idx, i_idx))
        vals = np.concatenate((w_diag, w_off, w_off))
    else:
        diag_idx = np.arange(n, dtype=np.int64)
        rows = diag_idx
        cols = diag_idx
        vals = np.full(n, r_min_mm, dtype=np.float64)

    W = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    return (sparse.diags(1.0 / row_sums) @ W).tocsr()


class V12MemoryAndFilterTests(unittest.TestCase):
    def test_density_filter_matches_kdtree_sparse_reference(self) -> None:
        cases = [
            ((6, 4, 3), (4.0, 4.0, 4.0), 8.0, False),
            ((5, 4, 3), (2.0, 3.0, 1.5), 9.0, False),
            ((3, 2, 4), (2.0, 2.0, 2.0), 14.0, False),
            ((6, 6, 5), (1.0, 1.0, 1.0), 8.0, True),
        ]
        rng = np.random.default_rng(123)
        for dims, (dx, dy, dz), min_t, expect_fft in cases:
            with self.subTest(dims=dims, h=(dx, dy, dz), min_t=min_t, expect_fft=expect_fft):
                grid = VoxelGrid(*dims, dx=dx, dy=dy, dz=dz)
                flt = DensityFilter(grid, min_thickness_mm=min_t)
                self.assertEqual(flt._use_fft, expect_fft)
                H_ref = _reference_kdtree_H(grid, min_thickness_mm=min_t)

                rho = rng.random(grid.n_elem)
                dproj = rng.random(grid.n_elem)
                df = rng.normal(size=grid.n_elem)

                np.testing.assert_allclose(flt.apply(rho), H_ref @ rho, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(
                    flt.chain_rule(dproj, df),
                    H_ref.T @ (df * dproj),
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_density_filter_adjoint_identity(self) -> None:
        grid = VoxelGrid(10, 6, 5, dx=2.0, dy=2.5, dz=3.0)
        flt = DensityFilter(grid, min_thickness_mm=10.0)
        rng = np.random.default_rng(99)
        x = rng.normal(size=grid.n_elem)
        y = rng.normal(size=grid.n_elem)
        ones = np.ones(grid.n_elem, dtype=np.float64)

        lhs = float(np.dot(flt.apply(x), y))
        rhs = float(np.dot(x, flt.chain_rule(ones, y)))
        self.assertAlmostEqual(lhs, rhs, delta=1e-12 * max(1.0, abs(lhs)))

    def test_fea_lazy_allocation_under_mgcg_direct_and_amg(self) -> None:
        grid = VoxelGrid(8, 4, 4, dx=4.0)
        fea = FEASolver(grid, nu=0.33)
        self.assertIsNone(fea._rows)
        self.assertIsNone(fea._cols)
        self.assertIsNone(fea._rbm)

        fixed_dofs = fixed_dofs_for_face(grid, "x_min")
        nodes, weights = grid.region_nodes_and_weights("x_max", "full_face")
        f = np.zeros(grid.n_dof, dtype=np.float64)
        f[3 * nodes + 1] = -1000.0 * weights
        E_elem = np.full(grid.n_elem, 68900.0, dtype=np.float64)

        if mgcg_status()["available"]:
            res_mg = fea.solve(E_elem, f, fixed_dofs, solver="mgcg", rtol=1e-7)
            self.assertEqual(res_mg.solver_used, "mgcg(c99+omp)")
            self.assertIsNone(fea._rows)
            self.assertIsNone(fea._cols)
            self.assertIsNone(fea._rbm)

        res_dir = fea.solve(E_elem, f, fixed_dofs, solver="direct", rtol=1e-8)
        self.assertIsNotNone(fea._rows)
        self.assertIsNotNone(fea._cols)
        self.assertIsNone(fea._rbm)

        res_amg = fea.solve(E_elem, f, fixed_dofs, solver="amg", rtol=1e-7)
        self.assertIsNotNone(fea._rbm)
        np.testing.assert_allclose(res_amg.u, res_dir.u, rtol=1e-4, atol=1e-7)

    def test_mgcg_bsr_coarse_vcycle_matches_direct_with_high_contrast(self) -> None:
        if not mgcg_status()["available"]:
            self.skipTest("MGCG C library unavailable")
        grid = VoxelGrid(16, 8, 8, dx=4.0)
        bnd = Boundary(
            fixed_face="z_min",
            ring_center_mm=(16.0, 16.0, 0.0),
            ring_axis="z",
            ring_r_mm=(6.0, 14.0),
        )
        fixed_dofs = fixed_dofs_for_boundary(grid, bnd)
        nodes, weights = grid.region_nodes_and_weights("x_max", "full_face")
        f = np.zeros(grid.n_dof, dtype=np.float64)
        f[3 * nodes + 1] = -1000.0 * weights

        # Checkerboard-like 3D solid/void ribs to exercise Galerkin coarse interpolation
        ijk = grid.elem_ijk
        solid = (ijk[:, 1] <= 3) | (ijk[:, 0] <= 4) | (ijk[:, 2] <= 3)
        E0 = 68900.0
        E_elem = np.where(solid, E0, 1e-9 * E0)

        fea = FEASolver(grid, nu=0.33)
        res_mg = fea.solve(E_elem, f, fixed_dofs, solver="mgcg", rtol=1e-7)
        res_dir = fea.solve(E_elem, f, fixed_dofs, solver="direct", rtol=1e-8)

        self.assertEqual(res_mg.solver_used, "mgcg(c99+omp)")
        np.testing.assert_allclose(res_mg.compliance, res_dir.compliance, rtol=1e-4)
        np.testing.assert_allclose(res_mg.u, res_dir.u, rtol=1e-4, atol=1e-7)

    def test_run_simp_warm_start_stages_override_and_elem_ce(self) -> None:
        toml_text = """
[meta]
name = "warm-start-test"

[design_space]
length_mm = 48.0
height_mm = 24.0
width_mm = 16.0
voxel_mm = 4.0

[material]
name = "Al6061-T6"
E_mpa = 68900.0
nu = 0.33
yield_mpa = 276.0

[boundary]
fixed_face = "x_min"

[[loads]]
name = "tip"
face = "x_max"
region = "full_face"
force_n = [0.0, -500.0, 0.0]

[[keep_out]]
name = "hole"
shape = "cylinder"
center_mm = [24.0, 12.0, 8.0]
axis = "z"
radius_mm = 5.0
length_mm = 16.0

[optimize]
volume_fraction = 0.40
min_thickness_mm = 8.0
penalty_schedule = [1.0, 2.0, 3.0]
beta_schedule = [1.0, 2.0, 4.0, 8.0]
max_iters_per_stage = 20
move_limit = 0.2
tol = 0.01

[export]
stl_path = "out/warm_start_test.stl"
max_volume_drift_pct = 2.0
"""
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.toml"
            spec_path.write_text(toml_text, encoding="utf-8")
            spec = load_spec(spec_path)
            grid = VoxelGrid(
                spec.design_space.nx,
                spec.design_space.ny,
                spec.design_space.nz,
                spec.design_space.voxel_mm,
            )

            res1 = run_simp(
                spec,
                stages_override=[(1.0, 1.0), (2.0, 2.0), (3.0, 4.0)],
                max_iters_override=12,
                save_rho=False,
                max_greyness_pct=100.0,
            )
            self.assertIsNotNone(res1.elem_ce)
            assert res1.elem_ce is not None
            self.assertEqual(res1.elem_ce.shape, (grid.n_elem,))
            self.assertTrue(np.all(np.isfinite(res1.elem_ce)))
            self.assertTrue(np.all(res1.elem_ce >= 0.0))
            self.assertGreater(float(np.sum(res1.elem_ce)), 0.0)

            res2 = run_simp(
                spec,
                warm_start_rho=res1.rho_phys,
                stages_override=[(3.0, 16.0)],
                max_iters_override=8,
                save_rho=False,
                max_greyness_pct=25.0,
            )
            self.assertLessEqual(res2.total_iters, 8)
            self.assertLess(res2.greyness_mnd_pct, res1.greyness_mnd_pct)
            self.assertIsNotNone(res2.elem_ce)
            assert res2.elem_ce is not None
            self.assertEqual(res2.elem_ce.shape, (grid.n_elem,))

            void_mask = grid.region_elements(spec.keep_out[0])
            self.assertTrue(np.all(res2.rho_phys[void_mask] == 0.0))

            with self.assertRaises(ValueError):
                run_simp(spec, warm_start_rho=np.ones(grid.n_elem - 1), save_rho=False)


if __name__ == "__main__":
    unittest.main()
