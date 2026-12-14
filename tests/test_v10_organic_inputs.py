#test_v10_organic_inputs.py  Tests for the organic-part plumbing: galerkin mgcg, bolt ring clamps, bore loads
# checks P matches the C kernel, galerkin coarse K is exact, bore loads add up to F and M, ring clamp is a ring.

import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Boundary, LoadCase
from hephaestus.modules.structural import galerkin
from hephaestus.modules.structural.fea import FEASolver, _single_load_vector, fixed_dofs_for_boundary
from hephaestus.modules.structural.mgcg import MGCGSolver, _compile_and_load_lib, _dptr, _u8ptr


class V10OrganicInputTests(unittest.TestCase):
    def test_galerkin_level1_equals_ptkp(self):
        g = VoxelGrid(8, 6, 4, 2.0)
        s = FEASolver(g, 0.3)
        E = np.random.default_rng(0).uniform(0.01, 1.0, g.n_elem)
        gc = VoxelGrid(4, 3, 2, 4.0)
        rows = np.repeat(gc.elem_dofs, 24, axis=1).ravel()
        cols = np.tile(gc.elem_dofs, (1, 24)).ravel()
        blocks = galerkin.child_blocks(s.ke_unit, (2, 2, 2))
        K1 = galerkin.level1_matrix(E, (8, 6, 4), (2, 2, 2), blocks, rows, cols, gc.n_dof)
        P = galerkin.prolongation((8, 6, 4), (2, 2, 2))
        ref = (P.T @ s.assemble(E) @ P).tocsr()
        self.assertLess(abs(K1 - ref).max() / abs(ref).max(), 1e-12)

    def test_sparse_p_matches_c_prolong(self):
        lib = _compile_and_load_lib()
        if lib is None:
            self.skipTest("no C compiler, mgcg kernel not built")
        rng = np.random.default_rng(1)
        P = galerkin.prolongation((8, 6, 4), (2, 2, 2))
        xc = rng.standard_normal(P.shape[1])
        xf = np.zeros(P.shape[0])
        lib.c3d8_prolong_add(8, 6, 4, 2, 2, 2, _dptr(xc), _dptr(xf), _u8ptr(np.ones(P.shape[0], np.uint8)))
        self.assertLess(np.abs(P @ xc - xf).max(), 1e-12)

    def test_bore_load_sums_to_force_and_moment(self):
        g = VoxelGrid(40, 30, 12, 2.0)
        lc = LoadCase(name="t", face="", region="bore", force_n=(100.0, -50.0, 20.0), center_mm=(40.0, 30.0, 12.0),
                      axis="z", radius_mm=8.0, spans_mm=((0.0, 8.0), (16.0, 24.0)), moment_nm=(1.0, 2.0, 3.0))
        f = _single_load_vector(g, lc).reshape(-1, 3)
        np.testing.assert_allclose(f.sum(0), lc.force_n, atol=1e-9)
        M = np.cross(g.node_coords - np.asarray(lc.center_mm), f).sum(0) / 1000.0
        np.testing.assert_allclose(M, lc.moment_nm, atol=1e-9)
        loaded_z = g.node_coords[np.abs(f).sum(1) > 0][:, 2]
        self.assertFalse(np.any((loaded_z > 8.0) & (loaded_z < 16.0)), "load leaked into the slot between spans")

    def test_ring_clamp_is_annulus_and_mgcg_converges_on_it(self):
        g = VoxelGrid(16, 16, 8, 2.0)
        b = Boundary("z_max", ring_center_mm=(16.0, 16.0, 16.0), ring_axis="z", ring_r_mm=(6.0, 12.0))
        n = g.boundary_nodes(b)
        r = np.hypot(g.node_coords[n, 0] - 16.0, g.node_coords[n, 1] - 16.0)
        self.assertTrue(np.all((r >= 6.0 - 1e-9) & (r <= 12.0 + 1e-9)))
        self.assertTrue(np.all(g.node_coords[n, 2] == 16.0))
        mg = MGCGSolver(g, 0.3, fixed_dofs_for_boundary(g, b))
        if not mg.supported:
            self.skipTest("no C compiler, mgcg kernel not built")
        f = np.zeros(g.n_dof)
        f[3 * g.face_nodes("z_min") + 0] = 1.0
        mg.prepare(np.full(g.n_elem, 1000.0))
        out = mg.solve_one(f, rtol=1e-8, maxiter=200)
        self.assertIsNotNone(out, "mgcg didn't converge on a ring clamp")


if __name__ == "__main__":
    unittest.main()
