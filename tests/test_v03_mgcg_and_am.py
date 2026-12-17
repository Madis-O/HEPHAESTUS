#test_v03_mgcg_and_am.py  tests for C99/OpenMP MGCG, AM 45-deg adjoint, and self-supporting prints
# proves matrix-free MGCG matches splu, overhang gradients match finite diffs, and 0 overhangs slip through.

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import LoadCase, load_spec
from hephaestus.modules.structural.am_filter import (
    am_overhang_adjoint,
    am_overhang_filter,
    audit_overhang_45deg,
)
from hephaestus.modules.structural.fea import FEASolver, build_load_vector, fixed_dofs_for_face
from hephaestus.modules.structural.mgcg import MGCGSolver
from hephaestus.modules.structural.simp import run_simp


class V03MgcgAndAmTests(unittest.TestCase):
    def test_mgcg_matches_direct_under_1e9_contrast(self) -> None:
        grid = VoxelGrid(12, 8, 4, dx=4.0)
        fixed = fixed_dofs_for_face(grid, "x_min")
        f = build_load_vector(
            grid, [LoadCase(name="tip", face="x_max", region="full_face", force_n=(0.0, -1000.0, 0.0))]
        )
        ijk = grid.elem_ijk
        solid = (ijk[:, 0] == 0) | (ijk[:, 0] == 11) | (ijk[:, 1] == 0) | (ijk[:, 1] == 7)
        E_elem = np.where(solid, 68900.0, 1e-9 * 68900.0)

        r_dir = FEASolver(grid, 0.33).solve(E_elem, f, fixed, solver="direct")
        mg = MGCGSolver(grid, 0.33, fixed)
        self.assertTrue(mg.supported)
        mg.prepare(E_elem)
        out = mg.solve_one(f, rtol=1e-7)
        self.assertIsNotNone(out)
        u_mg, _, _ = out
        rel_err = float(np.linalg.norm(r_dir.u - u_mg) / np.linalg.norm(r_dir.u))
        self.assertLess(rel_err, 1e-5)

    def test_am_overhang_adjoint_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(19)
        grid = VoxelGrid(5, 6, 4, dx=2.0)
        for axis in ("+y", "-y", "+x", "-z"):
            rho = rng.uniform(0.05, 0.95, size=grid.n_elem)
            w = rng.normal(size=grid.n_elem)
            _, cache = am_overhang_filter(rho, grid, axis)
            grad_adj = am_overhang_adjoint(w, cache)

            eps = 1e-6
            grad_fd = np.zeros_like(rho)
            for i in range(grid.n_elem):
                rp = rho.copy()
                rp[i] += eps
                rm = rho.copy()
                rm[i] -= eps
                xp, _ = am_overhang_filter(rp, grid, axis)
                xm, _ = am_overhang_filter(rm, grid, axis)
                grad_fd[i] = float(np.dot(w, xp - xm) / (2.0 * eps))

            rel = float(np.linalg.norm(grad_adj - grad_fd) / np.linalg.norm(grad_fd))
            self.assertLess(rel, 1e-5, msg=f"adjoint mismatch on {axis}")

    def test_cantilever_am_zero_overhang_and_z_symmetry(self) -> None:
        spec = load_spec(Path(__file__).resolve().parents[1] / "specs" / "cantilever_am.toml")
        res = run_simp(spec)
        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)

        bad, above = audit_overhang_45deg(res.rho_phys, grid, "+y")
        self.assertGreater(above, 100)
        self.assertEqual(bad, 0)
        self.assertEqual(res.unsupported_overhangs, 0)
        self.assertLessEqual(res.greyness_mnd_pct, 5.0)

        vol = np.reshape(res.rho_phys, (ds.nx, ds.ny, ds.nz), order="F")
        z_asym = float(np.max(np.abs(vol - vol[:, :, ::-1])))
        self.assertLess(z_asym, 1e-6)

    def test_am_overhang_strictly_blocks_near_threshold_support(self) -> None:
        grid = VoxelGrid(3, 3, 3, dx=2.0)
        rho_3d = np.zeros((3, 3, 3), dtype=np.float64)
        rho_3d[:, 0, :] = 0.499
        rho_3d[:, 1, :] = 1.0
        xi, _ = am_overhang_filter(np.ascontiguousarray(rho_3d.reshape(-1, order="F")), grid, "+y")
        xi_3d = np.reshape(xi, (3, 3, 3), order="F")
        self.assertLess(float(np.max(xi_3d[:, 1, :])), 0.5)
        bad, _ = audit_overhang_45deg(xi, grid, "+y")
        self.assertEqual(bad, 0)

    def test_wh8_block_diagonal_matches_full_ke_unit_1e14(self) -> None:
        import ctypes
        from hephaestus.modules.structural.element import stiffness_matrix_unit
        from hephaestus.modules.structural.mgcg import _compile_and_load_lib

        lib = _compile_and_load_lib()
        self.assertIsNotNone(lib)
        rng = np.random.default_rng(7)
        for dims in ((2.0, 2.0, 2.0), (2.0, 3.5, 5.0)):
            ke = np.ascontiguousarray(stiffness_matrix_unit(*dims, nu=0.33), dtype=np.float64)
            Ee = 68900.0
            for _ in range(4):
                ue = np.ascontiguousarray(rng.normal(size=24), dtype=np.float64)
                ye_wh = np.empty(24, dtype=np.float64)
                lib.c3d8_ke_wh8_apply(
                    ke.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    Ee,
                    ue.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ye_wh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                ye_ref = Ee * (ke @ ue)
                rel = float(np.linalg.norm(ye_wh - ye_ref) / np.linalg.norm(ye_ref))
                self.assertLessEqual(rel, 1e-14, msg=f"WH8 mismatch on dims={dims}: rel={rel:.3e}")


if __name__ == "__main__":
    unittest.main()
