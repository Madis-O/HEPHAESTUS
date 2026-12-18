#test_v03_mgcg_and_am.py  tests for C99/OpenMP MGCG, AM 45-deg adjoint, and self-supporting prints
# proves matrix-free MGCG matches splu, overhang gradients match finite diffs, and 0 overhangs slip through.

from __future__ import annotations

from pathlib import Path
import os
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

    def test_odd_grid_prolong_restrict_exact_transpose(self) -> None:
        from hephaestus.modules.structural import galerkin
        from hephaestus.modules.structural.mgcg import MGCGSolver, _compile_and_load_lib, _dptr, _u8ptr

        lib = _compile_and_load_lib()
        self.assertIsNotNone(lib)
        rng = np.random.default_rng(123)
        for dims in ((7, 5, 3), (9, 6, 5)):
            fnx, fny, fnz = dims
            cnx, cny, cnz = (fnx + 1) // 2, (fny + 1) // 2, (fnz + 1) // 2
            P = galerkin.prolongation(dims, (2, 2, 2))
            n_f = 3 * (fnx + 1) * (fny + 1) * (fnz + 1)
            n_c = 3 * (cnx + 1) * (cny + 1) * (cnz + 1)
            self.assertEqual(P.shape, (n_f, n_c))

            xc = rng.standard_normal(n_c)
            xf_c = np.zeros(n_f, dtype=np.float64)
            lib.c3d8_prolong_add(fnx, fny, fnz, 2, 2, 2, _dptr(xc), _dptr(xf_c), _u8ptr(np.ones(n_f, np.uint8)))
            self.assertLess(float(np.max(np.abs(xf_c - P @ xc))), 1e-14)

            rf = rng.standard_normal(n_f)
            rc_c = np.zeros(n_c, dtype=np.float64)
            lib.c3d8_restrict(fnx, fny, fnz, 2, 2, 2, _dptr(rf), _dptr(rc_c), _u8ptr(np.ones(n_c, np.uint8)))
            self.assertLess(float(np.max(np.abs(rc_c - P.T @ rf))), 1e-14)

            fix_f = rng.choice(n_f, size=25, replace=False)
            fmask = np.ones(n_f, dtype=np.uint8)
            fmask[fix_f] = 0
            cf_new = MGCGSolver._coarsen_fixed(fmask, dims, (2, 2, 2))
            fv = np.zeros(n_f)
            fv[fix_f] = 1.0
            self.assertTrue(np.array_equal(cf_new, np.flatnonzero((P.T @ fv) > 0.0)))

    def test_mgcg_f32_vcycle_and_chebyshev_match_fp64_high_contrast(self) -> None:
        grid = VoxelGrid(12, 6, 4, dx=4.0)
        fixed = fixed_dofs_for_face(grid, "x_min")
        f = build_load_vector(
            grid, [LoadCase(name="tip", face="x_max", region="full_face", force_n=(0.0, -1000.0, 250.0))]
        )
        cx = grid.elem_centers[:, 0]
        cy = grid.elem_centers[:, 1]
        void_cutout = (cx >= 16.0) & (cx <= 36.0) & (cy >= 12.0)
        E0 = 68900.0
        E_elem = np.where(void_cutout, 1e-9 * E0, E0)

        r_dir = FEASolver(grid, 0.33).solve(E_elem, f, fixed, solver="direct")
        mg = MGCGSolver(grid, 0.33, fixed)
        self.assertTrue(mg.supported)
        mg.prepare(E_elem)

        out_f32 = mg.solve_one(f, rtol=1e-7)
        self.assertIsNotNone(out_f32)
        u_f32, _, _ = out_f32

        prev = os.environ.get("HEPHAESTUS_MGCG_FP64_VCYCLE")
        os.environ["HEPHAESTUS_MGCG_FP64_VCYCLE"] = "1"
        try:
            out_f64 = mg.solve_one(f, rtol=1e-7)
        finally:
            if prev is None:
                os.environ.pop("HEPHAESTUS_MGCG_FP64_VCYCLE", None)
            else:
                os.environ["HEPHAESTUS_MGCG_FP64_VCYCLE"] = prev
        self.assertIsNotNone(out_f64)
        u_f64, _, _ = out_f64

        c_dir = float(np.dot(f, r_dir.u))
        c_f32 = float(np.dot(f, u_f32))
        c_f64 = float(np.dot(f, u_f64))
        self.assertLess(abs(c_f32 - c_dir) / abs(c_dir), 1e-6)
        self.assertLess(abs(c_f32 - c_f64) / abs(c_f64), 1e-6)
        self.assertLess(float(np.linalg.norm(u_f32 - u_f64) / np.linalg.norm(u_f64)), 1e-6)

    def test_mgcg_solve_batch_matches_solve_one(self) -> None:
        grid = VoxelGrid(12, 6, 4, dx=4.0)
        fixed = fixed_dofs_for_face(grid, "x_min")
        ijk = grid.elem_ijk
        solid = (ijk[:, 0] == 0) | (ijk[:, 0] == 11) | (ijk[:, 1] == 0) | (ijk[:, 1] == 5)
        E_elem = np.where(solid, 68900.0, 1e-9 * 68900.0)

        f0 = build_load_vector(grid, [LoadCase(name="l0", face="x_max", region="full_face", force_n=(0.0, -1000.0, 0.0))])
        f1 = build_load_vector(grid, [LoadCase(name="l1", face="x_max", region="full_face", force_n=(500.0, 0.0, 200.0))])
        f2 = build_load_vector(grid, [LoadCase(name="l2", face="x_max", region="full_face", force_n=(0.0, -50.0, -400.0))])
        f3 = build_load_vector(grid, [LoadCase(name="l3", face="x_max", region="full_face", force_n=(250.0, -250.0, 150.0))])
        loads = [f0, f1, f2, f3]

        mg = MGCGSolver(grid, 0.33, fixed)
        self.assertTrue(mg.supported)
        mg.prepare(E_elem)

        ref_exact = mg.solve_one(f2, rtol=1e-7)
        self.assertIsNotNone(ref_exact)
        u0_list = [None, None, ref_exact[0].copy(), None]

        single_out = [mg.solve_one(fk, u0=u0, rtol=1e-6) for fk, u0 in zip(loads, u0_list)]
        for s in single_out:
            self.assertIsNotNone(s)

        batch_out = mg.solve_batch(loads, u0_list=u0_list, rtol=1e-6)
        self.assertIsNotNone(batch_out)
        self.assertEqual(batch_out[2][1], 0)

        for fk, (u_s, _, _), (u_b, _, _) in zip(loads, single_out, batch_out):
            c_s = float(np.dot(fk, u_s))
            c_b = float(np.dot(fk, u_b))
            self.assertLess(abs(c_b - c_s) / abs(c_s), 1e-6)
            self.assertLess(float(np.linalg.norm(u_b - u_s) / np.linalg.norm(u_s)), 1e-6)


if __name__ == "__main__":
    unittest.main()
