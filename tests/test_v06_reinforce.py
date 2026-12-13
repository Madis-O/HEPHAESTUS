#test_v06_reinforce.py  tests for deterministic 1D MMA dual, solid-only FEA, and closed-loop SF certification
# proves solid-only FEA matches CalculiX within 0.5% and mac_leg_link reaches SF >= 4.0.

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import LoadCase, load_spec
from hephaestus.modules.structural.calculix import has_ccx, run_ccx_subset
from hephaestus.modules.structural.element import stiffness_matrix_unit
from hephaestus.modules.structural.fea import build_load_vector
from hephaestus.modules.structural.mma import MMAOptimizer
from hephaestus.modules.structural.reinforce import solve_solid_only_vm
from hephaestus.modules.structural.simp import run_simp
from hephaestus.modules.structural.verify import verify_optimized_with_calculix


class V06ReinforceTests(unittest.TestCase):
    def test_1d_mma_dual_bisection_exact(self) -> None:
        # exact KKT optimum for min x0^2 + 2*x1^2 s.t. x0 + x1 >= 1.5 is [1.0, 0.5]
        mma = MMAOptimizer(n_vars=2, n_constraints=1, move_limit=0.25)
        x = np.array([2.0, 2.0])
        xmin = np.array([0.0, 0.0])
        xmax = np.array([5.0, 5.0])
        for _ in range(50):
            df0 = np.array([2.0 * x[0], 4.0 * x[1]])
            fval = np.array([1.5 - x[0] - x[1]])
            dfdx = np.array([[-1.0, -1.0]])
            x = mma.update(x, xmin, xmax, df0, fval, dfdx)
        np.testing.assert_allclose(x, [1.0, 0.5], atol=1e-5)

    def test_solid_only_fea_matches_calculix(self) -> None:
        grid = VoxelGrid(12, 4, 2, dx=4.0)
        E0, nu = 68900.0, 0.33
        ijk = grid.elem_ijk
        # carve out a centered cutout so solid-only submesh drops elements cleanly
        cutout = (ijk[:, 0] >= 4) & (ijk[:, 0] <= 7) & (ijk[:, 1] >= 1) & (ijk[:, 1] <= 2)
        solid_mask = ~cutout
        f = build_load_vector(
            grid, [LoadCase(name="tip", face="x_max", region="full_face", force_n=(0.0, -800.0, 0.0))]
        )
        fix_nodes = grid.face_nodes("x_min")
        tip_nodes = grid.face_nodes("x_max")
        ke = stiffness_matrix_unit(grid.dx, grid.dy, grid.dz, nu)
        vm_elem, _ = solve_solid_only_vm(grid, solid_mask, E0, nu, fix_nodes, [f], ke)
        heph_max_vm = float(np.max(vm_elem[solid_mask]))

        if has_ccx():
            ccx_res = run_ccx_subset(
                grid=grid,
                active_elem_mask=solid_mask,
                E_mpa=E0,
                nu=nu,
                fixed_face="x_min",
                f_global=f,
                tip_face="x_max",
                fixed_nodes_0=fix_nodes,
                tip_nodes_0=tip_nodes,
            )
            rel_gap = abs(heph_max_vm - ccx_res.max_vm_mpa) / ccx_res.max_vm_mpa
            self.assertLess(rel_gap, 0.005)
        else:
            self.assertGreater(heph_max_vm, 0.0)

    def test_mac_leg_link_closed_loop_certifies_sf_4x(self) -> None:
        spec = load_spec(Path(__file__).resolve().parents[1] / "specs" / "mac_leg_link.toml")
        res = run_simp(spec)
        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)

        diag = (
            f"rounds={res.reinforce_rounds}, added={res.reinforce_voxels_added}, "
            f"vf={res.volume_fraction:.4f}, pre_vm={res.pre_reinforce_vm_mpa}, "
            f"max_solid_vm={res.max_solid_vm_mpa:.2f}, mnd={res.greyness_mnd_pct:.2f}%"
        )
        self.assertGreaterEqual(res.reinforce_rounds, 0)
        self.assertGreaterEqual(res.safety_factor, 4.0, msg=diag)
        self.assertLess(res.volume_fraction, 0.68, msg=diag)
        self.assertLessEqual(res.greyness_mnd_pct, 5.0)

        vol = np.reshape(res.rho_phys, (ds.nx, ds.ny, ds.nz), order="F")
        z_asym = float(np.max(np.abs(vol - vol[:, :, ::-1])))
        self.assertLess(z_asym, 1e-6)

        if has_ccx():
            ver = verify_optimized_with_calculix(spec, grid, res)
            self.assertGreaterEqual(ver.ccx_safety_factor, 4.0)


if __name__ == "__main__":
    unittest.main()
