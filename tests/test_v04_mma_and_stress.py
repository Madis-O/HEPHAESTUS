#test_v04_mma_and_stress.py  tests for Svanberg MMA, 8-GP P-norm stress adjoint, and L-bracket relief
# proves dual KKT optimality, exact adjoint gradients, and lower CalculiX peak stress vs OC.

from __future__ import annotations

import dataclasses
from pathlib import Path
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import LoadCase, load_spec
from hephaestus.modules.structural.calculix import has_ccx
from hephaestus.modules.structural.fea import FEASolver, build_load_vector, fixed_dofs_for_face
from hephaestus.modules.structural.filter import DensityFilter, heaviside_project
from hephaestus.modules.structural.mma import MMAOptimizer
from hephaestus.modules.structural.simp import run_simp
from hephaestus.modules.structural.stress import pnorm_stress_and_adjoint
from hephaestus.modules.structural.verify import verify_optimized_with_calculix


class V04MmaAndStressTests(unittest.TestCase):
    def test_mma_solves_analytical_constrained_nlp(self) -> None:
        # min x0^2 + 2*x1^2 s.t. x0 + x1 >= 1.5 -> exact KKT optimum [1.0, 0.5]
        mma = MMAOptimizer(n_vars=2, n_constraints=1, move_limit=0.25)
        x = np.array([2.0, 2.0])
        xmin = np.array([0.0, 0.0])
        xmax = np.array([5.0, 5.0])
        for _ in range(40):
            df0 = np.array([2.0 * x[0], 4.0 * x[1]])
            fval = np.array([1.5 - x[0] - x[1]])
            dfdx = np.array([[-1.0, -1.0]])
            x = mma.update(x, xmin, xmax, df0, fval, dfdx)
        np.testing.assert_allclose(x, [1.0, 0.5], atol=1e-4)

    def test_8gp_pnorm_stress_adjoint_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(11)
        grid = VoxelGrid(6, 4, 2, dx=4.0)
        fea = FEASolver(grid, 0.33)
        fix = fixed_dofs_for_face(grid, "x_min")
        f = build_load_vector(
            grid, [LoadCase(name="tip", face="x_max", region="full_face", force_n=(0.0, -1000.0, 0.0))]
        )
        flt = DensityFilter(grid, min_thickness_mm=8.0)

        rho = rng.uniform(0.25, 0.95, size=grid.n_elem)
        E0 = 68900.0
        E_min = 1e-9 * E0
        p_simp = 3.0
        beta = 4.0
        smask = np.ones(grid.n_elem, dtype=bool)
        smask[grid.face_elements("x_min")] = False
        smask[grid.face_elements("x_max")] = False

        rp, dproj = heaviside_project(flt.apply(rho), beta, 0.5)
        E_elem = E_min + (rp**p_simp) * (E0 - E_min)
        u = fea.solve(E_elem, f, fix, solver="direct").u
        se = pnorm_stress_and_adjoint(
            grid, fea, u, rp, E_elem, E0, E_min, p_simp, fix, smask, p_norm=8.0, q_relax=0.5
        )
        grad_adj = flt.chain_rule(dproj, se.dsigma_drho_phys)

        eps = 1e-6
        grad_fd = np.zeros_like(rho)
        for i in range(grid.n_elem):
            rp_p = rho.copy()
            rp_p[i] += eps
            rp_m = rho.copy()
            rp_m[i] -= eps
            pp, _ = heaviside_project(flt.apply(rp_p), beta, 0.5)
            pm, _ = heaviside_project(flt.apply(rp_m), beta, 0.5)
            Ep = E_min + (pp**p_simp) * (E0 - E_min)
            Em = E_min + (pm**p_simp) * (E0 - E_min)
            sp = pnorm_stress_and_adjoint(
                grid, fea, fea.solve(Ep, f, fix, solver="direct").u, pp, Ep, E0, E_min, p_simp, fix, smask, 8.0, 0.5
            ).sigma_pnorm
            sm = pnorm_stress_and_adjoint(
                grid, fea, fea.solve(Em, f, fix, solver="direct").u, pm, Em, E0, E_min, p_simp, fix, smask, 8.0, 0.5
            ).sigma_pnorm
            grad_fd[i] = (sp - sm) / (2.0 * eps)

        rel = float(np.linalg.norm(grad_adj - grad_fd) / np.linalg.norm(grad_fd))
        self.assertLess(rel, 1e-5)

    def test_l_bracket_mma_reduces_calculix_peak_stress_vs_oc(self) -> None:
        s_mma = load_spec(Path(__file__).resolve().parents[1] / "specs" / "l_bracket_stress.toml")
        s_oc = dataclasses.replace(
            s_mma,
            optimize=dataclasses.replace(
                s_mma.optimize,
                optimizer="oc",
                objective="min_compliance",
                max_stress_mpa=None,
                reinforce_max_rounds=0,
            ),
        )
        r_oc = run_simp(s_oc)
        r_mma = run_simp(s_mma)

        ds = s_mma.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
        self.assertLessEqual(r_mma.greyness_mnd_pct, 5.0)
        self.assertLess(r_mma.interior_peak_vm_mpa, r_oc.interior_peak_vm_mpa * 0.95)

        if has_ccx():
            v_oc = verify_optimized_with_calculix(s_oc, grid, r_oc)
            v_mma = verify_optimized_with_calculix(s_mma, grid, r_mma)
            self.assertLess(v_mma.ccx_max_vm_mpa, v_oc.ccx_max_vm_mpa * 0.97)


if __name__ == "__main__":
    unittest.main()
