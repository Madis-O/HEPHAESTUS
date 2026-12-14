#test_v09_thermomechanical_and_sweep.py  tests for coupled thermo-mechanical adjoint, CalculiX parity, and Pareto sweeps
# proves free expansion, clamped stress, coupled adjoints, DC3D8->C3D8 CalculiX parity, and parallel sweeps.

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus import api
from hephaestus.core.filter import DensityFilter, heaviside_project
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import HeatLoad, LoadCase, load_spec
from hephaestus.core.stl import export_watertight_stl
from hephaestus.core.sweep import mark_pareto_frontier, run_pareto_sweep
from hephaestus.modules.structural.calculix import has_ccx
from hephaestus.modules.structural.fea import FEASolver, build_load_vector, fixed_dofs_for_face
from hephaestus.modules.thermal.fea import ThermalFEASolver, build_heat_vector
from hephaestus.modules.thermomechanical.coupling import thermal_load_matrix_unit
from hephaestus.modules.thermomechanical.gate import _check_analytical_patch_tests, run_tm_validation_gate
from hephaestus.modules.thermomechanical.simp import coupled_compliance_and_adjoint, run_tm_simp
from hephaestus.modules.thermomechanical.verify import verify_tm_with_calculix


class V09ThermomechanicalAndSweepTests(unittest.TestCase):
    def test_free_expansion_and_clamped_thermal_stress_exact(self) -> None:
        free_err_pct, clamp_err_pct = _check_analytical_patch_tests(68900.0, 0.33, 23.1e-6)
        self.assertLess(free_err_pct, 1e-8)
        self.assertLess(clamp_err_pct, 1e-8)

    def test_coupled_thermomechanical_adjoint_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(71)
        grid = VoxelGrid(5, 3, 2, dx=4.0)
        E0, nu, alpha = 113800.0, 0.34, 8.6e-6
        E_min = 1e-9 * E0
        k0 = 0.0067
        k_min = 1e-4 * k0
        p_simp, beta = 3.0, 4.0

        s_fea = FEASolver(grid, nu)
        t_fea = ThermalFEASolver(grid)
        m_th = thermal_load_matrix_unit(grid.dx, grid.dy, grid.dz, nu)
        fix_dofs = fixed_dofs_for_face(grid, "x_min")
        sink_nodes = grid.face_nodes("x_min")
        sink_temp = 25.0

        f_mech = build_load_vector(
            grid, [LoadCase(name="shear", face="x_max", region="full_face", force_n=(0.0, -500.0, 0.0))]
        )
        q_vec = build_heat_vector(
            grid, [HeatLoad(name="heat", kind="surface", power_w=25.0, face="x_max", region="full_face")]
        )
        flt = DensityFilter(grid, min_thickness_mm=6.0)
        rho = rng.uniform(0.25, 0.90, size=grid.n_elem)

        rp, dproj = heaviside_project(flt.apply(rho), beta, 0.5)
        c_s, _, dc_s_phys, _, _, _, _, _ = coupled_compliance_and_adjoint(
            grid, s_fea, t_fea, m_th, rp, E0, E_min, k0, k_min, alpha,
            p_simp, fix_dofs, sink_nodes, sink_temp, f_mech, q_vec, rtol=1e-9,
        )
        self.assertGreater(c_s, 0.0)
        grad_adj = flt.chain_rule(dproj, dc_s_phys)

        eps = 1e-6
        grad_fd = np.zeros_like(rho)
        for i in range(grid.n_elem):
            rp_p = rho.copy()
            rp_p[i] += eps
            rp_m = rho.copy()
            rp_m[i] -= eps
            pp, _ = heaviside_project(flt.apply(rp_p), beta, 0.5)
            pm, _ = heaviside_project(flt.apply(rp_m), beta, 0.5)
            cp, _, _, _, _, _, _, _ = coupled_compliance_and_adjoint(
                grid, s_fea, t_fea, m_th, pp, E0, E_min, k0, k_min, alpha,
                p_simp, fix_dofs, sink_nodes, sink_temp, f_mech, q_vec, rtol=1e-9,
            )
            cm, _, _, _, _, _, _, _ = coupled_compliance_and_adjoint(
                grid, s_fea, t_fea, m_th, pm, E0, E_min, k0, k_min, alpha,
                p_simp, fix_dofs, sink_nodes, sink_temp, f_mech, q_vec, rtol=1e-9,
            )
            grad_fd[i] = (cp - cm) / (2.0 * eps)

        rel = float(np.linalg.norm(grad_adj - grad_fd) / np.linalg.norm(grad_fd))
        self.assertLess(rel, 1e-5)

    def test_tm_calculix_validation_gate_passes(self) -> None:
        if not has_ccx():
            self.skipTest("CalculiX ccx not installed on this machine")
        spec = load_spec(Path(__file__).resolve().parents[1] / "specs" / "hot_bracket_tm.toml")
        report = run_tm_validation_gate(spec)
        self.assertTrue(report.passed)
        self.assertLess(report.max_temp_err_pct, 0.5)
        self.assertLess(report.disp_err_pct, 0.5)
        self.assertLess(report.vm_rel_err_pct, 5.0)

    def test_hot_bracket_tm_topopt_and_solid_ccx_verify(self) -> None:
        spec = load_spec(Path(__file__).resolve().parents[1] / "specs" / "hot_bracket_tm.toml")
        res = run_tm_simp(spec)
        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)

        self.assertLessEqual(res.greyness_mnd_pct, 5.0)
        self.assertGreater(res.safety_factor, 1.0)
        self.assertGreater(res.final_max_temp_c, spec.boundary.sink_temp_c)

        vol = np.reshape(res.rho_phys, (ds.nx, ds.ny, ds.nz), order="F")
        self.assertLess(float(np.max(np.abs(vol - vol[:, :, ::-1]))), 1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            audit = export_watertight_stl(
                res.rho_phys,
                grid,
                Path(tmp) / "hot_bracket.stl",
                max_volume_drift_pct=spec.export.max_volume_drift_pct,
                smooth_iters=spec.export.smooth_iters,
            )
            self.assertEqual(audit.boundary_edges, 0)
            self.assertEqual(audit.non_manifold_edges, 0)
            self.assertEqual(audit.flipped_edges, 0)

        if has_ccx():
            ver = verify_tm_with_calculix(spec, grid, res)
            self.assertLess(ver.temp_gap_pct, 10.0)
            self.assertLess(ver.disp_gap_pct, 10.0)

    def test_pareto_sweep_and_frontier_detection(self) -> None:
        rows = [
            {"mass_g": 10.0, "metric_value": 100.0},
            {"mass_g": 15.0, "metric_value": 110.0},  # dominated by row 0
            {"mass_g": 20.0, "metric_value": 60.0},
        ]
        self.assertEqual(mark_pareto_frontier(rows, "mass_g", "metric_value"), [True, False, True])

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            spec_p = api.init_spec("heat_sink", td / "hs.toml", material="Cu110")
            summary = run_pareto_sweep(
                spec_path=spec_p,
                volume_fractions=[0.30, 0.45],
                materials=["Cu110"],
                out_dir=td / "sweep_out",
                workers=2,
            )
            self.assertEqual(summary["n_variants"], 2)
            self.assertEqual(summary["n_pareto"], 2)
            for var in summary["variants"]:
                self.assertTrue(var["watertight"])
                self.assertTrue(Path(var["stl_path"]).is_file())
            self.assertTrue(Path(summary["summary_path"]).is_file())
            parsed = json.loads(Path(summary["summary_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["variants"]), 2)


if __name__ == "__main__":
    unittest.main()
