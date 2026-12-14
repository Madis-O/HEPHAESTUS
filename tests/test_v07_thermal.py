#test_v07_thermal.py  tests for DC3D8 thermal element, 1D Fourier law, CalculiX DC3D8 gate, and 3D AM heat sink
# proves steady-state heat conduction physics independently before topological branching.

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus.core.am_filter import audit_overhang_45deg
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import HeatLoad, load_spec
from hephaestus.core.stl import export_watertight_stl
from hephaestus.modules.structural.calculix import has_ccx
from hephaestus.modules.thermal.element import conductivity_matrix_unit
from hephaestus.modules.thermal.fea import ThermalFEASolver, build_heat_vector
from hephaestus.modules.thermal.gate import run_thermal_validation_gate
from hephaestus.modules.thermal.simp import run_thermal_simp
from hephaestus.modules.thermal.verify import verify_thermal_with_calculix


class V07ThermalTests(unittest.TestCase):
    def test_dc3d8_conductivity_symmetry_and_constant_nullspace(self) -> None:
        ke = conductivity_matrix_unit(4.0, 4.0, 4.0)
        self.assertEqual(ke.shape, (8, 8))
        np.testing.assert_allclose(ke, ke.T, atol=1e-12)
        evals = np.linalg.eigvalsh(ke)
        # 1 constant-temperature zero mode + 7 strictly positive modes
        self.assertLess(abs(evals[0]), 1e-12)
        self.assertTrue(np.all(evals[1:] > 1e-8))
        np.testing.assert_allclose(ke @ np.ones(8), np.zeros(8), atol=1e-12)

    def test_1d_fourier_conduction_exact(self) -> None:
        grid = VoxelGrid(10, 2, 2, dx=4.0)
        k_mm = 0.167  # Al6061 ~167 W/(m*K)
        k_elem = np.full(grid.n_elem, k_mm, dtype=np.float64)
        q = build_heat_vector(
            grid, [HeatLoad(name="heat", kind="surface", power_w=100.0, face="x_max", region="full_face")]
        )
        sink_nodes = grid.face_nodes("x_min")
        res = ThermalFEASolver(grid).solve(k_elem, q, sink_nodes, sink_temp_c=25.0, solver="direct")
        dt_heph = float(np.mean(res.T[grid.face_nodes("x_max")] - 25.0))
        dt_exact = 100.0 * grid.lx / (k_mm * (grid.ly * grid.lz))
        rel_err = abs(dt_heph - dt_exact) / dt_exact
        self.assertLess(rel_err, 1e-10)

    def test_thermal_calculix_dc3d8_gate_passes(self) -> None:
        if not has_ccx():
            self.skipTest("CalculiX ccx not installed on this machine")
        spec = load_spec(Path(__file__).resolve().parents[1] / "specs" / "heat_sink_3d.toml")
        report = run_thermal_validation_gate(spec)
        self.assertTrue(report.passed)
        self.assertLess(report.max_temp_err_pct, 0.1)
        self.assertLess(report.temp_rel_l2_err_pct, 0.1)
        self.assertLess(report.fourier_1d_err_pct, 1e-4)
        self.assertLess(report.amg_parity_err, 1e-6)

    def test_3d_am_copper_heat_sink_topopt_and_solid_ccx_verify(self) -> None:
        spec = load_spec(Path(__file__).resolve().parents[1] / "specs" / "heat_sink_3d.toml")
        res = run_thermal_simp(spec)
        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)

        bad, above = audit_overhang_45deg(res.rho_phys, grid, "+y")
        self.assertGreater(above, 100)
        self.assertEqual(bad, 0)
        self.assertEqual(res.unsupported_overhangs, 0)
        self.assertLessEqual(res.greyness_mnd_pct, 5.0)
        self.assertGreater(res.thermal_resistance_k_per_w, 0.0)

        vol = np.reshape(res.rho_phys, (ds.nx, ds.ny, ds.nz), order="F")
        self.assertLess(float(np.max(np.abs(vol - vol[::-1, :, :]))), 1e-6)
        self.assertLess(float(np.max(np.abs(vol - vol[:, :, ::-1]))), 1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            audit = export_watertight_stl(
                res.rho_phys,
                grid,
                Path(tmp) / "heat_sink.stl",
                max_volume_drift_pct=spec.export.max_volume_drift_pct,
            )
            self.assertEqual(audit.boundary_edges, 0)
            self.assertEqual(audit.non_manifold_edges, 0)
            self.assertEqual(audit.flipped_edges, 0)

        if has_ccx():
            ver = verify_thermal_with_calculix(spec, grid, res)
            self.assertLess(ver.delta_t_gap_pct, 10.0)


if __name__ == "__main__":
    unittest.main()
