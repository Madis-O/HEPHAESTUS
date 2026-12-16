#test_v16_grouped_bore.py  tests for grouped load superposition, bore boundary clamps, SIMP, and CalculiX parity
# verifies spec validation, build_load_vectors grouping, bore passive mask cleanup, SIMP, and ccx verify.

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import SpecError, load_spec
from hephaestus.modules.structural.calculix import has_ccx
from hephaestus.modules.structural.fea import FEASolver, build_load_vectors, fixed_dofs_for_boundary
from hephaestus.modules.structural.simp import _build_passive_masks, run_simp
from hephaestus.modules.structural.verify import verify_optimized_with_calculix


def _write_temp_spec(text: str, tmpdir: Path, name: str = "spec.toml") -> Path:
    p = tmpdir / name
    p.write_text(text, encoding="utf-8")
    return p


class V16GroupedBoreTests(unittest.TestCase):
    def test_grouped_loads_superposition_and_order(self) -> None:
        toml_grouped = """
[meta]
name = "grouped-cantilever"

[design_space]
length_mm = 20.0
height_mm = 10.0
width_mm = 10.0
voxel_mm = 5.0

[material]
name = "Al6061-T6"
E_mpa = 68900.0
nu = 0.33
yield_mpa = 276.0

[boundary]
fixed_face = "x_min"

[[loads]]
name = "solo_a"
region = "full_face"
face = "x_max"
force_n = [0.0, -50.0, 0.0]
weight = 2.0

[[loads]]
name = "part_1"
group = "combo"
region = "full_face"
face = "x_max"
force_n = [0.0, -100.0, 0.0]
weight = 1.5

[[loads]]
name = "solo_b"
region = "full_face"
face = "y_max"
force_n = [30.0, 0.0, 0.0]
weight = 1.0

[[loads]]
name = "part_2"
group = "combo"
region = "full_face"
face = "y_max"
force_n = [0.0, 0.0, 80.0]
weight = 1.5

[optimize]
volume_fraction = 0.4
min_thickness_mm = 6.0

[export]
stl_path = "out/grouped.stl"
max_volume_drift_pct = 5.0
"""
        with tempfile.TemporaryDirectory() as td:
            sp = load_spec(_write_temp_spec(toml_grouped, Path(td)))
            ds = sp.design_space
            grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
            pairs = build_load_vectors(grid, sp.loads)

            self.assertEqual([lc.name for lc, _ in pairs], ["solo_a", "combo", "solo_b"])
            self.assertAlmostEqual(pairs[1][0].weight, 1.5)

            # Build ungrouped baseline to check exact linear superposition: u(part_1+part_2) == u(part_1) + u(part_2)
            sp_ungrouped = load_spec(
                _write_temp_spec(toml_grouped.replace('group = "combo"\n', ""), Path(td), "ungrouped.toml")
            )
            upairs = build_load_vectors(grid, sp_ungrouped.loads)
            f_sum = upairs[1][1] + upairs[3][1]
            self.assertLess(float(np.max(np.abs(pairs[1][1] - f_sum))), 1e-12)

            fea = FEASolver(grid, sp.material.nu)
            fixed = fixed_dofs_for_boundary(grid, sp.boundary)
            E_elem = np.full(grid.n_elem, sp.material.E_mpa, dtype=np.float64)
            u_combo = fea.solve(E_elem, pairs[1][1], fixed, solver="direct").u
            u_1 = fea.solve(E_elem, upairs[1][1], fixed, solver="direct").u
            u_2 = fea.solve(E_elem, upairs[3][1], fixed, solver="direct").u
            rel_err = float(np.linalg.norm(u_combo - (u_1 + u_2)) / np.linalg.norm(u_combo))
            self.assertLess(rel_err, 1e-10)

    def test_grouped_loads_mismatched_weights_fail(self) -> None:
        toml_bad = """
[meta]
name = "bad-group"

[design_space]
length_mm = 20.0
height_mm = 10.0
width_mm = 10.0
voxel_mm = 5.0

[material]
name = "Al6061-T6"
E_mpa = 68900.0
nu = 0.33
yield_mpa = 276.0

[boundary]
fixed_face = "x_min"

[[loads]]
name = "a"
group = "pair"
face = "x_max"
force_n = [0.0, -10.0, 0.0]
weight = 1.0

[[loads]]
name = "b"
group = "pair"
face = "y_max"
force_n = [0.0, -10.0, 0.0]
weight = 2.0

[optimize]
volume_fraction = 0.4
min_thickness_mm = 6.0

[export]
stl_path = "out/bad.stl"
max_volume_drift_pct = 5.0
"""
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SpecError):
                load_spec(_write_temp_spec(toml_bad, Path(td)))

    def test_bore_boundary_masks_simp_and_calculix(self) -> None:
        toml_bore = """
[meta]
name = "bore-link"

[design_space]
length_mm = 60.0
height_mm = 30.0
width_mm = 15.0
voxel_mm = 5.0

[material]
name = "Al6061-T6"
E_mpa = 68900.0
nu = 0.33
yield_mpa = 276.0

[boundary]
region = "bore"
center_mm = [12.5, 15.0, 7.5]
axis = "z"
radius_mm = 5.0

[[loads]]
name = "tip_force"
group = "main"
region = "bore"
center_mm = [50.0, 15.0, 7.5]
axis = "z"
radius_mm = 4.0
force_n = [0.0, -500.0, 0.0]

[[loads]]
name = "mid_balance"
group = "main"
region = "bore"
center_mm = [27.5, 15.0, 7.5]
axis = "z"
radius_mm = 3.0
force_n = [0.0, 1250.0, 0.0]

[[keep_out]]
name = "clamp_hole"
shape = "cylinder"
center_mm = [12.5, 15.0, 7.5]
axis = "z"
radius_mm = 5.0
length_mm = 15.0

[[keep_in]]
name = "clamp_ring"
shape = "cylinder"
center_mm = [12.5, 15.0, 7.5]
axis = "z"
radius_mm = 9.0
inner_radius_mm = 5.1
length_mm = 15.0

[optimize]
optimizer = "oc"
objective = "min_compliance"
volume_fraction = 0.72
min_thickness_mm = 6.0
penalty_schedule = [1.0, 3.0]
beta_schedule = [1.0, 4.0, 16.0]
max_iters_per_stage = 15
tol = 0.01

[export]
stl_path = "out/bore_link.stl"
max_volume_drift_pct = 5.0
"""
        with tempfile.TemporaryDirectory() as td:
            sp = load_spec(_write_temp_spec(toml_bore, Path(td)))
            self.assertEqual(sp.boundary.region, "bore")
            self.assertEqual(sp.boundary.fixed_face, "")

            ds = sp.design_space
            grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
            bnodes = grid.boundary_nodes(sp.boundary)
            self.assertGreater(len(bnodes), 0)

            ps, pv, clamp_elems, load_elems, _ = _build_passive_masks(grid, sp)
            self.assertFalse(np.any(ps & pv))
            self.assertFalse(np.any(pv[clamp_elems]))
            self.assertFalse(np.any(pv[load_elems]))

            simp_res = run_simp(sp, save_rho=False, max_greyness_pct=15.0)
            self.assertGreater(simp_res.final_compliance, 0.0)
            self.assertLessEqual(simp_res.greyness_mnd_pct, 15.0)

            if has_ccx():
                rep = verify_optimized_with_calculix(sp, grid, simp_res, max_disp_gap_pct=10.0)
                self.assertLessEqual(rep.disp_gap_pct, 10.0)
                self.assertGreater(rep.ccx_max_vm_mpa, 0.0)


if __name__ == "__main__":
    unittest.main()
