"""Tests for axis-selective roller BCs (fixed_axes) and [[extra_boundaries]]."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import SpecError, load_spec
from hephaestus.modules.structural.calculix import has_ccx, run_ccx_subset
from hephaestus.modules.structural.element import compute_gauss_stresses
from hephaestus.modules.structural.fea import FEASolver, build_load_vectors, fixed_dofs_for_spec
from hephaestus.modules.structural.simp import _build_passive_masks


def _roller_spec_toml(extra: str = "") -> str:
    return f"""
[meta]
name = "v19-roller"

[design_space]
length_mm = 32.0
height_mm = 16.0
width_mm = 16.0
voxel_mm = 4.0

[material]
name = "Al6061-T6"
E_mpa = 68900.0
nu = 0.33
yield_mpa = 276.0

[boundary]
fixed_face = "y_min"
fixed_axes = ["y"]

[[extra_boundaries]]
fixed_face = "x_min"
fixed_axes = ["x", "z"]
keep_solid = true

[[loads]]
name = "tip_xz"
face = "x_max"
region = "full_face"
force_n = [400.0, 0.0, -500.0]

[[keep_out]]
name = "y0_cutout"
shape = "box"
min_mm = [8.0, 0.0, 4.0]
max_mm = [24.0, 8.0, 12.0]

[optimize]
volume_fraction = 0.40
min_thickness_mm = 6.0
penalty_schedule = [1.0, 3.0]
beta_schedule = [1.0, 4.0]
max_iters_per_stage = 10
tol = 0.01

[export]
stl_path = "out/v19_roller.stl"
max_volume_drift_pct = 5.0
{extra}
"""


class V19RollerBCTests(unittest.TestCase):
    def test_spec_parsing_fixed_axes_and_extra_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "roller.toml"
            sp.write_text(_roller_spec_toml(), encoding="utf-8")
            spec = load_spec(sp)

            self.assertEqual(spec.boundary.fixed_axes, ("y",))
            self.assertFalse(spec.boundary.is_solid_clamp)
            self.assertEqual(len(spec.extra_boundaries), 1)
            self.assertEqual(spec.extra_boundaries[0].fixed_axes, ("x", "z"))
            self.assertTrue(spec.extra_boundaries[0].is_solid_clamp)
            self.assertEqual(len(spec.all_boundaries()), 2)

            # Invalid empty fixed_axes fails loud
            bad_empty = sp.with_name("bad_empty.toml")
            bad_empty.write_text(_roller_spec_toml().replace('fixed_axes = ["y"]', "fixed_axes = []"), encoding="utf-8")
            with self.assertRaises(SpecError):
                load_spec(bad_empty)

            # Invalid axis fails loud
            bad_ax = sp.with_name("bad_ax.toml")
            bad_ax.write_text(_roller_spec_toml().replace('fixed_axes = ["y"]', 'fixed_axes = ["w"]'), encoding="utf-8")
            with self.assertRaises(SpecError):
                load_spec(bad_ax)

            # Duplicate axis fails loud
            bad_dup = sp.with_name("bad_dup.toml")
            bad_dup.write_text(
                _roller_spec_toml().replace('fixed_axes = ["y"]', 'fixed_axes = ["y", "y"]'), encoding="utf-8"
            )
            with self.assertRaises(SpecError):
                load_spec(bad_dup)

    def test_roller_bc_mgcg_direct_parity_and_passive_masks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "roller.toml"
            sp.write_text(_roller_spec_toml(), encoding="utf-8")
            spec = load_spec(sp)

        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
        fixed_dofs = fixed_dofs_for_spec(grid, spec)
        _, f = build_load_vectors(grid, spec.loads)[0]

        # Passive mask must not force y_min roller face solid, so y0_cutout has zero overlap conflict
        passive_solid, passive_void, clamp_elems, _, _ = _build_passive_masks(grid, spec)
        self.assertFalse(np.any(passive_solid & passive_void))
        self.assertEqual(set(clamp_elems.tolist()), set(grid.boundary_elements(spec.extra_boundaries[0]).tolist()))

        # Direct LU vs MGCG parity on 8x4x4 mesh
        E_elem = np.full(grid.n_elem, spec.material.E_mpa, dtype=np.float64)
        solver = FEASolver(grid, spec.material.nu)
        res_dir = solver.solve(E_elem, f, fixed_dofs, solver="direct", rtol=1e-9)
        res_mg = solver.solve(E_elem, f, fixed_dofs, solver="mgcg", rtol=1e-8)

        rel_diff = float(np.linalg.norm(res_mg.u - res_dir.u) / np.linalg.norm(res_dir.u))
        self.assertLess(rel_diff, 1e-6)

        # y_min nodes must have uy == 0 while sliding freely in X and Z
        y_nodes = grid.face_nodes("y_min")
        self.assertEqual(float(np.max(np.abs(res_mg.u[3 * y_nodes + 1]))), 0.0)
        self.assertGreater(float(np.max(np.abs(res_mg.u[3 * y_nodes + 0]))), 1e-6)
        self.assertGreater(float(np.max(np.abs(res_mg.u[3 * y_nodes + 2]))), 1e-6)

    def test_roller_bc_calculix_parity(self) -> None:
        if not has_ccx():
            self.skipTest("CalculiX (ccx) not installed")

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "roller.toml"
            sp.write_text(_roller_spec_toml(), encoding="utf-8")
            spec = load_spec(sp)

        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
        fixed_dofs = fixed_dofs_for_spec(grid, spec)
        fixed_nodes = np.unique(fixed_dofs // 3)
        lc, f = build_load_vectors(grid, spec.loads)[0]
        tip_nodes, _ = grid.load_nodes(lc)

        E_elem = np.full(grid.n_elem, spec.material.E_mpa, dtype=np.float64)
        solver = FEASolver(grid, spec.material.nu)
        res = solver.solve(E_elem, f, fixed_dofs, solver="direct", rtol=1e-9)
        _, _, gp_vm = compute_gauss_stresses(grid, res.u, E_elem, spec.material.nu)
        heph_vm = float(np.max(gp_vm))
        heph_uz = float(np.mean(res.u[3 * tip_nodes + 2]))

        ccx = run_ccx_subset(
            grid=grid,
            active_elem_mask=np.ones(grid.n_elem, dtype=bool),
            E_mpa=spec.material.E_mpa,
            nu=spec.material.nu,
            fixed_face=spec.boundary.fixed_face,
            f_global=f,
            tip_face=lc.face,
            fixed_nodes_0=fixed_nodes,
            tip_nodes_0=tip_nodes,
            fixed_dofs_0=fixed_dofs,
        )
        ccx_uz = float(np.mean(ccx.tip_disp[:, 2]))
        disp_gap_pct = abs(heph_uz - ccx_uz) / abs(ccx_uz) * 100.0
        vm_gap_pct = abs(heph_vm - ccx.max_vm_mpa) / abs(ccx.max_vm_mpa) * 100.0
        self.assertLess(disp_gap_pct, 0.05)
        self.assertLess(vm_gap_pct, 0.05)


if __name__ == "__main__":
    unittest.main()
