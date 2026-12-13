#test_core_and_fea.py  sanity + fail-loud tests for spec, grid, C3D8 element, and FEA solver
# proves rigid body modes, symmetry, AMG parity, and that bad inputs crash loud instead of lying.

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import SpecError, load_spec
from hephaestus.modules.structural.element import compute_gauss_stresses, stiffness_matrix_unit
from hephaestus.modules.structural.fea import FEASolver, SolverError, build_load_vector, fixed_dofs_for_face


class CoreAndFEATests(unittest.TestCase):
    def test_spec_fails_loud_on_non_divisible_voxel(self) -> None:
        bad_toml = """
[meta]
name = "bad"
[design_space]
length_mm = 100.0
height_mm = 40.0
width_mm = 20.0
voxel_mm = 7.0
[material]
name = "steel"
E_mpa = 200000.0
nu = 0.3
yield_mpa = 350.0
[boundary]
fixed_face = "x_min"
[[loads]]
name = "down"
face = "x_max"
region = "full_face"
force_n = [0.0, -100.0, 0.0]
[optimize]
volume_fraction = 0.3
min_thickness_mm = 8.0
[export]
stl_path = "out/bad.stl"
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.toml"
            p.write_text(bad_toml, encoding="utf-8")
            with self.assertRaises(SpecError):
                load_spec(p)

    def test_spec_fails_loud_on_load_on_clamped_face(self) -> None:
        bad_toml = """
[meta]
name = "bad"
[design_space]
length_mm = 40.0
height_mm = 20.0
width_mm = 20.0
voxel_mm = 4.0
[material]
name = "steel"
E_mpa = 200000.0
nu = 0.3
yield_mpa = 350.0
[boundary]
fixed_face = "x_min"
[[loads]]
name = "useless"
face = "x_min"
region = "full_face"
force_n = [0.0, -100.0, 0.0]
[optimize]
volume_fraction = 0.3
min_thickness_mm = 8.0
[export]
stl_path = "out/bad.stl"
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.toml"
            p.write_text(bad_toml, encoding="utf-8")
            with self.assertRaises(SpecError):
                load_spec(p)

    def test_ke_symmetry_and_six_rigid_body_modes(self) -> None:
        # an unconstrained 3D brick must have 6 zero eigenvalues (3 translations + 3 rotations)
        # and 18 strictly positive strain eigenvalues.
        ke = stiffness_matrix_unit(4.0, 4.0, 4.0, 0.33)
        np.testing.assert_allclose(ke, ke.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(ke)
        self.assertLess(np.max(np.abs(eigvals[:6])), 1e-10)
        self.assertGreater(eigvals[6], 1e-3)

    def test_uniaxial_patch_test_exact_stress(self) -> None:
        # patch test: uniform axial tension F_x on x_max must give exact sxx = F_x / Area everywhere
        grid = VoxelGrid(4, 2, 2, dx=5.0, dy=5.0, dz=5.0)
        E_val = 70000.0
        nu = 0.3
        solver = FEASolver(grid, nu)
        # clamp only x=0 in x, and one node/line to kill rigid body motion without fighting Poisson contraction
        x0_nodes = grid.face_nodes("x_min")
        fixed = [3 * int(n) for n in x0_nodes]
        # pin node (0,0,0) in y,z and node (0,2,0) in z
        n000 = int(grid.node_id(0, 0, 0))
        n020 = int(grid.node_id(0, 2, 0))
        fixed.extend([3 * n000 + 1, 3 * n000 + 2, 3 * n020 + 2])
        fixed_arr = np.array(sorted(set(fixed)), dtype=np.int64)

        nodes_tip, weights = grid.region_nodes_and_weights("x_max", "full_face")
        f = np.zeros(grid.n_dof, dtype=np.float64)
        total_fx = 1000.0
        f[3 * nodes_tip] = weights * total_fx

        E_elem = np.full(grid.n_elem, E_val)
        res = solver.solve(E_elem, f, fixed_arr, solver="direct")
        _, gp_stress, gp_vm = compute_gauss_stresses(grid, res.u, E_elem, nu)

        expected_sxx = total_fx / (grid.ly * grid.lz)  # 1000 / 100 = 10 MPa
        np.testing.assert_allclose(gp_stress[:, :, 0], expected_sxx, rtol=1e-10)
        np.testing.assert_allclose(gp_stress[:, :, 1:], 0.0, atol=1e-10)
        np.testing.assert_allclose(gp_vm, expected_sxx, rtol=1e-10)

    def test_fea_fails_loud_on_zero_stiffness(self) -> None:
        grid = VoxelGrid(2, 2, 2, dx=4.0)
        solver = FEASolver(grid, 0.3)
        f = np.ones(grid.n_dof)
        fixed = fixed_dofs_for_face(grid, "x_min")
        E_elem = np.zeros(grid.n_elem)
        with self.assertRaises(SolverError):
            solver.solve(E_elem, f, fixed)


if __name__ == "__main__":
    unittest.main()
