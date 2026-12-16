#test_v13_coarse_to_fine.py  tests for surrogate grid_ops and zero-ML trilinear coarse-to-fine pipeline
# verifies Fortran<->C axis ordering, cell-centered trilinear upsampling, strain-energy scaling, and end-to-end c2f.

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import load_spec
from hephaestus.modules.structural.simp import OptimizationError
from hephaestus.surrogate import (
    CoarseToFineReport,
    build_coarse_spec,
    channel_first_to_flat,
    flat_to_3d,
    flat_to_channel_first,
    grid_3d_to_flat,
    normalize_strain_energy,
    run_coarse_to_fine_simp,
    upsample_field_trilinear,
)


class V13CoarseToFineTests(unittest.TestCase):
    def test_axis_order_and_channel_first_roundtrip(self) -> None:
        dims = (7, 5, 3)
        grid = VoxelGrid(*dims, dx=2.0)
        rng = np.random.default_rng(7)
        arr_flat = rng.normal(size=grid.n_elem)

        arr_3d = flat_to_3d(arr_flat, dims)
        self.assertEqual(arr_3d.shape, dims)
        for ix, iy, iz in ((0, 0, 0), (6, 0, 0), (2, 4, 1), (5, 3, 2)):
            self.assertEqual(arr_3d[ix, iy, iz], arr_flat[grid.elem_id(ix, iy, iz)])

        arr_dhw = flat_to_channel_first(arr_flat, dims)
        self.assertEqual(arr_dhw.shape, (dims[2], dims[1], dims[0]))
        self.assertTrue(arr_dhw.flags["C_CONTIGUOUS"])
        for ix, iy, iz in ((0, 0, 0), (6, 0, 0), (2, 4, 1), (5, 3, 2)):
            self.assertEqual(arr_dhw[iz, iy, ix], arr_flat[grid.elem_id(ix, iy, iz)])

        np.testing.assert_array_equal(grid_3d_to_flat(arr_3d), arr_flat)
        np.testing.assert_array_equal(channel_first_to_flat(arr_dhw), arr_flat)

    def test_trilinear_upsample_constants_symmetry_and_cell_centers(self) -> None:
        # Constant preservation on non-cubic dims
        c_dims = (4, 3, 2)
        f_dims = (8, 6, 4)
        ones_c = np.full(int(np.prod(c_dims)), 0.37, dtype=np.float64)
        ones_f = upsample_field_trilinear(ones_c, c_dims, f_dims)
        np.testing.assert_allclose(ones_f, 0.37, rtol=1e-12, atol=1e-12)

        # Symmetry preservation + exact midpoint interpolation on 2x2x2 -> 4x4x4
        c2 = np.zeros((2, 2, 2), dtype=np.float64)
        c2[1, :, :] = 1.0  # linear step in x: 0 at x=0.5, 1 at x=1.5
        f4 = flat_to_3d(upsample_field_trilinear(grid_3d_to_flat(c2), (2, 2, 2), (4, 4, 4)), (4, 4, 4))
        # Fine centers map to coarse coords [0.0, 0.25, 0.75, 1.0]
        np.testing.assert_allclose(f4[:, 0, 0], [0.0, 0.25, 0.75, 1.0], rtol=1e-12, atol=1e-12)
        # Symmetric along y and z
        np.testing.assert_allclose(f4, np.flip(f4, axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f4, np.flip(f4, axis=2), rtol=1e-12, atol=1e-12)

    def test_normalize_strain_energy_scale_invariance(self) -> None:
        rng = np.random.default_rng(11)
        ce_base = np.exp(rng.uniform(-4.0, 2.0, size=200))
        solid = rng.random(200) > 0.4
        ce_base[~solid] *= 1e-6

        n1 = normalize_strain_energy(ce_base * 1e-6, solid_mask=solid)
        n2 = normalize_strain_energy(ce_base * 1e6, solid_mask=solid)
        np.testing.assert_allclose(n1, n2, rtol=1e-12, atol=1e-12)
        self.assertGreaterEqual(float(np.min(n1)), 0.0)
        self.assertLessEqual(float(np.max(n1)), 1.0)
        np.testing.assert_array_equal(normalize_strain_energy(np.zeros(20)), np.zeros(20))

    def test_coarse_to_fine_small_cantilever_and_odd_grid_error(self) -> None:
        toml_tmpl = """
[meta]
name = "c2f-unit"

[design_space]
length_mm = {length}
height_mm = 24.0
width_mm = 16.0
voxel_mm = 2.0

[material]
name = "Al6061-T6"
E_mpa = 68900.0
nu = 0.33
yield_mpa = 276.0

[boundary]
fixed_face = "x_min"

[[loads]]
name = "tip_down"
face = "x_max"
region = "full_face"
force_n = [0.0, -500.0, 0.0]

[optimize]
volume_fraction = 0.40
min_thickness_mm = 6.0
penalty_schedule = [1.0, 2.0, 3.0]
beta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0]
max_iters_per_stage = 15
move_limit = 0.2
tol = 0.01

[export]
stl_path = "out/c2f_unit.stl"
max_volume_drift_pct = 2.0
"""
        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "ok.toml"
            ok_path.write_text(toml_tmpl.format(length=64.0), encoding="utf-8")
            spec = load_spec(ok_path)

            coarse_spec = build_coarse_spec(spec)
            self.assertEqual((coarse_spec.design_space.nx, coarse_spec.design_space.ny, coarse_spec.design_space.nz), (16, 6, 4))
            self.assertEqual(coarse_spec.design_space.voxel_mm, 4.0)

            res, report = run_coarse_to_fine_simp(spec, polish_iters=8, save_rho=False)
            self.assertIsInstance(report, CoarseToFineReport)
            self.assertEqual(report.mode, "trilinear")
            self.assertEqual(report.coarse_grid, "16x6x4")
            self.assertEqual(report.fine_grid, "32x12x8")
            self.assertLessEqual(res.greyness_mnd_pct, 5.0)
            self.assertEqual(res.n_components, 1)
            self.assertAlmostEqual(res.volume_fraction, 0.40, delta=0.02)
            self.assertIsNotNone(res.elem_ce)

            odd_path = Path(tmp) / "odd.toml"
            odd_path.write_text(toml_tmpl.format(length=62.0), encoding="utf-8")
            odd_spec = load_spec(odd_path)
            with self.assertRaises(OptimizationError):
                build_coarse_spec(odd_spec)


if __name__ == "__main__":
    unittest.main()
