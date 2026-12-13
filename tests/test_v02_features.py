#test_v02_features.py  tests for BSR3+RBM AMG parity, keep-in/keep-out masks, and multi-load cases
# proves opposing loads don't cancel out and keep-out bores stay cleanly void.

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import load_spec
from hephaestus.modules.structural.fea import FEASolver, build_load_vectors, fixed_dofs_for_face
from hephaestus.modules.structural.simp import OptimizationError, run_simp


class V02FeatureTests(unittest.TestCase):
    def test_bsr3_rbm_amg_matches_direct_under_1e9_contrast(self) -> None:
        grid = VoxelGrid(10, 6, 4, dx=4.0)
        fea = FEASolver(grid, 0.33)
        fixed = fixed_dofs_for_face(grid, "x_min")
        spec = load_spec(Path(__file__).resolve().parents[1] / "specs" / "cantilever.toml")
        f = build_load_vectors(grid, spec.loads)[0][1]

        ijk = grid.elem_ijk
        solid = (ijk[:, 0] == 0) | (ijk[:, 0] == 9) | (ijk[:, 1] == 0) | (ijk[:, 1] == 5)
        E_elem = np.where(solid, 68900.0, 1e-9 * 68900.0)

        r_dir = fea.solve(E_elem, f, fixed, solver="direct")
        r_amg = fea.solve(E_elem, f, fixed, solver="amg", rtol=1e-7)
        rel_err = float(np.linalg.norm(r_dir.u - r_amg.u) / np.linalg.norm(r_dir.u))
        self.assertLess(rel_err, 1e-4)

    def test_keep_out_void_respected_and_overlap_fails_loud(self) -> None:
        spec_path = Path(__file__).resolve().parents[1] / "specs" / "bracket_multiload.toml"
        spec = load_spec(spec_path)
        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
        bore_mask = grid.region_elements(spec.keep_out[0])
        self.assertGreater(int(np.sum(bore_mask)), 20)

        # overlapping keep_in and keep_out must fail loud
        bad_toml = spec_path.read_text(encoding="utf-8") + """
[[keep_in]]
name = "clash"
shape = "box"
min_mm = [30.0, 20.0, 0.0]
max_mm = [50.0, 40.0, 20.0]
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "clash.toml"
            p.write_text(bad_toml, encoding="utf-8")
            bad_spec = load_spec(p)
            with self.assertRaises(OptimizationError):
                run_simp(bad_spec)

    def test_opposing_multiload_stays_symmetric_and_positive_compliance(self) -> None:
        spec_path = Path(__file__).resolve().parents[1] / "specs" / "bracket_multiload.toml"
        spec = load_spec(spec_path)
        res = run_simp(spec)
        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)

        # bore voxels must stay exact 0.0
        bore_mask = grid.region_elements(spec.keep_out[0])
        self.assertEqual(float(np.max(res.rho_phys[bore_mask])), 0.0)
        self.assertGreater(res.final_compliance, 0.0)
        self.assertLessEqual(res.greyness_mnd_pct, 5.0)

        # symmetric opposing loads (+F and -F) -> y-flipped density field should match closely
        vol = np.reshape(res.rho_phys, (ds.nx, ds.ny, ds.nz), order="F")
        y_asym = float(np.mean(np.abs(vol - vol[:, ::-1, :])))
        self.assertLess(y_asym, 0.03)


if __name__ == "__main__":
    unittest.main()
