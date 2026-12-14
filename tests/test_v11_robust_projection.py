#test_v11_robust_projection.py  Tests for robust eroded/dilated projection, post-filter passive solids, spec checks
# small cantilever runs so it stays fast. checks the stuff that broke the 2 mm thigh, not the looks.

import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hephaestus.core.filter import DensityFilter
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import SpecError, load_spec
from hephaestus.modules.structural.simp import OptimizationError, _project_field, run_simp

CANTILEVER = Path(__file__).resolve().parents[1] / "specs" / "cantilever.toml"


def _spec_with(optimize_lines: dict[str, str], tmp: str):
    """cantilever.toml with some [optimize] lines swapped/added, written to tmp"""
    text = CANTILEVER.read_text(encoding="utf-8")
    for key, val in optimize_lines.items():
        line = f"{key} = {val}"
        if re.search(rf"^{key} = .*$", text, flags=re.M):
            text = re.sub(rf"^{key} = .*$", line, text, flags=re.M)
        else:
            text = text.replace("[optimize]\n", f"[optimize]\n{line}\n")
    text = re.sub(r'^stl_path = .*$', f'stl_path = "{Path(tmp, "c.stl").as_posix()}"', text, flags=re.M)
    p = Path(tmp) / "c.toml"
    p.write_text(text, encoding="utf-8")
    return load_spec(p)


class V11RobustProjectionTests(unittest.TestCase):
    def test_passive_solid_stays_one_after_projection(self):
        # thin forced ring next to void used to get blurred to grey and snapped to 0 at high beta
        g = VoxelGrid(20, 10, 4, 2.0)
        filt = DensityFilter(g, 14.0)
        rho = np.zeros(g.n_elem)
        solid = np.zeros(g.n_elem, dtype=bool)
        solid[g.elem_centers[:, 0] < 3.0] = True  # 1-voxel strip, all neighbours void
        rho[solid] = 1.0
        void = np.zeros(g.n_elem, dtype=bool)
        phys, _, _ = _project_field(filt, g, rho, 32.0, 0.5, void, None, passive_solid=solid)
        self.assertTrue(np.all(phys[solid] == 1.0))

    def test_robust_eta_spec_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SpecError):
                _spec_with({"robust_eta": "[0.35, 0.5, 0.65]"}, tmp)  # wrong order
            spec = _spec_with({"robust_eta": "[0.65, 0.5, 0.35]"}, tmp)
            self.assertEqual(spec.optimize.robust_eta, (0.65, 0.5, 0.35))
            with self.assertRaises(OptimizationError):
                run_simp(spec)  # oc + robust isn't wired, must scream

    def test_robust_mma_run_hits_volume_and_stays_one_piece(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = _spec_with(
                {
                    "optimizer": '"mma"',
                    "robust_eta": "[0.65, 0.5, 0.35]",
                    "penalty_schedule": "[3.0]",
                    "beta_schedule": "[1.0, 2.0, 4.0, 8.0]",
                    "max_iters_per_stage": "25",
                },
                tmp,
            )
            res = run_simp(spec)
        # intermediate lands near the target even though mma only ever sees the dilated volume
        self.assertAlmostEqual(res.volume_fraction, spec.optimize.volume_fraction, delta=0.05)
        self.assertEqual(res.n_components, 1)
        self.assertGreater(res.final_compliance, 0.0)


if __name__ == "__main__":
    unittest.main()
