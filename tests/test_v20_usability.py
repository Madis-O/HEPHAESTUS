"""Usability tests: strict inspect preflight, loud fallback status, and batch/sweep --resume."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from hephaestus import api
from hephaestus.cli import _print_c2f_card, build_parser
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import SpecError
from hephaestus.core.stl import export_watertight_stl
from hephaestus.surrogate.coarse_to_fine import CoarseToFineReport


def _base_toml(stl_path: Path, extra: str = "", vf: float = 0.40) -> str:
    return f"""
[meta]
name = "v20-test"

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
fixed_face = "x_min"

[[loads]]
name = "tip"
face = "x_max"
region = "full_face"
force_n = [0.0, -500.0, 0.0]

[optimize]
volume_fraction = {vf}
min_thickness_mm = 6.0
penalty_schedule = [1.0, 3.0]
beta_schedule = [1.0, 4.0]
max_iters_per_stage = 10
tol = 0.01

[export]
stl_path = "{stl_path.as_posix()}"
max_volume_drift_pct = 5.0
{extra}
"""


class V20UsabilityTests(unittest.TestCase):
    def test_inspect_spec_catches_impossible_volume_fractions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            sp_solid = p / "too_much_solid.toml"
            sp_solid.write_text(
                _base_toml(
                    p / "s.stl",
                    vf=0.40,
                    extra="""
[[keep_in]]
name = "big_block"
shape = "box"
min_mm = [4.0, 0.0, 0.0]
max_mm = [28.0, 16.0, 16.0]
""",
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SpecError):
                api.inspect_spec(sp_solid)

            sp_void = p / "too_much_void.toml"
            sp_void.write_text(
                _base_toml(
                    p / "v.stl",
                    vf=0.40,
                    extra="""
[[keep_out]]
name = "huge_cut"
shape = "box"
min_mm = [4.0, 0.0, 0.0]
max_mm = [28.0, 16.0, 16.0]
""",
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SpecError):
                api.inspect_spec(sp_void)

    def test_c2f_card_loud_fallback_warning(self) -> None:
        rep_fb = CoarseToFineReport(
            mode="onnx:surrogate_v1",
            coarse_grid="4x2x2",
            fine_grid="8x4x4",
            coarse_voxel_mm=8.0,
            fine_voxel_mm=4.0,
            coarse_iters=10,
            polish_iters=8,
            coarse_time_s=0.5,
            upsample_time_s=0.05,
            polish_time_s=0.4,
            total_time_s=0.95,
            coarse_greyness_mnd_pct=1.2,
            surrogate_path="trilinear_fallback",
        )
        buf_fb = io.StringIO()
        with contextlib.redirect_stdout(buf_fb):
            _print_c2f_card(rep_fb, "demo")
        out_fb = buf_fb.getvalue()
        self.assertIn("[WARN]", out_fb)
        self.assertIn("trilinear_fallback", out_fb)

        rep_ok = CoarseToFineReport(**{**rep_fb.__dict__, "surrogate_path": "onnx"})
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            _print_c2f_card(rep_ok, "demo")
        out_ok = buf_ok.getvalue()
        self.assertIn("[INFO]", out_ok)
        self.assertIn("path=onnx", out_ok)

    def test_batch_resume_skips_cached_watertight_part(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            stl_p = p / "cached_part.stl"
            export_watertight_stl(np.ones(8, dtype=np.float64), VoxelGrid(2, 2, 2, 4.0), stl_p, smooth_iters=0)
            cache_p = stl_p.with_name(stl_p.name + ".heph.json")
            cache_p.write_text(
                json.dumps(
                    {
                        "physics": "structural",
                        "simp": {"final_compliance": 12.34, "safety_factor": 3.5},
                        "stl": {"stl_path": str(stl_p)},
                    }
                ),
                encoding="utf-8",
            )
            sp = p / "part.toml"
            sp.write_text(_base_toml(stl_p), encoding="utf-8")

            with mock.patch("hephaestus.api.subprocess.run", side_effect=AssertionError("should not invoke worker")):
                res = api.run_batch([sp], workers=1, resume=True)

            self.assertEqual(res["resumed_count"], 1)
            self.assertEqual(res["n_specs"], 1)
            self.assertTrue(res["runs"][0]["resumed"])
            self.assertEqual(res["runs"][0]["provider"], "cached")
            self.assertEqual(res["runs"][0]["wall_time_s"], 0.0)

    def test_sweep_resume_reuses_completed_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            out_dir = p / "sweep_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            sp = p / "base.toml"
            sp.write_text(_base_toml(p / "base.stl"), encoding="utf-8")

            stl_var = out_dir / "Al6061-T6_vf35.stl"
            export_watertight_stl(np.ones(8, dtype=np.float64), VoxelGrid(2, 2, 2, 4.0), stl_var, smooth_iters=0)
            (out_dir / "sweep_summary.json").write_text(
                json.dumps(
                    {
                        "variants": [
                            {
                                "material": "Al6061-T6",
                                "volume_fraction": 0.35,
                                "mass_g": 42.0,
                                "volume_mm3": 15555.0,
                                "metric_name": "final_compliance",
                                "metric_value": 10.5,
                                "greyness_mnd_pct": 0.1,
                                "runtime_s": 1.2,
                                "stl_path": str(stl_var),
                                "watertight": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch(
                "hephaestus.core.sweep._run_variant_worker", side_effect=AssertionError("should not run worker")
            ):
                res = api.run_sweep(
                    sp,
                    volume_fractions=[0.35],
                    materials=["Al6061-T6"],
                    out_dir=out_dir,
                    workers=1,
                    resume=True,
                )

            self.assertEqual(res["resumed_count"], 1)
            self.assertEqual(res["n_variants"], 1)
            self.assertTrue(res["variants"][0]["resumed"])
            self.assertTrue(res["variants"][0]["pareto"])

    def test_cli_batch_and_sweep_resume_flags(self) -> None:
        parser = build_parser()
        b_def = parser.parse_args(["batch", "a.toml"])
        self.assertFalse(b_def.resume)
        b_res = parser.parse_args(["batch", "a.toml", "--resume"])
        self.assertTrue(b_res.resume)

        s_def = parser.parse_args(["sweep", "a.toml"])
        self.assertFalse(s_def.resume)
        s_res = parser.parse_args(["sweep", "a.toml", "--resume"])
        self.assertTrue(s_res.resume)


if __name__ == "__main__":
    unittest.main()
