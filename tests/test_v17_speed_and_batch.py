#test_v17_speed_and_batch.py  tests for CPU default, fail-loud --gpu flag, and parallel batch execution
# verifies CPU default without GPU, zero silent fallback when CUDA is absent, and batch vs sequential parity.

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from hephaestus import api
from hephaestus.surrogate.infer import OnnxSurrogateUpsampler, SurrogateError, cuda_available


def _tiny_cantilever_toml(stl_path: Path) -> str:
    return f"""
[meta]
name = "v17-tiny"

[design_space]
length_mm = 64.0
height_mm = 32.0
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
volume_fraction = 0.40
min_thickness_mm = 6.0
penalty_schedule = [1.0, 2.0, 3.0]
beta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0]
max_iters_per_stage = 15
tol = 0.01

[export]
stl_path = "{stl_path.as_posix()}"
max_volume_drift_pct = 5.0
"""


class V17SpeedAndBatchTests(unittest.TestCase):
    def test_cpu_default_and_fail_loud_gpu_flag(self) -> None:
        model_path = Path(__file__).resolve().parents[1] / "out" / "surrogate_models" / "surrogate_v1.onnx"
        if model_path.is_file():
            up = OnnxSurrogateUpsampler(model_path)
            self.assertEqual(up.providers[0], "CPUExecutionProvider")

            if not cuda_available():
                with self.assertRaises(SurrogateError):
                    OnnxSurrogateUpsampler(model_path, provider="cuda")

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "tiny.toml"
            sp.write_text(_tiny_cantilever_toml(Path(td) / "out.stl"), encoding="utf-8")

            # Missing --surrogate-model fails loud when use_gpu=True
            with self.assertRaises(SurrogateError):
                api.run_spec(sp, skip_gate=True, skip_verify=True, use_gpu=True)

            if not cuda_available():
                if model_path.is_file():
                    with self.assertRaises(SurrogateError):
                        api.run_spec(
                            sp,
                            skip_gate=True,
                            skip_verify=True,
                            coarse_to_fine=True,
                            surrogate_model=model_path,
                            use_gpu=True,
                        )
                    with self.assertRaises(SurrogateError):
                        api.run_batch(
                            [sp],
                            workers=1,
                            coarse_to_fine=True,
                            surrogate_model=model_path,
                            gpu_workers=1,
                        )

                # CLI --gpu must fail non-zero, zero silent fallback
                proc = subprocess.run(
                    [sys.executable, "-m", "hephaestus", "run", str(sp), "--skip-gate", "--skip-verify", "--gpu"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)

    def test_parallel_batch_matches_sequential_results(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            sp1 = p / "part1.toml"
            sp2 = p / "part2.toml"
            sp1.write_text(_tiny_cantilever_toml(p / "part1_seq.stl"), encoding="utf-8")
            sp2.write_text(_tiny_cantilever_toml(p / "part2_seq.stl"), encoding="utf-8")

            seq1 = api.run_spec(sp1, skip_gate=True, skip_verify=True, threads=2)
            seq2 = api.run_spec(sp2, skip_gate=True, skip_verify=True, threads=2)

            sp1.write_text(_tiny_cantilever_toml(p / "part1_par.stl"), encoding="utf-8")
            sp2.write_text(_tiny_cantilever_toml(p / "part2_par.stl"), encoding="utf-8")
            batch = api.run_batch(
                [sp1, sp2],
                workers=2,
                threads_per_worker=2,
                skip_gate=True,
                skip_verify=True,
            )

            self.assertEqual(batch["n_specs"], 2)
            self.assertEqual(batch["workers"], 2)
            self.assertEqual(batch["threads_per_worker"], 2)
            for seq, item in zip((seq1, seq2), batch["runs"]):
                par = item["result"]
                self.assertEqual(par["stl"]["boundary_edges"], 0)
                self.assertEqual(par["stl"]["non_manifold_edges"], 0)
                self.assertEqual(par["stl"]["flipped_edges"], 0)
                self.assertAlmostEqual(
                    par["simp"]["volume_fraction"], seq["simp"]["volume_fraction"], delta=1e-6
                )
                self.assertLess(
                    abs(par["simp"]["final_compliance"] - seq["simp"]["final_compliance"])
                    / max(seq["simp"]["final_compliance"], 1e-12),
                    1e-4,
                )
                self.assertLess(
                    abs(par["simp"]["safety_factor"] - seq["simp"]["safety_factor"])
                    / max(seq["simp"]["safety_factor"], 1e-12),
                    1e-4,
                )

    def test_longest_first_and_weighted_threads_14cap(self) -> None:
        root = Path(__file__).resolve().parents[1]
        mac_specs = [
            root / "specs" / "mac_shin.toml",
            root / "specs" / "mac_body.toml",
            root / "specs" / "mac_abad.toml",
            root / "out" / "thigh_2mm.toml",
        ]
        if all(p.is_file() for p in mac_specs):
            works = [api._estimate_spec_work(p) for p in mac_specs]
            order = sorted(range(len(mac_specs)), key=lambda i: (-works[i], i))
            self.assertEqual([mac_specs[i].stem for i in order], ["mac_abad", "mac_body", "thigh_2mm", "mac_shin"])
            alloc = api._allocate_weighted_threads([works[i] for i in order], 14)
            self.assertEqual(alloc, [5, 4, 3, 2])
            self.assertEqual(sum(alloc), 14)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            small = p / "small.toml"
            large = p / "large.toml"
            small.write_text(_tiny_cantilever_toml(p / "small.stl"), encoding="utf-8")
            large_txt = _tiny_cantilever_toml(p / "large.stl").replace("length_mm = 64.0", "length_mm = 96.0")
            large.write_text(large_txt, encoding="utf-8")

            batch = api.run_batch(
                [small, large],
                workers=2,
                threads_per_worker=None,
                max_total_threads=6,
                skip_gate=True,
                skip_verify=True,
            )
            self.assertEqual(batch["launch_order"], [str(large), str(small)])
            self.assertEqual([r["spec_path"] for r in batch["runs"]], [str(small), str(large)])
            t_small, t_large = batch["runs"][0]["threads"], batch["runs"][1]["threads"]
            self.assertGreaterEqual(t_large, t_small)
            self.assertLessEqual(t_small + t_large, 6)

    def test_cli_max_total_threads_and_coarse_iters_flags(self) -> None:
        from hephaestus.cli import build_parser

        parser = build_parser()
        args_def = parser.parse_args(["batch", "a.toml", "b.toml"])
        self.assertIsNone(args_def.max_total_threads)  # None = cpu profile if set, else api falls back to 14
        self.assertIsNone(args_def.coarse_iters)

        args_bat = parser.parse_args(
            ["batch", "a.toml", "b.toml", "--max-total-threads", "6", "--coarse-to-fine", "--coarse-iters", "12"]
        )
        self.assertEqual(args_bat.max_total_threads, 6)
        self.assertEqual(args_bat.coarse_iters, 12)

        args_run = parser.parse_args(["run", "a.toml", "--coarse-to-fine", "--coarse-iters", "12"])
        self.assertEqual(args_run.coarse_iters, 12)


if __name__ == "__main__":
    unittest.main()
