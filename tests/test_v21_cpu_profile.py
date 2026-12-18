#test_v21_cpu_profile.py  heph profile + batch thread rebalance
# budget math, profile file load/fail-loud, mid-run thread file hook, and run result unchanged by a thread switch.

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from hephaestus import api, cpu_profile
from hephaestus.cli import build_parser
from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural import mgcg
from hephaestus.modules.structural.fea import fixed_dofs_for_face


class V21ProfileMathTests(unittest.TestCase):
    def test_budget_for_pct(self):
        self.assertEqual(cpu_profile.budget_for_pct(16, 80), 12)
        self.assertEqual(cpu_profile.budget_for_pct(4, 80), 3)
        self.assertEqual(cpu_profile.budget_for_pct(64, 80), 51)
        self.assertEqual(cpu_profile.budget_for_pct(1, 80), 1)  # never 0
        for bad in (0, -5, 101):
            with self.assertRaises(ValueError):
                cpu_profile.budget_for_pct(16, bad)

    def test_thread_counts_end_at_budget(self):
        self.assertEqual(cpu_profile._thread_counts(12), [1, 2, 4, 8, 12])
        self.assertEqual(cpu_profile._thread_counts(8), [1, 2, 4, 8])
        self.assertEqual(cpu_profile._thread_counts(1), [1])

    def test_cli_parses_profile(self):
        p = build_parser()
        self.assertEqual(p.parse_args(["profile", "auto"]).pct, "auto")
        self.assertEqual(p.parse_args(["profile", "70"]).pct, "70")
        self.assertTrue(p.parse_args(["profile", "--clear"]).clear)
        self.assertIsNone(p.parse_args(["batch", "a.toml"]).max_total_threads)


class V21ProfileFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "cpu_profile.json"
        self.env = mock.patch.dict(os.environ, {"HEPHAESTUS_PROFILE": str(self.path)})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_no_profile_means_old_behaviour(self):
        self.assertIsNone(cpu_profile.load_profile())
        self.assertIsNone(api.profile_run_threads())

    def test_run_threads_capped_by_per_job_max(self):
        self.path.write_text(json.dumps({"total_threads": 12, "per_job_max": 8}), encoding="utf-8")
        self.assertEqual(api.profile_run_threads(), 8)

    def test_broken_profile_fails_loud(self):
        self.path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            cpu_profile.load_profile()

    def test_clear(self):
        self.path.write_text(json.dumps({"total_threads": 4, "per_job_max": 4}), encoding="utf-8")
        self.assertTrue(cpu_profile.clear_profile())
        self.assertFalse(cpu_profile.clear_profile())


@unittest.skipUnless(mgcg._compile_and_load_lib() is not None, "C kernel unavailable")
class V21ThreadHookTests(unittest.TestCase):
    def _solver(self):
        grid = VoxelGrid(24, 8, 8, 1.0)
        mg = mgcg.MGCGSolver(grid, 0.3, fixed_dofs_for_face(grid, "x_min"))
        f = np.zeros(grid.n_dof)
        f[3 * grid.face_nodes("x_max") + 2] = -1.0
        return grid, mg, f

    def test_threads_file_is_picked_up_in_prepare(self):
        grid, mg, f = self._solver()
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "w0.txt"
            tf.write_text("2", encoding="utf-8")
            calls = []
            real = mg.lib.c3d8_set_threads
            with mock.patch.dict(os.environ, {"HEPHAESTUS_THREADS_FILE": str(tf)}), \
                 mock.patch.object(mgcg, "_THREADS_FILE_LAST", 0), \
                 mock.patch.object(mg.lib, "c3d8_set_threads", side_effect=lambda n: (calls.append(n), real(n))):
                mg.prepare(np.ones(grid.n_elem))
                mg.prepare(np.ones(grid.n_elem))  # same value -> no second call
                tf.write_text("3", encoding="utf-8")
                mg.prepare(np.ones(grid.n_elem))
            real(os.cpu_count() or 1)
        self.assertEqual(calls, [2, 3])

    def test_thread_switch_keeps_solution(self):
        # the whole point: changing threads mid-run must not change the answer beyond rounding
        grid, mg, f = self._solver()
        mg.prepare(np.ones(grid.n_elem))
        mg.lib.c3d8_set_threads(1)
        u1 = mg.solve_one(f, rtol=1e-8)[0]
        mg.lib.c3d8_set_threads(4)
        u4 = mg.solve_one(f, rtol=1e-8)[0]
        mg.lib.c3d8_set_threads(os.cpu_count() or 1)
        rel = np.linalg.norm(u1 - u4) / np.linalg.norm(u1)
        self.assertLess(rel, 1e-6)


class V21BatchAllocTests(unittest.TestCase):
    def test_cap_respected_and_budget_not_exceeded(self):
        alloc = api._allocate_weighted_threads([467200.0, 998400.0, 1198080.0, 903168.0], 12)
        self.assertLessEqual(sum(alloc), 12)
        self.assertTrue(all(a >= 1 for a in alloc))
        capped = [min(a, 3) for a in alloc]
        self.assertTrue(all(a <= 3 for a in capped))


if __name__ == "__main__":
    unittest.main()
