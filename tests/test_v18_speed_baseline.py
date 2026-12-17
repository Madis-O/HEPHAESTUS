"""Deterministic 4mm mac_shin baseline & regression test (1e-6 rel tol on per-iter compliance)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "tests" / "baselines" / "shin_4mm_baseline.json"
PINNED_THREADS = "8"


def run_shin_4mm_case() -> dict:
    """Run deterministic 4mm mac_shin case with fixed seeds and pinned thread count."""
    import numpy as np

    np.random.seed(42)
    from hephaestus.api import MATERIALS
    from hephaestus.core.spec import load_spec
    from hephaestus.modules.structural.simp import run_simp
    from hephaestus.surrogate.coarse_to_fine import build_coarse_spec

    env_stl = ROOT / "out" / "mac_shin_envelope.stl"
    if not env_stl.is_file():
        subprocess.run(
            [sys.executable, str(ROOT / "specs" / "mac_shin_envelope.py")],
            cwd=str(ROOT),
            check=True,
        )

    spec_2mm = load_spec(ROOT / "specs" / "mac_shin.toml")
    spec_4mm = build_coarse_spec(spec_2mm, factor=2)
    res = run_simp(
        spec_4mm,
        stages_override=[(3.0, 2.0), (3.0, 8.0), (3.0, 32.0)],
        max_iters_override=15,
        save_rho=False,
        max_greyness_pct=100.0,
    )
    voxel_vol_cm3 = (spec_4mm.design_space.voxel_mm ** 3) * 1e-3
    density_g_cm3 = float(MATERIALS.get(spec_4mm.material.name, {}).get("density_g_cm3", 2.70))
    mass_simp_g = float(res.volume_fraction * res.rho_phys.size * voxel_vol_cm3 * density_g_cm3)
    mass_bin_g = float(np.sum(res.rho_phys >= 0.5) * voxel_vol_cm3 * density_g_cm3)
    sf_interior = (
        float(spec_4mm.material.yield_mpa / res.interior_peak_vm_mpa)
        if res.interior_peak_vm_mpa > 0.0
        else float("inf")
    )
    return {
        "spec": "mac_shin_4mm_coarsen2",
        "threads": int(os.environ.get("OMP_NUM_THREADS", PINNED_THREADS)),
        "stages": [[3.0, 2.0], [3.0, 8.0], [3.0, 32.0]],
        "max_iters_per_stage": 15,
        "total_iters": int(res.total_iters),
        "iter_compliances": [float(c) for c in res.iter_compliances],
        "final_compliance": float(res.final_compliance),
        "volume_fraction": float(res.volume_fraction),
        "mass_simp_g": mass_simp_g,
        "mass_bin_g": mass_bin_g,
        "max_solid_vm_mpa": float(res.max_solid_vm_mpa),
        "interior_peak_vm_mpa": float(res.interior_peak_vm_mpa),
        "sf_global": float(res.safety_factor),
        "sf_interior": sf_interior,
        "runtime_s": float(res.runtime_s),
    }


def run_in_pinned_subprocess() -> dict:
    """Execute the baseline case in a fresh Python process with pinned thread env vars."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = PINNED_THREADS
    env["MKL_NUM_THREADS"] = PINNED_THREADS
    env["OPENBLAS_NUM_THREADS"] = PINNED_THREADS
    env["NUMEXPR_NUM_THREADS"] = PINNED_THREADS
    code = (
        "import json; "
        "from tests.test_v18_speed_baseline import run_shin_4mm_case; "
        "print(json.dumps(run_shin_4mm_case()))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Baseline subprocess failed (exit={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Baseline subprocess produced no JSON output:\n{proc.stdout}\n{proc.stderr}")


class TestV18SpeedBaseline(unittest.TestCase):
    @unittest.skipIf(
        os.environ.get("HEPHAESTUS_SKIP_SLOW_TESTS") == "1",
        "slow baseline skipped by HEPHAESTUS_SKIP_SLOW_TESTS=1",
    )
    def test_matches_4mm_shin_baseline_1e6(self) -> None:
        self.assertTrue(BASELINE_PATH.exists(), f"Missing baseline file: {BASELINE_PATH}")
        ref = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        cur = run_in_pinned_subprocess()

        self.assertEqual(cur["total_iters"], ref["total_iters"])
        self.assertEqual(len(cur["iter_compliances"]), len(ref["iter_compliances"]))
        self.assertGreater(len(cur["iter_compliances"]), 0)

        max_rel = 0.0
        for idx, (c_cur, c_ref) in enumerate(zip(cur["iter_compliances"], ref["iter_compliances"])):
            rel = abs(c_cur - c_ref) / max(abs(c_ref), 1e-30)
            max_rel = max(max_rel, rel)
            self.assertLessEqual(
                rel,
                1e-6,
                f"Iter {idx + 1} compliance diverged: cur={c_cur:.12g} ref={c_ref:.12g} rel={rel:.3e}",
            )

        for key in ("final_compliance", "mass_simp_g", "mass_bin_g", "sf_global", "sf_interior"):
            v_cur = cur[key]
            v_ref = ref[key]
            rel = abs(v_cur - v_ref) / max(abs(v_ref), 1e-30)
            self.assertLessEqual(
                rel,
                1e-6,
                f"Metric {key} diverged: cur={v_cur:.12g} ref={v_ref:.12g} rel={rel:.3e}",
            )

        print(
            f"[baseline] iters={cur['total_iters']} max_iter_rel={max_rel:.3e} "
            f"runtime={cur['runtime_s']:.3f}s (ref={ref['runtime_s']:.3f}s) "
            f"c={cur['final_compliance']:.6f} mass_simp={cur['mass_simp_g']:.2f}g "
            f"sf_int={cur['sf_interior']:.4f}"
        )


if __name__ == "__main__":
    unittest.main()
