#test_v14_datagen.py  unit tests for randomized 3D training-pair spec generation and npz bundling
# checks all 6 part families, real coarse+fine pair roundtrip, quality gates, and resume behavior.

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural.simp import _build_passive_masks
from hephaestus.surrogate.coarse_to_fine import build_coarse_spec
from hephaestus.surrogate.datagen import (
    FAMILIES,
    generate_dataset,
    generate_pair,
    generate_random_spec,
    load_pair_npz,
)


class V14DatagenTests(unittest.TestCase):
    def test_all_six_families_generate_feasible_coarse_and_fine_specs(self) -> None:
        for fam in FAMILIES:
            for offset in (0, 1):
                seed = 300 + offset
                with self.subTest(family=fam, seed=seed):
                    fine_spec, meta = generate_random_spec(seed=seed, family=fam)
                    self.assertEqual(meta["family"], fam)
                    coarse_spec = build_coarse_spec(fine_spec, factor=2)
                    for sp in (coarse_spec, fine_spec):
                        ds = sp.design_space
                        g = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
                        ps, pv, _, _, _ = _build_passive_masks(g, sp)
                        self.assertFalse(np.any(ps & pv))
                        self.assertLess(float(np.mean(ps)), sp.optimize.volume_fraction)
                        self.assertGreater(1.0 - float(np.mean(pv)), sp.optimize.volume_fraction)

    def test_generate_pair_and_npz_roundtrip_on_small_grid(self) -> None:
        spec, meta = generate_random_spec(seed=42, family="cantilever_cutouts", small_for_test=True)
        bundle = generate_pair(spec, meta=meta, max_fine_mnd_pct=2.0)
        self.assertIsNotNone(bundle)
        assert bundle is not None

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pair_0000.npz"
            np.savez_compressed(p, **bundle)
            loaded = load_pair_npz(p)

        c_dims = tuple(int(x) for x in loaded["coarse_dims"])
        f_dims = tuple(int(x) for x in loaded["fine_dims"])
        n_c = int(np.prod(c_dims))
        n_f = int(np.prod(f_dims))

        self.assertEqual(loaded["rho_c"].shape, (n_c,))
        self.assertEqual(loaded["ce_c"].shape, (n_c,))
        self.assertEqual(loaded["ce_c_norm"].shape, (n_c,))
        self.assertEqual(loaded["rho_f"].shape, (n_f,))
        self.assertEqual(loaded["fine_passive_void"].shape, (n_f,))
        self.assertEqual(loaded["fine_passive_solid"].shape, (n_f,))

        self.assertGreaterEqual(float(np.min(loaded["ce_c_norm"])), 0.0)
        self.assertLessEqual(float(np.max(loaded["ce_c_norm"])), 1.0)
        self.assertLess(loaded["meta"]["fine_mnd_pct"], 2.0)
        self.assertEqual(loaded["meta"]["n_components"], 1)

        pv = loaded["fine_passive_void"].astype(bool)
        ps = loaded["fine_passive_solid"].astype(bool)
        if np.any(pv):
            self.assertTrue(np.all(loaded["rho_f"][pv] == 0.0))
        if np.any(ps):
            self.assertTrue(np.all(loaded["rho_f"][ps] == 1.0))

    def test_generate_dataset_resume_skips_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "pair_0000.npz"
            np.savez_compressed(
                existing,
                rho_c=np.zeros(4, dtype=np.float32),
                meta_json=np.asarray('{"family": "cantilever_cutouts", "fine_mnd_pct": 1.0, "total_time_s": 1.0}'),
            )
            mtime_before = existing.stat().st_mtime_ns
            paths = generate_dataset(tmp, count=1, base_seed=100)
            self.assertEqual(paths, [existing])
            self.assertEqual(existing.stat().st_mtime_ns, mtime_before)
            self.assertTrue((Path(tmp) / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
