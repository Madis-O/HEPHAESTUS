#test_v15_surrogate_onnx.py  tests for ONNX surrogate features, zero-PyTorch runtime guard, parity, and c2f wiring
# verifies pure-NumPy features, PyTorch->ONNX parity (<1e-4), non-32 tiled inference, and end-to-end c2f.

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from hephaestus.core.spec import load_spec
from hephaestus.surrogate import (
    OnnxSurrogateUpsampler,
    SurrogateError,
    build_fine_input_tensor,
    channel_first_to_flat,
    flat_to_channel_first,
    run_coarse_to_fine_simp,
)
from hephaestus.surrogate.features import (
    NUM_INPUT_CHANNELS,
    make_cosine_blend_window,
    make_tile_starts,
    pad_tensor_to_min_size,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None


class V15SurrogateOnnxTests(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    _onnx_path: Path | None = None
    _parity_path: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if not (HAS_TORCH and HAS_ONNX and HAS_ORT):
            return
        # Export in a subprocess so PyTorch's libiomp5md.dll never enters the unittest process
        # alongside libc3d8.dll's libomp140.x86_64.dll on Windows.
        cls._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmpdir.name)
        cls._onnx_path = tmp / "tiny_surrogate.onnx"
        cls._parity_path = tmp / "parity_ref.npz"
        script = f"""
import numpy as np
import torch
from hephaestus.surrogate.model import ResidualUNet3D, SurrogateExportWrapper, export_to_onnx

torch.manual_seed(7)
net = ResidualUNet3D(base_channels=(8, 16, 24))
wrapper = SurrogateExportWrapper(net)
wrapper.eval()

rng = np.random.default_rng(19)
bx = rng.uniform(0.05, 0.95, size=(2, 6, 32, 32, 32)).astype(np.float32)
pv = (rng.random((2, 32, 32, 32)) > 0.85).astype(np.float32)
ps = ((rng.random((2, 32, 32, 32)) > 0.90) & (pv < 0.5)).astype(np.float32)
bx[:, 2] = pv
bx[:, 3] = ps

export_to_onnx(net, r"{cls._onnx_path}", tile_size=32)
with torch.no_grad():
    pt_out = wrapper(torch.from_numpy(bx)).numpy()

np.savez_compressed(r"{cls._parity_path}", bx=bx, pv=pv, ps=ps, pt_out=pt_out)
"""
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ONNX test export failed:\nstdout={proc.stdout}\nstderr={proc.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()
            cls._tmpdir = None

    def test_zero_pytorch_runtime_guard(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, hephaestus.surrogate, hephaestus.surrogate.infer; "
                "assert 'torch' not in sys.modules, f'torch leaked: {sys.modules.get(\"torch\")}'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertNotIn("torch", sys.modules)

    def test_feature_builder_and_exterior_void_padding(self) -> None:
        c_dims = (6, 4, 3)
        f_dims = (12, 8, 6)
        n_c = int(np.prod(c_dims))
        n_f = int(np.prod(f_dims))

        rng = np.random.default_rng(5)
        rho_c = rng.uniform(0.0, 1.0, size=n_c)
        ce_c_norm = rng.uniform(0.0, 1.0, size=n_c)
        pv = np.zeros(n_f, dtype=np.uint8)
        ps = np.zeros(n_f, dtype=np.uint8)
        pv[0] = 1
        ps[-1] = 1

        x = build_fine_input_tensor(
            rho_c=rho_c,
            ce_c_norm=ce_c_norm,
            coarse_dims=c_dims,
            fine_dims=f_dims,
            passive_void=pv,
            passive_solid=ps,
            volume_fraction=0.28,
            r_min_voxels=2.0,
        )
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(x.shape, (NUM_INPUT_CHANNELS, f_dims[2], f_dims[1], f_dims[0]))
        self.assertTrue(x.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(channel_first_to_flat(x[2]), pv.astype(np.float64))
        np.testing.assert_array_equal(channel_first_to_flat(x[3]), ps.astype(np.float64))
        np.testing.assert_allclose(x[4], 0.28, atol=1e-6)
        np.testing.assert_allclose(x[5], 0.5, atol=1e-6)

        x_pad, valid_mask, orig_dhw = pad_tensor_to_min_size(x, (16, 16, 16))
        self.assertEqual(orig_dhw, (6, 8, 12))
        self.assertEqual(x_pad.shape, (NUM_INPUT_CHANNELS, 16, 16, 16))
        self.assertTrue(bool(np.all(valid_mask[:6, :8, :12])))
        self.assertFalse(bool(np.any(valid_mask[6:, :, :])))
        np.testing.assert_array_equal(x_pad[0, 6:, :, :], 0.0)
        np.testing.assert_array_equal(x_pad[2, 6:, :, :], 1.0)
        np.testing.assert_array_equal(x_pad[3, 6:, :, :], 0.0)

        self.assertEqual(make_tile_starts(16, 32, 16), [0])
        self.assertEqual(make_tile_starts(40, 32, 16), [0, 8])
        self.assertEqual(make_tile_starts(48, 32, 16), [0, 16])
        blend = make_cosine_blend_window(32)
        self.assertEqual(blend.shape, (32, 32, 32))
        self.assertGreaterEqual(float(blend.min()), 0.05 - 1e-7)

    @unittest.skipUnless(HAS_TORCH and HAS_ONNX and HAS_ORT, "requires torch, onnx, and onnxruntime")
    def test_pytorch_onnx_parity_and_passive_clamping(self) -> None:
        import onnxruntime as ort

        assert self._onnx_path is not None and self._parity_path is not None
        with np.load(self._parity_path) as data:
            bx = data["bx"]
            pv = data["pv"]
            ps = data["ps"]
            pt_out = data["pt_out"]

        sess = ort.InferenceSession(str(self._onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: bx})[0]

        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        self.assertLess(max_diff, 1e-4)
        np.testing.assert_array_equal(ort_out[pv[:, None, ...] > 0.5], 0.0)
        np.testing.assert_array_equal(ort_out[ps[:, None, ...] > 0.5], 1.0)

    @unittest.skipUnless(HAS_TORCH and HAS_ONNX and HAS_ORT, "requires torch, onnx, and onnxruntime")
    def test_tiled_sliding_window_non32_shapes(self) -> None:
        assert self._onnx_path is not None
        rng = np.random.default_rng(29)
        up = OnnxSurrogateUpsampler(self._onnx_path, provider="cpu", stride=16, batch_size=4)

        for shape in ((16, 24, 48), (20, 32, 64)):
            x = rng.uniform(0.05, 0.95, size=(6, *shape)).astype(np.float32)
            pv = (rng.random(shape) > 0.85).astype(np.float32)
            ps = ((rng.random(shape) > 0.90) & (pv < 0.5)).astype(np.float32)
            x[2] = pv
            x[3] = ps
            x[4] = 0.30
            x[5] = 0.50

            pred = up.predict_tensor(x)
            self.assertEqual(pred.shape, shape)
            self.assertTrue(bool(np.all(np.isfinite(pred))))
            self.assertGreaterEqual(float(pred.min()), 0.0)
            self.assertLessEqual(float(pred.max()), 1.0)
            np.testing.assert_array_equal(pred[pv > 0.5], 0.0)
            np.testing.assert_array_equal(pred[ps > 0.5], 1.0)

        with self.assertRaises(SurrogateError):
            OnnxSurrogateUpsampler(self._onnx_path.parent / "does_not_exist.onnx")

    @unittest.skipUnless(HAS_TORCH and HAS_ONNX and HAS_ORT, "requires torch, onnx, and onnxruntime")
    def test_end_to_end_coarse_to_fine_with_onnx_model(self) -> None:
        assert self._onnx_path is not None
        toml_text = """
[meta]
name = "c2f-onnx-smoke"

[design_space]
length_mm = 64.0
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
move_limit = 0.2
tol = 0.01

[export]
stl_path = "out/test_v15_c2f_onnx.stl"
max_volume_drift_pct = 2.0
"""
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "cantilever.toml"
            spec_path.write_text(toml_text, encoding="utf-8")
            spec = load_spec(spec_path)
            res, report = run_coarse_to_fine_simp(
                spec,
                polish_iters=6,
                surrogate_model=self._onnx_path,
                save_rho=False,
            )

        self.assertEqual(report.mode, f"onnx:{self._onnx_path.stem}")
        self.assertTrue(np.isfinite(res.final_compliance))
        self.assertEqual(res.n_components, 1)
        self.assertLessEqual(res.greyness_mnd_pct, 5.0)
        _ = flat_to_channel_first

    def test_warm_start_repairs_disconnected_anchor_island_and_vf(self) -> None:
        from hephaestus.core.grid import VoxelGrid
        from hephaestus.modules.structural.filter import DensityFilter
        from hephaestus.surrogate.infer import (
            _check_well_conditioned_topology,
            _ensure_connected_warm_start,
            _project_design,
        )

        grid = VoxelGrid(20, 8, 8, 2.0)
        dens_filter = DensityFilter(grid, 4.0)
        passive_void = np.zeros(grid.n_elem, dtype=bool)
        # Put a void obstacle in the middle so Dijkstra must route around it
        c = grid.elem_centers
        passive_void[(c[:, 0] >= 18.0) & (c[:, 0] <= 22.0) & (c[:, 1] <= 8.0)] = True

        clamp_elems = grid.face_elements("x_min")
        load_elems = grid.face_elements("x_max")
        passive_solid = np.zeros(grid.n_elem, dtype=bool)
        passive_solid[clamp_elems] = True
        passive_solid[load_elems] = True

        # Broken ML prediction: dense near clamp + disconnected blob at x_max + isolated island in top corner
        rho_ml = np.full(grid.n_elem, 0.02, dtype=np.float64)
        rho_ml[(c[:, 0] <= 8.0)] = 0.92
        rho_ml[(c[:, 0] >= 32.0)] = 0.92
        rho_ml[(c[:, 0] >= 18.0) & (c[:, 0] <= 22.0) & (c[:, 1] >= 12.0) & (c[:, 2] >= 12.0)] = 0.95  # floating speck
        rho_ml[passive_void] = 0.0
        rho_tri = rho_ml.copy()

        target_vf = 0.30
        rho_design, path = _ensure_connected_warm_start(
            rho_ml=rho_ml,
            rho_tri=rho_tri,
            dens_filter=dens_filter,
            grid=grid,
            clamp_elems=clamp_elems,
            load_elems=load_elems,
            target_vf=target_vf,
            passive_void=passive_void,
            passive_solid=passive_solid,
            r_min_voxels=1.5,
        )
        self.assertEqual(path, "onnx")
        rho_phys = _project_design(rho_design, dens_filter, passive_void, passive_solid, beta=16.0, eta=0.5)
        ok, detached = _check_well_conditioned_topology(
            rho_phys, grid, clamp_elems, load_elems, passive_solid, thresh=0.45
        )
        self.assertTrue(ok)
        self.assertEqual(int(np.sum(detached)), 0)
        self.assertLess(abs(float(np.mean(rho_phys)) - target_vf), 0.015)
        np.testing.assert_array_equal(rho_phys[passive_void], 0.0)
