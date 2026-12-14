#test_v08_cad_and_smooth.py  tests for CAD STL voxelizer (binary + ASCII), Taubin smoothing, and multi-physics UX
# proves STL design-space envelopes/bores voxelize accurately and Taubin smooths struts without warping clamp faces.

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus import api, cli
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import load_spec
from hephaestus.core.stl import (
    export_watertight_stl,
    read_binary_stl,
    taubin_smooth_mesh,
    write_binary_stl,
)
from hephaestus.core.voxelize import voxelize_stl_to_grid
from hephaestus.modules.structural.simp import run_simp


def _box_mesh(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    # outward-wound 12 triangles of a closed hexahedron
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # z0 (-z)
            [4, 5, 6], [4, 6, 7],  # z1 (+z)
            [0, 1, 5], [0, 5, 4],  # y0 (-y)
            [2, 3, 7], [2, 7, 6],  # y1 (+y)
            [0, 4, 7], [0, 7, 3],  # x0 (-x)
            [1, 2, 6], [1, 6, 5],  # x1 (+x)
        ],
        dtype=np.int64,
    )
    return verts, faces


def _write_ascii_stl(path: Path, verts: np.ndarray, faces: np.ndarray) -> Path:
    lines = ["solid test_ascii"]
    for f in faces:
        v0, v1, v2 = verts[f[0]], verts[f[1]], verts[f[2]]
        n = np.cross(v1 - v0, v2 - v0)
        n = n / max(float(np.linalg.norm(n)), 1e-30)
        lines.append(f"  facet normal {n[0]:.8g} {n[1]:.8g} {n[2]:.8g}")
        lines.append("    outer loop")
        for v in (v0, v1, v2):
            lines.append(f"      vertex {v[0]:.8g} {v[1]:.8g} {v[2]:.8g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid test_ascii")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class V08CadAndSmoothTests(unittest.TestCase):
    def test_voxelize_binary_and_ascii_stl_matches_analytical_box(self) -> None:
        grid = VoxelGrid(10, 6, 4, dx=4.0)  # 40 x 24 x 16 mm
        verts, faces = _box_mesh((8.0, 4.0, 4.0), (28.0, 20.0, 12.0))
        with tempfile.TemporaryDirectory() as tmp:
            bin_p = write_binary_stl(Path(tmp) / "box_bin.stl", verts, faces)
            asc_p = _write_ascii_stl(Path(tmp) / "box_asc.stl", verts, faces)

            m_bin = voxelize_stl_to_grid(bin_p, grid)
            m_asc = voxelize_stl_to_grid(asc_p, grid)

        c = grid.elem_centers
        expected = (
            (c[:, 0] > 8.0) & (c[:, 0] < 28.0)
            & (c[:, 1] > 4.0) & (c[:, 1] < 20.0)
            & (c[:, 2] > 4.0) & (c[:, 2] < 12.0)
        )
        np.testing.assert_array_equal(m_bin, expected)
        np.testing.assert_array_equal(m_asc, expected)
        self.assertEqual(int(np.sum(m_bin)), 5 * 4 * 2)

    def test_stl_keep_out_and_envelope_respected_in_topopt(self) -> None:
        grid = VoxelGrid(12, 8, 2, dx=4.0)  # 48 x 32 x 8 mm
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # L-like stepped STL envelope: drops top-right corner box cleanly while staying watertight
            v_env, f_env = _box_mesh((0.0, 0.0, 0.0), (48.0, 24.0, 8.0))
            v_hole, f_hole = _box_mesh((16.0, 8.0, 0.0), (32.0, 16.0, 8.0))
            env_path = write_binary_stl(tmp_dir / "env.stl", v_env, f_env)
            hole_path = write_binary_stl(tmp_dir / "hole.stl", v_hole, f_hole)
            stl_out = tmp_dir / "out.stl"

            spec_path = tmp_dir / "cad_topopt.toml"
            spec_path.write_text(
                f"""[meta]
name = "cad-topopt"

[design_space]
length_mm = 48.0
height_mm = 32.0
width_mm = 8.0
voxel_mm = 4.0
stl_envelope = "{env_path.as_posix()}"

[material]
name = "Al6061-T6"
E_mpa = 68900.0
nu = 0.33
yield_mpa = 276.0

[boundary]
fixed_face = "x_min"
box_min_mm = [0.0, 0.0, 0.0]
box_max_mm = [0.0, 16.0, 8.0]

[[loads]]
name = "tip"
face = "x_max"
region = "full_face"
box_min_mm = [48.0, 0.0, 0.0]
box_max_mm = [48.0, 16.0, 8.0]
force_n = [0.0, -400.0, 0.0]

[[keep_out]]
name = "stl_pocket"
shape = "stl"
stl_path = "{hole_path.as_posix()}"

[optimize]
volume_fraction = 0.45
min_thickness_mm = 6.0
penalty_schedule = [1.0, 2.0, 3.0]
beta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
max_iters_per_stage = 25
move_limit = 0.2
tol = 0.01

[export]
stl_path = "{stl_out.as_posix()}"
max_volume_drift_pct = 2.0
smooth_iters = 6
""",
                encoding="utf-8",
            )
            spec = load_spec(spec_path)
            res = run_simp(spec)
            solid = res.rho_phys >= 0.5
            inside_env = voxelize_stl_to_grid(env_path, grid)
            inside_hole = voxelize_stl_to_grid(hole_path, grid)

            self.assertFalse(np.any(solid & (~inside_env)))
            self.assertFalse(np.any(solid & inside_hole))

            audit = export_watertight_stl(
                res.rho_phys,
                grid,
                stl_out,
                max_volume_drift_pct=spec.export.max_volume_drift_pct,
                smooth_iters=spec.export.smooth_iters,
            )
            self.assertEqual(audit.boundary_edges, 0)
            self.assertEqual(audit.non_manifold_edges, 0)
            self.assertEqual(audit.flipped_edges, 0)

    def test_taubin_smoothing_preserves_watertightness_flat_faces_and_volume(self) -> None:
        grid = VoxelGrid(12, 6, 4, dx=4.0)
        ijk = grid.elem_ijk
        # stepped diagonal beam so staircase edges exist to smooth
        solid = (ijk[:, 1] >= (ijk[:, 0] // 3)) & (ijk[:, 1] <= (ijk[:, 0] // 3 + 2))
        rho = solid.astype(np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            raw_p = Path(tmp) / "raw.stl"
            smt_p = Path(tmp) / "smooth.stl"
            export_watertight_stl(rho, grid, raw_p, max_volume_drift_pct=2.0, smooth_iters=0)
            audit = export_watertight_stl(rho, grid, smt_p, max_volume_drift_pct=2.0, smooth_iters=10)

            self.assertEqual(audit.boundary_edges, 0)
            self.assertEqual(audit.non_manifold_edges, 0)
            self.assertEqual(audit.flipped_edges, 0)
            self.assertLess(audit.volume_drift_pct, 1.0)

            v_raw, f_raw = read_binary_stl(raw_p)
            v_smt, f_smt = read_binary_stl(smt_p)
            self.assertEqual(len(f_raw), len(f_smt))

            # verify x=0 clamp face stayed dead flat within 1e-6
            clamp_v = v_raw[:, 0] <= 1e-5
            self.assertTrue(np.any(clamp_v))
            self.assertLess(float(np.max(np.abs(v_smt[clamp_v, 0]))), 1e-6)

            # verify interior staircase vertices actually moved smoothly
            interior = (
                (v_raw[:, 0] > 0.1) & (v_raw[:, 0] < grid.lx - 0.1)
                & (v_raw[:, 1] > 0.1) & (v_raw[:, 1] < grid.ly - 0.1)
                & (v_raw[:, 2] > 0.1) & (v_raw[:, 2] < grid.lz - 0.1)
            )
            moved = float(np.linalg.norm(v_smt[interior] - v_raw[interior]))
            self.assertGreater(moved, 1.0)

            # standalone helper check (0 iters is exact identity copy)
            ident = taubin_smooth_mesh(v_raw, f_raw, grid, iters=0)
            np.testing.assert_allclose(ident, v_raw)

    def test_unified_api_and_cli_support_heat_sink_preset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hs.toml"
            api.init_spec("heat_sink", p, material="Cu110")
            info = api.inspect_spec(p)
            self.assertEqual(info["physics"], "thermal")
            self.assertEqual(info["material"]["k_w_per_m_k"], 398.0)
            self.assertEqual(info["smooth_iters"], 8)

            import contextlib
            import io

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["inspect", str(p), "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["physics"], "thermal")


if __name__ == "__main__":
    unittest.main()
