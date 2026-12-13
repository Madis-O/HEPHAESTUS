#run_bench.py  reproducible torture benchmark for HEPHAESTUS
# measures C99/OpenMP MGCG scaling (1.5k -> 96k voxels / 312k DOFs) + full spec pipelines.

from __future__ import annotations

from pathlib import Path
import platform
import time

try:
    import resource
except ImportError:  # Windows has no POSIX resource module
    resource = None

import numpy as np

from hephaestus.core.card import print_card
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import LoadCase, load_spec
from hephaestus.core.stl import export_watertight_stl
from hephaestus.modules.structural.am_filter import audit_overhang_45deg
from hephaestus.modules.structural.fea import FEASolver, build_load_vector, fixed_dofs_for_face
from hephaestus.modules.structural.gate import run_validation_gate
from hephaestus.modules.structural.simp import run_simp
from hephaestus.modules.structural.verify import verify_optimized_with_calculix


def bench_solver_scaling() -> None:
    print("=== matrix-free C99/OpenMP MGCG scaling (1e-9 SIMP shell contrast) ===")
    cases = [
        ("1.5k vox (30x10x5)", 30, 10, 5, 4.0, "amg"),
        ("12k  vox (60x20x10)", 60, 20, 10, 2.0, "mgcg"),
        ("49k  vox (96x32x16)", 96, 32, 16, 1.25, "mgcg"),
        ("96k  vox (120x40x20)", 120, 40, 20, 1.0, "mgcg"),
    ]
    loads = (LoadCase(name="tip", face="x_max", region="full_face", force_n=(0.0, -1000.0, 0.0)),)
    for label, nx, ny, nz, h, mode in cases:
        grid = VoxelGrid(nx, ny, nz, h)
        fea = FEASolver(grid, 0.33)
        fix = fixed_dofs_for_face(grid, "x_min")
        f = build_load_vector(grid, loads)
        ijk = grid.elem_ijk
        solid = (
            (ijk[:, 0] == 0)
            | (ijk[:, 0] == nx - 1)
            | (ijk[:, 1] < max(1, ny // 8))
            | (ijk[:, 1] >= ny - max(1, ny // 8))
        )
        E_elem = np.where(solid, 68900.0, 1e-9 * 68900.0)
        res = fea.solve(E_elem, f, fix, solver=mode, rtol=1e-6)
        if resource is None:
            rss_str = "n/a"
        else:
            raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_mb = raw_rss / (1024 * 1024) if platform.system() == "Darwin" else raw_rss / 1024
            rss_str = f"{rss_mb:5.0f} MB"
        print(
            f"  {label:22s} | {grid.n_dof:6d} DOFs | {res.solve_time_s:5.3f}s | {res.solver_used:14s} | rss={rss_str}"
        )
    print()


def bench_specs() -> None:
    root = Path(__file__).resolve().parents[1]
    specs = [
        ("specs/cantilever.toml", True),
        ("specs/cantilever_am.toml", True),
        ("specs/bracket_multiload.toml", True),
        ("specs/l_bracket_stress.toml", False),
        ("specs/mac_leg_link.toml", False),
        ("specs/cantilever_2mm.toml", False),
    ]
    for rel_path, run_pre_gate in specs:
        spec = load_spec(root / rel_path)
        t0 = time.perf_counter()
        if run_pre_gate:
            gate = run_validation_gate(spec)
            gate_str = f"disp={gate.disp_err_pct:.4f}% vm={gate.vm_rel_err_pct:.4f}%"
        else:
            gate_str = "skipped (12k solid pre-gate)"

        simp_res = run_simp(spec)
        ds = spec.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
        ver = verify_optimized_with_calculix(spec, grid, simp_res)
        stl = export_watertight_stl(
            simp_res.rho_phys, grid, root / spec.export.stl_path, spec.export.max_volume_drift_pct
        )
        oh_str = ""
        if spec.optimize.am_overhang_axis:
            bad, _ = audit_overhang_45deg(simp_res.rho_phys, grid, spec.optimize.am_overhang_axis)
            oh_str = f", oh45_bad={bad}"
        wall = time.perf_counter() - t0
        print_card(
            tag="DONE",
            title=f"bench {spec.name} ({ds.nx}x{ds.ny}x{ds.nz} = {grid.n_elem} vox)",
            tldr=f"wall={wall:.2f}s, M_nd={simp_res.greyness_mnd_pct:.2f}%, ccx_gap={ver.disp_gap_pct:.2f}%, drift={stl.volume_drift_pct:.3f}%{oh_str}",
            fields=[
                ("pre gate", gate_str),
                ("simp", f"{simp_res.total_iters} iters in {simp_res.runtime_s:.2f}s | eff={simp_res.stiffness_efficiency:.2f}x/gram"),
                ("ccx ver", f"{ver.n_solid_elems} solid elems in {ver.ccx_runtime_s:.2f}s | vM={ver.ccx_max_vm_mpa:.2f} MPa (SF {ver.ccx_safety_factor:.2f}x)"),
                ("stl", f"{stl.n_faces} tris, boundary={stl.boundary_edges}, non_manifold={stl.non_manifold_edges}, flipped={stl.flipped_edges}"),
            ],
        )


if __name__ == "__main__":
    bench_solver_scaling()
    bench_specs()
