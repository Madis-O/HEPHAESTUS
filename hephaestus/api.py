#api.py  clean Python engine API shared by CLI, MCP server, and future sweeps
# bundles material presets, spec generator, instant preflight inspect, validation, topopt, and STL audit.

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import platform
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import pyamg
import scipy
import skimage

from hephaestus import __version__
from hephaestus import cpu_profile
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import SpecError, load_spec
from hephaestus.core.stl import audit_stl_file, export_watertight_stl
from hephaestus.core.sweep import run_pareto_sweep
from hephaestus.modules.structural.calculix import ccx_version, find_ccx, has_ccx
from hephaestus.modules.structural.fea import FEASolver, fixed_dofs_for_spec
from hephaestus.modules.structural.gate import run_validation_gate
from hephaestus.modules.structural.mgcg import mgcg_status
from hephaestus.modules.structural.simp import OptimizationError, _build_passive_masks, run_simp
from hephaestus.modules.structural.verify import verify_optimized_with_calculix
from hephaestus.surrogate.coarse_to_fine import run_coarse_to_fine_simp
from hephaestus.surrogate.infer import DEFAULT_MODEL_FILENAMES, SurrogateError, cuda_available, resolve_model_path
from hephaestus.modules.thermal.fea import ThermalFEASolver
from hephaestus.modules.thermal.gate import run_thermal_validation_gate
from hephaestus.modules.thermal.simp import _build_thermal_masks, run_thermal_simp
from hephaestus.modules.thermal.verify import verify_thermal_with_calculix
from hephaestus.modules.thermomechanical.gate import run_tm_validation_gate
from hephaestus.modules.thermomechanical.simp import _build_tm_masks, run_tm_simp
from hephaestus.modules.thermomechanical.verify import verify_tm_with_calculix

# standard engineering material presets (MPa, W/(m*K), 1/K, g/cm^3)
MATERIALS: dict[str, dict[str, Any]] = {
    "Al6061-T6": {"E_mpa": 68900.0, "nu": 0.33, "yield_mpa": 276.0, "k_w_per_m_k": 167.0, "alpha_cte": 23.1e-6, "density_g_cm3": 2.70, "note": "6061-T6 aluminum"},
    "Al7075-T6": {"E_mpa": 71700.0, "nu": 0.33, "yield_mpa": 503.0, "k_w_per_m_k": 130.0, "alpha_cte": 23.4e-6, "density_g_cm3": 2.81, "note": "7075-T6 aerospace aluminum"},
    "Cu110": {"E_mpa": 117000.0, "nu": 0.34, "yield_mpa": 210.0, "k_w_per_m_k": 398.0, "alpha_cte": 16.5e-6, "density_g_cm3": 8.94, "note": "C11000 copper (LPBF heat sinks)"},
    "Ti6Al4V": {"E_mpa": 113800.0, "nu": 0.34, "yield_mpa": 880.0, "k_w_per_m_k": 6.7, "alpha_cte": 8.6e-6, "density_g_cm3": 4.43, "note": "Grade 5 titanium (DMLS/LPBF)"},
    "SS316L": {"E_mpa": 193000.0, "nu": 0.30, "yield_mpa": 290.0, "k_w_per_m_k": 16.3, "alpha_cte": 16.0e-6, "density_g_cm3": 8.00, "note": "316L stainless steel"},
    "PLA": {"E_mpa": 3500.0, "nu": 0.36, "yield_mpa": 50.0, "k_w_per_m_k": 0.13, "alpha_cte": 68.0e-6, "density_g_cm3": 1.24, "note": "FDM PLA"},
    "PETG": {"E_mpa": 2100.0, "nu": 0.38, "yield_mpa": 45.0, "k_w_per_m_k": 0.20, "alpha_cte": 60.0e-6, "density_g_cm3": 1.27, "note": "FDM PETG"},
    "CF-Nylon": {"E_mpa": 7500.0, "nu": 0.35, "yield_mpa": 95.0, "k_w_per_m_k": 0.45, "alpha_cte": 25.0e-6, "density_g_cm3": 1.40, "note": "carbon-fiber reinforced PA12"},
}

PRESET_DESCRIPTIONS: dict[str, str] = {
    "cantilever": "classic 120x40x20 mm cantilever beam (4 mm voxels, fast sanity check)",
    "cantilever_am": "45-deg self-supporting AM cantilever (+y build plate, Z-symmetry, 0 supports)",
    "bracket_multiload": "80x60x20 mm bracket with 2 opposing loads + 24 mm keep-out bore",
    "l_bracket": "80x80x12 mm L-bracket with sharp inner corner + stress-constrained MMA",
    "mac_leg": "160x40x16 mm robot leg link with 2 Z bearing bores + 2 loads + min-mass SF",
    "heat_sink": "64x24x24 mm 45-deg AM thermal heat sink (DC3D8, Cu110, Taubin-smoothed STL)",
    "hot_bracket": "64x32x16 mm coupled thermo-mechanical bracket (DC3D8 + C3D8 + CTE expansion)",
}


def doctor() -> dict[str, Any]:
    """report platform, Python/C99 OpenMP MGCG readiness, and CalculiX availability."""
    ccx_path: str | None = None
    try:
        ccx_path = str(find_ccx())
    except Exception:
        ccx_path = None

    ort_available = False
    try:
        import onnxruntime  # noqa: F401
        ort_available = True
    except ImportError:
        ort_available = False

    default_model: str | None = None
    try:
        default_model = str(resolve_model_path("auto"))
    except SurrogateError:
        default_model = None

    return {
        "version": __version__,
        "os": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpus": os.cpu_count() or 1,
        "deps": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pyamg": pyamg.__version__,
            "scikit_image": skimage.__version__,
        },
        "mgcg": mgcg_status(),
        "calculix": {
            "available": has_ccx(),
            "path": ccx_path,
            "version": ccx_version(),
        },
        "surrogate": {
            "onnxruntime_available": ort_available,
            "default_model": default_model,
            "searched_paths": [str(p) for p in DEFAULT_MODEL_FILENAMES],
        },
    }


def list_presets() -> dict[str, Any]:
    """list built-in geometry presets and material datasheet presets."""
    return {
        "presets": dict(PRESET_DESCRIPTIONS),
        "materials": dict(MATERIALS),
    }


def _material_block(material_name: str) -> str:
    if material_name not in MATERIALS:
        raise SpecError(
            f"unknown material {material_name!r}. available: {', '.join(sorted(MATERIALS))}"
        )
    m = MATERIALS[material_name]
    k_line = f"k_w_per_m_k = {m['k_w_per_m_k']}\n" if "k_w_per_m_k" in m else ""
    a_line = f"alpha_cte = {m['alpha_cte']}\n" if "alpha_cte" in m else ""
    return (
        "[material]\n"
        f'name = "{material_name}"\n'
        f"E_mpa = {m['E_mpa']}\n"
        f"nu = {m['nu']}\n"
        f"yield_mpa = {m['yield_mpa']}\n"
        f"{k_line}"
        f"{a_line}"
    )


def _render_preset_toml(
    preset: str,
    material: str,
    stl_out: str,
    overrides: dict[str, Any] | None = None,
) -> str:
    ov = overrides or {}
    if preset not in PRESET_DESCRIPTIONS:
        raise SpecError(
            f"unknown preset {preset!r}. available: {', '.join(sorted(PRESET_DESCRIPTIONS))}"
        )

    mat_toml = _material_block(material)

    if preset == "cantilever":
        L = float(ov.get("length_mm", 120.0))
        H = float(ov.get("height_mm", 40.0))
        W = float(ov.get("width_mm", 20.0))
        vox = float(ov.get("voxel_mm", 4.0))
        vf = float(ov.get("volume_fraction", 0.35))
        min_t = float(ov.get("min_thickness_mm", max(2.0 * vox, 8.0)))
        fy = float(ov.get("force_y_n", -1000.0))
        sym = ov.get("symmetry", [])
        am = ov.get("am_overhang_axis")
        opt_extra = ""
        if sym:
            opt_extra += f"symmetry = {sym!r}\n".replace("'", '"')
        if am:
            opt_extra += f'am_overhang_axis = "{am}"\n'
        return (
            f'[meta]\nname = "cantilever"\n\n'
            f"[design_space]\nlength_mm = {L}\nheight_mm = {H}\nwidth_mm = {W}\nvoxel_mm = {vox}\n\n"
            f"{mat_toml}\n"
            f'[boundary]\nfixed_face = "x_min"\n\n'
            f'[[loads]]\nname = "tip_down"\nface = "x_max"\nregion = "full_face"\nforce_n = [0.0, {fy}, 0.0]\n\n'
            f"[optimize]\nvolume_fraction = {vf}\nmin_thickness_mm = {min_t}\n"
            f"penalty_schedule = [1.0, 2.0, 3.0]\nbeta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]\n"
            f"max_iters_per_stage = 30\nmove_limit = 0.2\ntol = 0.01\n{opt_extra}\n"
            f'[export]\nstl_path = "{stl_out}"\nmax_volume_drift_pct = 2.0\n'
        )

    if preset == "cantilever_am":
        vf = float(ov.get("volume_fraction", 0.35))
        vox = float(ov.get("voxel_mm", 4.0))
        am = str(ov.get("am_overhang_axis", "+y"))
        return (
            f'[meta]\nname = "cantilever-am"\n\n'
            f"[design_space]\nlength_mm = 120.0\nheight_mm = 40.0\nwidth_mm = 20.0\nvoxel_mm = {vox}\n\n"
            f"{mat_toml}\n"
            f'[boundary]\nfixed_face = "x_min"\n\n'
            f'[[loads]]\nname = "tip_down"\nface = "x_max"\nregion = "bottom_edge"\nforce_n = [0.0, -1000.0, 0.0]\n\n'
            f"[optimize]\nvolume_fraction = {vf}\nmin_thickness_mm = 8.0\n"
            f"penalty_schedule = [1.0, 2.0, 3.0]\nbeta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]\n"
            f'max_iters_per_stage = 30\nmove_limit = 0.2\ntol = 0.01\nsymmetry = ["z"]\nam_overhang_axis = "{am}"\n\n'
            f'[export]\nstl_path = "{stl_out}"\nmax_volume_drift_pct = 2.0\n'
        )

    if preset == "bracket_multiload":
        vf = float(ov.get("volume_fraction", 0.35))
        return (
            f'[meta]\nname = "bracket-multiload"\n\n'
            f"[design_space]\nlength_mm = 80.0\nheight_mm = 60.0\nwidth_mm = 20.0\nvoxel_mm = 4.0\n\n"
            f"{mat_toml}\n"
            f'[boundary]\nfixed_face = "x_min"\n\n'
            f'[[loads]]\nname = "up_shear"\nface = "x_max"\nregion = "full_face"\nforce_n = [400.0, 800.0, 0.0]\n\n'
            f'[[loads]]\nname = "down_shear"\nface = "x_max"\nregion = "full_face"\nforce_n = [400.0, -800.0, 0.0]\n\n'
            f'[[keep_out]]\nname = "clearance_bore"\nshape = "cylinder"\ncenter_mm = [40.0, 30.0, 10.0]\naxis = "z"\nradius_mm = 12.0\nlength_mm = 24.0\n\n'
            f"[optimize]\nvolume_fraction = {vf}\nmin_thickness_mm = 8.0\n"
            f"penalty_schedule = [1.0, 2.0, 3.0]\nbeta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]\n"
            f"max_iters_per_stage = 30\nmove_limit = 0.2\ntol = 0.01\n\n"
            f'[export]\nstl_path = "{stl_out}"\nmax_volume_drift_pct = 2.0\n'
        )

    if preset == "l_bracket":
        vf = float(ov.get("volume_fraction", 0.35))
        return (
            f'[meta]\nname = "l-bracket-stress"\n\n'
            f"[design_space]\nlength_mm = 80.0\nheight_mm = 80.0\nwidth_mm = 12.0\nvoxel_mm = 4.0\n\n"
            f"{mat_toml}\n"
            f'[boundary]\nfixed_face = "y_max"\nbox_min_mm = [0.0, 80.0, 0.0]\nbox_max_mm = [28.0, 80.0, 12.0]\n\n'
            f'[[loads]]\nname = "tip_down"\nface = "x_max"\nregion = "full_face"\nbox_min_mm = [80.0, 16.0, 0.0]\nbox_max_mm = [80.0, 28.0, 12.0]\nforce_n = [0.0, -2500.0, 0.0]\n\n'
            f'[[keep_out]]\nname = "l_cutout"\nshape = "box"\nmin_mm = [32.0, 32.0, 0.0]\nmax_mm = [80.0, 80.0, 12.0]\n\n'
            f'[optimize]\noptimizer = "mma"\nobjective = "min_stress"\nvolume_fraction = {vf}\n'
            f"min_thickness_mm = 8.0\nstress_p_norm = 12.0\nstress_q_relax = 0.5\nreinforce_max_rounds = 12\n"
            f"penalty_schedule = [1.0, 2.0, 3.0]\nbeta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]\n"
            f'max_iters_per_stage = 35\nmove_limit = 0.2\ntol = 0.01\nsymmetry = ["z"]\n\n'
            f'[export]\nstl_path = "{stl_out}"\nmax_volume_drift_pct = 2.0\n'
        )

    if preset == "heat_sink":
        vf = float(ov.get("volume_fraction", 0.35))
        power_w = float(ov.get("power_w", 100.0))
        sink_t = float(ov.get("sink_temp_c", 25.0))
        smooth = int(ov.get("smooth_iters", 8))
        return (
            f'[meta]\nname = "heat-sink-3d"\nphysics = "thermal"\n\n'
            f"[design_space]\nlength_mm = 64.0\nheight_mm = 24.0\nwidth_mm = 24.0\nvoxel_mm = 4.0\n\n"
            f"{mat_toml}\n"
            f'[boundary]\nfixed_face = "y_min"\nbox_min_mm = [20.0, 0.0, 4.0]\nbox_max_mm = [44.0, 0.0, 20.0]\nsink_temp_c = {sink_t}\n\n'
            f'[[heat_loads]]\nname = "cpu_die_flux"\nkind = "surface"\nface = "y_max"\nregion = "full_face"\n'
            f"box_min_mm = [12.0, 24.0, 4.0]\nbox_max_mm = [52.0, 24.0, 20.0]\npower_w = {power_w}\n\n"
            f"[optimize]\nvolume_fraction = {vf}\nmin_thickness_mm = 8.0\nk_min_ratio = 1e-4\n"
            f"penalty_schedule = [1.0, 2.0, 3.0]\nbeta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]\n"
            f'max_iters_per_stage = 30\nmove_limit = 0.2\ntol = 0.01\nsymmetry = ["x", "z"]\nam_overhang_axis = "+y"\n\n'
            f'[export]\nstl_path = "{stl_out}"\nmax_volume_drift_pct = 2.0\nsmooth_iters = {smooth}\n'
        )

    if preset == "hot_bracket":
        vf = float(ov.get("volume_fraction", 0.40))
        power_w = float(ov.get("power_w", 10.0))
        fy = float(ov.get("force_y_n", -1500.0))
        th_w = float(ov.get("thermal_weight", 0.5))
        smooth = int(ov.get("smooth_iters", 6))
        return (
            f'[meta]\nname = "hot-bracket-tm"\nphysics = "thermomechanical"\n\n'
            f"[design_space]\nlength_mm = 64.0\nheight_mm = 32.0\nwidth_mm = 16.0\nvoxel_mm = 4.0\n\n"
            f"{mat_toml}\n"
            f'[boundary]\nfixed_face = "x_min"\nsink_temp_c = 25.0\n\n'
            f'[[loads]]\nname = "thruster_shear"\nface = "x_max"\nregion = "full_face"\nforce_n = [0.0, {fy}, 0.0]\n\n'
            f'[[heat_loads]]\nname = "thruster_plume_heat"\nkind = "surface"\nface = "x_max"\nregion = "full_face"\npower_w = {power_w}\n\n'
            f'[optimize]\noptimizer = "mma"\nvolume_fraction = {vf}\nmin_thickness_mm = 8.0\n'
            f"thermal_weight = {th_w}\nk_min_ratio = 1e-4\n"
            f"penalty_schedule = [1.0, 2.0, 3.0]\nbeta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]\n"
            f'max_iters_per_stage = 30\nmove_limit = 0.2\ntol = 0.01\nsymmetry = ["z"]\n\n'
            f'[export]\nstl_path = "{stl_out}"\nmax_volume_drift_pct = 2.0\nsmooth_iters = {smooth}\n'
        )

    # preset == "mac_leg"
    sf = float(ov.get("target_safety_factor", 4.0))
    return (
        f'[meta]\nname = "mac-leg-link"\n\n'
        f"[design_space]\nlength_mm = 160.0\nheight_mm = 40.0\nwidth_mm = 16.0\nvoxel_mm = 4.0\n\n"
        f"{mat_toml}\n"
        f'[boundary]\nfixed_face = "x_min"\n\n'
        f'[[loads]]\nname = "stance_impact"\nface = "x_max"\nregion = "full_face"\nforce_n = [0.0, -1500.0, 0.0]\n\n'
        f'[[loads]]\nname = "trot_brake"\nface = "x_max"\nregion = "full_face"\nforce_n = [-1000.0, -800.0, 0.0]\n\n'
        f'[[keep_out]]\nname = "hip_bore"\nshape = "cylinder"\ncenter_mm = [20.0, 20.0, 8.0]\naxis = "z"\nradius_mm = 6.0\nlength_mm = 20.0\n\n'
        f'[[keep_out]]\nname = "knee_bore"\nshape = "cylinder"\ncenter_mm = [140.0, 20.0, 8.0]\naxis = "z"\nradius_mm = 6.0\nlength_mm = 20.0\n\n'
        f'[[keep_in]]\nname = "hip_clevis"\nshape = "box"\nmin_mm = [0.0, 8.0, 0.0]\nmax_mm = [12.0, 32.0, 16.0]\n\n'
        f'[[keep_in]]\nname = "knee_clevis"\nshape = "box"\nmin_mm = [148.0, 8.0, 0.0]\nmax_mm = [160.0, 32.0, 16.0]\n\n'
        f'[optimize]\noptimizer = "mma"\nobjective = "min_mass"\ntarget_safety_factor = {sf}\n'
        f"min_thickness_mm = 8.0\nstress_p_norm = 8.0\nstress_q_relax = 0.5\nreinforce_max_rounds = 40\n"
        f"penalty_schedule = [1.0, 2.0, 3.0]\nbeta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]\n"
        f'max_iters_per_stage = 35\nmove_limit = 0.2\ntol = 0.01\nsymmetry = ["z"]\n\n'
        f'[export]\nstl_path = "{stl_out}"\nmax_volume_drift_pct = 2.0\n'
    )


def init_spec(
    preset: str,
    out_path: str | Path,
    material: str = "Al6061-T6",
    overrides: dict[str, Any] | None = None,
) -> Path:
    """generate a validated TOML spec file from a preset + material."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stl_out = f"out/{out.stem}.stl"
    text = _render_preset_toml(preset, material, stl_out, overrides)
    out.write_text(text, encoding="utf-8")
    # validate immediately so any bogus override fails loud before returning
    load_spec(out)
    return out


def inspect_spec(spec_path: str | Path) -> dict[str, Any]:
    """instant preflight check: physics, dims, DOFs, solver choice, passive fractions, and RAM."""
    spec = load_spec(spec_path)
    ds = spec.design_space
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    mg = mgcg_status()

    if spec.physics == "thermal":
        passive_solid, passive_void, _, _ = _build_thermal_masks(grid, spec)
        n_dofs = grid.n_nodes
        n_free = n_dofs - len(grid.boundary_nodes(spec.boundary))
        solver_choice = "direct(splu)" if n_free <= ThermalFEASolver.DIRECT_DOF_CUTOFF else "amg(rs)+cg"
        est_ram_mb = round(max(25.0, n_free * 0.008), 1)
        n_loads = len(spec.heat_loads)
    else:
        if spec.physics == "thermomechanical":
            passive_solid, passive_void, _, _, _ = _build_tm_masks(grid, spec)
            n_loads = len(spec.loads) + len(spec.heat_loads)
        else:
            passive_solid, passive_void, _, _, _ = _build_passive_masks(grid, spec)
            n_loads = len(spec.loads)
        if spec.optimize.objective in ("min_compliance", "min_stress"):
            passive_vf = float(np.mean(passive_solid))
            void_vf = float(np.mean(passive_void))
            if passive_vf >= spec.optimize.volume_fraction:
                raise SpecError(
                    f"passive solid fraction ({passive_vf:.3f}) >= target volume_fraction ({spec.optimize.volume_fraction:.3f})"
                )
            if 1.0 - void_vf < spec.optimize.volume_fraction:
                raise SpecError(
                    f"available non-void fraction ({1.0 - void_vf:.3f}) < target volume_fraction ({spec.optimize.volume_fraction:.3f})"
                )
        n_dofs = grid.n_dof
        n_free = n_dofs - len(fixed_dofs_for_spec(grid, spec))
        if n_free <= FEASolver.DIRECT_DOF_CUTOFF:
            solver_choice = "direct(splu)"
            est_ram_mb = round(max(40.0, n_free * 0.018), 1)
        elif mg["available"]:
            solver_choice = "mgcg(c99+omp)" if mg["openmp_enabled"] else "mgcg(c99)"
            est_ram_mb = round(max(60.0, grid.n_elem * 0.008), 1)
        else:
            solver_choice = "amg+bsr3"
            est_ram_mb = round(max(60.0, grid.n_elem * 0.016), 1)

    return {
        "name": spec.name,
        "physics": spec.physics,
        "spec_path": str(spec.source_path),
        "grid": f"{ds.nx}x{ds.ny}x{ds.nz}",
        "dimensions_mm": [ds.length_mm, ds.height_mm, ds.width_mm],
        "voxel_mm": ds.voxel_mm,
        "n_elems": grid.n_elem,
        "n_dofs": n_dofs,
        "n_free_dofs": n_free,
        "auto_solver": solver_choice,
        "est_ram_mb": est_ram_mb,
        "material": {
            "name": spec.material.name,
            "E_mpa": spec.material.E_mpa,
            "nu": spec.material.nu,
            "yield_mpa": spec.material.yield_mpa,
            "k_w_per_m_k": spec.material.k_w_per_m_k,
        },
        "n_loads": n_loads,
        "passive_solid_pct": round(float(np.mean(passive_solid)) * 100.0, 2),
        "passive_void_pct": round(float(np.mean(passive_void)) * 100.0, 2),
        "optimizer": spec.optimize.optimizer,
        "objective": spec.optimize.objective,
        "volume_fraction": spec.optimize.volume_fraction,
        "allowable_stress_mpa": spec.optimize.allowable_stress_mpa,
        "reinforce_max_rounds": spec.optimize.reinforce_max_rounds,
        "am_overhang_axis": spec.optimize.am_overhang_axis,
        "symmetry": list(spec.optimize.symmetry),
        "smooth_iters": spec.export.smooth_iters,
        "stl_path": str(spec.export.stl_path),
    }


def validate_spec(spec_path: str | Path) -> dict[str, Any]:
    """run the CalculiX C3D8 / DC3D8 / coupled validation gate and return a dict."""
    spec = load_spec(spec_path)
    if spec.physics == "thermal":
        report = run_thermal_validation_gate(spec)
    elif spec.physics == "thermomechanical":
        report = run_tm_validation_gate(spec)
    else:
        report = run_validation_gate(spec)
    return {"spec": spec.name, "physics": spec.physics, "gate": asdict(report)}


def profile_cpu(pct: float | None = None) -> dict[str, Any]:
    """time MGCG at a few thread counts and save the opt-in thread budget. pct None = auto (80%)."""
    return cpu_profile.make_profile(pct)


def show_profile() -> dict[str, Any] | None:
    prof = cpu_profile.load_profile()
    if prof is not None:
        prof["path"] = str(cpu_profile.profile_path())
    return prof


def clear_profile() -> bool:
    return cpu_profile.clear_profile()


def profile_run_threads() -> int | None:
    """threads a single `run` gets from the profile, None = no profile, leave OMP alone."""
    prof = cpu_profile.load_profile()
    if prof is None:
        return None
    return max(1, min(int(prof["total_threads"]), int(prof["per_job_max"])))


def run_spec(
    spec_path: str | Path,
    skip_gate: bool = False,
    skip_verify: bool = False,
    coarse_to_fine: bool = False,
    polish_iters: int = 15,
    surrogate_model: str | Path | None = None,
    use_gpu: bool = False,
    threads: int | None = None,
) -> dict[str, Any]:
    """run full pipeline (optional gate -> SIMP -> optional solid ccx verify -> watertight STL)."""
    if threads is not None:
        if int(threads) < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")
        t_str = str(int(threads))
        os.environ["OMP_NUM_THREADS"] = t_str
        os.environ["MKL_NUM_THREADS"] = t_str
        os.environ["OPENBLAS_NUM_THREADS"] = t_str

    if use_gpu and surrogate_model is None:
        raise SurrogateError(
            "GPU execution requested (--gpu) without --surrogate-model; GPU FEA solver is not implemented"
        )

    spec = load_spec(spec_path)
    ds = spec.design_space
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    c2f_report = None

    if coarse_to_fine or surrogate_model is not None:
        if spec.physics != "structural":
            raise OptimizationError("coarse_to_fine is currently supported for structural specs only")
        gate_report = None if skip_gate else run_validation_gate(spec)
        simp_res, c2f_report = run_coarse_to_fine_simp(
            spec,
            polish_iters=polish_iters,
            surrogate_model=surrogate_model,
            surrogate_provider="cuda" if use_gpu else "cpu",
            surrogate_threads=threads,
        )
        ver_report = None if skip_verify else verify_optimized_with_calculix(spec, grid, simp_res)
    elif spec.physics == "thermal":
        gate_report = None if skip_gate else run_thermal_validation_gate(spec)
        simp_res = run_thermal_simp(spec)
        ver_report = None if skip_verify else verify_thermal_with_calculix(spec, grid, simp_res)
    elif spec.physics == "thermomechanical":
        gate_report = None if skip_gate else run_tm_validation_gate(spec)
        simp_res = run_tm_simp(spec)
        ver_report = None if skip_verify else verify_tm_with_calculix(spec, grid, simp_res)
    else:
        gate_report = None if skip_gate else run_validation_gate(spec)
        simp_res = run_simp(spec)
        ver_report = None if skip_verify else verify_optimized_with_calculix(spec, grid, simp_res)

    stl_audit = export_watertight_stl(
        rho_phys=simp_res.rho_phys,
        grid=grid,
        stl_path=spec.export.stl_path,
        max_volume_drift_pct=spec.export.max_volume_drift_pct,
        smooth_iters=spec.export.smooth_iters,
        upsample=spec.export.upsample,
    )
    stl_dict = asdict(stl_audit)
    stl_dict["stl_path"] = str(stl_audit.stl_path)
    out = {
        "spec": spec.name,
        "physics": spec.physics,
        "gate": None if gate_report is None else asdict(gate_report),
        "simp": {k: v for k, v in asdict(simp_res).items() if k not in ("rho_phys", "elem_ce")},
        "verify": None if ver_report is None else asdict(ver_report),
        "stl": stl_dict,
    }
    if c2f_report is not None:
        out["coarse_to_fine"] = asdict(c2f_report)
    return out


def run_sweep(
    spec_path: str | Path,
    volume_fractions: list[float] | None = None,
    materials: list[str] | None = None,
    out_dir: str | Path | None = None,
    workers: int | None = None,
    skip_gate: bool = True,
    skip_verify: bool = True,
    resume: bool = False,
) -> dict[str, Any]:
    """run parallel multi-point (material x volume_fraction) Pareto trade study."""
    return run_pareto_sweep(
        spec_path=spec_path,
        volume_fractions=volume_fractions,
        materials=materials,
        out_dir=out_dir,
        workers=workers,
        skip_gate=skip_gate,
        skip_verify=skip_verify,
        resume=resume,
    )


def _estimate_spec_work(spec_path: str | Path) -> float:
    """Estimate relative FEA solve cost as grid elements multiplied by distinct load groups."""
    spec = load_spec(spec_path)
    ds = spec.design_space
    n_elem = float(ds.nx * ds.ny * ds.nz)
    if spec.physics == "thermal":
        n_groups = max(1, len(spec.heat_loads))
    else:
        seen_groups: set[str] = set()
        ungrouped = 0
        for lc in spec.loads:
            if lc.group is None:
                ungrouped += 1
            else:
                seen_groups.add(lc.group)
        n_groups = ungrouped + len(seen_groups)
        if spec.physics == "thermomechanical":
            n_groups += len(spec.heat_loads)
        n_groups = max(1, n_groups)
    return n_elem * float(n_groups)


def _allocate_weighted_threads(weights: list[float], max_total_threads: int) -> list[int]:
    """Allocate integer threads >= 1 summing to <= max_total_threads weighted by w**1.5."""
    if max_total_threads < 1:
        raise ValueError(f"max_total_threads must be >= 1, got {max_total_threads}")
    n = len(weights)
    if n == 0:
        return []
    if max_total_threads <= n:
        return [1] * n

    scaled = [max(float(w), 1e-12) ** 1.5 for w in weights]
    total_w = sum(scaled)
    extra = int(max_total_threads) - n
    raw_extra = [extra * (s / total_w) for s in scaled]
    floors = [int(x) for x in raw_extra]
    alloc = [1 + f for f in floors]
    rem = extra - sum(floors)
    if rem > 0:
        order = sorted(range(n), key=lambda i: (-(raw_extra[i] - floors[i]), -scaled[i], i))
        for idx in order[:rem]:
            alloc[idx] += 1
    return alloc


def _batch_cache_path(stl_path: Path) -> Path:
    return stl_path.with_name(stl_path.name + ".heph.json")


def run_batch(
    spec_paths: list[str | Path],
    workers: int = 2,
    threads_per_worker: int | None = None,
    max_total_threads: int | None = None,
    coarse_to_fine: bool = False,
    polish_iters: int = 15,
    coarse_iters: int | None = None,
    surrogate_model: str | Path | None = None,
    gpu_workers: int = 0,
    skip_gate: bool = True,
    skip_verify: bool = True,
    resume: bool = False,
) -> dict[str, Any]:
    """Run multiple independent spec files in parallel OS processes, longest-job-first with weighted threads."""
    if not spec_paths:
        raise ValueError("spec_paths cannot be empty")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    # profile only kicks in when you didn't pin threads yourself. no profile = old fixed 14.
    prof = cpu_profile.load_profile() if (max_total_threads is None and threads_per_worker is None) else None
    if max_total_threads is None:
        max_total_threads = int(prof["total_threads"]) if prof is not None else 14
    per_job_cap = int(prof["per_job_max"]) if prof is not None else None
    if max_total_threads < 1:
        raise ValueError(f"max_total_threads must be >= 1, got {max_total_threads}")
    if coarse_iters is not None and coarse_iters < 1:
        raise ValueError(f"coarse_iters must be >= 1, got {coarse_iters}")
    if gpu_workers < 0:
        raise ValueError(f"gpu_workers must be >= 0, got {gpu_workers}")
    if gpu_workers > 0:
        if surrogate_model is None:
            raise SurrogateError(
                "gpu_workers > 0 requires --surrogate-model; GPU FEA solver is not implemented"
            )
        if not cuda_available():
            raise SurrogateError(
                f"gpu_workers={gpu_workers} requested but CUDAExecutionProvider is unavailable in ONNX Runtime"
            )

    works = [_estimate_spec_work(sp) for sp in spec_paths]
    launch_indices = sorted(range(len(spec_paths)), key=lambda i: (-works[i], i))

    by_orig: dict[int, dict[str, Any]] = {}
    pending_indices: list[int] = []
    for idx in launch_indices:
        sp = spec_paths[idx]
        if resume:
            sp_spec = load_spec(sp)
            stl_p = Path(sp_spec.export.stl_path)
            cache_p = _batch_cache_path(stl_p)
            if stl_p.is_file() and cache_p.is_file():
                try:
                    if audit_stl_file(stl_p)["watertight"]:
                        data = json.loads(cache_p.read_text(encoding="utf-8"))
                        by_orig[idx] = {
                            "spec_path": str(sp),
                            "provider": "cached",
                            "threads": 0,
                            "est_work": round(works[idx], 1),
                            "wall_time_s": 0.0,
                            "resumed": True,
                            "result": data,
                        }
                        continue
                except Exception:
                    pass
        pending_indices.append(idx)

    n_workers = max(1, min(int(workers), len(pending_indices))) if pending_indices else 0
    if not pending_indices:
        ordered_threads: list[int] = []
    elif threads_per_worker is None:
        if n_workers == len(pending_indices) and max_total_threads >= n_workers:
            ordered_threads = _allocate_weighted_threads([works[i] for i in pending_indices], int(max_total_threads))
            if per_job_cap is not None:
                ordered_threads = [min(t, per_job_cap) for t in ordered_threads]
        else:
            tpw_slot = max(1, int(max_total_threads) // n_workers)
            if per_job_cap is not None:
                tpw_slot = min(tpw_slot, per_job_cap)
            ordered_threads = [tpw_slot] * len(pending_indices)
    else:
        tpw_fixed = max(1, int(threads_per_worker))
        ordered_threads = [tpw_fixed] * len(pending_indices)

    # rebalance (profile only): every running worker reads its thread count from a file each iteration.
    # when one finishes, the budget gets re-split over whoever is still going. math per part unchanged.
    rebalance = per_job_cap is not None
    lock = threading.Lock()
    running: dict[int, Path] = {}
    peak_threads: dict[int, int] = {}
    thr_dir = Path(tempfile.mkdtemp(prefix="heph_threads_")) if rebalance else None

    def _write_threads(path: Path, n: int) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(str(int(n)), encoding="utf-8")
        os.replace(tmp, path)

    def _rebalance_locked(default_threads: int) -> None:
        ids = sorted(running)
        if not ids:
            return
        alloc = _allocate_weighted_threads([works[i] for i in ids], int(max_total_threads))
        for i, n in zip(ids, alloc):
            n = min(n, per_job_cap) if per_job_cap is not None else n
            _write_threads(running[i], n)
            peak_threads[i] = max(peak_threads.get(i, default_threads), n)

    def _run_one(item: tuple[int, int, str | Path, int]) -> tuple[int, dict[str, Any]]:
        launch_pos, orig_idx, sp, worker_threads = item
        thr_file = None
        if rebalance:
            thr_file = thr_dir / f"w{orig_idx}.txt"
            _write_threads(thr_file, worker_threads)
            with lock:
                running[orig_idx] = thr_file
                if launch_pos >= n_workers:  # first wave already got its split upfront
                    _rebalance_locked(worker_threads)
                worker_threads = int(thr_file.read_text(encoding="utf-8"))
        use_gpu = launch_pos < gpu_workers
        cmd = [sys.executable, "-m", "hephaestus", "run", str(sp), "--threads", str(worker_threads), "--json"]
        if skip_gate:
            cmd.append("--skip-gate")
        if skip_verify:
            cmd.append("--skip-verify")
        if coarse_to_fine:
            cmd.extend(["--coarse-to-fine", "--polish-iters", str(polish_iters)])
            if coarse_iters is not None:
                cmd.extend(["--coarse-iters", str(coarse_iters)])
        if surrogate_model is not None:
            cmd.extend(["--surrogate-model", str(surrogate_model)])
        if use_gpu:
            cmd.append("--gpu")

        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(worker_threads)
        env["MKL_NUM_THREADS"] = str(worker_threads)
        env["OPENBLAS_NUM_THREADS"] = str(worker_threads)
        if thr_file is not None:
            env["HEPHAESTUS_THREADS_FILE"] = str(thr_file)
        cmd[cmd.index("--threads") + 1] = str(worker_threads)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        finally:
            if rebalance:
                with lock:
                    running.pop(orig_idx, None)
                    _rebalance_locked(worker_threads)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr)[-1200:]
            raise RuntimeError(f"batch worker failed on {sp} (rc={proc.returncode}):\n{tail}")
        data = json.loads(proc.stdout)
        stl_str = str(data.get("stl", {}).get("stl_path", "")).strip()
        if stl_str:
            cache_p = _batch_cache_path(Path(stl_str))
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            cache_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return orig_idx, {
            "spec_path": str(sp),
            "provider": "cuda" if use_gpu else "cpu",
            "threads": worker_threads,
            "threads_peak": peak_threads.get(orig_idx, worker_threads),
            "est_work": round(works[orig_idx], 1),
            "wall_time_s": round(dt, 3),
            "resumed": False,
            "result": data,
        }

    t_all = time.perf_counter()
    if pending_indices:
        scheduled = [
            (launch_pos, orig_idx, spec_paths[orig_idx], ordered_threads[launch_pos])
            for launch_pos, orig_idx in enumerate(pending_indices)
        ]
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for orig_idx, item_res in pool.map(_run_one, scheduled):
                by_orig[orig_idx] = item_res
    total_wall = time.perf_counter() - t_all
    if thr_dir is not None:
        shutil.rmtree(thr_dir, ignore_errors=True)

    results = [by_orig[i] for i in range(len(spec_paths))]
    sum_worker = sum(r["wall_time_s"] for r in results)
    unique_t = set(ordered_threads)
    if not ordered_threads:
        tpw_summary: int | str = 0
    elif len(unique_t) == 1:
        tpw_summary = ordered_threads[0]
    else:
        tpw_summary = "/".join(str(t) for t in ordered_threads)
    return {
        "n_specs": len(spec_paths),
        "workers": n_workers,
        "threads_per_worker": tpw_summary,
        "max_total_threads": int(max_total_threads),
        "cpu_profile": None if prof is None else str(cpu_profile.profile_path()),
        "rebalanced": rebalance,
        "launch_order": [str(spec_paths[i]) for i in launch_indices],
        "gpu_workers": gpu_workers,
        "resumed_count": sum(1 for r in results if r.get("resumed")),
        "total_wall_s": round(total_wall, 3),
        "sum_worker_s": round(sum_worker, 3),
        "speedup": round(sum_worker / max(total_wall, 1e-6), 2),
        "runs": results,
    }


def audit_stl(stl_path: str | Path) -> dict[str, Any]:
    """audit any binary STL file on disk."""
    return audit_stl_file(stl_path)
