#datagen.py  real coarse-to-fine 3D topology-optimization pair generator
# generates diverse valid structural specs across 6 families and runs real (2*h -> h) SIMP solves.

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import (
    Boundary,
    DesignSpace,
    ExportConfig,
    LoadCase,
    Material,
    OptimizeConfig,
    RegionPrimitive,
    Spec,
)
from hephaestus.modules.structural.fea import SolverError, build_load_vectors, fixed_dofs_for_boundary
from hephaestus.modules.structural.simp import (
    OptimizationError,
    _build_passive_masks,
    run_simp,
)
from hephaestus.surrogate.coarse_to_fine import build_coarse_spec
from hephaestus.surrogate.grid_ops import normalize_strain_energy

FAMILIES: tuple[str, ...] = (
    "cantilever_cutouts",
    "limb_link",
    "l_bracket",
    "bridge_arch",
    "multiload_clevis",
    "block_3d_twist",
)

# Fine voxel is 2.0 mm (coarse = 4.0 mm); all dimensions are even and >= 8 on every axis.
_BEAM_DIMS: tuple[tuple[int, int, int], ...] = (
    (64, 24, 16),
    (64, 32, 16),
    (80, 28, 16),
    (48, 24, 16),
    (56, 28, 16),
)
_BRACKET_DIMS: tuple[tuple[int, int, int], ...] = (
    (48, 48, 16),
    (48, 32, 24),
    (64, 32, 20),
)
_BLOCK_DIMS: tuple[tuple[int, int, int], ...] = (
    (32, 32, 32),
    (40, 32, 24),
)

_MATERIALS: dict[str, tuple[float, float, float]] = {
    "Al6061-T6": (68900.0, 0.33, 276.0),
    "Ti6Al4V": (113800.0, 0.34, 880.0),
    "SS316L": (193000.0, 0.30, 290.0),
    "CF-Nylon": (7500.0, 0.35, 95.0),
    "PLA": (3500.0, 0.36, 50.0),
}


def _pick_dims(rng: np.random.Generator, family: str, small_for_test: bool) -> tuple[int, int, int]:
    if small_for_test:
        if family == "block_3d_twist":
            return (16, 16, 16)
        if family in ("l_bracket", "bridge_arch"):
            return (24, 24, 12)
        return (24, 12, 8)
    if family in ("l_bracket", "bridge_arch"):
        pool = _BRACKET_DIMS
    elif family == "block_3d_twist":
        pool = _BLOCK_DIMS
    else:
        pool = _BEAM_DIMS
    return pool[int(rng.integers(0, len(pool)))]


def _snap_even_mm(val: float, step: float = 4.0) -> float:
    return float(round(val / step) * step)


def _sample_spec_candidate(
    rng: np.random.Generator,
    family: str,
    seed: int,
    small_for_test: bool,
) -> tuple[Spec, dict[str, Any]]:
    nx, ny, nz = _pick_dims(rng, family, small_for_test)
    vox = 2.0
    lx, ly, lz = nx * vox, ny * vox, nz * vox

    mat_names = tuple(_MATERIALS.keys())
    mat_name = mat_names[int(rng.integers(0, len(mat_names)))]
    e_mpa, nu, y_mpa = _MATERIALS[mat_name]
    material = Material(name=mat_name, E_mpa=e_mpa, nu=nu, yield_mpa=y_mpa)

    r_ratio = float(rng.uniform(1.5, 2.0 if small_for_test else 3.0))
    min_thick_mm = round(2.0 * r_ratio * vox, 2)
    f_scale = float(rng.uniform(400.0, 4000.0))

    keep_in: list[RegionPrimitive] = []
    keep_out: list[RegionPrimitive] = []
    loads: list[LoadCase] = []
    symmetry: tuple[str, ...] = ()
    normalize_loads = False

    if family == "cantilever_cutouts":
        if bool(rng.integers(0, 2)):
            band = _snap_even_mm(float(rng.uniform(0.35, 0.7)) * ly)
            band = max(12.0, min(ly - 8.0, band))
            y0 = _snap_even_mm(float(rng.uniform(0.0, ly - band)))
            boundary = Boundary(fixed_face="x_min", box_min_mm=(0.0, y0, 0.0), box_max_mm=(0.0, y0 + band, lz))
        else:
            boundary = Boundary(fixed_face="x_min")

        n_loads = int(rng.integers(1, 3))
        for k in range(n_loads):
            region = ("full_face", "bottom_edge", "mid_line")[int(rng.integers(0, 3))]
            fx = float(rng.uniform(-0.3, 0.3) * f_scale)
            fy = float((-1.0 if k == 0 else rng.choice([-1.0, 1.0])) * rng.uniform(0.6, 1.3) * f_scale)
            fz = float(rng.uniform(-0.4, 0.4) * f_scale)
            loads.append(LoadCase(name=f"load_{k}", face="x_max", region=region, force_n=(fx, fy, fz)))
        normalize_loads = n_loads > 1

        n_holes = int(rng.integers(1, 3))
        for h_i in range(n_holes):
            if bool(rng.integers(0, 2)):
                cx = float(rng.uniform(0.28, 0.74) * lx)
                cy = float(rng.uniform(0.28, 0.72) * ly)
                rad = float(rng.uniform(0.12, 0.24) * min(lx * 0.4, ly))
                keep_out.append(
                    RegionPrimitive(
                        name=f"hole_{h_i}",
                        shape="cylinder",
                        center_mm=(cx, cy, 0.5 * lz),
                        axis="z",
                        radius_mm=max(4.0, rad),
                        length_mm=lz + 4.0,
                    )
                )
            else:
                bx0 = float(rng.uniform(0.25, 0.50) * lx)
                bx1 = float(bx0 + rng.uniform(0.12, 0.25) * lx)
                by0 = float(rng.uniform(0.20, 0.50) * ly)
                by1 = float(by0 + rng.uniform(0.15, 0.35) * ly)
                keep_out.append(
                    RegionPrimitive(name=f"slot_{h_i}", shape="box", min_mm=(bx0, by0, 0.0), max_mm=(bx1, by1, lz))
                )
        if bool(rng.integers(0, 2)):
            symmetry = ("z",)

    elif family == "limb_link":
        z_face = "z_max" if bool(rng.integers(0, 2)) else "z_min"
        z_bnd = lz if z_face == "z_max" else 0.0
        hip_x = float(rng.uniform(0.16, 0.24) * lx)
        hip_y = float(rng.uniform(0.42, 0.58) * ly)
        knee_x = float(rng.uniform(0.76, 0.86) * lx)
        knee_y = float(rng.uniform(0.42, 0.58) * ly)

        hip_bore_r = float(rng.uniform(4.5, min(9.0, 0.18 * ly)))
        r_in = hip_bore_r + float(rng.uniform(3.0, 6.0))
        r_out = min(0.45 * ly, r_in + float(rng.uniform(8.0, 12.0)))
        boundary = Boundary(
            fixed_face=z_face,
            ring_center_mm=(hip_x, hip_y, z_bnd),
            ring_axis="z",
            ring_r_mm=(r_in, r_out),
        )
        flange_len = float(rng.uniform(4.0, 6.0))
        flange_cz = (lz - 0.5 * flange_len) if z_face == "z_max" else (0.5 * flange_len)
        keep_in.append(
            RegionPrimitive(
                name="hip_flange",
                shape="cylinder",
                center_mm=(hip_x, hip_y, flange_cz),
                axis="z",
                radius_mm=r_out,
                inner_radius_mm=r_in,
                length_mm=flange_len,
            )
        )
        keep_out.append(
            RegionPrimitive(
                name="hip_bore",
                shape="cylinder",
                center_mm=(hip_x, hip_y, 0.5 * lz),
                axis="z",
                radius_mm=hip_bore_r,
                length_mm=lz + 4.0,
            )
        )

        knee_r = float(rng.uniform(5.0, min(9.0, 0.16 * ly)))
        seat_r = knee_r + float(rng.uniform(5.0, 8.0))
        use_cheeks = lz >= 36.0 and bool(rng.integers(0, 2))
        if use_cheeks:
            cheek_w = 10.0
            spans: tuple[tuple[float, float], ...] = ((0.0, cheek_w), (lz - cheek_w, lz))
            keep_in.append(
                RegionPrimitive(
                    name="knee_seat_low",
                    shape="cylinder",
                    center_mm=(knee_x, knee_y, 0.5 * cheek_w),
                    axis="z",
                    radius_mm=seat_r,
                    inner_radius_mm=knee_r,
                    length_mm=cheek_w,
                )
            )
            keep_in.append(
                RegionPrimitive(
                    name="knee_seat_high",
                    shape="cylinder",
                    center_mm=(knee_x, knee_y, lz - 0.5 * cheek_w),
                    axis="z",
                    radius_mm=seat_r,
                    inner_radius_mm=knee_r,
                    length_mm=cheek_w,
                )
            )
        else:
            spans = ()
            keep_in.append(
                RegionPrimitive(
                    name="knee_seat",
                    shape="cylinder",
                    center_mm=(knee_x, knee_y, 0.5 * lz),
                    axis="z",
                    radius_mm=seat_r,
                    inner_radius_mm=knee_r,
                    length_mm=lz,
                )
            )
        keep_out.append(
            RegionPrimitive(
                name="knee_bore",
                shape="cylinder",
                center_mm=(knee_x, knee_y, 0.5 * lz),
                axis="z",
                radius_mm=knee_r,
                length_mm=lz + 4.0,
            )
        )

        if bool(rng.integers(0, 2)):
            mid_x = 0.5 * (hip_x + knee_x)
            cut_w = float(rng.uniform(0.18, 0.30) * (knee_x - hip_x))
            cut_y0 = float(rng.uniform(0.25, 0.45) * ly)
            cut_y1 = float(min(ly - 6.0, cut_y0 + rng.uniform(0.20, 0.35) * ly))
            keep_out.append(
                RegionPrimitive(
                    name="mid_window",
                    shape="box",
                    min_mm=(mid_x - 0.5 * cut_w, cut_y0, 0.0),
                    max_mm=(mid_x + 0.5 * cut_w, cut_y1, lz),
                )
            )

        n_loads = int(rng.integers(2, 5))
        for k in range(n_loads):
            fx = float(rng.uniform(0.2, 1.5) * f_scale)
            fy = float(rng.uniform(-0.8, 0.8) * f_scale)
            fz = float(rng.uniform(-0.35, 0.35) * f_scale)
            if k == n_loads - 1 or bool(rng.integers(0, 2)):
                mx = float(rng.uniform(-80.0, 80.0))
                my = float(rng.uniform(-35.0, 35.0))
                mz = float(rng.uniform(-20.0, 20.0))
            else:
                mx = my = mz = 0.0
            loads.append(
                LoadCase(
                    name=f"bore_case_{k}",
                    face="",
                    region="bore",
                    force_n=(fx, fy, fz),
                    center_mm=(knee_x, knee_y, 0.5 * lz),
                    axis="z",
                    radius_mm=knee_r,
                    spans_mm=spans,
                    moment_nm=(mx, my, mz),
                )
            )
        normalize_loads = True

    elif family == "l_bracket":
        arm_x = _snap_even_mm(float(rng.uniform(0.32, 0.46) * lx))
        arm_y = _snap_even_mm(float(rng.uniform(0.32, 0.46) * ly))
        arm_x = max(12.0, min(lx - 12.0, arm_x))
        arm_y = max(12.0, min(ly - 12.0, arm_y))

        boundary = Boundary(fixed_face="y_max", box_min_mm=(0.0, ly, 0.0), box_max_mm=(arm_x, ly, lz))
        keep_out.append(
            RegionPrimitive(name="l_cutout", shape="box", min_mm=(arm_x, arm_y, 0.0), max_mm=(lx, ly, lz))
        )
        if bool(rng.integers(0, 2)):
            keep_out.append(
                RegionPrimitive(
                    name="corner_bore",
                    shape="cylinder",
                    center_mm=(0.5 * arm_x, 0.5 * arm_y, 0.5 * lz),
                    axis="z",
                    radius_mm=max(4.0, min(arm_x, arm_y) * 0.22),
                    length_mm=lz + 4.0,
                )
            )
        l_h = _snap_even_mm(float(rng.uniform(0.35, 0.70) * arm_y))
        l_h = max(8.0, min(arm_y, l_h))
        l_y0 = _snap_even_mm(float(rng.uniform(0.0, arm_y - l_h)))
        loads.append(
            LoadCase(
                name="tip_shear",
                face="x_max",
                region="full_face",
                box_min_mm=(lx, l_y0, 0.0),
                box_max_mm=(lx, l_y0 + l_h, lz),
                force_n=(float(rng.uniform(-0.3, 0.3) * f_scale), -f_scale, float(rng.uniform(-0.2, 0.2) * f_scale)),
            )
        )
        if bool(rng.integers(0, 2)):
            symmetry = ("z",)

    elif family == "bridge_arch":
        patch_w = _snap_even_mm(float(rng.uniform(0.18, 0.30) * lx))
        patch_w = max(8.0, patch_w)
        boundary = Boundary(fixed_face="y_min", box_min_mm=(0.0, 0.0, 0.0), box_max_mm=(patch_w, 0.0, lz))
        load_w = _snap_even_mm(float(rng.uniform(0.20, 0.38) * lx))
        load_w = max(12.0, min(lx - 8.0, load_w))
        load_x0 = _snap_even_mm(float(rng.uniform(0.45 * lx, lx - load_w)))
        loads.append(
            LoadCase(
                name="deck_load",
                face="y_max",
                region="full_face",
                box_min_mm=(load_x0, ly, 0.0),
                box_max_mm=(load_x0 + load_w, ly, lz),
                force_n=(float(rng.uniform(-0.4, 0.4) * f_scale), -f_scale, float(rng.uniform(-0.2, 0.2) * f_scale)),
            )
        )
        arch_r = float(rng.uniform(0.16, 0.28) * min(lx, ly))
        keep_out.append(
            RegionPrimitive(
                name="arch_void",
                shape="cylinder",
                center_mm=(float(rng.uniform(0.40, 0.65) * lx), float(rng.uniform(0.25, 0.48) * ly), 0.5 * lz),
                axis="z",
                radius_mm=max(5.0, arch_r),
                length_mm=lz + 4.0,
            )
        )
        if bool(rng.integers(0, 2)):
            symmetry = ("z",)

    elif family == "multiload_clevis":
        if bool(rng.integers(0, 2)):
            r_in = float(rng.uniform(4.0, 0.18 * min(ly, lz)))
            r_out = min(0.45 * min(ly, lz), r_in + float(rng.uniform(6.0, 10.0)))
            boundary = Boundary(
                fixed_face="x_min",
                ring_center_mm=(0.0, 0.5 * ly, 0.5 * lz),
                ring_axis="x",
                ring_r_mm=(r_in, r_out),
            )
        else:
            boundary = Boundary(fixed_face="x_min")

        bore_r = float(rng.uniform(5.0, min(9.0, 0.18 * ly)))
        bore_x = float(rng.uniform(0.72, 0.84) * lx)
        bore_y = float(rng.uniform(0.40, 0.60) * ly)
        keep_out.append(
            RegionPrimitive(
                name="pin_bore",
                shape="cylinder",
                center_mm=(bore_x, bore_y, 0.5 * lz),
                axis="z",
                radius_mm=bore_r,
                length_mm=lz + 4.0,
            )
        )
        keep_in.append(
            RegionPrimitive(
                name="pin_boss",
                shape="cylinder",
                center_mm=(bore_x, bore_y, 0.5 * lz),
                axis="z",
                radius_mm=bore_r + float(rng.uniform(4.0, 7.0)),
                inner_radius_mm=bore_r,
                length_mm=lz,
            )
        )
        if bool(rng.integers(0, 2)):
            keep_out.append(
                RegionPrimitive(
                    name="center_relief",
                    shape="cylinder",
                    center_mm=(float(rng.uniform(0.35, 0.55) * lx), 0.5 * ly, 0.5 * lz),
                    axis="z",
                    radius_mm=max(4.5, float(rng.uniform(0.14, 0.24) * ly)),
                    length_mm=lz + 4.0,
                )
            )
        n_loads = int(rng.integers(2, 4))
        dirs = [
            (0.8 * f_scale, 0.9 * f_scale, 0.0),
            (0.5 * f_scale, -1.1 * f_scale, 0.0),
            (-0.4 * f_scale, 0.3 * f_scale, 0.6 * f_scale),
        ]
        for k in range(n_loads):
            fx, fy, fz = dirs[k]
            loads.append(
                LoadCase(
                    name=f"clevis_{k}",
                    face="",
                    region="bore",
                    center_mm=(bore_x, bore_y, 0.5 * lz),
                    axis="z",
                    radius_mm=bore_r,
                    force_n=(fx, fy, fz),
                    moment_nm=(float(rng.uniform(-30.0, 30.0)), float(rng.uniform(-30.0, 30.0)), 0.0),
                )
            )
        normalize_loads = True

    else:  # block_3d_twist
        z_face = "z_min" if bool(rng.integers(0, 2)) else "z_max"
        z_bnd = 0.0 if z_face == "z_min" else lz
        r_in = float(rng.uniform(6.0, 0.16 * min(lx, ly)))
        r_out = min(0.44 * min(lx, ly), r_in + float(rng.uniform(8.0, 12.0)))
        boundary = Boundary(
            fixed_face=z_face,
            ring_center_mm=(0.5 * lx, 0.5 * ly, z_bnd),
            ring_axis="z",
            ring_r_mm=(r_in, r_out),
        )
        bore_r = float(rng.uniform(5.0, min(9.0, 0.16 * min(lx, ly))))
        bx = float(rng.uniform(0.38, 0.62) * lx)
        by = float(rng.uniform(0.38, 0.62) * ly)
        opp_z0, opp_z1 = (lz - 10.0, lz) if z_face == "z_min" else (0.0, 10.0)
        keep_out.append(
            RegionPrimitive(
                name="core_bore",
                shape="cylinder",
                center_mm=(bx, by, 0.5 * lz),
                axis="z",
                radius_mm=bore_r,
                length_mm=lz + 4.0,
            )
        )
        keep_in.append(
            RegionPrimitive(
                name="load_collar",
                shape="cylinder",
                center_mm=(bx, by, 0.5 * (opp_z0 + opp_z1)),
                axis="z",
                radius_mm=bore_r + 6.0,
                inner_radius_mm=bore_r,
                length_mm=10.0,
            )
        )
        keep_out.append(
            RegionPrimitive(
                name="side_window",
                shape="cylinder",
                center_mm=(0.5 * lx, float(rng.uniform(0.22, 0.36) * ly), 0.5 * lz),
                axis="x",
                radius_mm=max(4.5, float(rng.uniform(0.12, 0.20) * min(ly, lz))),
                length_mm=lx + 4.0,
            )
        )
        loads.append(
            LoadCase(
                name="twist_shear",
                face="",
                region="bore",
                center_mm=(bx, by, 0.5 * lz),
                axis="z",
                radius_mm=bore_r,
                spans_mm=((opp_z0, opp_z1),),
                force_n=(float(rng.uniform(-1.0, 1.0) * f_scale), float(rng.uniform(0.5, 1.2) * f_scale), float(rng.uniform(-0.5, 0.5) * f_scale)),
                moment_nm=(float(rng.uniform(-90.0, 90.0)), float(rng.uniform(-90.0, 90.0)), float(rng.uniform(40.0, 140.0))),
            )
        )

    use_mma = True if (family == "limb_link" or bool(rng.random() < 0.7)) else False
    vf_target = float(rng.uniform(0.16 if use_mma else 0.22, 0.42))
    if use_mma:
        p_sched: tuple[float, ...] = (3.0,)
        b_sched: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 48.0)
        max_its = 30
        tol = 0.01
    else:
        p_sched = (1.0, 2.0, 3.0)
        b_sched = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 48.0)
        max_its = 22
        tol = 0.012

    spec = Spec(
        name=f"{family}_s{seed}",
        design_space=DesignSpace(length_mm=lx, height_mm=ly, width_mm=lz, voxel_mm=vox, nx=nx, ny=ny, nz=nz),
        material=material,
        boundary=boundary,
        loads=tuple(loads),
        optimize=OptimizeConfig(
            volume_fraction=round(vf_target, 3),
            min_thickness_mm=min_thick_mm,
            penalty_schedule=p_sched,
            beta_schedule=b_sched,
            max_iters_per_stage=max_its,
            move_limit=0.2,
            tol=tol,
            symmetry=symmetry,
            optimizer="mma" if use_mma else "oc",
            objective="min_compliance",
            normalize_loads=normalize_loads,
        ),
        export=ExportConfig(stl_path=Path(f"out/{family}_s{seed}.stl"), max_volume_drift_pct=2.0),
        source_path=Path(f"{family}_s{seed}.toml"),
        keep_in=tuple(keep_in),
        keep_out=tuple(keep_out),
    )
    meta = {
        "seed": int(seed),
        "family": family,
        "material": mat_name,
        "optimizer": spec.optimize.optimizer,
        "fine_dims": [nx, ny, nz],
        "volume_fraction": spec.optimize.volume_fraction,
        "min_thickness_mm": min_thick_mm,
        "n_loads": len(loads),
        "normalize_loads": normalize_loads,
        "symmetry": list(symmetry),
    }
    return spec, meta


def _preflight_pair_specs(fine_spec: Spec) -> tuple[Spec, Spec] | None:
    """Validate that both fine and 2x coarse grids have valid non-overlapping masks and feasible vf."""
    try:
        coarse_spec = build_coarse_spec(fine_spec, factor=2)
    except OptimizationError:
        return None

    checked_specs: list[Spec] = []
    # Check coarse first, then fine; verify passive fractions leave enough design room
    bounds: list[tuple[float, float]] = []
    for sp in (coarse_spec, fine_spec):
        ds = sp.design_space
        grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
        try:
            fixed_dofs_for_boundary(grid, sp.boundary)
            build_load_vectors(grid, sp.loads)
            ps, pv, _, _, _ = _build_passive_masks(grid, sp)
        except (OptimizationError, SolverError, ValueError):
            return None
        p_vf = float(np.mean(ps))
        v_vf = float(np.mean(pv))
        bounds.append((p_vf + 0.05, 1.0 - v_vf - 0.10))
        checked_specs.append(sp)

    lo_vf = max(b[0] for b in bounds)
    hi_vf = min(b[1] for b in bounds)
    if lo_vf >= hi_vf:
        return None

    vf = float(np.clip(fine_spec.optimize.volume_fraction, max(0.12, lo_vf), min(0.45, hi_vf)))
    vf = round(vf, 3)
    if vf != fine_spec.optimize.volume_fraction:
        fine_spec = dataclasses.replace(fine_spec, optimize=dataclasses.replace(fine_spec.optimize, volume_fraction=vf))
        coarse_spec = build_coarse_spec(fine_spec, factor=2)
    return fine_spec, coarse_spec


def generate_random_spec(
    seed: int,
    family: str | None = None,
    small_for_test: bool = False,
) -> tuple[Spec, dict[str, Any]]:
    """Deterministically sample a valid (fine, coarse) structural Spec for the given seed and family."""
    fam = family if family is not None else FAMILIES[seed % len(FAMILIES)]
    if fam not in FAMILIES:
        raise ValueError(f"unknown family {fam!r}, expected one of {FAMILIES}")

    rng = np.random.default_rng(seed)
    for attempt in range(40):
        cand, meta = _sample_spec_candidate(rng, fam, seed=seed, small_for_test=small_for_test)
        checked = _preflight_pair_specs(cand)
        if checked is not None:
            fine_spec, _ = checked
            meta["volume_fraction"] = fine_spec.optimize.volume_fraction
            meta["preflight_attempts"] = attempt + 1
            return fine_spec, meta

    raise RuntimeError(f"failed to sample a feasible spec for family={fam!r}, seed={seed}")


def generate_pair(
    spec: Spec,
    meta: dict[str, Any] | None = None,
    coarse_max_beta: float = 8.0,
    max_fine_mnd_pct: float = 2.0,
) -> dict[str, Any] | None:
    """Solve BOTH coarse (2*h) and fine (h) real SIMP problems; return compact bundle or None on rejection."""
    t0 = time.perf_counter()
    coarse_spec = build_coarse_spec(spec, factor=2)
    opt = spec.optimize
    beta0 = float(opt.beta_schedule[0])
    p_final = float(opt.penalty_schedule[-1])
    coarse_stages: list[tuple[float, float]] = [(float(p), beta0) for p in opt.penalty_schedule]
    for b in opt.beta_schedule[1:]:
        if float(b) <= coarse_max_beta:
            coarse_stages.append((p_final, float(b)))

    try:
        coarse_res = run_simp(
            coarse_spec,
            stages_override=coarse_stages,
            save_rho=False,
            max_greyness_pct=100.0,
        )
        fine_res = run_simp(
            spec,
            save_rho=False,
            max_greyness_pct=max_fine_mnd_pct,
        )
    except (OptimizationError, SolverError, ValueError) as exc:
        print(f"[datagen] reject {spec.name}: {exc}", file=sys.stderr, flush=True)
        return None

    if fine_res.n_components != 1:
        print(f"[datagen] reject {spec.name}: n_components={fine_res.n_components} != 1", file=sys.stderr, flush=True)
        return None
    if fine_res.greyness_mnd_pct >= max_fine_mnd_pct:
        print(
            f"[datagen] reject {spec.name}: greyness={fine_res.greyness_mnd_pct:.2f}% >= {max_fine_mnd_pct:.2f}%",
            file=sys.stderr,
            flush=True,
        )
        return None
    if abs(fine_res.volume_fraction - opt.volume_fraction) > 0.02:
        print(f"[datagen] reject {spec.name}: vf drift ({fine_res.volume_fraction:.4f})", file=sys.stderr, flush=True)
        return None
    if coarse_res.elem_ce is None or fine_res.elem_ce is None:
        return None

    f_ds = spec.design_space
    c_ds = coarse_spec.design_space
    fine_grid = VoxelGrid(f_ds.nx, f_ds.ny, f_ds.nz, f_ds.voxel_mm)
    passive_solid, passive_void, _, _, _ = _build_passive_masks(fine_grid, spec)
    ce_c_norm = normalize_strain_energy(coarse_res.elem_ce, coarse_res.rho_phys >= 0.5)

    rho_f = np.asarray(fine_res.rho_phys, dtype=np.float32).copy()
    rho_f[passive_void] = 0.0
    rho_f[passive_solid] = 1.0

    bundle_meta = dict(meta or {})
    bundle_meta.update(
        {
            "spec_name": spec.name,
            "coarse_iters": int(coarse_res.total_iters),
            "fine_iters": int(fine_res.total_iters),
            "coarse_time_s": round(float(coarse_res.runtime_s), 2),
            "fine_time_s": round(float(fine_res.runtime_s), 2),
            "total_time_s": round(time.perf_counter() - t0, 2),
            "coarse_mnd_pct": round(float(coarse_res.greyness_mnd_pct), 3),
            "fine_mnd_pct": round(float(fine_res.greyness_mnd_pct), 3),
            "coarse_compliance": round(float(coarse_res.final_compliance), 4),
            "fine_compliance": round(float(fine_res.final_compliance), 4),
            "fine_vf": round(float(fine_res.volume_fraction), 4),
            "n_components": int(fine_res.n_components),
        }
    )

    return {
        "rho_c": np.asarray(coarse_res.rho_phys, dtype=np.float32),
        "ce_c": np.asarray(coarse_res.elem_ce, dtype=np.float32),
        "ce_c_norm": np.asarray(ce_c_norm, dtype=np.float32),
        "rho_f": rho_f,
        "fine_passive_void": passive_void.astype(np.uint8),
        "fine_passive_solid": passive_solid.astype(np.uint8),
        "coarse_dims": np.asarray([c_ds.nx, c_ds.ny, c_ds.nz], dtype=np.int32),
        "fine_dims": np.asarray([f_ds.nx, f_ds.ny, f_ds.nz], dtype=np.int32),
        "fine_voxel_mm": np.asarray(f_ds.voxel_mm, dtype=np.float32),
        "volume_fraction": np.asarray(opt.volume_fraction, dtype=np.float32),
        "r_min_mm": np.asarray(fine_res.r_min_mm, dtype=np.float32),
        "r_min_voxels": np.asarray(fine_res.r_min_mm / f_ds.voxel_mm, dtype=np.float32),
        "meta_json": np.asarray(json.dumps(bundle_meta)),
    }


def load_pair_npz(path: str | Path) -> dict[str, Any]:
    """Load a saved training pair bundle (.npz) with decoded meta_json."""
    with np.load(path, allow_pickle=False) as z:
        out: dict[str, Any] = {k: z[k] for k in z.files}
    if "meta_json" in out:
        out["meta"] = json.loads(str(out["meta_json"].item()))
    return out


def _write_manifest(out_path: Path, pair_paths: list[Path], attempted: int) -> None:
    entries: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    mnds: list[float] = []
    times: list[float] = []
    for p in pair_paths:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
        fam = str(meta.get("family", "unknown"))
        family_counts[fam] = family_counts.get(fam, 0) + 1
        if "fine_mnd_pct" in meta:
            mnds.append(float(meta["fine_mnd_pct"]))
        if "total_time_s" in meta:
            times.append(float(meta["total_time_s"]))
        entries.append({"file": p.name, **meta})

    manifest = {
        "n_pairs": len(pair_paths),
        "attempted": attempted,
        "accept_rate": round(len(pair_paths) / max(attempted, 1), 3),
        "family_counts": family_counts,
        "mean_fine_mnd_pct": round(float(np.mean(mnds)), 3) if mnds else None,
        "max_fine_mnd_pct": round(float(np.max(mnds)), 3) if mnds else None,
        "mean_pair_time_s": round(float(np.mean(times)), 2) if times else None,
        "pairs": entries,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def generate_dataset(
    out_dir: str | Path,
    count: int = 48,
    base_seed: int = 2000,
    max_fine_mnd_pct: float = 2.0,
    max_attempts_factor: int = 4,
) -> list[Path]:
    """Generate `count` real coarse->fine .npz training pairs, resuming cleanly from existing files."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    existing = sorted(out_path.glob("pair_*.npz"))
    saved: list[Path] = list(existing)
    if len(saved) >= count:
        _write_manifest(out_path, saved[:count], attempted=len(saved))
        return saved[:count]

    next_idx = len(saved)
    max_attempts = max(count * max_attempts_factor, count + 20)
    attempt = len(saved)
    fam_counts: dict[str, int] = {f: 0 for f in FAMILIES}
    for p in saved:
        with np.load(p, allow_pickle=False) as z:
            m = json.loads(str(z["meta_json"].item()))
        fam = str(m.get("family", ""))
        if fam in fam_counts:
            fam_counts[fam] += 1

    while len(saved) < count and attempt < max_attempts:
        # Always pick the currently least-represented family for balanced coverage across all 6 archetypes
        fam = min(FAMILIES, key=lambda f: fam_counts[f])
        seed = base_seed + attempt
        attempt += 1

        spec, meta = generate_random_spec(seed=seed, family=fam)
        print(
            f"[datagen] [{len(saved) + 1}/{count}] attempt={attempt} family={fam} "
            f"dims={meta['fine_dims']} vf={meta['volume_fraction']} opt={meta['optimizer']} mat={meta['material']}",
            file=sys.stderr,
            flush=True,
        )
        bundle = generate_pair(spec, meta=meta, max_fine_mnd_pct=max_fine_mnd_pct)
        if bundle is None:
            continue

        dst = out_path / f"pair_{next_idx:04d}.npz"
        tmp = out_path / f".pair_{next_idx:04d}.tmp.npz"
        np.savez_compressed(tmp, **bundle)
        tmp.replace(dst)
        saved.append(dst)
        fam_counts[fam] += 1
        next_idx += 1
        _write_manifest(out_path, saved, attempted=attempt)

    return saved


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Generate real coarse-to-fine 3D SIMP training pairs.")
    parser.add_argument("--out-dir", default="out/surrogate_data", help="Destination directory for pair_*.npz")
    parser.add_argument("--count", type=int, default=48, help="Target number of accepted pairs")
    parser.add_argument("--seed", type=int, default=2000, help="Base deterministic RNG seed")
    parser.add_argument("--max-mnd", type=float, default=2.0, help="Max allowed fine greyness M_nd (%)")
    args = parser.parse_args(argv)

    paths = generate_dataset(
        out_dir=args.out_dir,
        count=args.count,
        base_seed=args.seed,
        max_fine_mnd_pct=args.max_mnd,
    )
    print(f"Generated/verified {len(paths)} pairs in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
