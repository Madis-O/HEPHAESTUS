#spec.py  TOML spec parser and fail-loud validator
# reads the single source of truth for design space, material, BCs, loads, and topopt knobs.

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib

VALID_FACES = frozenset({"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"})
VALID_LOAD_REGIONS = frozenset({"full_face", "bottom_edge", "mid_line"})


class SpecError(ValueError):
    """raised when a spec file is missing, malformed, or physically bogus."""


@dataclass(frozen=True)
class DesignSpace:
    length_mm: float
    height_mm: float
    width_mm: float
    voxel_mm: float
    nx: int
    ny: int
    nz: int


@dataclass(frozen=True)
class Material:
    name: str
    E_mpa: float
    nu: float
    yield_mpa: float


@dataclass(frozen=True)
class Boundary:
    fixed_face: str


@dataclass(frozen=True)
class LoadCase:
    name: str
    face: str
    region: str
    force_n: tuple[float, float, float]


@dataclass(frozen=True)
class OptimizeConfig:
    volume_fraction: float
    min_thickness_mm: float
    penalty_schedule: tuple[float, ...]
    beta_schedule: tuple[float, ...]
    max_iters_per_stage: int
    move_limit: float
    tol: float


@dataclass(frozen=True)
class ExportConfig:
    stl_path: Path
    max_volume_drift_pct: float


@dataclass(frozen=True)
class Spec:
    name: str
    design_space: DesignSpace
    material: Material
    boundary: Boundary
    loads: tuple[LoadCase, ...]
    optimize: OptimizeConfig
    export: ExportConfig
    source_path: Path


def _pos_float(val: object, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SpecError(f"{label} must be a number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise SpecError(f"{label} must be finite and > 0, got {val!r}")
    return f


def _require_section(data: dict, key: str) -> dict:
    if key not in data or not isinstance(data[key], dict):
        raise SpecError(f"missing required [{key}] table in spec")
    return data[key]


def _divides_cleanly(total_mm: float, step_mm: float, axis_name: str) -> int:
    ratio = total_mm / step_mm
    n = int(round(ratio))
    if n < 1 or abs(ratio - n) > 1e-6:
        raise SpecError(
            f"design_space.{axis_name} ({total_mm} mm) isn't evenly divisible by "
            f"voxel_mm ({step_mm} mm) — ratio is {ratio:.6f}. pick a voxel size that divides cleanly."
        )
    return n


def load_spec(path: str | Path) -> Spec:
    """load and strictly validate a TOML spec file; fails loud on anything sketchy."""
    p = Path(path)
    if not p.is_file():
        raise SpecError(f"spec file not found: {p}")

    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise SpecError(f"broken TOML in {p}: {exc}") from exc

    meta = _require_section(raw, "meta")
    name = str(meta.get("name", "")).strip()
    if not name:
        raise SpecError("meta.name must be a non-empty string")

    ds_raw = _require_section(raw, "design_space")
    length_mm = _pos_float(ds_raw.get("length_mm"), "design_space.length_mm")
    height_mm = _pos_float(ds_raw.get("height_mm"), "design_space.height_mm")
    width_mm = _pos_float(ds_raw.get("width_mm"), "design_space.width_mm")
    voxel_mm = _pos_float(ds_raw.get("voxel_mm"), "design_space.voxel_mm")
    nx = _divides_cleanly(length_mm, voxel_mm, "length_mm")
    ny = _divides_cleanly(height_mm, voxel_mm, "height_mm")
    nz = _divides_cleanly(width_mm, voxel_mm, "width_mm")
    design_space = DesignSpace(
        length_mm=length_mm,
        height_mm=height_mm,
        width_mm=width_mm,
        voxel_mm=voxel_mm,
        nx=nx,
        ny=ny,
        nz=nz,
    )

    mat_raw = _require_section(raw, "material")
    mat_name = str(mat_raw.get("name", "")).strip()
    if not mat_name:
        raise SpecError("material.name must be a non-empty string")
    E_mpa = _pos_float(mat_raw.get("E_mpa"), "material.E_mpa")
    nu_raw = mat_raw.get("nu")
    if isinstance(nu_raw, bool) or not isinstance(nu_raw, (int, float)):
        raise SpecError(f"material.nu must be a number, got {nu_raw!r}")
    nu = float(nu_raw)
    if not math.isfinite(nu) or nu < 0.0 or nu >= 0.5:
        raise SpecError(f"material.nu must be in [0.0, 0.5), got {nu!r}")
    yield_mpa = _pos_float(mat_raw.get("yield_mpa"), "material.yield_mpa")
    material = Material(name=mat_name, E_mpa=E_mpa, nu=nu, yield_mpa=yield_mpa)

    bnd_raw = _require_section(raw, "boundary")
    fixed_face = str(bnd_raw.get("fixed_face", "")).strip()
    if fixed_face not in VALID_FACES:
        raise SpecError(
            f"boundary.fixed_face must be one of {sorted(VALID_FACES)}, got {fixed_face!r}"
        )
    boundary = Boundary(fixed_face=fixed_face)

    loads_raw = raw.get("loads")
    if not isinstance(loads_raw, list) or not loads_raw:
        raise SpecError("spec must define at least one [[loads]] entry")
    loads: list[LoadCase] = []
    for i, item in enumerate(loads_raw):
        if not isinstance(item, dict):
            raise SpecError(f"loads[{i}] must be a table")
        lname = str(item.get("name", f"load_{i}")).strip() or f"load_{i}"
        face = str(item.get("face", "")).strip()
        if face not in VALID_FACES:
            raise SpecError(f"loads[{i}].face must be one of {sorted(VALID_FACES)}, got {face!r}")
        if face == fixed_face:
            raise SpecError(f"loads[{i}].face ({face}) is the clamped face — force would vanish into the wall")
        region = str(item.get("region", "full_face")).strip()
        if region not in VALID_LOAD_REGIONS:
            raise SpecError(
                f"loads[{i}].region must be one of {sorted(VALID_LOAD_REGIONS)}, got {region!r}"
            )
        fvec = item.get("force_n")
        if not isinstance(fvec, list) or len(fvec) != 3:
            raise SpecError(f"loads[{i}].force_n must be a 3-element [fx, fy, fz] list")
        fx, fy, fz = (float(x) for x in fvec)
        if not all(math.isfinite(x) for x in (fx, fy, fz)):
            raise SpecError(f"loads[{i}].force_n contains non-finite values: {fvec!r}")
        if (fx * fx + fy * fy + fz * fz) == 0.0:
            raise SpecError(f"loads[{i}].force_n cannot be [0, 0, 0]")
        loads.append(LoadCase(name=lname, face=face, region=region, force_n=(fx, fy, fz)))

    opt_raw = _require_section(raw, "optimize")
    vf = _pos_float(opt_raw.get("volume_fraction"), "optimize.volume_fraction")
    if vf >= 1.0:
        raise SpecError(f"optimize.volume_fraction must be < 1.0, got {vf}")
    min_thick = _pos_float(opt_raw.get("min_thickness_mm"), "optimize.min_thickness_mm")

    p_sched = opt_raw.get("penalty_schedule", [1.0, 2.0, 3.0])
    if not isinstance(p_sched, list) or not p_sched:
        raise SpecError("optimize.penalty_schedule must be a non-empty list")
    penalties = tuple(_pos_float(x, "optimize.penalty_schedule[]") for x in p_sched)
    if any(x < 1.0 for x in penalties):
        raise SpecError(f"optimize.penalty_schedule values must be >= 1.0, got {penalties}")

    b_sched = opt_raw.get("beta_schedule", [1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    if not isinstance(b_sched, list) or not b_sched:
        raise SpecError("optimize.beta_schedule must be a non-empty list")
    betas = tuple(_pos_float(x, "optimize.beta_schedule[]") for x in b_sched)
    if any(x < 1.0 for x in betas):
        raise SpecError(f"optimize.beta_schedule values must be >= 1.0, got {betas}")

    max_iters = opt_raw.get("max_iters_per_stage", 30)
    if isinstance(max_iters, bool) or not isinstance(max_iters, int) or max_iters < 1:
        raise SpecError(f"optimize.max_iters_per_stage must be int >= 1, got {max_iters!r}")

    move_limit = _pos_float(opt_raw.get("move_limit", 0.2), "optimize.move_limit")
    if move_limit > 1.0:
        raise SpecError(f"optimize.move_limit must be <= 1.0, got {move_limit}")
    tol = _pos_float(opt_raw.get("tol", 0.01), "optimize.tol")

    optimize = OptimizeConfig(
        volume_fraction=vf,
        min_thickness_mm=min_thick,
        penalty_schedule=penalties,
        beta_schedule=betas,
        max_iters_per_stage=max_iters,
        move_limit=move_limit,
        tol=tol,
    )

    exp_raw = _require_section(raw, "export")
    stl_str = str(exp_raw.get("stl_path", "")).strip()
    if not stl_str:
        raise SpecError("export.stl_path must be a non-empty path")
    max_drift = _pos_float(
        exp_raw.get("max_volume_drift_pct", 2.0), "export.max_volume_drift_pct"
    )
    export = ExportConfig(stl_path=Path(stl_str), max_volume_drift_pct=max_drift)

    return Spec(
        name=name,
        design_space=design_space,
        material=material,
        boundary=boundary,
        loads=tuple(loads),
        optimize=optimize,
        export=export,
        source_path=p,
    )
