#spec.py  TOML spec parser and fail-loud validator
# reads the single source of truth for design space, material, BCs, loads, and topopt knobs.

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib

VALID_FACES = frozenset({"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"})
VALID_LOAD_REGIONS = frozenset({"full_face", "bottom_edge", "mid_line"})
VALID_AXES = frozenset({"x", "y", "z"})
VALID_BUILD_DIRS = frozenset({"+x", "-x", "+y", "-y", "+z", "-z"})
VALID_OPTIMIZERS = frozenset({"auto", "oc", "mma"})
VALID_OBJECTIVES = frozenset({"min_compliance", "min_mass", "min_stress"})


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
    box_min_mm: tuple[float, float, float] | None = None
    box_max_mm: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class LoadCase:
    name: str
    face: str
    region: str
    force_n: tuple[float, float, float]
    weight: float = 1.0
    box_min_mm: tuple[float, float, float] | None = None
    box_max_mm: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class RegionPrimitive:
    name: str
    shape: str  # "box" | "cylinder"
    min_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: str = "z"
    radius_mm: float = 0.0
    length_mm: float = 0.0


@dataclass(frozen=True)
class OptimizeConfig:
    volume_fraction: float
    min_thickness_mm: float
    penalty_schedule: tuple[float, ...]
    beta_schedule: tuple[float, ...]
    max_iters_per_stage: int
    move_limit: float
    tol: float
    symmetry: tuple[str, ...] = ()
    am_overhang_axis: str | None = None
    optimizer: str = "oc"
    objective: str = "min_compliance"
    max_stress_mpa: float | None = None
    target_safety_factor: float | None = None
    stress_p_norm: float = 8.0
    stress_q_relax: float = 0.5
    reinforce_max_rounds: int = 0

    @property
    def allowable_stress_mpa(self) -> float | None:
        return self.max_stress_mpa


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
    keep_in: tuple[RegionPrimitive, ...] = ()
    keep_out: tuple[RegionPrimitive, ...] = ()


def _vec3(val: object, label: str) -> tuple[float, float, float]:
    if not isinstance(val, list) or len(val) != 3:
        raise SpecError(f"{label} must be a 3-element [x, y, z] list")
    out: list[float] = []
    for x in val:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise SpecError(f"{label} entries must be numbers, got {val!r}")
        fx = float(x)
        if not math.isfinite(fx):
            raise SpecError(f"{label} contains non-finite value: {val!r}")
        out.append(fx)
    return (out[0], out[1], out[2])


def _parse_regions(raw: dict, key: str) -> tuple[RegionPrimitive, ...]:
    items = raw.get(key)
    if items is None:
        return ()
    if not isinstance(items, list):
        raise SpecError(f"[[{key}]] must be an array of tables")
    out: list[RegionPrimitive] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise SpecError(f"{key}[{i}] must be a table")
        rname = str(item.get("name", f"{key}_{i}")).strip() or f"{key}_{i}"
        shape = str(item.get("shape", "")).strip()
        if shape == "box":
            pmin = _vec3(item.get("min_mm"), f"{key}[{i}].min_mm")
            pmax = _vec3(item.get("max_mm"), f"{key}[{i}].max_mm")
            for a, lo, hi in zip(("x", "y", "z"), pmin, pmax):
                if lo >= hi:
                    raise SpecError(f"{key}[{i}] box min_mm.{a} ({lo}) must be < max_mm.{a} ({hi})")
            out.append(RegionPrimitive(name=rname, shape="box", min_mm=pmin, max_mm=pmax))
        elif shape == "cylinder":
            center = _vec3(item.get("center_mm"), f"{key}[{i}].center_mm")
            axis = str(item.get("axis", "")).strip()
            if axis not in ("x", "y", "z"):
                raise SpecError(f"{key}[{i}].axis must be 'x', 'y', or 'z', got {axis!r}")
            radius = _pos_float(item.get("radius_mm"), f"{key}[{i}].radius_mm")
            length = _pos_float(item.get("length_mm"), f"{key}[{i}].length_mm")
            out.append(
                RegionPrimitive(
                    name=rname,
                    shape="cylinder",
                    center_mm=center,
                    axis=axis,
                    radius_mm=radius,
                    length_mm=length,
                )
            )
        else:
            raise SpecError(f"{key}[{i}].shape must be 'box' or 'cylinder', got {shape!r}")
    return tuple(out)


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
    bnd_bmin = _vec3(bnd_raw["box_min_mm"], "boundary.box_min_mm") if "box_min_mm" in bnd_raw else None
    bnd_bmax = _vec3(bnd_raw["box_max_mm"], "boundary.box_max_mm") if "box_max_mm" in bnd_raw else None
    if (bnd_bmin is None) != (bnd_bmax is None):
        raise SpecError("boundary must set both box_min_mm and box_max_mm together")
    if bnd_bmin is not None and bnd_bmax is not None:
        for a, lo, hi in zip(("x", "y", "z"), bnd_bmin, bnd_bmax):
            if lo > hi:
                raise SpecError(f"boundary.box_min_mm.{a} ({lo}) must be <= box_max_mm.{a} ({hi})")
    boundary = Boundary(fixed_face=fixed_face, box_min_mm=bnd_bmin, box_max_mm=bnd_bmax)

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
        weight = _pos_float(item.get("weight", 1.0), f"loads[{i}].weight")
        lc_bmin = _vec3(item["box_min_mm"], f"loads[{i}].box_min_mm") if "box_min_mm" in item else None
        lc_bmax = _vec3(item["box_max_mm"], f"loads[{i}].box_max_mm") if "box_max_mm" in item else None
        if (lc_bmin is None) != (lc_bmax is None):
            raise SpecError(f"loads[{i}] must set both box_min_mm and box_max_mm together")
        if lc_bmin is not None and lc_bmax is not None:
            for a, lo, hi in zip(("x", "y", "z"), lc_bmin, lc_bmax):
                if lo > hi:
                    raise SpecError(f"loads[{i}].box_min_mm.{a} ({lo}) must be <= box_max_mm.{a} ({hi})")
        loads.append(
            LoadCase(
                name=lname,
                face=face,
                region=region,
                force_n=(fx, fy, fz),
                weight=weight,
                box_min_mm=lc_bmin,
                box_max_mm=lc_bmax,
            )
        )

    opt_raw = _require_section(raw, "optimize")
    objective = str(opt_raw.get("objective", "min_compliance")).strip()
    if objective not in VALID_OBJECTIVES:
        raise SpecError(
            f"optimize.objective must be one of {sorted(VALID_OBJECTIVES)}, got {objective!r}"
        )
    if objective == "min_mass" and "volume_fraction" not in opt_raw:
        vf = 0.5
    else:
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

    sym_raw = opt_raw.get("symmetry", [])
    if not isinstance(sym_raw, list):
        raise SpecError("optimize.symmetry must be a list of axes like [\"z\"]")
    sym_axes: list[str] = []
    for ax in sym_raw:
        s = str(ax).strip()
        if s not in VALID_AXES:
            raise SpecError(f"optimize.symmetry axis must be in {sorted(VALID_AXES)}, got {s!r}")
        if s not in sym_axes:
            sym_axes.append(s)

    am_raw = opt_raw.get("am_overhang_axis")
    am_axis: str | None = None
    if am_raw is not None and str(am_raw).strip():
        am_axis = str(am_raw).strip()
        if am_axis not in VALID_BUILD_DIRS:
            raise SpecError(
                f"optimize.am_overhang_axis must be in {sorted(VALID_BUILD_DIRS)}, got {am_axis!r}"
            )

    max_stress: float | None = None
    if "max_stress_mpa" in opt_raw:
        max_stress = _pos_float(opt_raw["max_stress_mpa"], "optimize.max_stress_mpa")
    target_sf: float | None = None
    if "target_safety_factor" in opt_raw:
        target_sf = _pos_float(opt_raw["target_safety_factor"], "optimize.target_safety_factor")
        sf_stress = yield_mpa / target_sf
        max_stress = sf_stress if max_stress is None else min(max_stress, sf_stress)

    if objective == "min_mass" and max_stress is None:
        raise SpecError(
            "optimize.objective='min_mass' requires optimize.max_stress_mpa or optimize.target_safety_factor"
        )

    reinforce_rounds = opt_raw.get("reinforce_max_rounds", 0)
    if isinstance(reinforce_rounds, bool) or not isinstance(reinforce_rounds, int) or reinforce_rounds < 0:
        raise SpecError(
            f"optimize.reinforce_max_rounds must be int >= 0, got {reinforce_rounds!r}"
        )
    if reinforce_rounds > 0 and max_stress is None and objective != "min_stress":
        raise SpecError(
            "optimize.reinforce_max_rounds requires max_stress_mpa, target_safety_factor, or objective='min_stress'"
        )

    opt_mode_raw = str(opt_raw.get("optimizer", "auto")).strip()
    if opt_mode_raw not in VALID_OPTIMIZERS:
        raise SpecError(
            f"optimize.optimizer must be one of {sorted(VALID_OPTIMIZERS)}, got {opt_mode_raw!r}"
        )
    if opt_mode_raw == "auto":
        opt_mode = "mma" if (max_stress is not None or objective in ("min_mass", "min_stress")) else "oc"
    else:
        opt_mode = opt_mode_raw
    if opt_mode == "oc" and (max_stress is not None or objective in ("min_mass", "min_stress")):
        raise SpecError("OC optimizer only supports min_compliance without stress constraints; use optimizer='mma'")

    p_norm = _pos_float(opt_raw.get("stress_p_norm", 8.0), "optimize.stress_p_norm")
    if p_norm < 2.0:
        raise SpecError(f"optimize.stress_p_norm must be >= 2.0, got {p_norm}")
    q_relax = _pos_float(opt_raw.get("stress_q_relax", 0.5), "optimize.stress_q_relax")
    if q_relax > 1.0:
        raise SpecError(f"optimize.stress_q_relax must be <= 1.0, got {q_relax}")

    optimize = OptimizeConfig(
        volume_fraction=vf,
        min_thickness_mm=min_thick,
        penalty_schedule=penalties,
        beta_schedule=betas,
        max_iters_per_stage=max_iters,
        move_limit=move_limit,
        tol=tol,
        symmetry=tuple(sym_axes),
        am_overhang_axis=am_axis,
        optimizer=opt_mode,
        objective=objective,
        max_stress_mpa=max_stress,
        target_safety_factor=target_sf,
        stress_p_norm=p_norm,
        stress_q_relax=q_relax,
        reinforce_max_rounds=reinforce_rounds,
    )

    exp_raw = _require_section(raw, "export")
    stl_str = str(exp_raw.get("stl_path", "")).strip()
    if not stl_str:
        raise SpecError("export.stl_path must be a non-empty path")
    max_drift = _pos_float(
        exp_raw.get("max_volume_drift_pct", 2.0), "export.max_volume_drift_pct"
    )
    export = ExportConfig(stl_path=Path(stl_str), max_volume_drift_pct=max_drift)

    keep_in = _parse_regions(raw, "keep_in")
    keep_out = _parse_regions(raw, "keep_out")

    return Spec(
        name=name,
        design_space=design_space,
        material=material,
        boundary=boundary,
        loads=tuple(loads),
        optimize=optimize,
        export=export,
        source_path=p,
        keep_in=keep_in,
        keep_out=keep_out,
    )
