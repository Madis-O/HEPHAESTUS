#spec.py  TOML spec parser and fail-loud validator
# reads the single source of truth for design space, material, BCs, loads, and topopt knobs.

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib

VALID_FACES = frozenset({"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"})
VALID_BOUNDARY_REGIONS = frozenset({"face", "bore"})
VALID_LOAD_REGIONS = frozenset({"full_face", "bottom_edge", "mid_line", "bore"})
VALID_AXES = frozenset({"x", "y", "z"})
VALID_BUILD_DIRS = frozenset({"+x", "-x", "+y", "-y", "+z", "-z"})
VALID_OPTIMIZERS = frozenset({"auto", "oc", "mma"})
VALID_OBJECTIVES = frozenset({"min_compliance", "min_mass", "min_stress"})
VALID_PHYSICS = frozenset({"structural", "thermal", "thermomechanical"})
VALID_HEAT_KINDS = frozenset({"surface", "volumetric"})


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
    stl_envelope: Path | None = None


@dataclass(frozen=True)
class Material:
    name: str
    E_mpa: float
    nu: float
    yield_mpa: float
    k_w_per_m_k: float | None = None
    alpha_cte: float | None = None


@dataclass(frozen=True)
class Boundary:
    fixed_face: str = ""
    box_min_mm: tuple[float, float, float] | None = None
    box_max_mm: tuple[float, float, float] | None = None
    sink_temp_c: float = 25.0
    ring_center_mm: tuple[float, float, float] | None = None  # bolt ring: only clamp face nodes in r_in..r_out
    ring_axis: str = "z"
    ring_r_mm: tuple[float, float] | None = None
    region: str = "face"
    center_mm: tuple[float, float, float] | None = None
    axis: str = "z"
    radius_mm: float = 0.0
    spans_mm: tuple[tuple[float, float], ...] = ()
    fixed_axes: tuple[str, ...] = ("x", "y", "z")
    keep_solid: bool | None = None

    @property
    def is_solid_clamp(self) -> bool:
        return bool(self.keep_solid) if self.keep_solid is not None else (len(self.fixed_axes) == 3)


@dataclass(frozen=True)
class LoadCase:
    name: str
    face: str
    region: str
    force_n: tuple[float, float, float]
    weight: float = 1.0
    box_min_mm: tuple[float, float, float] | None = None
    box_max_mm: tuple[float, float, float] | None = None
    # region = "bore": force + moment smeared over the bore surface like a rigid pin would
    center_mm: tuple[float, float, float] | None = None
    axis: str = "z"
    radius_mm: float = 0.0
    spans_mm: tuple[tuple[float, float], ...] = ()  # axial stretches that get load (cheeks), empty = all
    moment_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    group: str | None = None


@dataclass(frozen=True)
class HeatLoad:
    name: str
    kind: str  # "surface" | "volumetric"
    power_w: float
    face: str | None = None
    region: str = "full_face"
    box_min_mm: tuple[float, float, float] | None = None
    box_max_mm: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class RegionPrimitive:
    name: str
    shape: str  # "box" | "cylinder" | "stl"
    min_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: str = "z"
    radius_mm: float = 0.0
    length_mm: float = 0.0
    stl_path: Path | None = None
    inner_radius_mm: float = 0.0  # >0 makes a cylinder a ring (bearing seat, bolt flange)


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
    normalize_loads: bool = False  # divide each load case by its own solid compliance
    robust_eta: tuple[float, float, float] | None = None  # (eroded, intermediate, dilated) thresholds, e.g. 0.65/0.5/0.35
    k_min_ratio: float = 1e-4
    thermal_weight: float = 0.5

    @property
    def allowable_stress_mpa(self) -> float | None:
        return self.max_stress_mpa


@dataclass(frozen=True)
class ExportConfig:
    stl_path: Path
    max_volume_drift_pct: float
    smooth_iters: int = 0
    upsample: int = 1  # >1 = zoom + blur density before marching cubes, round skin instead of voxel stairs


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
    physics: str = "structural"
    heat_loads: tuple[HeatLoad, ...] = ()
    keep_in: tuple[RegionPrimitive, ...] = ()
    keep_out: tuple[RegionPrimitive, ...] = ()
    extra_boundaries: tuple[Boundary, ...] = ()

    def all_boundaries(self) -> tuple[Boundary, ...]:
        return (self.boundary, *self.extra_boundaries)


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


def _resolve_spec_path(raw_path: object, spec_dir: Path, label: str) -> Path:
    s = str(raw_path or "").strip()
    if not s:
        raise SpecError(f"{label} must be a non-empty STL path")
    cand = Path(s)
    if not cand.is_absolute():
        rel = spec_dir / cand
        cand = rel if rel.is_file() else cand
    if not cand.is_file():
        raise SpecError(f"{label} STL file not found: {cand}")
    return cand


def _parse_regions(raw: dict, key: str, spec_dir: Path) -> tuple[RegionPrimitive, ...]:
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
            r_in = item.get("inner_radius_mm", 0.0)
            if isinstance(r_in, bool) or not isinstance(r_in, (int, float)) or not 0.0 <= r_in < radius:
                raise SpecError(f"{key}[{i}].inner_radius_mm must be >= 0 and < radius_mm, got {r_in!r}")
            out.append(
                RegionPrimitive(
                    name=rname,
                    shape="cylinder",
                    center_mm=center,
                    axis=axis,
                    radius_mm=radius,
                    length_mm=length,
                    inner_radius_mm=float(r_in),
                )
            )
        elif shape == "stl":
            stl_p = _resolve_spec_path(item.get("stl_path"), spec_dir, f"{key}[{i}].stl_path")
            out.append(RegionPrimitive(name=rname, shape="stl", stl_path=stl_p))
        else:
            raise SpecError(f"{key}[{i}].shape must be 'box', 'cylinder', or 'stl', got {shape!r}")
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


def _parse_boundary_table(bnd_raw: dict, label: str) -> Boundary:
    bnd_region = str(bnd_raw.get("region", "face")).strip()
    if bnd_region not in VALID_BOUNDARY_REGIONS:
        raise SpecError(
            f"{label}.region must be one of {sorted(VALID_BOUNDARY_REGIONS)}, got {bnd_region!r}"
        )
    sink_temp_raw = bnd_raw.get("sink_temp_c", 25.0)
    if isinstance(sink_temp_raw, bool) or not isinstance(sink_temp_raw, (int, float)):
        raise SpecError(f"{label}.sink_temp_c must be a number, got {sink_temp_raw!r}")
    sink_temp_c = float(sink_temp_raw)
    if not math.isfinite(sink_temp_c):
        raise SpecError(f"{label}.sink_temp_c must be finite, got {sink_temp_raw!r}")

    if "fixed_axes" in bnd_raw:
        fa_raw = bnd_raw["fixed_axes"]
        if not isinstance(fa_raw, list) or not fa_raw:
            raise SpecError(f"{label}.fixed_axes must be a non-empty list of 'x', 'y', 'z'")
        seen_axes: set[str] = set()
        for ax in fa_raw:
            s = str(ax).strip()
            if s not in VALID_AXES:
                raise SpecError(f"{label}.fixed_axes entries must be 'x', 'y', or 'z', got {ax!r}")
            if s in seen_axes:
                raise SpecError(f"{label}.fixed_axes contains duplicate axis {s!r}")
            seen_axes.add(s)
        fixed_axes = tuple(a for a in ("x", "y", "z") if a in seen_axes)
    else:
        fixed_axes = ("x", "y", "z")

    keep_solid: bool | None = None
    if "keep_solid" in bnd_raw:
        ks_raw = bnd_raw["keep_solid"]
        if not isinstance(ks_raw, bool):
            raise SpecError(f"{label}.keep_solid must be a boolean, got {ks_raw!r}")
        keep_solid = ks_raw

    fixed_face = ""
    bnd_bmin: tuple[float, float, float] | None = None
    bnd_bmax: tuple[float, float, float] | None = None
    ring_c: tuple[float, float, float] | None = None
    ring_axis = "z"
    ring_r: tuple[float, float] | None = None
    bnd_center: tuple[float, float, float] | None = None
    bnd_axis = "z"
    bnd_radius = 0.0
    bnd_spans: tuple[tuple[float, float], ...] = ()

    if bnd_region == "bore":
        for bad_key in ("box_min_mm", "box_max_mm", "ring_center_mm", "ring_r_mm"):
            if bad_key in bnd_raw:
                raise SpecError(f"{label}.{bad_key} is not valid when {label}.region='bore'")
        bnd_center = _vec3(bnd_raw.get("center_mm"), f"{label}.center_mm")
        bnd_axis = str(bnd_raw.get("axis", "")).strip()
        if bnd_axis not in VALID_AXES:
            raise SpecError(f"{label}.axis must be x, y or z for a bore boundary, got {bnd_axis!r}")
        bnd_radius = _pos_float(bnd_raw.get("radius_mm"), f"{label}.radius_mm")
        spans_raw = bnd_raw.get("spans_mm", [])
        if not isinstance(spans_raw, list) or any(
            not isinstance(s, list) or len(s) != 2 or float(s[0]) >= float(s[1]) for s in spans_raw
        ):
            raise SpecError(f"{label}.spans_mm must be a list of [lo, hi] pairs with lo < hi")
        bnd_spans = tuple((float(s[0]), float(s[1])) for s in spans_raw)
    else:
        fixed_face = str(bnd_raw.get("fixed_face", "")).strip()
        if fixed_face not in VALID_FACES:
            raise SpecError(
                f"{label}.fixed_face must be one of {sorted(VALID_FACES)}, got {fixed_face!r}"
            )
        bnd_bmin = _vec3(bnd_raw["box_min_mm"], f"{label}.box_min_mm") if "box_min_mm" in bnd_raw else None
        bnd_bmax = _vec3(bnd_raw["box_max_mm"], f"{label}.box_max_mm") if "box_max_mm" in bnd_raw else None
        if (bnd_bmin is None) != (bnd_bmax is None):
            raise SpecError(f"{label} must set both box_min_mm and box_max_mm together")
        if bnd_bmin is not None and bnd_bmax is not None:
            for a, lo, hi in zip(("x", "y", "z"), bnd_bmin, bnd_bmax):
                if lo > hi:
                    raise SpecError(f"{label}.box_min_mm.{a} ({lo}) must be <= box_max_mm.{a} ({hi})")
        ring_c = _vec3(bnd_raw["ring_center_mm"], f"{label}.ring_center_mm") if "ring_center_mm" in bnd_raw else None
        ring_axis = str(bnd_raw.get("ring_axis", "z")).strip()
        if ring_c is not None:
            if ring_axis not in VALID_AXES:
                raise SpecError(f"{label}.ring_axis must be x, y or z, got {ring_axis!r}")
            rr = bnd_raw.get("ring_r_mm")
            if not isinstance(rr, list) or len(rr) != 2 or not (0.0 <= float(rr[0]) < float(rr[1])):
                raise SpecError(f"{label}.ring_r_mm must be [r_in, r_out] with 0 <= r_in < r_out, got {rr!r}")
            ring_r = (float(rr[0]), float(rr[1]))
        elif "ring_r_mm" in bnd_raw:
            raise SpecError(f"{label}.ring_r_mm needs {label}.ring_center_mm")

    return Boundary(
        fixed_face=fixed_face, box_min_mm=bnd_bmin, box_max_mm=bnd_bmax, sink_temp_c=sink_temp_c,
        ring_center_mm=ring_c, ring_axis=ring_axis, ring_r_mm=ring_r,
        region=bnd_region, center_mm=bnd_center, axis=bnd_axis, radius_mm=bnd_radius, spans_mm=bnd_spans,
        fixed_axes=fixed_axes, keep_solid=keep_solid,
    )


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
    physics = str(meta.get("physics", "structural")).strip()
    if physics not in VALID_PHYSICS:
        raise SpecError(f"meta.physics must be one of {sorted(VALID_PHYSICS)}, got {physics!r}")

    ds_raw = _require_section(raw, "design_space")
    length_mm = _pos_float(ds_raw.get("length_mm"), "design_space.length_mm")
    height_mm = _pos_float(ds_raw.get("height_mm"), "design_space.height_mm")
    width_mm = _pos_float(ds_raw.get("width_mm"), "design_space.width_mm")
    voxel_mm = _pos_float(ds_raw.get("voxel_mm"), "design_space.voxel_mm")
    nx = _divides_cleanly(length_mm, voxel_mm, "length_mm")
    ny = _divides_cleanly(height_mm, voxel_mm, "height_mm")
    nz = _divides_cleanly(width_mm, voxel_mm, "width_mm")
    stl_env: Path | None = None
    if "stl_envelope" in ds_raw and str(ds_raw["stl_envelope"]).strip():
        stl_env = _resolve_spec_path(ds_raw["stl_envelope"], p.parent, "design_space.stl_envelope")
    design_space = DesignSpace(
        length_mm=length_mm,
        height_mm=height_mm,
        width_mm=width_mm,
        voxel_mm=voxel_mm,
        nx=nx,
        ny=ny,
        nz=nz,
        stl_envelope=stl_env,
    )

    mat_raw = _require_section(raw, "material")
    mat_name = str(mat_raw.get("name", "")).strip()
    if not mat_name:
        raise SpecError("material.name must be a non-empty string")
    k_cond: float | None = None
    if "k_w_per_m_k" in mat_raw or physics in ("thermal", "thermomechanical"):
        k_cond = _pos_float(mat_raw.get("k_w_per_m_k"), "material.k_w_per_m_k")
    alpha_cte: float | None = None
    if "alpha_cte" in mat_raw or physics == "thermomechanical":
        alpha_cte = _pos_float(mat_raw.get("alpha_cte"), "material.alpha_cte")
    need_mech = physics in ("structural", "thermomechanical")
    if need_mech or "E_mpa" in mat_raw:
        E_mpa = _pos_float(mat_raw.get("E_mpa"), "material.E_mpa")
    else:
        E_mpa = 0.0
    if need_mech or "nu" in mat_raw:
        nu_raw = mat_raw.get("nu")
        if isinstance(nu_raw, bool) or not isinstance(nu_raw, (int, float)):
            raise SpecError(f"material.nu must be a number, got {nu_raw!r}")
        nu = float(nu_raw)
        if not math.isfinite(nu) or nu < 0.0 or nu >= 0.5:
            raise SpecError(f"material.nu must be in [0.0, 0.5), got {nu!r}")
    else:
        nu = 0.3
    if need_mech or "yield_mpa" in mat_raw:
        yield_mpa = _pos_float(mat_raw.get("yield_mpa"), "material.yield_mpa")
    else:
        yield_mpa = 0.0
    material = Material(
        name=mat_name,
        E_mpa=E_mpa,
        nu=nu,
        yield_mpa=yield_mpa,
        k_w_per_m_k=k_cond,
        alpha_cte=alpha_cte,
    )

    bnd_raw = _require_section(raw, "boundary")
    boundary = _parse_boundary_table(bnd_raw, "boundary")
    fixed_face = boundary.fixed_face

    extra_raw = raw.get("extra_boundaries", [])
    if not isinstance(extra_raw, list):
        raise SpecError("extra_boundaries must be an array of [[extra_boundaries]] tables")
    extra_boundaries: list[Boundary] = []
    for i, item in enumerate(extra_raw):
        if not isinstance(item, dict):
            raise SpecError(f"extra_boundaries[{i}] must be a table")
        extra_boundaries.append(_parse_boundary_table(item, f"extra_boundaries[{i}]"))

    loads: list[LoadCase] = []
    group_weights: dict[str, float] = {}
    loads_raw = raw.get("loads")
    if physics in ("structural", "thermomechanical"):
        if not isinstance(loads_raw, list) or not loads_raw:
            raise SpecError("spec must define at least one [[loads]] entry")
    if isinstance(loads_raw, list):
        for i, item in enumerate(loads_raw):
            if not isinstance(item, dict):
                raise SpecError(f"loads[{i}] must be a table")
            lname = str(item.get("name", f"load_{i}")).strip() or f"load_{i}"
            region = str(item.get("region", "full_face")).strip()
            face = str(item.get("face", "")).strip()
            if region == "bore":
                face = ""  # bore loads sit on a pin hole, not a box face
            elif face not in VALID_FACES:
                raise SpecError(f"loads[{i}].face must be one of {sorted(VALID_FACES)}, got {face!r}")
            if fixed_face and face == fixed_face and boundary.fixed_axes == ("x", "y", "z"):
                raise SpecError(
                    f"loads[{i}].face ({face}) is the clamped face — force would vanish into the wall"
                )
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
            lgroup = str(item["group"]).strip() or None if "group" in item else None
            if lgroup is not None:
                prev_w = group_weights.get(lgroup)
                if prev_w is None:
                    group_weights[lgroup] = weight
                elif not math.isclose(prev_w, weight, rel_tol=1e-9, abs_tol=1e-12):
                    raise SpecError(
                        f"loads[{i}] in group {lgroup!r} has weight={weight}, expected {prev_w} to match group"
                    )
            lc_bmin = _vec3(item["box_min_mm"], f"loads[{i}].box_min_mm") if "box_min_mm" in item else None
            lc_bmax = _vec3(item["box_max_mm"], f"loads[{i}].box_max_mm") if "box_max_mm" in item else None
            if (lc_bmin is None) != (lc_bmax is None):
                raise SpecError(f"loads[{i}] must set both box_min_mm and box_max_mm together")
            if lc_bmin is not None and lc_bmax is not None:
                for a, lo, hi in zip(("x", "y", "z"), lc_bmin, lc_bmax):
                    if lo > hi:
                        raise SpecError(f"loads[{i}].box_min_mm.{a} ({lo}) must be <= box_max_mm.{a} ({hi})")
            bore = {}
            if region == "bore":
                bore["center_mm"] = _vec3(item.get("center_mm"), f"loads[{i}].center_mm")
                bore["axis"] = str(item.get("axis", "")).strip()
                if bore["axis"] not in VALID_AXES:
                    raise SpecError(f"loads[{i}].axis must be x, y or z for a bore load, got {bore['axis']!r}")
                bore["radius_mm"] = _pos_float(item.get("radius_mm"), f"loads[{i}].radius_mm")
                spans = item.get("spans_mm", [])
                if not isinstance(spans, list) or any(
                    not isinstance(s, list) or len(s) != 2 or float(s[0]) >= float(s[1]) for s in spans
                ):
                    raise SpecError(f"loads[{i}].spans_mm must be a list of [lo, hi] pairs with lo < hi")
                bore["spans_mm"] = tuple((float(s[0]), float(s[1])) for s in spans)
                if "moment_nm" in item:
                    bore["moment_nm"] = _vec3(item["moment_nm"], f"loads[{i}].moment_nm")
            loads.append(
                LoadCase(
                    name=lname,
                    face=face,
                    region=region,
                    force_n=(fx, fy, fz),
                    weight=weight,
                    box_min_mm=lc_bmin,
                    box_max_mm=lc_bmax,
                    group=lgroup,
                    **bore,
                )
            )

    heat_loads: list[HeatLoad] = []
    hl_raw = raw.get("heat_loads")
    if physics in ("thermal", "thermomechanical"):
        if not isinstance(hl_raw, list) or not hl_raw:
            raise SpecError(f"{physics} spec must define at least one [[heat_loads]] entry")
    if isinstance(hl_raw, list):
        for i, item in enumerate(hl_raw):
            if not isinstance(item, dict):
                raise SpecError(f"heat_loads[{i}] must be a table")
            hname = str(item.get("name", f"heat_{i}")).strip() or f"heat_{i}"
            kind = str(item.get("kind", "surface")).strip()
            if kind not in VALID_HEAT_KINDS:
                raise SpecError(
                    f"heat_loads[{i}].kind must be one of {sorted(VALID_HEAT_KINDS)}, got {kind!r}"
                )
            power_w = _pos_float(item.get("power_w"), f"heat_loads[{i}].power_w")
            face: str | None = None
            region = "full_face"
            hl_bmin: tuple[float, float, float] | None = None
            hl_bmax: tuple[float, float, float] | None = None
            if kind == "surface":
                face = str(item.get("face", "")).strip()
                if face not in VALID_FACES:
                    raise SpecError(f"heat_loads[{i}].face must be one of {sorted(VALID_FACES)}, got {face!r}")
                if fixed_face and face == fixed_face:
                    raise SpecError(
                        f"heat_loads[{i}].face ({face}) is the Dirichlet sink face — heat vanishes straight to sink"
                    )
                region = str(item.get("region", "full_face")).strip()
                if region not in VALID_LOAD_REGIONS:
                    raise SpecError(
                        f"heat_loads[{i}].region must be one of {sorted(VALID_LOAD_REGIONS)}, got {region!r}"
                    )
                hl_bmin = _vec3(item["box_min_mm"], f"heat_loads[{i}].box_min_mm") if "box_min_mm" in item else None
                hl_bmax = _vec3(item["box_max_mm"], f"heat_loads[{i}].box_max_mm") if "box_max_mm" in item else None
                if (hl_bmin is None) != (hl_bmax is None):
                    raise SpecError(f"heat_loads[{i}] must set both box_min_mm and box_max_mm together")
                if hl_bmin is not None and hl_bmax is not None:
                    for a, lo, hi in zip(("x", "y", "z"), hl_bmin, hl_bmax):
                        if lo > hi:
                            raise SpecError(
                                f"heat_loads[{i}].box_min_mm.{a} ({lo}) must be <= box_max_mm.{a} ({hi})"
                            )
            heat_loads.append(
                HeatLoad(
                    name=hname,
                    kind=kind,
                    power_w=power_w,
                    face=face,
                    region=region,
                    box_min_mm=hl_bmin,
                    box_max_mm=hl_bmax,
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

    normalize_loads = opt_raw.get("normalize_loads", False)
    if not isinstance(normalize_loads, bool):
        raise SpecError(f"optimize.normalize_loads must be true/false, got {normalize_loads!r}")
    robust_eta = None
    if "robust_eta" in opt_raw:
        re_raw = opt_raw["robust_eta"]
        if not isinstance(re_raw, list) or len(re_raw) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in re_raw):
            raise SpecError(f"optimize.robust_eta must be [eroded, intermediate, dilated], got {re_raw!r}")
        e_e, e_i, e_d = (float(v) for v in re_raw)
        if not (0.0 < e_d < e_i < e_e < 1.0):
            raise SpecError(f"optimize.robust_eta needs 0 < dilated < intermediate < eroded < 1, got {re_raw!r}")
        robust_eta = (e_e, e_i, e_d)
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
        opt_mode = (
            "mma"
            if (max_stress is not None or objective in ("min_mass", "min_stress") or physics == "thermomechanical")
            else "oc"
        )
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
    k_min_ratio = _pos_float(opt_raw.get("k_min_ratio", 1e-4), "optimize.k_min_ratio")
    if k_min_ratio >= 0.1:
        raise SpecError(f"optimize.k_min_ratio must be < 0.1, got {k_min_ratio}")
    tw_raw = opt_raw.get("thermal_weight", 0.5)
    if isinstance(tw_raw, bool) or not isinstance(tw_raw, (int, float)):
        raise SpecError(f"optimize.thermal_weight must be a number, got {tw_raw!r}")
    thermal_weight = float(tw_raw)
    if not math.isfinite(thermal_weight) or thermal_weight < 0.0 or thermal_weight > 1.0:
        raise SpecError(f"optimize.thermal_weight must be in [0.0, 1.0], got {tw_raw!r}")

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
        normalize_loads=normalize_loads,
        robust_eta=robust_eta,
        k_min_ratio=k_min_ratio,
        thermal_weight=thermal_weight,
    )

    exp_raw = _require_section(raw, "export")
    stl_str = str(exp_raw.get("stl_path", "")).strip()
    if not stl_str:
        raise SpecError("export.stl_path must be a non-empty path")
    max_drift = _pos_float(
        exp_raw.get("max_volume_drift_pct", 2.0), "export.max_volume_drift_pct"
    )
    smooth_iters = exp_raw.get("smooth_iters", 0)
    if isinstance(smooth_iters, bool) or not isinstance(smooth_iters, int) or smooth_iters < 0:
        raise SpecError(f"export.smooth_iters must be int >= 0, got {smooth_iters!r}")
    upsample = exp_raw.get("upsample", 1)
    if isinstance(upsample, bool) or not isinstance(upsample, int) or not 1 <= upsample <= 4:
        raise SpecError(f"export.upsample must be int 1..4, got {upsample!r}")
    export = ExportConfig(
        stl_path=Path(stl_str), max_volume_drift_pct=max_drift, smooth_iters=smooth_iters, upsample=upsample
    )

    keep_in = _parse_regions(raw, "keep_in", p.parent)
    keep_out = _parse_regions(raw, "keep_out", p.parent)

    return Spec(
        name=name,
        design_space=design_space,
        material=material,
        boundary=boundary,
        loads=tuple(loads),
        optimize=optimize,
        export=export,
        source_path=p,
        physics=physics,
        heat_loads=tuple(heat_loads),
        keep_in=keep_in,
        keep_out=keep_out,
        extra_boundaries=tuple(extra_boundaries),
    )
