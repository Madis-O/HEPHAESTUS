#sweep.py  parallel multi-point Pareto trade-study runner (Monolith sweep seam)
# sweeps (material x volume_fraction) grids via ProcessPoolExecutor, flags Pareto frontier, writes JSON.

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import time
import tomllib
from typing import Any

from hephaestus.core.spec import load_spec


def _toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        esc = v.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{esc}"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    raise TypeError(f"unsupported TOML sweep value type: {type(v)}")


def _dump_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    for k, v in data.items():
        if isinstance(v, dict):
            lines.append(f"[{k}]")
            for sk, sv in v.items():
                lines.append(f"{sk} = {_toml_val(sv)}")
            lines.append("")
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    lines.append(f"[[{k}]]")
                    for sk, sv in item.items():
                        lines.append(f"{sk} = {_toml_val(sv)}")
                    lines.append("")
    return "\n".join(lines)


def mark_pareto_frontier(
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
) -> list[bool]:
    """flag non-dominated rows minimizing both x_key (mass) and y_key (compliance / R_th)."""
    n = len(rows)
    flags = [True] * n
    for i in range(n):
        xi = float(rows[i][x_key])
        yi = float(rows[i][y_key])
        for j in range(n):
            if i == j:
                continue
            xj = float(rows[j][x_key])
            yj = float(rows[j][y_key])
            if xj <= xi and yj <= yi and (xj < xi or yj < yi):
                flags[i] = False
                break
    return flags


def _run_variant_worker(task: dict[str, Any]) -> dict[str, Any]:
    from hephaestus import api

    spec_p = Path(task["variant_toml"])
    out = api.run_spec(
        spec_p,
        skip_gate=bool(task["skip_gate"]),
        skip_verify=bool(task["skip_verify"]),
    )
    physics = out["physics"]
    simp = out["simp"]
    stl = out["stl"]
    vol_mm3 = float(stl["mesh_volume_mm3"])
    density = float(task["density_g_cm3"])
    mass_g = (vol_mm3 / 1000.0) * density

    if physics == "thermal":
        metric_name = "thermal_resistance_k_per_w"
        metric_val = float(simp["thermal_resistance_k_per_w"])
        perf_extra = {"max_temp_c": round(float(simp["final_max_temp_c"]), 3)}
    elif physics == "thermomechanical":
        metric_name = "final_struct_comp"
        metric_val = float(simp["final_struct_comp"])
        perf_extra = {
            "max_temp_c": round(float(simp["final_max_temp_c"]), 3),
            "thermal_resistance_k_per_w": round(float(simp["thermal_resistance_k_per_w"]), 4),
            "max_solid_vm_mpa": round(float(simp["max_solid_vm_mpa"]), 2),
            "safety_factor": round(float(simp["safety_factor"]), 2),
        }
    else:
        metric_name = "final_compliance"
        metric_val = float(simp["final_compliance"])
        perf_extra = {
            "max_solid_vm_mpa": round(float(simp["max_solid_vm_mpa"]), 2),
            "safety_factor": round(float(simp["safety_factor"]), 2),
        }

    return {
        "material": task["material"],
        "volume_fraction": float(simp["volume_fraction"]),
        "mass_g": round(mass_g, 3),
        "volume_mm3": round(vol_mm3, 2),
        "metric_name": metric_name,
        "metric_value": round(metric_val, 4),
        "greyness_mnd_pct": round(float(simp["greyness_mnd_pct"]), 2),
        "runtime_s": round(float(simp["runtime_s"]), 2),
        "stl_path": str(stl["stl_path"]),
        "watertight": stl["boundary_edges"] == 0 and stl["non_manifold_edges"] == 0 and stl["flipped_edges"] == 0,
        **perf_extra,
    }


def run_pareto_sweep(
    spec_path: str | Path,
    volume_fractions: list[float] | None = None,
    materials: list[str] | None = None,
    out_dir: str | Path | None = None,
    workers: int | None = None,
    skip_gate: bool = True,
    skip_verify: bool = True,
    resume: bool = False,
) -> dict[str, Any]:
    """run parallel (material x volume_fraction) sweep and return Pareto frontier trade study."""
    from hephaestus.api import MATERIALS

    t0 = time.perf_counter()
    base_spec = load_spec(spec_path)
    raw = tomllib.loads(base_spec.source_path.read_text(encoding="utf-8"))
    spec_dir = base_spec.source_path.parent

    # absolutize any relative STL paths before writing variant TOMLs into out_dir
    ds_raw = raw.get("design_space", {})
    if isinstance(ds_raw, dict) and isinstance(ds_raw.get("stl_envelope"), str):
        p_env = Path(ds_raw["stl_envelope"])
        if not p_env.is_absolute():
            ds_raw["stl_envelope"] = str((spec_dir / p_env).resolve())
    for sec in ("keep_in", "keep_out"):
        if isinstance(raw.get(sec), list):
            for item in raw[sec]:
                if isinstance(item, dict) and isinstance(item.get("stl_path"), str):
                    sp = Path(item["stl_path"])
                    if not sp.is_absolute():
                        item["stl_path"] = str((spec_dir / sp).resolve())

    vfs = volume_fractions if volume_fractions else [base_spec.optimize.volume_fraction]
    mats = materials if materials else [base_spec.material.name]

    out_root = Path(out_dir) if out_dir is not None else Path("out") / f"sweep_{base_spec.source_path.stem}"
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "sweep_summary.json"

    cached_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if resume and summary_path.is_file():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            for item in prev.get("variants", []):
                stl_p = Path(str(item.get("stl_path", "")))
                if item.get("watertight") is True and stl_p.is_file():
                    cached_by_key[(str(item["material"]), stl_p.name)] = dict(item)
        except Exception:
            cached_by_key.clear()

    tasks: list[dict[str, Any]] = []
    for mat_name in mats:
        for vf in vfs:
            vraw = tomllib.loads(_dump_toml(raw))
            if mat_name in MATERIALS:
                m = MATERIALS[mat_name]
                vraw["material"]["name"] = mat_name
                vraw["material"]["E_mpa"] = m["E_mpa"]
                vraw["material"]["nu"] = m["nu"]
                vraw["material"]["yield_mpa"] = m["yield_mpa"]
                if "k_w_per_m_k" in m:
                    vraw["material"]["k_w_per_m_k"] = m["k_w_per_m_k"]
                if "alpha_cte" in m:
                    vraw["material"]["alpha_cte"] = m["alpha_cte"]
                density = float(m.get("density_g_cm3", 2.70))
            elif mat_name == base_spec.material.name:
                density = 2.70
            else:
                raise ValueError(f"unknown material {mat_name!r} for sweep")

            vraw["optimize"]["volume_fraction"] = float(vf)
            if vraw["optimize"].get("objective") == "min_mass":
                vraw["optimize"]["objective"] = "min_compliance"
                vraw["optimize"].pop("max_stress_mpa", None)
                vraw["optimize"].pop("target_safety_factor", None)
                vraw["optimize"].pop("reinforce_max_rounds", None)

            tag = f"{mat_name.replace('/', '_')}_vf{int(round(vf * 100)):02d}"
            v_toml = out_root / f"{tag}.toml"
            v_stl = out_root / f"{tag}.stl"
            vraw["export"]["stl_path"] = str(v_toml.parent / v_stl.name)
            v_toml.write_text(_dump_toml(vraw), encoding="utf-8")
            # sanity check serialized variant before fanning out
            load_spec(v_toml)

            tasks.append(
                {
                    "variant_toml": str(v_toml),
                    "material": mat_name,
                    "stl_name": v_stl.name,
                    "density_g_cm3": density,
                    "skip_gate": skip_gate,
                    "skip_verify": skip_verify,
                }
            )

    rows_dict: dict[int, dict[str, Any]] = {}
    pending: list[tuple[int, dict[str, Any]]] = []
    resumed_count = 0
    for idx, t in enumerate(tasks):
        cached = cached_by_key.get((t["material"], t["stl_name"])) if resume else None
        if cached is not None:
            cached_row = dict(cached)
            cached_row["resumed"] = True
            rows_dict[idx] = cached_row
            resumed_count += 1
        else:
            pending.append((idx, t))

    def _write_checkpoint() -> None:
        ordered = [rows_dict[i] for i in sorted(rows_dict)]
        summary_path.write_text(
            json.dumps(
                {
                    "spec": base_spec.name,
                    "physics": base_spec.physics,
                    "n_variants": len(ordered),
                    "resumed_count": resumed_count,
                    "wall_time_s": round(time.perf_counter() - t0, 2),
                    "variants": ordered,
                    "summary_path": str(summary_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    n_workers = 1 if len(pending) <= 1 else (max(1, int(workers)) if workers is not None else min(len(pending), 4))
    if n_workers == 1:
        for idx, t in pending:
            row = _run_variant_worker(t)
            row["resumed"] = False
            rows_dict[idx] = row
            _write_checkpoint()
    elif pending:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            fut_to_idx = {pool.submit(_run_variant_worker, t): idx for idx, t in pending}
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                row = fut.result()
                row["resumed"] = False
                rows_dict[idx] = row
                _write_checkpoint()

    rows = [rows_dict[i] for i in range(len(tasks))]
    pareto_flags = mark_pareto_frontier(rows, "mass_g", "metric_value")
    for row, is_p in zip(rows, pareto_flags):
        row["pareto"] = is_p

    summary = {
        "spec": base_spec.name,
        "physics": base_spec.physics,
        "n_variants": len(rows),
        "n_pareto": int(sum(1 for f in pareto_flags if f)),
        "resumed_count": resumed_count,
        "workers": n_workers if pending else 0,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "variants": rows,
        "summary_path": str(summary_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
