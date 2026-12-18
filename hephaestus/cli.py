#cli.py  thin CLI wrapper around the hephaestus engine
# parses args, runs workflows, and prints pure-ASCII TYTO-style aligned cards (or JSON for sweeps).

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
import sys
from pathlib import Path
from typing import Sequence

from hephaestus import __version__, api
from hephaestus.core.card import emit_json, print_card
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import SpecError, load_spec
from hephaestus.core.stl import MeshAuditError, STLAudit, export_watertight_stl
from hephaestus.mcp_server import print_mcp_config, serve_stdio
from hephaestus.modules.structural.calculix import CalculiXError
from hephaestus.modules.structural.fea import SolverError
from hephaestus.modules.structural.gate import GateReport, ValidationGateError, run_validation_gate
from hephaestus.modules.structural.simp import OptimizationError, SimpResult, run_simp
from hephaestus.surrogate.coarse_to_fine import CoarseToFineReport, run_coarse_to_fine_simp
from hephaestus.surrogate.infer import SurrogateError
from hephaestus.modules.structural.verify import (
    PostVerifyError,
    PostVerifyReport,
    verify_optimized_with_calculix,
)
from hephaestus.modules.thermal.fea import ThermalSolverError
from hephaestus.modules.thermal.gate import (
    ThermalGateReport,
    ThermalValidationGateError,
    run_thermal_validation_gate,
)
from hephaestus.modules.thermal.simp import (
    ThermalOptimizationError,
    ThermalSimpResult,
    run_thermal_simp,
)
from hephaestus.modules.thermal.verify import (
    ThermalVerifyError,
    ThermalVerifyReport,
    verify_thermal_with_calculix,
)
from hephaestus.modules.thermomechanical.gate import (
    TMGateReport,
    TMValidationGateError,
    run_tm_validation_gate,
)
from hephaestus.modules.thermomechanical.simp import (
    TMOptimizationError,
    TMSimpResult,
    run_tm_simp,
)
from hephaestus.modules.thermomechanical.verify import (
    TMVerifyError,
    TMVerifyReport,
    verify_tm_with_calculix,
)

HELP_EXAMPLES = """examples (run with `heph` or `hephaestus`):
  heph doctor                                 check OS, C99/OpenMP MGCG, and CalculiX
  heph init cantilever -o specs/my_beam.toml  generate a starter spec from a preset
  heph inspect specs/cantilever.toml          instant preflight (DOFs, solver, RAM)
  heph validate specs/cantilever.toml         run CalculiX + analytical physics gate
  heph run specs/cantilever.toml              gate -> SIMP -> solid ccx verify -> STL
  heph sweep specs/cantilever.toml --vf 0.3,0.45 --materials Al6061-T6,Ti6Al4V
  heph audit out/cantilever.stl               verify binary STL has 0 leaks/bad winding
  heph mcp --print-config                     print Claude Code / Cursor MCP config
"""


def _print_gate_card(report: GateReport, spec_name: str) -> None:
    beam_str = " -> ".join(f"{mesh}:{err:.2f}%" for mesh, err in report.beam_errors_pct)
    print_card(
        tag="PASS",
        title=f"physics gate ({spec_name})",
        tldr=(
            f"C3D8 matches CalculiX within {report.disp_err_pct:.4f}% disp / "
            f"{report.vm_rel_err_pct:.4f}% vM; beam theory converges cleanly"
        ),
        fields=[
            ("heph tip", f"{report.heph_tip_disp_mm:.6f} mm ({report.heph_runtime_s:.3f}s)"),
            ("ccx  tip", f"{report.ccx_tip_disp_mm:.6f} mm ({report.ccx_runtime_s:.3f}s)"),
            ("disp err", f"{report.disp_err_pct:.4f}%  (gate <= 2.0%)"),
            (
                "vm   err",
                f"{report.vm_rel_err_pct:.4f}% rel / {report.vm_peak_norm_err_pct:.4f}% peak-norm "
                f"({report.interior_elem_count} interior elems, gate <= 5.0%)",
            ),
            ("amg  gap", f"{report.amg_parity_err:.2e}  (gate <= 1e-4)"),
            ("beam eb", beam_str),
        ],
    )


def _print_simp_card(res: SimpResult, spec_name: str, material_name: str) -> None:
    ratio = res.final_compliance / res.initial_compliance
    oh_str = (
        f", overhang_45={res.unsupported_overhangs} bad"
        if res.unsupported_overhangs is not None
        else ""
    )
    opt_str = res.optimizer_used
    if res.allowable_stress_mpa is not None:
        opt_str += f" (stress <= {res.allowable_stress_mpa:.1f} MPa)"
    fields = [
        ("material", material_name),
        ("solver", opt_str),
        ("vol frac", f"{res.volume_fraction * 100:.2f}%"),
        ("greyness", f"{res.greyness_mnd_pct:.2f}%  (gate <= 5.0%)"),
        ("filter r", f"{res.r_min_mm:.2f} mm"),
        ("comp c", f"{res.initial_compliance:.2f} (full) -> {res.final_compliance:.2f} N*mm ({ratio:.2f}x)"),
        ("eff/gram", f"{res.stiffness_efficiency:.2f}x vs solid block"),
        ("topo", f"components={res.n_components}, pruned_dust={res.pruned_dust_voxels}{oh_str}"),
        ("tip disp", f"{res.tip_disp_mm:.6f} mm"),
        (
            "peak vM",
            f"{res.max_solid_vm_mpa:.2f} MPa global / {res.interior_peak_vm_mpa:.2f} MPa interior  "
            f"(SF {res.safety_factor:.2f}x)",
        ),
    ]
    if res.reinforce_rounds > 0 and res.pre_reinforce_vm_mpa is not None:
        fields.append(
            (
                "reinforce",
                f"{res.reinforce_rounds} rounds (+{res.reinforce_voxels_added} add, "
                f"{res.reinforce_voxels_swapped} swap, {res.pre_reinforce_vm_mpa:.1f} -> {res.max_solid_vm_mpa:.1f} MPa)",
            )
        )
    fields.append(("iters", f"{res.total_iters} ({res.runtime_s:.2f}s)"))
    print_card(
        tag="DONE",
        title=f"simp topopt ({spec_name})",
        tldr=(
            f"{res.volume_fraction * 100:.1f}% material kept ({res.optimizer_used}), "
            f"greyness M_nd={res.greyness_mnd_pct:.2f}%, {res.total_iters} iters in {res.runtime_s:.2f}s"
        ),
        fields=fields,
    )


def _print_verify_card(ver: PostVerifyReport, spec_name: str) -> None:
    print_card(
        tag="PASS",
        title=f"solid-only verify ({spec_name})",
        tldr=(
            f"CalculiX on {ver.n_solid_elems} pure-solid C3D8 elems matches SIMP within "
            f"{ver.disp_gap_pct:.2f}% (zero void glue)"
        ),
        fields=[
            ("heph tip", f"{ver.heph_tip_disp_mm:.6f} mm (with 1e-9 voids)"),
            ("ccx  tip", f"{ver.ccx_tip_disp_mm:.6f} mm (pure solid, {ver.ccx_runtime_s:.2f}s)"),
            ("disp gap", f"{ver.disp_gap_pct:.2f}%  (gate <= 10.0%)"),
            ("ccx  vM", f"{ver.ccx_max_vm_mpa:.2f} MPa  (SF {ver.ccx_safety_factor:.2f}x)"),
        ],
    )


def _print_thermal_gate_card(report: ThermalGateReport, spec_name: str) -> None:
    print_card(
        tag="PASS",
        title=f"thermal gate ({spec_name})",
        tldr=(
            f"DC3D8 matches CalculiX within {report.max_temp_err_pct:.4f}% max dT / "
            f"{report.temp_rel_l2_err_pct:.4f}% L2; 1D Fourier exact"
        ),
        fields=[
            ("heph max", f"{report.heph_max_temp_c:.4f} C ({report.heph_runtime_s:.3f}s)"),
            ("ccx  max", f"{report.ccx_max_temp_c:.4f} C ({report.ccx_runtime_s:.3f}s)"),
            ("dT   err", f"{report.max_temp_err_pct:.4f}%  (gate <= 1.0%)"),
            ("L2   err", f"{report.temp_rel_l2_err_pct:.4f}%  (gate <= 1.0%)"),
            ("amg  gap", f"{report.amg_parity_err:.2e}  (gate <= 1e-5)"),
            ("fourier", f"{report.fourier_1d_err_pct:.2e}% 1D exact"),
        ],
    )


def _print_thermal_simp_card(res: ThermalSimpResult, spec_name: str, material_name: str) -> None:
    ratio = res.final_compliance / res.initial_compliance
    oh_str = (
        f", overhang_45={res.unsupported_overhangs} bad"
        if res.unsupported_overhangs is not None
        else ""
    )
    print_card(
        tag="DONE",
        title=f"thermal simp ({spec_name})",
        tldr=(
            f"{res.volume_fraction * 100:.1f}% material kept, T_max={res.final_max_temp_c:.2f} C "
            f"(R_th={res.thermal_resistance_k_per_w:.3f} K/W), {res.total_iters} iters in {res.runtime_s:.2f}s"
        ),
        fields=[
            ("material", material_name),
            ("vol frac", f"{res.volume_fraction * 100:.2f}%"),
            ("greyness", f"{res.greyness_mnd_pct:.2f}%  (gate <= 5.0%)"),
            ("filter r", f"{res.r_min_mm:.2f} mm"),
            ("comp c", f"{res.initial_compliance:.2f} -> {res.final_compliance:.2f} W*K ({ratio:.2f}x)"),
            ("cond/gram", f"{res.conductance_efficiency:.2f}x vs solid block"),
            ("temp", f"{res.initial_max_temp_c:.2f} C (full) -> {res.final_max_temp_c:.2f} C (sink {res.sink_temp_c:.1f} C)"),
            ("R_th", f"{res.thermal_resistance_k_per_w:.4f} K/W @ {res.total_power_w:.1f} W"),
            ("topo", f"components={res.n_components}, pruned_dust={res.pruned_dust_voxels}{oh_str}"),
            ("iters", f"{res.total_iters} ({res.runtime_s:.2f}s)"),
        ],
    )


def _print_thermal_verify_card(ver: ThermalVerifyReport, spec_name: str) -> None:
    print_card(
        tag="PASS",
        title=f"solid-only thermal verify ({spec_name})",
        tldr=(
            f"CalculiX DC3D8 on {ver.n_solid_elems} pure-solid elems matches SIMP within "
            f"{ver.delta_t_gap_pct:.2f}% (R_th={ver.thermal_resistance_k_per_w:.4f} K/W)"
        ),
        fields=[
            ("heph max", f"{ver.heph_max_temp_c:.4f} C (with k_min voids)"),
            ("ccx  max", f"{ver.ccx_max_temp_c:.4f} C (pure solid, {ver.ccx_runtime_s:.2f}s)"),
            ("dT   gap", f"{ver.delta_t_gap_pct:.2f}%  (gate <= 10.0%)"),
            ("R_th", f"{ver.thermal_resistance_k_per_w:.4f} K/W"),
        ],
    )


def _print_tm_gate_card(report: TMGateReport, spec_name: str) -> None:
    print_card(
        tag="PASS",
        title=f"thermomechanical gate ({spec_name})",
        tldr=(
            f"coupled DC3D8->C3D8 matches CalculiX within {report.disp_err_pct:.3f}% disp / "
            f"{report.vm_rel_err_pct:.3f}% vM / {report.max_temp_err_pct:.4f}% dT"
        ),
        fields=[
            ("patch test", f"free_exp={report.free_expansion_err_pct:.2e}%, clamp_sxx={report.clamped_stress_err_pct:.2e}%"),
            ("temp max", f"{report.heph_max_temp_c:.3f} C vs {report.ccx_max_temp_c:.3f} C ccx ({report.max_temp_err_pct:.4f}% err)"),
            ("disp err", f"{report.disp_err_pct:.4f}%  (gate <= 2.0%)"),
            ("vm   err", f"{report.vm_rel_err_pct:.4f}%  (gate <= 5.0%)"),
            ("runtime", f"{report.runtime_s:.2f}s"),
        ],
    )


def _print_tm_simp_card(res: TMSimpResult, spec_name: str, material_name: str) -> None:
    print_card(
        tag="DONE",
        title=f"thermomechanical simp ({spec_name})",
        tldr=(
            f"{res.volume_fraction * 100:.1f}% kept, T_max={res.final_max_temp_c:.2f} C, "
            f"SF {res.safety_factor:.2f}x ({res.total_iters} iters in {res.runtime_s:.2f}s)"
        ),
        fields=[
            ("material", material_name),
            ("vol frac", f"{res.volume_fraction * 100:.2f}%"),
            ("greyness", f"{res.greyness_mnd_pct:.2f}%  (gate <= 5.0%)"),
            ("struct c", f"{res.initial_struct_comp:.2f} -> {res.final_struct_comp:.2f} N*mm"),
            ("therm c", f"{res.initial_therm_comp:.2f} -> {res.final_therm_comp:.2f} W*K"),
            ("temp", f"{res.final_max_temp_c:.2f} C (sink {res.sink_temp_c:.1f} C, R_th={res.thermal_resistance_k_per_w:.3f} K/W)"),
            ("peak vM", f"{res.max_solid_vm_mpa:.2f} MPa global / {res.interior_peak_vm_mpa:.2f} MPa interior (SF {res.safety_factor:.2f}x)"),
            ("iters", f"{res.total_iters} ({res.runtime_s:.2f}s)"),
        ],
    )


def _print_tm_verify_card(ver: TMVerifyReport, spec_name: str) -> None:
    print_card(
        tag="PASS",
        title=f"solid-only thermomechanical verify ({spec_name})",
        tldr=f"CalculiX on {ver.n_solid_elems} pure-solid elems: temp_gap={ver.temp_gap_pct:.2f}%, disp_gap={ver.disp_gap_pct:.2f}%",
        fields=[
            ("temp max", f"{ver.heph_max_temp_c:.3f} C vs {ver.ccx_max_temp_c:.3f} C ccx ({ver.temp_gap_pct:.2f}% gap)"),
            ("tip disp", f"{ver.heph_tip_disp_mm:.5f} mm vs {ver.ccx_tip_disp_mm:.5f} mm ccx ({ver.disp_gap_pct:.2f}% gap)"),
            ("ccx  vM", f"{ver.ccx_max_vm_mpa:.2f} MPa  (SF {ver.ccx_safety_factor:.2f}x)"),
        ],
    )


def _print_stl_card(audit: STLAudit, spec_name: str) -> None:
    print_card(
        tag="DONE",
        title=f"stl export ({spec_name})",
        tldr=(
            f"watertight binary STL ({audit.n_faces} tris, "
            f"0 leaks, {audit.volume_drift_pct:.3f}% vol drift)"
        ),
        fields=[
            ("mesh", f"{audit.n_verts} verts / {audit.n_faces} tris"),
            ("leaks", f"boundary={audit.boundary_edges}, non_manifold={audit.non_manifold_edges}, flipped={audit.flipped_edges}"),
            ("iso tau", f"{audit.iso_level:.4f}"),
            ("volume", f"{audit.mesh_volume_mm3:.2f} mm^3 vs {audit.voxel_volume_mm3:.2f} mm^3 voxel ({audit.volume_drift_pct:.3f}% drift)"),
            ("out", str(audit.stl_path)),
        ],
    )


def _cmd_doctor(args: argparse.Namespace) -> int:
    info = api.doctor()
    if args.json:
        emit_json(info)
        return 0

    mg = info["mgcg"]
    ccx = info["calculix"]
    mg_str = (
        f"ready (openmp={mg['openmp_enabled']}, {mg['compiler']})"
        if mg["available"]
        else "fallback to pyamg (no C compiler found)"
    )
    ccx_str = f"{ccx['version']} ({ccx['path']})" if ccx["available"] else "missing (needed for validate/verify)"
    print_card(
        tag="INFO",
        title=f"hephaestus {info['version']} doctor",
        tldr=f"{info['os']} {info['machine']} ({info['cpus']} CPUs), Python {info['python']}",
        fields=[
            ("deps", f"numpy {info['deps']['numpy']} | scipy {info['deps']['scipy']} | pyamg {info['deps']['pyamg']} | skimage {info['deps']['scikit_image']}"),
            ("mgcg c99", mg_str),
            ("calculix", ccx_str),
        ],
    )
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    if args.list or not args.preset:
        data = api.list_presets()
        if args.json:
            emit_json(data)
            return 0
        print_card(
            tag="INFO",
            title="hephaestus presets & materials",
            tldr="use: hephaestus init <preset> -o specs/part.toml --material <name>",
            fields=[
                *[("preset", f"{k:18s} {v}") for k, v in data["presets"].items()],
                ("materials", ", ".join(data["materials"].keys())),
            ],
        )
        return 0

    out_path = Path(args.out) if args.out else Path(f"{args.preset}.toml")
    written = api.init_spec(args.preset, out_path, material=args.material)
    info = api.inspect_spec(written)
    if args.json:
        emit_json({"created": str(written), "inspect": info})
        return 0

    print_card(
        tag="DONE",
        title=f"created {written}",
        tldr=f"preset={args.preset}, material={args.material}, {info['grid']} ({info['n_elems']} elems)",
        fields=[
            ("next", f"hephaestus run {written}"),
            ("solver", f"{info['auto_solver']} (~{info['est_ram_mb']} MB RAM)"),
            ("out stl", info["stl_path"]),
        ],
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = api.inspect_spec(args.spec)
    if args.json:
        emit_json(info)
        return 0

    stress_str = f"{info['allowable_stress_mpa']:.1f} MPa" if info["allowable_stress_mpa"] else "none"
    sym_str = ", ".join(info["symmetry"]) if info["symmetry"] else "none"
    mat = info["material"]
    if info["physics"] == "thermal":
        mat_str = f"{mat['name']} (k={mat['k_w_per_m_k']} W/(m*K))"
        opt_str = f"oc / thermal_compliance (vf={info['volume_fraction']}, smooth={info['smooth_iters']})"
    else:
        mat_str = f"{mat['name']} (E={mat['E_mpa']} MPa, yield={mat['yield_mpa']} MPa)"
        opt_str = f"{info['optimizer']} / {info['objective']} (vf={info['volume_fraction']}, stress<={stress_str}, smooth={info['smooth_iters']})"
    print_card(
        tag="INFO",
        title=f"spec inspect ({info['name']}, {info['physics']})",
        tldr=f"{info['grid']} ({info['n_elems']} elems, {info['n_dofs']} DOFs) -> {info['auto_solver']} (~{info['est_ram_mb']} MB)",
        fields=[
            ("dims", f"{info['dimensions_mm'][0]} x {info['dimensions_mm'][1]} x {info['dimensions_mm'][2]} mm @ {info['voxel_mm']} mm"),
            ("material", mat_str),
            ("masks", f"passive_solid={info['passive_solid_pct']}%, passive_void={info['passive_void_pct']}%"),
            ("opt", opt_str),
            ("am / sym", f"overhang={info['am_overhang_axis'] or 'off'}, symmetry={sym_str}"),
            ("out stl", info["stl_path"]),
        ],
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    if spec.physics == "thermal":
        report = run_thermal_validation_gate(spec)
        if args.json:
            emit_json({"physics": "thermal", "gate": asdict(report)})
        else:
            _print_thermal_gate_card(report, spec.name)
    elif spec.physics == "thermomechanical":
        report = run_tm_validation_gate(spec)
        if args.json:
            emit_json({"physics": "thermomechanical", "gate": asdict(report)})
        else:
            _print_tm_gate_card(report, spec.name)
    else:
        report = run_validation_gate(spec)
        if args.json:
            emit_json({"physics": "structural", "gate": asdict(report)})
        else:
            _print_gate_card(report, spec.name)
    return 0


def _print_c2f_card(c2f: CoarseToFineReport, spec_name: str) -> None:
    path_str = c2f.surrogate_path or c2f.mode
    is_fallback = "fallback" in path_str.lower()
    tag = "WARN" if is_fallback else "INFO"
    print_card(
        tag=tag,
        title=f"coarse-to-fine ({spec_name})",
        tldr=(
            f"{c2f.coarse_grid} ({c2f.coarse_voxel_mm:g}mm, {c2f.coarse_iters} iters) -> "
            f"{c2f.mode} (path={path_str}) -> {c2f.fine_grid} ({c2f.fine_voxel_mm:g}mm, {c2f.polish_iters} polish) in {c2f.total_time_s:.2f}s"
        ),
        fields=[
            ("coarse", f"{c2f.coarse_grid} @ {c2f.coarse_voxel_mm:g}mm, {c2f.coarse_iters} iters, M_nd={c2f.coarse_greyness_mnd_pct:.2f}% ({c2f.coarse_time_s:.2f}s)"),
            ("upsample", f"{c2f.mode} [path={path_str}] ({c2f.upsample_time_s:.3f}s)"),
            ("polish", f"{c2f.fine_grid} @ {c2f.fine_voxel_mm:g}mm, {c2f.polish_iters} iters ({c2f.polish_time_s:.2f}s)"),
        ],
    )


def _cmd_profile(args: argparse.Namespace) -> int:
    if args.clear:
        gone = api.clear_profile()
        print("cpu profile removed, back to default threading" if gone else "no cpu profile to remove")
        return 0
    if args.show or args.pct is None:
        prof = api.show_profile()
        if prof is None:
            print("no cpu profile yet. opt in with: heph profile auto   (or: heph profile 70)")
            return 0 if args.show else 1
        if args.json:
            emit_json(prof)
            return 0
    else:
        mode = str(args.pct).strip().lower().rstrip("%")
        pct = None if mode == "auto" else float(mode)
        if not args.json:
            print("profiling cpu (timing one solve at a few thread counts, a few seconds)...", file=sys.stderr)
        prof = api.profile_cpu(pct)
        if args.json:
            emit_json(prof)
            return 0
    timings = "  ".join(f"{t}t={s:.2f}s" for t, s in prof["solve_s_by_threads"].items())
    print_card(
        tag="DONE",
        title="cpu profile",
        tldr=f"{prof['total_threads']} of {prof['logical_cpus']} threads ({prof['cpu_pct']:g}%), max {prof['per_job_max']} per part",
        fields=[
            ("timings", timings),
            ("applies to", "heph run (no --threads) and heph batch (no --max-total-threads/--threads-per-worker)"),
            ("file", prof["path"]),
        ],
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.threads is None:
        prof_t = api.profile_run_threads()
        if prof_t is not None:
            args.threads = prof_t
            print(f"[profile] using {prof_t} threads from cpu profile (override with --threads)", file=sys.stderr)
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError(f"--threads must be >= 1, got {args.threads}")
        t_str = str(args.threads)
        os.environ["OMP_NUM_THREADS"] = t_str
        os.environ["MKL_NUM_THREADS"] = t_str
        os.environ["OPENBLAS_NUM_THREADS"] = t_str

    if args.gpu and args.surrogate_model is None:
        raise SurrogateError(
            "--gpu requires --surrogate-model; GPU FEA solver is not implemented"
        )

    spec = load_spec(args.spec)
    ds = spec.design_space
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    c2f_report: CoarseToFineReport | None = None

    if args.coarse_to_fine or args.surrogate_model is not None:
        gate_report = None if args.skip_gate else run_validation_gate(spec)
        if gate_report is not None and not args.json:
            _print_gate_card(gate_report, spec.name)
        simp_res, c2f_report = run_coarse_to_fine_simp(
            spec,
            polish_iters=args.polish_iters,
            coarse_iters=args.coarse_iters,
            surrogate_model=args.surrogate_model,
            surrogate_provider="cuda" if args.gpu else "cpu",
            surrogate_threads=args.threads,
        )
        ver_report = None if args.skip_verify else verify_optimized_with_calculix(spec, grid, simp_res)
    elif spec.physics == "thermal":
        gate_report = None if args.skip_gate else run_thermal_validation_gate(spec)
        if gate_report is not None and not args.json:
            _print_thermal_gate_card(gate_report, spec.name)
        simp_res = run_thermal_simp(spec)
        ver_report = None if args.skip_verify else verify_thermal_with_calculix(spec, grid, simp_res)
    elif spec.physics == "thermomechanical":
        gate_report = None if args.skip_gate else run_tm_validation_gate(spec)
        if gate_report is not None and not args.json:
            _print_tm_gate_card(gate_report, spec.name)
        simp_res = run_tm_simp(spec)
        ver_report = None if args.skip_verify else verify_tm_with_calculix(spec, grid, simp_res)
    else:
        gate_report = None if args.skip_gate else run_validation_gate(spec)
        if gate_report is not None and not args.json:
            _print_gate_card(gate_report, spec.name)
        simp_res = run_simp(spec)
        ver_report = None if args.skip_verify else verify_optimized_with_calculix(spec, grid, simp_res)

    stl_audit = export_watertight_stl(
        rho_phys=simp_res.rho_phys,
        grid=grid,
        stl_path=spec.export.stl_path,
        max_volume_drift_pct=spec.export.max_volume_drift_pct,
        smooth_iters=spec.export.smooth_iters,
        upsample=spec.export.upsample,
    )

    if args.json:
        stl_dict = asdict(stl_audit)
        stl_dict["stl_path"] = str(stl_audit.stl_path)
        payload = {
            "physics": spec.physics,
            "gate": None if gate_report is None else asdict(gate_report),
            "simp": {k: v for k, v in asdict(simp_res).items() if k not in ("rho_phys", "elem_ce")},
            "verify": None if ver_report is None else asdict(ver_report),
            "stl": stl_dict,
        }
        if c2f_report is not None:
            payload["coarse_to_fine"] = asdict(c2f_report)
        emit_json(payload)
    else:
        if c2f_report is not None:
            _print_c2f_card(c2f_report, spec.name)
        if spec.physics == "thermal":
            _print_thermal_simp_card(simp_res, spec.name, spec.material.name)
            if ver_report is not None:
                _print_thermal_verify_card(ver_report, spec.name)
        elif spec.physics == "thermomechanical":
            _print_tm_simp_card(simp_res, spec.name, spec.material.name)
            if ver_report is not None:
                _print_tm_verify_card(ver_report, spec.name)
        else:
            _print_simp_card(simp_res, spec.name, spec.material.name)
            if ver_report is not None:
                _print_verify_card(ver_report, spec.name)
        _print_stl_card(stl_audit, spec.name)
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    vfs = [float(x.strip()) for x in args.vf.split(",") if x.strip()] if args.vf else None
    mats = [x.strip() for x in args.materials.split(",") if x.strip()] if args.materials else None
    res = api.run_sweep(
        args.spec,
        volume_fractions=vfs,
        materials=mats,
        out_dir=args.out_dir,
        workers=args.workers,
        skip_gate=not args.with_gate,
        skip_verify=not args.with_verify,
        resume=args.resume,
    )
    if args.json:
        emit_json(res)
        return 0

    fields = []
    for v in res["variants"]:
        star = "*PARETO*" if v["pareto"] else "        "
        fields.append(
            (
                f"{v['material']:9s}",
                f"vf={v['volume_fraction']:.2f}  mass={v['mass_g']:7.2f}g  "
                f"{v['metric_name']}={v['metric_value']:8.3f}  {star}  {v['stl_path']}",
            )
        )
    fields.append(("summary", res["summary_path"]))
    print_card(
        tag="DONE",
        title=f"pareto sweep ({res['spec']}, {res['physics']})",
        tldr=f"{res['n_variants']} variants ({res['n_pareto']} Pareto optimal) in {res['wall_time_s']:.2f}s ({res['workers']} workers)",
        fields=fields,
    )
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    res = api.run_batch(
        spec_paths=args.specs,
        workers=args.workers,
        threads_per_worker=args.threads_per_worker,
        max_total_threads=args.max_total_threads,
        coarse_to_fine=args.coarse_to_fine,
        polish_iters=args.polish_iters,
        coarse_iters=args.coarse_iters,
        surrogate_model=args.surrogate_model,
        gpu_workers=args.gpu_workers,
        skip_gate=not args.with_gate,
        skip_verify=not args.with_verify,
        resume=args.resume,
    )
    if args.json:
        emit_json(res)
        return 0

    fields = []
    for r in res["runs"]:
        mode_tag = "cached(resumed)" if r.get("resumed") else f"{r['provider']}@{r['threads']}t"
        fields.append(
            (
                Path(r["spec_path"]).stem,
                f"{mode_tag}  {r['wall_time_s']:.1f}s  "
                f"c={r['result']['simp']['final_compliance']:.2f}  SF={r['result']['simp']['safety_factor']:.2f}x  "
                f"{r['result']['stl']['stl_path']}",
            )
        )
    print_card(
        tag="DONE",
        title=f"parallel batch ({res['n_specs']} parts)",
        tldr=f"{res['total_wall_s']:.1f}s wall vs {res['sum_worker_s']:.1f}s sum ({res['speedup']:.2f}x, {res['workers']}w x {res['threads_per_worker']}t)",
        fields=fields,
    )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    res = api.audit_stl(args.stl)
    if args.json:
        emit_json(res)
        return 0 if res["watertight"] else 1

    tag = "PASS" if res["watertight"] else "FAIL"
    status = "watertight manifold STL" if res["watertight"] else "NOT watertight (leaks or bad winding)"
    print_card(
        tag=tag,
        title=f"stl audit ({res['stl_path']})",
        tldr=f"{status} ({res['n_faces']} tris, {res['volume_mm3']:.2f} mm^3)",
        fields=[
            ("mesh", f"{res['n_verts']} verts / {res['n_faces']} tris (degen={res['degenerate_tris']})"),
            ("leaks", f"boundary={res['boundary_edges']}, non_manifold={res['non_manifold_edges']}, flipped={res['flipped_edges']}"),
            ("bbox", f"{res['size_mm'][0]} x {res['size_mm'][1]} x {res['size_mm'][2]} mm"),
            ("volume", f"{res['volume_mm3']:.2f} mm^3"),
        ],
    )
    return 0 if res["watertight"] else 1


def _cmd_mcp(args: argparse.Namespace) -> int:
    if args.print_config:
        print_mcp_config()
        return 0
    return serve_stdio()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hephaestus",
        description="HEPHAESTUS open-source generative engineering engine (short alias: heph)",
        epilog=HELP_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"hephaestus {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="check OS, C99/OpenMP MGCG, and CalculiX readiness")
    p_doc.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_doc.set_defaults(func=_cmd_doctor)

    p_init = sub.add_parser("init", help="generate a validated TOML spec from a built-in preset")
    p_init.add_argument("preset", nargs="?", help="preset name (omit or --list to list presets)")
    p_init.add_argument("-o", "--out", help="destination .toml path (default: <preset>.toml)")
    p_init.add_argument("--material", default="Al6061-T6", help="material preset (default: Al6061-T6)")
    p_init.add_argument("--list", action="store_true", help="list available presets and materials")
    p_init.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_init.set_defaults(func=_cmd_init)

    p_ins = sub.add_parser("inspect", help="instant preflight check on a TOML spec")
    p_ins.add_argument("spec", help="path to TOML spec file")
    p_ins.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_ins.set_defaults(func=_cmd_inspect)

    p_val = sub.add_parser("validate", help="run CalculiX C3D8 + beam theory validation gate")
    p_val.add_argument("spec", help="path to TOML spec file")
    p_val.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="validate physics, run SIMP topopt, export watertight STL")
    p_run.add_argument("spec", help="path to TOML spec file")
    p_run.add_argument("--skip-gate", action="store_true", help="skip pre-opt CalculiX gate (debug only)")
    p_run.add_argument("--skip-verify", action="store_true", help="skip post-opt solid-only CalculiX check")
    p_run.add_argument("--coarse-to-fine", action="store_true", help="run fast 2x coarse solve -> upsample -> fine polish")
    p_run.add_argument("--polish-iters", type=int, default=15, help="fine-grid polish iterations for --coarse-to-fine (default: 15)")
    p_run.add_argument("--coarse-iters", type=int, default=None, help="coarse-stage max iters per stage for --coarse-to-fine (default: spec setting)")
    p_run.add_argument("--surrogate-model", default=None, help="path to .onnx surrogate model (or 'auto') for --coarse-to-fine")
    p_run.add_argument("--gpu", action="store_true", help="require GPU execution (CUDA) for ONNX surrogate; fails loud if unavailable")
    p_run.add_argument("--threads", type=int, default=None, help="CPU threads for solver and surrogate (sets OMP_NUM_THREADS)")
    p_run.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_run.set_defaults(func=_cmd_run)

    p_bat = sub.add_parser("batch", help="run multiple specs concurrently across partitioned CPU threads")
    p_bat.add_argument("specs", nargs="+", help="list of TOML spec paths")
    p_bat.add_argument("--workers", type=int, default=2, help="number of concurrent worker processes (default: 2)")
    p_bat.add_argument("--threads-per-worker", type=int, default=None, help="fixed OMP threads per worker (default: weighted longest-first split up to --max-total-threads)")
    p_bat.add_argument("--max-total-threads", type=int, default=None, help="total CPU thread cap across batch workers when --threads-per-worker is omitted (default: cpu profile if set, else 14)")
    p_bat.add_argument("--coarse-to-fine", action="store_true", help="run coarse-to-fine on each part")
    p_bat.add_argument("--polish-iters", type=int, default=15, help="fine polish iters when --coarse-to-fine is set")
    p_bat.add_argument("--coarse-iters", type=int, default=None, help="coarse-stage max iters per stage when --coarse-to-fine is set (default: spec setting)")
    p_bat.add_argument("--surrogate-model", default=None, help="path to .onnx surrogate model for each part")
    p_bat.add_argument("--gpu-workers", type=int, default=0, help="assign --gpu to first K parts and CPU to the rest (fails loud if CUDA unavailable)")
    p_bat.add_argument("--with-gate", action="store_true", help="run CalculiX pre-gate on every part")
    p_bat.add_argument("--with-verify", action="store_true", help="run CalculiX solid verify on every part")
    p_bat.add_argument("--resume", action="store_true", help="skip parts whose watertight STL and cached run JSON already exist")
    p_bat.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_bat.set_defaults(func=_cmd_batch)

    p_prof = sub.add_parser("profile", help="opt-in: measure this CPU and set how many threads heph may use")
    p_prof.add_argument("pct", nargs="?", help="'auto' (80%% of threads) or a percentage like 70")
    p_prof.add_argument("--show", action="store_true", help="print the saved profile")
    p_prof.add_argument("--clear", action="store_true", help="delete the profile (back to default threading)")
    p_prof.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_prof.set_defaults(func=_cmd_profile)

    p_swp = sub.add_parser("sweep", help="parallel Pareto trade study across materials & volume fractions")
    p_swp.add_argument("spec", help="base TOML spec path")
    p_swp.add_argument("--vf", help="comma-separated volume fractions (e.g. 0.25,0.35,0.45)")
    p_swp.add_argument("--materials", help="comma-separated materials (e.g. Al6061-T6,Ti6Al4V)")
    p_swp.add_argument("--out-dir", help="directory for variant specs, STLs, and sweep_summary.json")
    p_swp.add_argument("--workers", type=int, help="parallel worker processes")
    p_swp.add_argument("--with-gate", action="store_true", help="also run pre-gate on every variant")
    p_swp.add_argument("--with-verify", action="store_true", help="also run solid ccx verify on every variant")
    p_swp.add_argument("--resume", action="store_true", help="reuse completed watertight variants from existing sweep_summary.json")
    p_swp.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_swp.set_defaults(func=_cmd_sweep)

    p_aud = sub.add_parser("audit", help="audit any binary STL file for leaks and winding")
    p_aud.add_argument("stl", help="path to binary .stl file")
    p_aud.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_aud.set_defaults(func=_cmd_audit)

    p_mcp = sub.add_parser("mcp", help="run STDIO Model Context Protocol (MCP) server for AI agents")
    p_mcp.add_argument("--print-config", action="store_true", help="print Claude Code / Cursor MCP config")
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        SpecError,
        CalculiXError,
        SolverError,
        ValidationGateError,
        OptimizationError,
        PostVerifyError,
        ThermalSolverError,
        ThermalValidationGateError,
        ThermalOptimizationError,
        ThermalVerifyError,
        TMValidationGateError,
        TMOptimizationError,
        TMVerifyError,
        SurrogateError,
        MeshAuditError,
        ValueError,
    ) as exc:
        print_card(
            tag="FAIL",
            title="hephaestus aborted",
            tldr=str(exc),
            fields=[("spec", getattr(args, "spec", getattr(args, "stl", "-")))],
        )
        return 1
