#cli.py  thin CLI wrapper around the hephaestus engine
# parses args, runs gated workflows, and prints TYTO-style aligned cards (or JSON for sweeps).

from __future__ import annotations

import argparse
from dataclasses import asdict
import sys
from typing import Sequence

from hephaestus import __version__
from hephaestus.core.card import emit_json, print_card
from hephaestus.core.spec import SpecError, load_spec
from hephaestus.modules.structural.calculix import CalculiXError
from hephaestus.modules.structural.fea import SolverError
from hephaestus.modules.structural.gate import GateReport, ValidationGateError, run_validation_gate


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
            ("vm   err", f"{report.vm_rel_err_pct:.4f}% rel / {report.vm_peak_norm_err_pct:.4f}% peak-norm ({report.interior_elem_count} interior elems, gate <= 5.0%)"),
            ("amg  gap", f"{report.amg_parity_err:.2e}  (gate <= 1e-4)"),
            ("beam eb", beam_str),
        ],
    )


def _cmd_validate(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    report = run_validation_gate(spec)
    if args.json:
        emit_json({"gate": asdict(report)})
    else:
        _print_gate_card(report, spec.name)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    gate_report = None
    if not args.skip_gate:
        gate_report = run_validation_gate(spec)
        if not args.json:
            _print_gate_card(gate_report, spec.name)

    raise NotImplementedError("SIMP topology optimisation + STL export drop in next (Phase 2/3)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hephaestus",
        description="HEPHAESTUS generative engineering engine",
    )
    parser.add_argument("--version", action="version", version=f"hephaestus {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="run CalculiX C3D8 + beam theory validation gate")
    p_val.add_argument("spec", help="path to TOML spec file")
    p_val.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="validate physics, run SIMP topopt, export watertight STL")
    p_run.add_argument("spec", help="path to TOML spec file")
    p_run.add_argument("--skip-gate", action="store_true", help="skip CalculiX gate (debug only)")
    p_run.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (SpecError, CalculiXError, SolverError, ValidationGateError, ValueError) as exc:
        print_card(
            tag="FAIL",
            title="hephaestus aborted",
            tldr=str(exc),
            fields=[("spec", getattr(args, "spec", "-"))],
        )
        return 1
