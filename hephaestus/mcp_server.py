#mcp_server.py  Zero-dependency Model Context Protocol (MCP) STDIO server for HEPHAESTUS
# Lets AI coding agents generate specs, inspect meshes, verify CalculiX physics, optimise parts, and audit STLs.

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from hephaestus import __version__
from hephaestus import api
from hephaestus.core.spec import SpecError
from hephaestus.core.stl import MeshAuditError
from hephaestus.modules.structural.calculix import CalculiXError
from hephaestus.modules.structural.fea import SolverError
from hephaestus.modules.structural.gate import ValidationGateError
from hephaestus.modules.structural.simp import OptimizationError
from hephaestus.modules.structural.verify import PostVerifyError
from hephaestus.surrogate.infer import SurrogateError
from hephaestus.modules.thermal.fea import ThermalSolverError
from hephaestus.modules.thermal.gate import ThermalValidationGateError
from hephaestus.modules.thermal.simp import ThermalOptimizationError
from hephaestus.modules.thermal.verify import ThermalVerifyError
from hephaestus.modules.thermomechanical.gate import TMValidationGateError
from hephaestus.modules.thermomechanical.simp import TMOptimizationError
from hephaestus.modules.thermomechanical.verify import TMVerifyError

SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL = "2025-03-26"
WIN_RESERVED = {"con", "prn", "aux", "nul"} | {f"{p}{n}" for p in ("com", "lpt") for n in range(1, 10)}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "doctor",
        "description": (
            "Check HEPHAESTUS runtime health: OS, CPU cores, Python/SciPy/PyAMG versions, "
            "C99/OpenMP MGCG compiler status, and CalculiX (ccx) availability."
        ),
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "list_presets",
        "description": "List built-in mechanical, thermal, & coupled thermo-mechanical presets (cantilever, cantilever_am, bracket_multiload, l_bracket, mac_leg, heat_sink, hot_bracket) and material datasheet presets.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "create_spec",
        "description": (
            "Generate and validate a TOML engineering spec file from a built-in structural, thermal, or thermo-mechanical preset, "
            "with optional geometry, volume fraction, stress limit, safety factor, power/smoothing, or 45-deg AM overhang overrides."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "Preset name (e.g. 'cantilever', 'cantilever_am', 'bracket_multiload', 'l_bracket', 'mac_leg', 'heat_sink', 'hot_bracket')"},
                "out_path": {"type": "string", "description": "Destination .toml path to write"},
                "material": {"type": "string", "description": "Material preset name (default: 'Al6061-T6'; e.g. 'Cu110', 'Ti6Al4V')"},
                "overrides": {
                    "type": "object",
                    "description": "Optional overrides such as length_mm, height_mm, width_mm, voxel_mm, volume_fraction, max_stress_mpa, target_safety_factor, power_w, thermal_weight, smooth_iters, am_overhang_axis, symmetry",
                },
            },
            "required": ["preset", "out_path"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "inspect_spec",
        "description": "Instant preflight check on a TOML spec: physics, grid size, voxel/DOF counts, auto-selected solver, passive solid/void percentages (including CAD STL envelopes), and RAM estimate.",
        "inputSchema": {
            "type": "object",
            "properties": {"spec_path": {"type": "string", "description": "Path to .toml spec file"}},
            "required": ["spec_path"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "validate_physics",
        "description": "Run the HEPHAESTUS C3D8 structural or DC3D8 thermal FEA solver against CalculiX (ccx) and Euler-Bernoulli / 1D Fourier theory before optimising.",
        "inputSchema": {
            "type": "object",
            "properties": {"spec_path": {"type": "string", "description": "Path to .toml spec file"}},
            "required": ["spec_path"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "optimize_part",
        "description": (
            "Run full structural or thermal generative topology optimisation from a TOML spec: optional pre-gate, SIMP (OC/MMA/RSI), "
            "post-opt solid-only CalculiX verification, optional Taubin surface smoothing, and audited watertight binary STL export."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {"type": "string", "description": "Path to .toml spec file"},
                "skip_gate": {"type": "boolean", "description": "Skip pre-opt solid-block CalculiX gate (default: false; set true for cutout/12k specs)"},
                "skip_verify": {"type": "boolean", "description": "Skip post-opt solid-only CalculiX verify (default: false)"},
                "coarse_to_fine": {"type": "boolean", "description": "Run fast 2x coarse solve -> upsample -> fine polish (default: false)"},
                "polish_iters": {"type": "integer", "description": "Fine-grid polish iterations when coarse_to_fine is true (default: 15)"},
                "surrogate_model": {"type": "string", "description": "Optional path to .onnx surrogate model (or 'auto') for coarse_to_fine"},
            },
            "required": ["spec_path"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "audit_stl",
        "description": "Independently audit any binary STL file for open boundary edges, non-manifold edges, flipped winding, bounding box, and volume.",
        "inputSchema": {
            "type": "object",
            "properties": {"stl_path": {"type": "string", "description": "Path to binary .stl file"}},
            "required": ["stl_path"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "run_sweep",
        "description": "Run a parallel (material x volume_fraction) Pareto trade study from a base TOML spec, flag non-dominated designs, and export STLs + sweep_summary.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {"type": "string", "description": "Base .toml spec path"},
                "volume_fractions": {"type": "array", "items": {"type": "number"}, "description": "List of volume fractions to sweep (e.g. [0.25, 0.35, 0.45])"},
                "materials": {"type": "array", "items": {"type": "string"}, "description": "List of material preset names (e.g. ['Al6061-T6', 'Ti6Al4V'])"},
                "out_dir": {"type": "string", "description": "Output directory for variant STLs and sweep_summary.json"},
                "workers": {"type": "integer", "description": "Parallel worker processes"},
            },
            "required": ["spec_path"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
]


def _check_safe_path(raw: object, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a non-empty path string")
    p = raw.strip()
    stem = Path(p).stem.lower()
    if stem in WIN_RESERVED:
        raise ValueError(f"refusing reserved device name in {label}: {p!r}")
    return p


def _tool_result(payload: Any, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        if name == "doctor":
            return _tool_result(api.doctor())
        if name == "list_presets":
            return _tool_result(api.list_presets())
        if name == "create_spec":
            preset = str(args.get("preset", "")).strip()
            out_path = _check_safe_path(args.get("out_path"), "out_path")
            material = str(args.get("material", "Al6061-T6")).strip() or "Al6061-T6"
            overrides = args.get("overrides")
            if overrides is not None and not isinstance(overrides, dict):
                raise ValueError("overrides must be an object")
            written = api.init_spec(preset, out_path, material=material, overrides=overrides)
            return _tool_result({"created": str(written), "inspect": api.inspect_spec(written)})
        if name == "inspect_spec":
            spec_path = _check_safe_path(args.get("spec_path"), "spec_path")
            return _tool_result(api.inspect_spec(spec_path))
        if name == "validate_physics":
            spec_path = _check_safe_path(args.get("spec_path"), "spec_path")
            return _tool_result(api.validate_spec(spec_path))
        if name == "optimize_part":
            spec_path = _check_safe_path(args.get("spec_path"), "spec_path")
            skip_gate = bool(args.get("skip_gate", False))
            skip_verify = bool(args.get("skip_verify", False))
            coarse_to_fine = bool(args.get("coarse_to_fine", False))
            polish_iters = int(args.get("polish_iters", 15))
            surrogate_model = args.get("surrogate_model")
            if surrogate_model is not None:
                surrogate_model = str(surrogate_model)
                if surrogate_model.strip().lower() not in ("", "auto"):
                    surrogate_model = str(_check_safe_path(surrogate_model, "surrogate_model"))
            return _tool_result(
                api.run_spec(
                    spec_path,
                    skip_gate=skip_gate,
                    skip_verify=skip_verify,
                    coarse_to_fine=coarse_to_fine,
                    polish_iters=polish_iters,
                    surrogate_model=surrogate_model,
                )
            )
        if name == "audit_stl":
            stl_path = _check_safe_path(args.get("stl_path"), "stl_path")
            return _tool_result(api.audit_stl(stl_path))
        if name == "run_sweep":
            spec_path = _check_safe_path(args.get("spec_path"), "spec_path")
            out_dir = _check_safe_path(args["out_dir"], "out_dir") if args.get("out_dir") else None
            vfs = [float(x) for x in args["volume_fractions"]] if args.get("volume_fractions") else None
            mats = [str(x) for x in args["materials"]] if args.get("materials") else None
            workers = int(args["workers"]) if args.get("workers") is not None else None
            return _tool_result(
                api.run_sweep(
                    spec_path,
                    volume_fractions=vfs,
                    materials=mats,
                    out_dir=out_dir,
                    workers=workers,
                )
            )
        return _tool_result(f"unknown tool: {name!r}", is_error=True)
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
        OSError,
    ) as exc:
        return _tool_result(f"error: {exc}", is_error=True)


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """process a single JSON-RPC 2.0 MCP message; returns None for notifications."""
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}

    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized" or (isinstance(method, str) and method.startswith("notifications/")):
        return None
    if req_id is None:
        return None

    if method == "initialize":
        client_ver = params.get("protocolVersion", DEFAULT_PROTOCOL)
        proto = client_ver if client_ver in SUPPORTED_PROTOCOLS else DEFAULT_PROTOCOL
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "hephaestus", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        if not isinstance(targs, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "arguments must be an object"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": _call_tool(str(tname), targs)}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def serve_stdio() -> int:
    """run blocking newline-delimited JSON-RPC 2.0 MCP loop on stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def print_mcp_config() -> None:
    """print copy-paste MCP client configuration snippets."""
    sib = Path(sys.executable).parent / ("hephaestus.exe" if os.name == "nt" else "hephaestus")
    exe = shutil.which("hephaestus") or (str(sib) if sib.is_file() else None)
    if exe:
        cmd = exe
        args = ["mcp"]
        q_exe = f'"{exe}"' if " " in exe else exe
        claude_line = f"claude mcp add hephaestus -- {q_exe} mcp"
    else:
        cmd = sys.executable
        args = ["-m", "hephaestus", "mcp"]
        q_py = f'"{sys.executable}"' if " " in sys.executable else sys.executable
        claude_line = f"claude mcp add hephaestus -- {q_py} -m hephaestus mcp"

    cfg = {"mcpServers": {"hephaestus": {"command": cmd, "args": args}}}
    print("# Claude Code (one command):")
    print(claude_line)
    print()
    print("# Cursor (.cursor/mcp.json) / Claude Desktop / VS Code:")
    print(json.dumps(cfg, indent=2))
