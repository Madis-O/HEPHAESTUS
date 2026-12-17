# HEPHAESTUS

[![CI](https://github.com/Madis-O/HEPHAESTUS/actions/workflows/ci.yml/badge.svg)](https://github.com/Madis-O/HEPHAESTUS/actions/workflows/ci.yml)

My own open-source generative engineering engine, built from scratch in Python and C99/OpenMP. Currently aiming to compete with Generative engines like PicoGK and Noyron. Not to mention AutoDesks own generative engine. Also doubles as the part generator for [M.C.F.D.](https://github.com/Madis-O/M.C.F.D.) (my robot dog project). Still a work in progress so bear with me !!

Same deal as [CVEngine](https://github.com/Madis-O/CVEngine): build it, break it, fix it, and check the numbers against real tools. Everything gets verified straight against CalculiX before and after optimizing so the solver can't cheat or fake stiffness. Started this on an 8 GB M1 Air which forced me to actually optimize the solver instead of throwing cloud GPUs at shitty math. 

## What it does

You hand it a small `.toml` spec describing the part envelope (a box or an existing CAD `.stl`), the material, where it's bolted down, and what loads or heat hit it. HEPHAESTUS carves out everything that isn't carrying load and spits out a watertight, print-ready binary `.stl`

- Structural topology optimization (stiffness, min-stress, and min-mass with automatic reinforcement rounds)
- Steady-state thermal (heat sinks) and coupled thermo-mechanical (parts that expand under heat)
- 45 deg self-supporting overhang filter for 3D printing plus optional mesh smoothing
- Custom C99/OpenMP matrix-free multigrid solver so it actually runs fast on normal CPUs without eating all your RAM
- Optional coarse-to-fine mode with an ONNX surrogate model to speed up fine 2 mm meshes
- Independent CalculiX check on the final solid-only skeleton (all void voxels stripped out) plus a watertight STL audit
- Multi-part batch runner, material/mass Pareto sweeps, and a built-in MCP server like I did with [CVEngine](https://github.com/Madis-O/CVEngine)

Still single-material per part for now, and no fluids module yet or that fancy shit.

## Does the math actually hold up?

Before anything optimizes, HEPHAESTUS checks its own FEA solver straight against CalculiX (`C3D8` / `DC3D8`) and analytical beam/Fourier theory. If it drifts, it fails loud instead of silently handing you garbage.

After optimization finishes, it strips out every void voxel and sends the bare solid skeleton back through CalculiX. If the voids were faking stiffness, it shows up right there.

| Part / Spec | What it tests | Solid CalculiX gap | Result |
|---|---|---|---|
| `cantilever_2mm.toml` | 2 mm structural (12k vox, 42k DOFs) | `0.00%` disp | `1.47x` stiffness/gram, watertight |
| `l_bracket_stress.toml` | Sharp 90 deg corner (`min_stress`) | `0.92%` | `-15.6%` peak stress vs standard OC |
| `heat_sink_3d.toml` | `Cu110` thermal + 45 deg AM print | `0.26%` | `1.48x` conductance, 0 bad overhangs |
| `hot_bracket_tm.toml` | `Ti6Al4V` coupled thermal + mechanical | `0.48%` disp / `0.07%` dT | `SF 4.43x` |
| `mac_thigh` / `shin` / `abad` / `body` | 2 mm M.C.F.D. robot dog parts (17 load cases) | `<= 0.0002%` disp / `<= 0.0001%` stress | All 4 watertight |

On the solver side, the C99/OpenMP geometric multigrid solver runs matrix-free (zero giant global stiffness matrix sitting in RAM). A 96k-voxel / 312k-DOF mesh solves in ~3s under 750 MB RAM on an 8 GB M1 Air, and scales across desktop/laptop CPU cores on macOS, Linux, and Windows.

## Platforms

- **macOS** (Apple Silicon & Intel): C99 + OpenMP (`libomp` via Homebrew), CalculiX via Homebrew. Tested live + CI.
- **Linux**: C99 + OpenMP (`gcc` / `clang`), `calculix-ccx` via apt. Tested in CI.
- **Windows** (10 / 11): C99 + OpenMP (MSVC), or automatic `pyamg` fallback if no compiler is installed. Set `HEPHAESTUS_CCX` to `ccx.exe` for CalculiX checks. Tested live + CI.

## Install

Needs Python 3.11+. Uses its own isolated venv so it never messes with your system Python:

```bash
git clone https://github.com/Madis-O/HEPHAESTUS.git
cd HEPHAESTUS
python3 install.py        # Windows: python install.py
```

This sets up `~/.hephaestus`, compiles the C99 kernel if you have a compiler, and offers to add `heph` (and `hephaestus`) to your `PATH` (`--add-path` / `--no-path` to skip the prompt, `--uninstall` to wipe it).

Or if you'd rather just install it into your own venv:

```bash
pip install -e .
# optional: pip install -e ".[surrogate]" for the ONNX coarse-to-fine upsampler
```

CalculiX (`ccx`, needed for `validate` and post-opt solid checks):
- macOS: `brew install costerwi/homebrew-calculix/calculix-ccx` (and `brew install libomp` for OpenMP)
- Linux (Debian/Ubuntu): `sudo apt-get install -y calculix-ccx`
- Windows: grab `ccx.exe` (conda-forge or PrePoMax) and add it to `PATH` or set `HEPHAESTUS_CCX`

## Quick start

Use `heph` (short alias) or `hephaestus`, both do the exact same thing:

```bash
heph doctor                                 # check compiler, OpenMP, and CalculiX
heph init --list                            # list built-in presets & materials
heph init cantilever -o part.toml --material Ti6Al4V
heph inspect part.toml                      # quick dry-run (DOFs, solver, RAM)
heph run specs/cantilever.toml              # gate -> optimize -> solid ccx verify -> STL
heph run specs/cantilever_am.toml           # 45 deg self-supporting print + Z-sym
heph run specs/mac_shin.toml --coarse-to-fine --surrogate-model auto
heph batch specs/mac_thigh.toml specs/mac_shin.toml --workers 2 --coarse-to-fine
heph sweep specs/cantilever.toml --vf 0.35,0.45 --materials Al6061-T6,Ti6Al4V
heph audit out/cantilever.stl               # check STL for leaks / bad winding
```

## MCP server

Ships with a zero-dependency STDIO MCP server (`heph mcp`) if you want an AI tool or editor inspecting specs, running optimizations, and auditing STLs directly cus yk how it is with the current world of AI:

```bash
heph mcp --print-config
```

## Layout

Clean split between core and physics so new physics modules can drop in without tearing the whole thing apart:

- `hephaestus/core/`: spec loader, voxelizer (boxes + CAD STLs), cone/overhang filters, STL export + smoothing + audit, Pareto sweeps. Zero physics in here on purpose to keep shit clean.
- `hephaestus/modules/structural/`: `C3D8` elasticity, C99/OpenMP multigrid solver (`c3d8_kernel.c` + `mgcg.py`), stress/MMA/reinforcement, CalculiX bridge & gates.
- `hephaestus/modules/thermal/`: steady-state `DC3D8` heat conduction, Fourier + CalculiX gate, thermal topopt.
- `hephaestus/modules/thermomechanical/`: coupled thermal expansion (`DC3D8 -> C3D8`) + MMA adjoint topopt.
- `hephaestus/surrogate/`: optional 3D U-Net / ONNX coarse-to-fine upsampler.
- `hephaestus/api.py`, `cli.py`, `mcp_server.py`: unified Python API, CLI, and MCP server.

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
