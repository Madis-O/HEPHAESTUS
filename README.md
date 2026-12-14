# HEPHAESTUS

[![CI](https://github.com/Madis-O/HEPHAESTUS/actions/workflows/ci.yml/badge.svg)](https://github.com/Madis-O/HEPHAESTUS/actions/workflows/ci.yml)

My own open-source generative engineering engine, built from scratch in Python + C99/OpenMP. Aiming straight at LEAP 71's Noyron down the line, not layered on top of PicoGK or somebody else's black box.

Same ethic as [CVEngine](https://github.com/Madis-O/CVEngine): build it, torture test it until it cracks, fix right there, rinse and repeat. Honest numbers against real tools (CalculiX, Fusion, Noyron), zero spin. Running on an 8 GB M1 Air forces me to actually optimize the solver instead of throwing cloud GPUs at sloppy math lol.

## Platform Support

| Platform | Status | Notes |
|---|---|---|
| **macOS** (Apple Silicon + Intel) | **Tested live + CI** | C99 + OpenMP MGCG (`libomp`), CalculiX (`ccx` via brew), full unit + STL suite |
| **Linux** (Ubuntu CI / servers) | **Tested in CI** | C99 + OpenMP MGCG (`gcc`/`clang`), `calculix-ccx` via `apt`, live gate + STL run in CI |
| **Windows** (10 / 11) | **Tested in CI** | Isolated `install.py` + `Scripts\hephaestus.exe`, unit/API/MCP/CLI suite; falls back cleanly to `pyamg` if no C compiler, set `HEPHAESTUS_CCX` for `ccx.exe` |

## Benchmarks (Apple M1 8 GB, CalculiX 2.23)

Nothing optimizes until the physics solver proves itself against CalculiX (`C3D8`) and Euler-Bernoulli beam theory (`20x2x2:10.67% -> 40x4x4:2.48% -> 60x6x6:0.79% -> 80x8x8:0.19%`). Any miss fails loud.

After SIMP finishes, HEPHAESTUS strips out every `1e-9` void voxel and sends the raw solid skeleton straight back to CalculiX. If the voids were faking stiffness, it blows up right there.

| Spec | Mesh | Pre-gate (disp / vM) | SIMP | Greyness `M_nd` | Stiffness/gram | Solid-only `ccx` gap | STL leaks / drift |
|---|---|---|---|---|---|---|---|
| `cantilever.toml` | `30x10x5` (1.5k vox, 4 mm) | `0.0000%` / `0.0000%` | 185 iters (22.37s) | `0.59%` | `1.25x` | `0.66%` (528 elems, 0.14s) | `0` / `0.003%` |
| `cantilever_am.toml` | `30x10x5` (45 deg AM `+y`, `z` sym) | `0.0000%` / `0.0000%` | 240 iters (33.81s) | `0.68%` | `1.45x` | `1.13%` (526 elems, 0.14s) | `0` / `0.004%` (`0` bad overhangs) |
| `bracket_multiload.toml` | `20x15x5` (2 opposing loads + bore) | `0.0000%` / `0.0000%` | 180 iters (36.09s) | `0.22%` | `0.94x` | `0.08%` (526 elems, 0.24s) | `0` / `0.004%` |
| `l_bracket_stress.toml` | `20x20x3` (1.2k vox, MMA `min_stress`) | skipped (cutout) | 270 iters (48.40s) | `0.43%` | `1.84x` | `0.92%` (420 elems, 0.21s, `110.74 MPa`) | `0` / `0.003%` |
| `mac_leg_link.toml` | `40x10x4` (1.6k vox, `min_mass` + RSI loop) | skipped (`min_mass`) | 279 iters + 15 RSI (43.41s) | `0.00%` | `1.18x` (`53.9%` vol) | `0.00%` (862 elems, 0.32s, `SF 4.42x`) | `0` / `0.001%` |
| `cantilever_2mm.toml` | `60x20x10` (12k vox, 2 mm, 42k DOFs) | skipped (`12k` pre-gate) | 136 iters (58.73s) | `0.01%` | `1.47x` | `0.00%` (4,200 elems, 0.69s) | `0` / `0.000%` |
| `heat_sink_3d.toml` | `16x6x6` (`Cu110`, 45 deg AM `+y`, X/Z sym, 8x smooth) | `0.0000%` dT / `0.0001%` L2 | 169 iters (2.22s) | `0.71%` | `1.48x` cond | `0.26%` (200 elems, 0.05s, `0.153 K/W`) | `0` / `0.001%` (`0` bad overhangs) |
| `hot_bracket_tm.toml` | `16x8x4` (`Ti6Al4V`, `DC3D8->C3D8` + CTE, 6x smooth) | `0.0000%` / `1.26%` (`0.00%` dT) | 134 iters MMA (4.78s) | `0.50%` | `SF 4.50x` (`677 C`) | `0.48%` disp / `0.07%` dT (204 elems, `SF 4.43x`) | `0` / `0.007%` |

**C99/OpenMP MGCG single-solve scaling (`1e-9` SIMP shell contrast, zero global `K` in RAM):**

| Mesh | DOFs | Solve time | Solver | Peak RSS |
|---|---|---|---|---|
| `30x10x5` (1.5k vox) | 6,138 | 0.184s | `amg+bsr3` | 136 MB |
| `60x20x10` (12k vox) | 42,273 | 0.436s | `mgcg(c99+omp)` | 237 MB |
| `96x32x16` (49k vox) | 163,251 | 1.450s | `mgcg(c99+omp)` | 478 MB |
| `120x40x20` (96k vox) | 312,543 | 2.962s | `mgcg(c99+omp)` | 737 MB |

**Read this honestly:**
- Standard scalar AMG choked at `9.17s` per solve on 12k voxels under `1e-9` void contrast. Moving to `BSR(3x3)` + rigid-body modes dropped `12k` SIMP to `156.65s`, and porting the hot loops to matrix-free C99/OpenMP geometric multigrid (`MGCG`) cut it down to `58.73s`.
- On `l_bracket_stress.toml` (sharp 90 deg corner), `objective = "min_stress"` (`MMA` + deterministic 1D dual bisection + 8-GP P-norm adjoint) cuts solid-only CalculiX peak von Mises from `131.14 MPa` (`OC`) down to **`110.74 MPa` (`-15.6%`)** at the same `35%` mass.
- On `mac_leg_link.toml`, `min_mass` + closed-loop solid-only FEA reinforcement (`reinforce.py`) strips void glue, solves the pure-solid skeleton, diffuses outer-fiber bending stress inward, and adds `+154` targeted symmetric voxels across 15 rounds: dropping solid CalculiX stress from `119.11 MPa` down to **`62.51 MPa` (`SF 4.42x` vs `4.0x` target, `0.00%` greyness, `0.00%` ccx disp gap)** at `53.9%` mass.
- `bracket_multiload` scores `0.94x` stiffness/gram against its full-with-hole baseline because punching a 24 mm keep-out bore right through the middle AND loading it in two opposing directions leaves very little slack at 35% mass.
- Multi-physics now covers linear elasticity (`C3D8`), steady-state heat conduction (`DC3D8`, 1D Fourier + CalculiX gated), coupled thermo-mechanical expansion (`DC3D8 -> C3D8` + exact thermal-elastic adjoint), binary/ASCII CAD STL envelopes & cutouts (`voxelize.py`), clamp-preserving Taubin smoothing (`export.smooth_iters`), and parallel `(material x volume_fraction)` Pareto sweeps (`hephaestus sweep`). Still single-material per design and no `modules/fluids` yet.

## Install

Needs Python 3.11+. Never touches your global Python install.

**Isolated installer (macOS, Linux, Windows):**
```bash
git clone https://github.com/Madis-O/HEPHAESTUS.git
cd HEPHAESTUS
python3 install.py        # Windows: python install.py
```
Creates an isolated venv in `~/.hephaestus`, compiles the C99 kernel if a compiler is present, and offers to add `hephaestus` to your user `PATH` (`--add-path` / `--no-path` to skip the prompt; `--uninstall` to clean up).

**Or inside your own venv:**
```bash
pip install -e .
```

CalculiX (`ccx`, needed for `validate` and post-opt solid verification):
- **macOS:** `brew install costerwi/homebrew-calculix/calculix-ccx` (and `brew install libomp` for OpenMP MGCG)
- **Linux (Debian/Ubuntu):** `sudo apt-get install -y calculix-ccx`
- **Windows:** install `ccx.exe` (conda-forge or PrePoMax) and add to `PATH` or set `HEPHAESTUS_CCX`

## Run it

```bash
hephaestus doctor                                 # check OS, C99/OpenMP MGCG, and CalculiX
hephaestus init --list                            # list built-in presets & materials
hephaestus init cantilever -o part.toml --material Ti6Al4V
hephaestus inspect part.toml                      # instant dry-run (DOFs, solver, RAM)
hephaestus validate specs/cantilever.toml         # physics gate only (CalculiX + beam theory)
hephaestus run specs/cantilever.toml              # gate -> SIMP -> solid ccx verify -> STL
hephaestus run specs/cantilever_am.toml           # 45 deg self-supporting AM print + Z-sym
hephaestus run specs/l_bracket_stress.toml --skip-gate
hephaestus run specs/heat_sink_3d.toml            # DC3D8 gate -> Cu110 AM tree -> ccx verify -> smoothed STL
hephaestus run specs/hot_bracket_tm.toml          # coupled DC3D8->C3D8 gate -> MMA -> solid ccx verify -> STL
hephaestus sweep specs/cantilever.toml --vf 0.35,0.45 --materials Al6061-T6,Ti6Al4V --workers 2
hephaestus audit out/cantilever.stl               # verify binary STL has 0 leaks/bad winding
```

## MCP Server (For AI Agents)

HEPHAESTUS ships a zero-dependency **Model Context Protocol (MCP)** STDIO server (`hephaestus mcp`) exposing `doctor`, `list_presets`, `create_spec`, `inspect_spec`, `validate_physics`, `optimize_part`, `audit_stl`, and `run_sweep`.

```bash
hephaestus mcp --print-config   # prints Claude Code one-liner + Cursor/VS Code JSON
```

## Layout

Hard boundaries between layers (`core/` knows zero physics so thermal and fluids can drop into `modules/` later without ripping the guts out):

- `hephaestus/core/`: `tomllib` spec loader, `C3D8`/`DC3D8` voxel grid + binary/ASCII STL ray-parity voxelizer (`voxelize.py`), shared cone filter + `tanh` + 45 deg AM overhang filter, parallel Pareto sweep runner (`sweep.py`), TYTO cards + JSON, watertight STL writer/reader + normal-locked Taubin smoother + auditor.
- `hephaestus/modules/structural/`: `C3D8` element math, `c3d8_kernel.c` + `mgcg.py` + `fea.py`, `stress.py` + `mma.py` + `reinforce.py`, CalculiX `.inp`/`.dat` bridge, pre/post CalculiX gates, multi-load SIMP + OC.
- `hephaestus/modules/thermal/`: `DC3D8` element math, steady-state thermal FEA + AMG (`fea.py`), CalculiX `DC3D8` `.inp`/`.dat` bridge, CalculiX + 1D Fourier validation gate (`gate.py`), thermal SIMP + solid verify (`simp.py`, `verify.py`).
- `hephaestus/modules/thermomechanical/`: consistent `M_th` CTE coupling + thermo-elastic stresses (`coupling.py`), sequential `DC3D8 -> C3D8` CalculiX `*EXPANSION` bridge, analytical + CalculiX gate (`gate.py`), coupled MMA adjoint SIMP + solid verify (`simp.py`, `verify.py`).
- `hephaestus/api.py` + `hephaestus/mcp_server.py` + `hephaestus/cli.py`: unified multi-physics API, zero-dep STDIO MCP server (8 tools including `run_sweep`), and CLI.

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
