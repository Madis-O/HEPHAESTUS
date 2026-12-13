# HEPHAESTUS

open-source generative engineering engine built from scratch in python + C99/OpenMP. aiming straight at LEAP 71's Noyron down the line, not strapped on top of PicoGK.

same ethic as [CVEngine](https://github.com/Madis-O/CVEngine): build it, torture test it, find where it snaps, fix right there, repeat. honest numbers against real tools (CalculiX, Fusion, Noyron), zero spin.

## benchmarks (Apple M1 8GB, CalculiX 2.23)

nothing optimises until the physics solver proves itself against CalculiX (`C3D8`) and Euler-Bernoulli beam theory (`20x2x2:10.67% -> 40x4x4:2.48% -> 60x6x6:0.79% -> 80x8x8:0.19%`). after SIMP finishes, HEPHAESTUS strips out all `1e-9` void elements and hands the raw solid skeleton straight back to CalculiX — so void glue can't fake stiffness.

| spec | mesh | pre-gate (disp / vM) | SIMP | greyness `M_nd` | stiffness/gram | solid-only `ccx` gap | STL leaks / drift |
|---|---|---|---|---|---|---|---|
| `cantilever.toml` | `30x10x5` (1.5k vox, 4mm) | `0.0000%` / `0.0000%` | 185 iters (22.37s) | `0.59%` | `1.25x` | `0.66%` (528 elems, 0.14s) | `0` / `0.003%` |
| `cantilever_am.toml` | `30x10x5` (1.5k vox, 45° AM `+y` + `z` sym) | `0.0000%` / `0.0000%` | 240 iters (31.90s) | `1.29%` | `1.44x` | `0.85%` (523 elems, 0.14s) | `0` / `0.071%` (`0` bad overhangs) |
| `bracket_multiload.toml` | `20x15x5` (1.5k vox, 2 opposing loads + bore) | `0.0000%` / `0.0000%` | 180 iters (36.09s) | `0.22%` | `0.94x` | `0.08%` (526 elems, 0.24s) | `0` / `0.004%` |
| `cantilever_2mm.toml` | `60x20x10` (12k vox, 2mm, 42k DOFs) | skipped (`12k` pre-gate) | 136 iters (58.73s) | `0.01%` | `1.47x` | `0.00%` (4,200 elems, 0.69s) | `0` / `0.000%` |

*(C99/OpenMP matrix-free geometric multigrid `MGCG` cut `12k` SIMP from `156.65s` in v0.2 down to **`58.73s`**, with zero global stiffness matrix in RAM. single-solve scaling under `1e-9` SIMP shell contrast: `1.5k` vox = `0.184s` (`136 MB`), `12k` vox = `0.436s` (`237 MB`), `49k` vox = `1.450s` (`478 MB`), `96k` vox / `312,543` DOFs = **`2.962s` (`737 MB` peak RSS)** on 8 GB RAM.)*

## what's in

- **matrix-free C99/OpenMP `MGCG` + hybrid `splu` / `BSR3+RBM` AMG:** 8-color OpenMP `C3D8` matvec, `3×3` block-Jacobi smoother, anisotropic geometric coarsening, and `ctypes` auto-compile into `_build/` (falls back cleanly to Python `BSR3+RBM` AMG if no compiler).
- **independent multi-load SIMP + OC:** solves `K u_k = f_k` per load case (opposing loads don't cancel out), KD-tree cone filter (`min_thickness_mm`), ramped `tanh` projection, 6-connected load-path audit.
- **AM 45° overhang + symmetry + keep-in/out:** Langelaar-style 3D 45° self-supporting overhang filter with exact reverse-mode adjoint + binary overhang auditor (`0` unsupported voxels), mirror symmetry axes, `box` and `cylinder` primitives.
- **two-stage CalculiX gates + watertight STL:** pre-opt `C3D8` gate, post-opt pure-solid `ccx` verification, zero-padded Lewiner Marching Cubes with volume bisection + edge/winding/drift audit.

## layout

hard boundaries between layers — `core/` knows zero physics so thermal and fluids can drop into `modules/` later without ripping the guts out:

- `hephaestus/core/`: TOML spec parser (`tomllib`), `C3D8` voxel grid + region masks, TYTO cards + JSON hook, watertight STL + auditor.
- `hephaestus/modules/structural/`: `C3D8` element math, `c3d8_kernel.c` + `mgcg.py` + `fea.py`, CalculiX `.inp`/`.dat` oracle bridge, pre/post CalculiX gates, cone filter + `tanh` projection, Langelaar 45° AM overhang filter, multi-load SIMP + OC.

## run it

needs Python 3.11+, `clang`/`gcc` (auto-compiles the C99/OpenMP kernel; optional `libomp` on macOS via Homebrew), and CalculiX (`ccx` — on macOS: `brew install costerwi/homebrew-calculix/calculix-ccx`):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .

.venv/bin/hephaestus validate specs/cantilever.toml          # physics gate only
.venv/bin/hephaestus run specs/cantilever.toml               # gate -> SIMP -> solid ccx verify -> STL
.venv/bin/hephaestus run specs/cantilever_am.toml            # 45-deg self-supporting AM print + Z-sym
.venv/bin/hephaestus run specs/bracket_multiload.toml        # multi-load + keep-out bore
.venv/bin/hephaestus run specs/cantilever_2mm.toml --skip-gate
.venv/bin/python benchmarks/run_bench.py                     # full torture benchmark
```

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
