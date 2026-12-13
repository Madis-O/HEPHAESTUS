# HEPHAESTUS

open-source generative engineering engine built from scratch in python (hot loops ported later when they actually bottleneck). aiming straight at LEAP 71's Noyron down the line, not strapped on top of PicoGK.

same ethic as [CVEngine](https://github.com/Madis-O/CVEngine): build it, torture test it, find where it snaps, fix right there, repeat. honest numbers against real tools (CalculiX, Fusion, Noyron), zero spin.

## benchmarks (Apple M1 8GB, CalculiX 2.23)

nothing optimises until the physics solver proves itself against CalculiX (`C3D8`) and Euler-Bernoulli beam theory (`20x2x2:10.67% -> 40x4x4:2.48% -> 60x6x6:0.79% -> 80x8x8:0.19%`). after SIMP finishes, HEPHAESTUS strips out all `1e-9` void elements and hands the raw solid skeleton straight back to CalculiX — so void glue can't fake stiffness.

| spec | mesh | pre-gate (disp / vM) | SIMP | greyness `M_nd` | stiffness/gram | solid-only `ccx` gap | STL leaks / drift |
|---|---|---|---|---|---|---|---|
| `cantilever.toml` | `30x10x5` (1.5k vox, 4mm) | `0.0000%` / `0.0000%` | 185 iters (22.39s) | `0.59%` | `1.25x` | `0.66%` (528 elems, 0.14s) | `0` / `0.003%` |
| `bracket_multiload.toml` | `20x15x5` (1.5k vox, 4mm, 2 opposing loads + bore) | `0.0000%` / `0.0000%` | 180 iters (36.03s) | `0.22%` | `0.94x` | `0.08%` (526 elems, 0.28s) | `0` / `0.004%` |
| `cantilever_2mm.toml` | `60x20x10` (12k vox, 2mm, 42k DOFs) | skipped (`12k` pre-gate) | 136 iters (156.65s) | `0.01%` | `1.47x` | `0.00%` (4,200 elems, 0.75s) | `0` / `0.000%` |

*(honest note on `bracket_multiload`: keeping `35%` mass around a `24 mm` keep-out bore under two opposing `+-800 N` shear + `400 N` pull cases scores `0.94x` stiffness/gram vs the full-with-hole block — multi-load + big bore eats geometry margin fast. solver scaling under `1e-9` SIMP contrast with `BSR(3x3)` + 6 rigid-body-mode SA-AMG: `1.5k` vox = `0.19s`, `12k` vox = `1.56s`, `49k` vox (`163k` DOFs) = `7.81s`.)*

## what's in

- **3D `C3D8` FEA solver:** vectorized CSR assembly, `splu` direct solver for small grids, `BSR(3x3)` + 6 rigid-body-mode elasticity AMG-PCG (`pyamg`) with preconditioner reuse so 8 GB RAM doesn't choke.
- **independent multi-load SIMP + OC:** solves `K u_k = f_k` per load case (opposing loads don't cancel out), KD-tree cone filter (`min_thickness_mm`), ramped `tanh` projection, 6-connected load-path audit.
- **keep-in / keep-out primitives:** `box` and `cylinder` zones in TOML (`[[keep_in]]`, `[[keep_out]]`).
- **two-stage CalculiX gates + watertight STL:** pre-opt `C3D8` gate, post-opt pure-solid `ccx` verification, zero-padded Lewiner Marching Cubes with volume bisection + edge/winding/drift audit.

## layout

hard boundaries between layers — `core/` knows zero physics so thermal and fluids can drop into `modules/` later without ripping the guts out:

- `hephaestus/core/`: TOML spec parser (`tomllib`), `C3D8` voxel grid + region masks, TYTO cards + JSON hook, watertight STL + auditor.
- `hephaestus/modules/structural/`: `C3D8` 2x2x2 Gauss element math, hybrid `splu` / `BSR3+RBM` AMG solver, CalculiX `.inp`/`.dat` oracle bridge, pre/post CalculiX gates, cone filter + `tanh` projection, multi-load SIMP + OC.

## run it

needs Python 3.11+ and CalculiX (`ccx` — on macOS: `brew install costerwi/homebrew-calculix/calculix-ccx`):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .

.venv/bin/hephaestus validate specs/cantilever.toml          # physics gate only
.venv/bin/hephaestus run specs/cantilever.toml               # gate -> SIMP -> solid ccx verify -> STL
.venv/bin/hephaestus run specs/bracket_multiload.toml        # multi-load + keep-out bore
.venv/bin/hephaestus run specs/cantilever_2mm.toml --skip-gate
.venv/bin/python benchmarks/run_bench.py                     # full torture benchmark
```

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
