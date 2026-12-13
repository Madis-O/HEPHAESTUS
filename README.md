# HEPHAESTUS

My own open-source generative engineering engine, built from scratch in Python + C99/OpenMP. Aiming straight at LEAP 71's Noyron down the line, not layered on top of PicoGK or somebody else's black box.

Same ethic as [CVEngine](https://github.com/Madis-O/CVEngine): build it, torture test it until it cracks, fix right there, rinse and repeat. Honest numbers against real tools (CalculiX, Fusion, Noyron), zero spin. Running on an 8 GB M1 Air forces me to actually optimize the solver instead of throwing cloud GPUs at sloppy math lol.

## Benchmarks (Apple M1 8 GB, CalculiX 2.23)

Nothing optimizes until the physics solver proves itself against CalculiX (`C3D8`) and Euler-Bernoulli beam theory (`20x2x2:10.67% -> 40x4x4:2.48% -> 60x6x6:0.79% -> 80x8x8:0.19%`). Any miss fails loud.

After SIMP finishes, HEPHAESTUS strips out every `1e-9` void voxel and sends the raw solid skeleton straight back to CalculiX. If the voids were faking stiffness, it blows up right there.

| Spec | Mesh | Pre-gate (disp / vM) | SIMP | Greyness `M_nd` | Stiffness/gram | Solid-only `ccx` gap | STL leaks / drift |
|---|---|---|---|---|---|---|---|
| `cantilever.toml` | `30x10x5` (1.5k vox, 4 mm) | `0.0000%` / `0.0000%` | 185 iters (22.37s) | `0.59%` | `1.25x` | `0.66%` (528 elems, 0.14s) | `0` / `0.003%` |
| `cantilever_am.toml` | `30x10x5` (45 deg AM `+y`, `z` sym) | `0.0000%` / `0.0000%` | 240 iters (31.90s) | `1.29%` | `1.44x` | `0.85%` (523 elems, 0.14s) | `0` / `0.071%` (`0` bad overhangs) |
| `bracket_multiload.toml` | `20x15x5` (2 opposing loads + bore) | `0.0000%` / `0.0000%` | 180 iters (36.09s) | `0.22%` | `0.94x` | `0.08%` (526 elems, 0.24s) | `0` / `0.004%` |
| `l_bracket_stress.toml` | `20x20x3` (1.2k vox, MMA stress) | skipped (cutout) | 268 iters (47.68s) | `0.24%` | `1.75x` | `0.18%` (420 elems, 0.13s, `126.76 MPa`) | `0` / `0.001%` |
| `mac_leg_link.toml` | `40x10x4` (1.6k vox, min-mass + 2 bores) | skipped (`min_mass`) | 280 iters (43.88s) | `4.70%` | `1.10x` (`49.9%` vol) | `1.02%` (798 elems, 0.30s, `SF 2.90x`) | `0` / `0.004%` |
| `cantilever_2mm.toml` | `60x20x10` (12k vox, 2 mm, 42k DOFs) | skipped (`12k` pre-gate) | 136 iters (58.73s) | `0.01%` | `1.47x` | `0.00%` (4,200 elems, 0.69s) | `0` / `0.000%` |

**C99/OpenMP MGCG single-solve scaling (`1e-9` SIMP shell contrast, zero global `K` in RAM):**

| Mesh | DOFs | Solve time | Solver | Peak RSS |
|---|---|---|---|---|
| `30x10x5` (1.5k vox) | 6,138 | 0.184s | `amg+bsr3` | 136 MB |
| `60x20x10` (12k vox) | 42,273 | 0.436s | `mgcg(c99+omp)` | 237 MB |
| `96x32x16` (49k vox) | 163,251 | 1.450s | `mgcg(c99+omp)` | 478 MB |
| `120x40x20` (96k vox) | 312,543 | 2.962s | `mgcg(c99+omp)` | 737 MB |

**Read this honestly:**
- Standard scalar AMG choked at `9.17s` per solve on 12k voxels under `1e-9` void contrast. Moving to `BSR(3x3)` + rigid-body modes dropped `12k` SIMP to `156.65s`, and porting the hot loops to matrix-free C99/OpenMP geometric multigrid (`MGCG`) cut it down to `58.73s`.
- On `l_bracket_stress.toml` (sharp 90 deg corner), stress-constrained `MMA` (`8`-Gauss-point P-norm + adjoint) cut CalculiX solid-only peak von Mises from `131.1 MPa` (`OC`) down to `126.76 MPa` at the same `35%` mass, while `95 MPa` wasn't physically reachable at `35%` on a 12 mm thick L-leg.
- On `mac_leg_link.toml`, `min_mass` shed half the block (`49.89%` mass) around two Z bearing bores under two independent stance/brake loads, landing at `SF 2.90x` (`95.26 MPa` in CalculiX) vs the `4.0x` target (`69 MPa`) once `tanh` sharpened to `beta=32`. Still a massive jump from blind compliance, and gives a clean target to tighten next.
- `bracket_multiload` scores `0.94x` stiffness/gram against its full-with-hole baseline because punching a 24 mm keep-out bore right through the middle AND loading it in two opposing directions leaves very little slack at 35% mass.
- Still linear elastic single-material atm, no `modules/thermal` or `modules/fluids` yet.

<details>
<summary>Raw terminal output (mac_leg_link.toml + cantilever_2mm.toml, unedited)</summary>

```text
[DONE] simp topopt (mac-leg-link)
tl;dr     49.9% material kept (mma), greyness M_nd=4.70%, 280 iters in 43.88s
material  Al6061-T6
solver    mma (stress <= 69.0 MPa)
vol frac  49.89%
greyness  4.70%  (gate <= 5.0%)
filter r  6.00 mm
comp c    698.42 (full) -> 1275.36 N*mm (1.83x)
eff/gram  1.10x vs solid block
topo      components=1, pruned_dust=0
tip disp  -0.655798 mm
peak vM   91.71 MPa global / 91.71 MPa interior  (SF 3.01x)
iters     280 (43.88s)

[PASS] solid-only verify (mac-leg-link)
tl;dr     CalculiX on 798 pure-solid C3D8 elems matches SIMP within 1.02% (zero void glue)
heph tip  -0.655798 mm (with 1e-9 voids)
ccx  tip  -0.649163 mm (pure solid, 0.30s)
disp gap  1.02%  (gate <= 10.0%)
ccx  vM   95.26 MPa  (SF 2.90x)

[DONE] stl export (mac-leg-link)
tl;dr    watertight binary STL (3136 tris, 0 leaks, 0.004% vol drift)
mesh     1546 verts / 3136 tris
leaks    boundary=0, non_manifold=0, flipped=0
iso tau  0.4418
volume   51081.59 mm^3 vs 51083.58 mm^3 voxel (0.004% drift)
out      out/mac_leg_link.stl
```

</details>

## What's in rn

- **3D `C3D8` FEA + matrix-free `MGCG`:** vectorized CSR + `splu` (with iterative refinement) for small grids, `BSR(3x3)` + 6 rigid-body-mode AMG fallback, and an 8-color OpenMP C99 geometric multigrid solver (`c3d8_kernel.c`, auto-compiled via `ctypes`) that runs 312k DOFs in 737 MB RAM.
- **Svanberg `MMA` + 8-Gauss-point P-norm stress:** pure NumPy/SciPy convex separable dual solver supporting both `min_compliance` and `min_mass` under yield / safety-factor limits, with an adjoint checked to `1.28e-8` against finite differences.
- **Multi-load SIMP (no grey spaghetti):** solves `K u_k = f_k` independently per `[[loads]]` entry so opposing loads don't cancel out, KD-tree cone filter (`min_thickness_mm`), ramped `tanh` projection, 6-connected load-path + dust-pruning check.
- **45 deg AM overhang + symmetry + keep-in/out + partial BCs:** Langelaar-style 3D self-supporting print filter with exact adjoint (`0` unsupported overhang voxels), mirror symmetry axes, `box`/`cylinder` keep-in/out zones, and partial `box_min_mm..box_max_mm` clamp/load pads.
- **Fail-loud verification + watertight STL:** pre-opt `C3D8` CalculiX gate, post-opt solid-only `ccx` verification, zero-padded Lewiner Marching Cubes with volume bisection, and an independent pure-NumPy mesh auditor (0 boundary edges, 0 non-manifold edges, 0 flipped winding).
- **TYTO-style cards + `--json`:** clean aligned terminal output instead of wall-of-text solver spam, plus a JSON flag ready for Monolith sweeps and AI/MCP wrapping next ^^

## Layout

Hard boundaries between layers (`core/` knows zero physics so thermal and fluids can drop into `modules/` later without ripping the guts out):

- `hephaestus/core/`: `tomllib` spec loader, `C3D8` voxel grid + region masks, TYTO cards + JSON, watertight STL + auditor.
- `hephaestus/modules/structural/`: `C3D8` element math, `c3d8_kernel.c` + `mgcg.py` + `fea.py`, `stress.py` + `mma.py`, CalculiX `.inp`/`.dat` bridge, pre/post CalculiX gates, cone filter + `tanh` projection, Langelaar 45 deg AM overhang filter, multi-load SIMP + OC.

## Run it

Needs Python 3.11+, `clang`/`gcc` (auto-compiles the C99/OpenMP kernel; on macOS grab `libomp` via brew), and CalculiX (`ccx`, on macOS: `brew install costerwi/homebrew-calculix/calculix-ccx`):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .

.venv/bin/hephaestus validate specs/cantilever.toml               # physics gate only
.venv/bin/hephaestus run specs/cantilever.toml                    # gate -> SIMP -> solid ccx verify -> STL
.venv/bin/hephaestus run specs/cantilever_am.toml                 # 45 deg self-supporting AM print + Z-sym
.venv/bin/hephaestus run specs/bracket_multiload.toml             # opposing multi-load + keep-out bore
.venv/bin/hephaestus run specs/l_bracket_stress.toml --skip-gate  # stress-constrained MMA on sharp corner
.venv/bin/hephaestus run specs/mac_leg_link.toml --skip-gate      # min-mass under 2 loads + SF target
.venv/bin/hephaestus run specs/cantilever_2mm.toml --skip-gate    # 12k voxels via C99/OpenMP MGCG
.venv/bin/python benchmarks/run_bench.py                          # full benchmark suite
```

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
