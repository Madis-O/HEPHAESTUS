# HEPHAESTUS

open-source generative engineering engine built from scratch in python (hot loops ported later when they actually bottleneck). aiming straight at LEAP 71's Noyron down the line, not strapped on top of PicoGK.

same ethic as [CVEngine](https://github.com/Madis-O/CVEngine): build it, torture test it, find where it snaps, fix right there, repeat. honest numbers against real tools (CalculiX, Fusion, Noyron), zero spin.

## v0.1 — cantilever beam end-to-end

nothing optimises until the physics solver proves itself against CalculiX (`C3D8`) and beam theory (`P*L^3 / (3*E*I)`). any miss fails loud.

```text
[PASS] physics gate (cantilever-v01)
tl;dr     C3D8 matches CalculiX within 0.0000% disp / 0.0000% vM; beam theory converges cleanly
heph tip  -0.082942 mm (0.124s)
ccx  tip  -0.082942 mm (0.289s)
disp err  0.0000%  (gate <= 2.0%)
vm   err  0.0000% rel / 0.0000% peak-norm (1000 interior elems, gate <= 5.0%)
amg  gap  9.14e-12  (gate <= 1e-4)
beam eb   20x2x2:10.67% -> 40x4x4:2.48% -> 60x6x6:0.79% -> 80x8x8:0.19%

[DONE] simp topopt (cantilever-v01)
tl;dr     35.0% material kept, greyness M_nd=0.83%, 225 iters in 27.23s
material  Al6061-T6
vol frac  35.00%
greyness  0.83%  (gate <= 5.0%)
filter r  6.00 mm
comp c    82.93 (full) -> 189.56 N*mm (2.29x)
tip disp  -0.189613 mm
peak vM   44.32 MPa  (SF 6.23x)
iters     225 (27.23s)

[DONE] stl export (cantilever-v01)
tl;dr    watertight binary STL (2840 tris, 0 leaks, 0.004% vol drift)
mesh     1388 verts / 2840 tris
leaks    boundary=0, non_manifold=0, flipped=0
iso tau  0.4414
volume   33598.82 mm^3 vs 33600.00 mm^3 voxel (0.004% drift)
out      out/cantilever.stl
```

*(measured on Apple M1 8GB, Al6061-T6 `120 x 40 x 20 mm` @ `4 mm` voxels, `1000 N` tip load, CalculiX `2.23`.)*

## layout

hard boundaries between layers — `core/` knows zero physics so thermal and fluids can drop into `modules/` later without ripping the guts out:

- `hephaestus/core/`: TOML spec parser (`tomllib`), `C3D8` voxel grid, TYTO cards + JSON hook, zero-padded Lewiner Marching Cubes + independent watertight/winding/volume auditor.
- `hephaestus/modules/structural/`: `C3D8` 2x2x2 Gauss element math, vectorized CSR + `spsolve`/AMG-PCG solver, CalculiX `.inp`/`.dat` oracle bridge, validation gate, KD-tree cone filter + `tanh` projection, ramped SIMP + OC.

## run it

needs Python 3.11+ and CalculiX (`ccx` — on macOS: `brew install costerwi/homebrew-calculix/calculix-ccx`):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .

.venv/bin/hephaestus validate specs/cantilever.toml   # physics gate only
.venv/bin/hephaestus run specs/cantilever.toml        # gate -> SIMP -> watertight STL
.venv/bin/hephaestus run specs/cantilever.toml --json # machine-readable output for sweeps
```

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
