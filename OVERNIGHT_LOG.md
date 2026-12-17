# Overnight Speed & Verification Log (`overnight-speed`)

Started from tag `pre-overnight` on branch `ML-Core` (`97524ab`).

## Executive Summary

- **Branch & Tag Safety:** All work stayed on branch `overnight-speed` branched from tag `pre-overnight` (`ML-Core` @ `97524ab`). `main` and `ML-Core` untouched; `CLAUDE.md`, `.claude/`, and compiled `_build/` artifacts never committed.
- **Keep-Awake & Machine Health:** Used `SetThreadExecutionState(0x80000003)` + `MCFD\train\blackout.pyw` daemon throughout; capped batch/runs at `<= 12` threads (`<= 14` limit). GPU temperature stayed **`38.3°C – 46.3°C`** (`< 80°C`) across all runs; free disk stayed **`100.9 GB`**.
- **What Changed (Kept Commits on `overnight-speed`):**
  1. `6d98d94` (**Task 1**): Added `SimpResult.iter_compliances` (`simp.py`), saved deterministic 4 mm `mac_shin` baseline (`tests/baselines/shin_4mm_baseline.json`), added `1e-6` regression test (`tests/test_v18_speed_baseline.py`), verified twice unchanged at `0.000e+00` error (`93.615s`, `93.639s`).
  2. `74a56c7` (**Task 2**): Moved MGCG level-1+ `_v_cycle_sparse` residual/smoothing out of Python/SciPy into OpenMP C kernels (`c3d8_bsr3_residual`, `c3d8_bsr3_smooth` in `c3d8_kernel.c`), fixed Windows MSVC `/Fo:` batch quoting & OpenMP 2.0 loop headers (`openmp_enabled=True`), kept legacy Python fallback under `HEPHAESTUS_MGCG_PY_SPARSE=1`.
  3. `fa9fce6` (**Task 3a**): Replaced outer-only MSVC OpenMP loops with flattened 2D loops `(ez, ey)/(cz, cy)/(fz, fy)`, fused 8-color `omp parallel` regions, and added `__restrict` in `c3d8_kernel.c`.
  4. `e460e4f` (**Task 3c**): Precomputed level-1 Galerkin COO->CSR sparsity map (`galerkin.build_level1_map()` + `np.bincount`) once per solver, cutting `prepare()` on 2 mm `mac_shin` by **`-21.9%`** (`239.8 ms -> 187.3 ms`).
  5. `3edd745` (**Telemetry**): Exposed `surrogate_path` on `CoarseToFineReport` (`coarse_to_fine.py`).
- **What Was Reverted (Task 3b):**
  - `MSVC /O2 /arch:AVX2 /openmp`: `4 mm = 39.120s`, `2 mm 5-load = 2.298s` (no speedup vs MSVC `/O2` `38.708s` -> reverted).
  - `LLVM clang -O3 -mavx2 -fno-fast-math -fopenmp`: `4 mm = 56.901s`, `2 mm 5-load = 2.892s` (`4.86` effective cores under `libomp.dll` vs MSVC `11.08` -> reverted).
- **Speedup Results (Zero Accuracy Drift — `max_iter_rel <= 1.36e-09` vs `1e-6` limit):**
  - **4 mm `mac_shin` baseline (`OMP=8`):** `93.654s` -> `43.933s` (Task 2) -> **`38.568s`** (Task 3c) = **`2.43x` faster** (`c = 11.670667`, `mass_simp = 282.56g`, `sf_int = 2.1571`).
  - **2 mm `mac_shin` c2f (`OMP=12`, ONNX):** `417.4s` -> `166.146s` (Task 2) -> **`149.375s`** (Task 3a) = **`2.79x` faster overall** (`coarse: 281.38s -> 91.013s` [**`3.09x`**], `polish: 134.61s -> 56.187s` [**`2.40x`**], `mgcg_solve_one: 387.76s -> 123.158s` [**`3.15x`**], `sub_vcycle_sparse_lvl1plus: 229.83s -> 40.853s` [**`5.63x`**], `avg_effective_cores: 2.21 -> 11.42 / 12`; `2 mm 5-load @ OMP=14` reached **`2.149s`** / `12.75` cores).
  - **Parallel 4-Part Batch (`4 workers x 3 threads = 12`):** **`714.469s`** (`11m 54s`) wall time vs **`1911.101s`** sequential sum (**`2.67x`** batch speedup).
- **Fleet Surrogate Verification & Rerender (Tasks 4 & 5):**
  - All 4 parts (`mac-body`, `mac-abad`, `mac-thigh`, `mac-shin`) confirmed **`surrogate_path = "onnx"`** directly (no fallback/bridging) and passed `audit_stl()` watertightness (`0` bad edges/tris). Rendered in `out/mac_full_fleet_overnight.png`.
- **Fewer Coarse & Polish Iterations (Task 6, `out/fewer_iters_study.json`, `OMP=12`):**
  - On **`mac_shin`**, cutting coarse `35 -> 12` and polish `15 -> 10` cuts wall time **`46%`** (`145.59s -> 79.06s`) while ONNX keeps `SF_int = 2.387x` (~matching full `35/15` Trilinear `2.396x`!) and better binary compliance than Trilinear at every cut (`421.2` vs `436.3` at `12/10`).
  - On **`mac_body`**, ONNX preserves `SF_int` much better under aggressive cuts (`1.708x` at `12/10`, `1.677x` at `10/8` vs Trilinear dropping to `1.606x` and `1.540x`), though at full `35/15` Trilinear still finishes ~`8%` faster (`215.9s` vs `234.8s`) with slightly lower raw compliance (`190.9` vs `218.8`).
- **Body `1.79x` Lateral Check (Task 7):** The **`3x` design factor is NOT in `mac_body` loads** (`F_Z = 500 N` ~1.35x leg peak and `M_Y = 60 Nm` 1x cap per hip). Lateral load is `[0, -200, 500] N + [40, 60, 0] Nm` on both `rear_hip_lateral` and `front_hip_lateral` simultaneously; clamp is `y_min` box `[160, 0, 15]..[440, 0, 25]`.
- **What's Left:** Merge `overnight-speed` into `ML-Core` once reviewed; optionally investigate `mgcg_prepare_galerkin_lu` remaining ~13% (`P^T K P` + `get_block_diag` + `splu`) or C-side CG inner loop if another CPU speed pass is ever wanted.

---

## Environment & Keep-Awake Setup
- Branch: `overnight-speed` (from `pre-overnight` @ `97524ab`)
- Keep-awake: `SetThreadExecutionState(0x80000003)` + `C:\Users\Madis\Project cunt\MCFD\train\blackout.pyw`
- Hardware cap: `workers * threads <= 14` (16-core host, RTX 5070 Ti Laptop GPU)

---

## Chronological Log

### Task 1 — Deterministic 4 mm `mac_shin` Baseline & Test
- Added `iter_compliances: tuple[float, ...]` telemetry to `SimpResult` in `hephaestus/modules/structural/simp.py`.
- Created `tests/baselines/shin_4mm_baseline.json` (`build_coarse_spec(mac_shin, 2)` -> `73x16x10`, `41,514` DOFs, `stages=[(3.0, 2.0), (3.0, 8.0), (3.0, 32.0)]`, `15` iters/stage = `45` iters, pinned `OMP_NUM_THREADS=8`, `np.random.seed(42)`).
  - Baseline metrics: `runtime_s = 93.654s`, `final_compliance = 11.670667`, `mass_simp_g = 282.56g`, `mass_bin_g = 284.43g`, `sf_interior = 2.1571`, `sf_global = 2.1571`.
- Verified `tests.test_v18_speed_baseline` (`1e-6` relative tolerance across all 45 per-iteration compliances and final metrics) **twice unchanged**:
  - Run 1: `PASS`, `max_iter_rel = 0.000e+00`, `runtime = 93.615s`.
  - Run 2: `PASS`, `max_iter_rel = 0.000e+00`, `runtime = 93.639s`.
- Committed as standalone Task 1 commit (`hephaestus/modules/structural/simp.py`, `tests/baselines/shin_4mm_baseline.json`, `tests/test_v18_speed_baseline.py`).

### Task 2 — C/OpenMP Level-1+ Sparse V-Cycle (`74a56c7`)
- Implemented `c3d8_bsr3_residual` and `c3d8_bsr3_smooth` (with OpenMP `schedule(static)` and shared `bsr3_row_dot` helper) in `hephaestus/modules/structural/c3d8_kernel.c`, and declared OpenMP loop counters before `#pragma omp` so MSVC `/openmp` (OpenMP 2.0) builds with `openmp_enabled = True` (previously failed due to `/Fo:` trailing backslash quote bug and OpenMP 2.0 `for (int ...)` syntax).
- Cached contiguous `int32` `bsr_indptr`, `bsr_indices`, and `float64` `bsr_data` in `MGCGSolver.prepare()`, replaced Python/SciPy level-1+ `_v_cycle_sparse` calls with C/OpenMP calls, and retained legacy Python path behind `HEPHAESTUS_MGCG_PY_SPARSE=1`.
- Verification:
  - `tests.test_v18_speed_baseline` (`OMP=8`): **PASS**, `max_iter_rel = 1.135e-09` (`< 1e-6`), runtime **`43.933s`** vs `93.654s` baseline (**2.13x faster**).
  - `HEPHAESTUS_MGCG_PY_SPARSE=1` + `test_core_and_fea` + `test_v03_mgcg_and_am` + `test_v16_grouped_bore`: **12/12 PASS** (`31.723s`).
- 2 mm `mac_shin` c2f Reprofile (`OMP_NUM_THREADS=12`, ONNX `surrogate_v1`, `out/shin_2mm_profile_task2.json`):
  - `total_c2f_wall_s`: `417.4s` -> **`166.146s`** (**2.51x faster**)
  - `coarse_wall_s` (`140` iters): `281.38s` -> **`107.506s`** (**2.62x faster**)
  - `polish_wall_s` (`15` iters): `134.61s` -> **`56.455s`** (**2.38x faster**)
  - `mgcg_solve_one`: `387.76s` -> **`139.678s`** (**2.78x faster**)
  - `sub_vcycle_sparse_lvl1plus`: `229.83s` -> **`41.490s`** (**5.54x faster**)
  - `mgcg_prepare_galerkin_lu`: `22.43s` -> **`19.324s`**
  - `avg_effective_cores`: `2.21 / 12` -> **`11.41 / 12`**
  - 2 mm 5-load single solve (`OMP=12`): `10.013s` (`2.90` cores) -> **`2.289s`** (`10.95` cores) (**4.37x faster**; `OMP=14`: `2.237s`, `12.81` cores)
  - Final accuracy unchanged: `c = 11.300765`, `vf = 0.139947`, `SF = 2.5165`.

### Task 3a — Finer Loop Splitting & Fused OpenMP Parallel Regions
- Updated `hephaestus/modules/structural/c3d8_kernel.c`:
  - Replaced MSVC outer-only `HEPH_OMP_COLLAPSE2` (`ez += 2` only) with flattened 2D loops `(ez, ey)` in `matvec_omp_body` / `c3d8_block_diag_inv`, `(cz, cy)` in `c3d8_restrict`, `(fz, fy)` in `c3d8_prolong_add`, and `(ez, ey)` in `c3d8_elem_ce`.
  - Fused zeroing + 8-color sweeps + Jacobi updates into single `#pragma omp parallel` regions in `c3d8_matvec`, `c3d8_block_diag_inv`, `c3d8_block_jacobi_smooth`, and `c3d8_bsr3_smooth`.
  - Added `HEPH_RESTRICT` (`__restrict` on `_MSC_VER`, `restrict` otherwise) on non-aliasing kernel pointers.
- Verification:
  - `tests.test_v18_speed_baseline` (`OMP=8`): **PASS**, `max_iter_rel = 1.135e-09`, runtime **`38.708s`** vs Task 2 `43.933s` (**-5.225s / -11.9%**; **2.42x faster** than `93.654s` baseline).
  - `test_core_and_fea` + `test_v03_mgcg_and_am`: **9/9 PASS** (`30.778s`).
  - 2 mm 5-load single solve (`OMP=12`): **`2.313s`** (`11.08` eff cores).
- **KEPT & COMMITTED** (`c3d8_kernel.c`).

### Task 3b — Compiler Flags & LLVM Clang Benchmark (REVERTED)
- Benchmarked two compiler flag changes against Task 3a (`MSVC /O2 /LD /openmp`: `4mm = 38.708s`, `2mm 5-load = 2.313s` at `11.08` cores):
  1. `MSVC /O2 /arch:AVX2 /LD /openmp` (no fast-math): `4mm = 39.120s` (`max_iter_rel = 1.135e-09`), `2mm 5-load = 2.298s` (`11.00` cores) -> no measurable speedup on 4mm/2mm.
  2. `LLVM clang -O3 -mavx2 -fno-fast-math -shared -fopenmp`: `4mm = 56.901s` (`max_iter_rel = 1.135e-09`), `2mm 5-load = 2.892s` (`4.86` effective cores, vs `11.08` under MSVC `vcomp140.dll`).
- **REVERTED** `mgcg.py` back to Task 3a (`MSVC /O2 /LD /openmp`), rebuilt `libc3d8.dll`.

### Task 3c — Reprofile 2 mm `mac_shin` after Task 3a (`out/shin_2mm_profile_task3.json`, `OMP=12`)
- `total_c2f_wall_s`: `417.4s` (pre-overnight) -> `166.146s` (Task 2) -> **`149.375s`** (**2.79x faster** than pre-overnight)
- `coarse_wall_s` (`140` iters): `281.38s` -> `107.506s` -> **`91.013s`** (**3.09x faster**)
- `polish_wall_s` (`15` iters): `134.61s` -> `56.455s` -> **`56.187s`** (**2.40x faster**)
- `mgcg_solve_one` (`795` calls): `387.76s` -> `139.678s` -> **`123.158s`** (**3.15x faster**)
- `sub_vcycle_sparse_lvl1plus`: `229.83s` -> `41.490s` -> **`40.853s`** (**5.63x faster**)
- `mgcg_prepare_galerkin_lu` (`159` calls): `22.43s` -> `19.324s` -> **`19.117s`** (`12.8%` of total 2 mm runtime)
- `avg_effective_cores`: `2.21 / 12` -> `11.41 / 12` -> **`11.42 / 12`**
- 2 mm 5-load single-solve thread sweep (`solve_5loads_s` / `eff_cores`):
  - `OMP=2`: `6.722s` (`1.93`)
  - `OMP=4`: `4.096s` (`3.86`)
  - `OMP=8`: `2.688s` (`7.42`)
  - `OMP=10`: `2.424s` (`9.19`)
  - `OMP=12`: `2.248s` (`10.96`)
  - `OMP=14`: **`2.149s`** (`12.75`)
- Accuracy preserved cleanly: `c = 11.300765`, `vf = 0.139947`, `SF = 2.5165`.

### Task 3c (Extra Speedup) — Precomputed Galerkin COO->CSR Gather Map
- Precomputed sorted level-1 CSR sparsity structure (`indptr`, `indices`) and `np.unique(..., return_inverse=True)` slot index `map_idx` once in `MGCGSolver.__init__` via `galerkin.build_level1_map()`, replacing repeated 6.7M-entry `coo_matrix().tocsr()` + `sum_duplicates()` sorting inside `prepare()` with `np.bincount(map_idx, weights=vals, minlength=nnz)`.
- Microbenchmark (2 mm `mac_shin`, `OMP=12`): `init = 0.408s`, `prepare()` dropped **`239.8 ms -> 187.3 ms`** (`-52.5 ms` / `-21.9%`).
- Verification:
  - `tests.test_v18_speed_baseline` (`OMP=8`): **PASS**, `max_iter_rel = 1.357e-09`, runtime **`38.568s`** (vs `38.708s` Task 3a, `93.654s` baseline -> **2.43x** on 4 mm).
  - `test_core_and_fea` + `test_v03_mgcg_and_am`: **9/9 PASS** (`30.647s`).
- **KEPT & COMMITTED** (`galerkin.py`, `mgcg.py`).

### Telemetry Commit — Expose `surrogate_path` on `CoarseToFineReport` (`3edd745`)
- Added `surrogate_path: str = ""` to `CoarseToFineReport` (`hephaestus/surrogate/coarse_to_fine.py`) so every run/batch reports `"onnx"`, `"onnx_repaired(...)"`, `"onnx+tri(...)"`, or `"trilinear"`.
- Verified `test_v13_coarse_to_fine` + `test_v15_surrogate_onnx` + `test_v17_speed_and_batch`: **12/12 PASS** (`21.339s`).

### Task 4 — Parallel 4-Part Batch (`workers=4, threads_per_worker=3`, 12 cores <= 14)
- Batch run across `specs/mac_shin.toml`, `specs/mac_body.toml`, `specs/mac_abad.toml`, `out/thigh_2mm.toml` with ONNX `surrogate_v1`, `polish_iters=15`:
  - **Total batch wall time: `714.469s`** (`11m 54s`) vs sequential worker sum **`1911.101s`** (**`2.67x`** parallel speedup).
  - Post-batch thermal check: GPU temp `42.59 °C`; all 4 exported STLs independently audited via `audit_stl()` as **`watertight = True`**, zero boundary/non-manifold/flipped/degenerate triangles.
- Per-part results (all 4 confirmed **`surrogate_path = "onnx"`**):
  - `mac-shin` (`146x32x20`, `2.0 mm`): `302.19s` (`158.20s` coarse / `1.74s` up / `138.51s` polish), `mass = 282.45g` (`vf = 0.13995`), `c = 11.300765` (matches single run `11.3008`), `SF_glob = SF_int = 2.5165` (`104,732` tris, watertight).
  - `mac-body` (`240x40x52`, `2.5 mm`, half-domain): `488.41s` (`211.95s` / `8.07s` / `264.66s`), `mass = 2313.32g` half / `4626.64g` mirrored full (`vf = 0.10984`), `c = 6.835716` (matches single run `6.8357`), `SF_glob = SF_int = 1.7612` (`78,820` half tris, watertight).
  - `mac-abad` (`64x52x60`, `2.0 mm`): `714.47s` (`341.73s` / `2.54s` / `366.23s`), `mass = 473.86g` (`vf = 0.10986`), `c = 30.395240`, `SF_glob = SF_int = 6.3167` (`152,388` tris, watertight).
  - `mac-thigh` (`168x56x24`, `2.0 mm`): `406.04s` (`165.26s` / `5.26s` / `230.40s`), `mass = 584.85g` (`vf = 0.11992`), `c = 28.674717`, `SF_glob = SF_int = 2.6518` (`214,496` tris, watertight).
  - Note: single-run `repaired_surrogate_summary.json` reported binary (`rho >= 0.5`) FEA `SF_int` (`2.563x` shin, `1.788x` body), whereas `batch` prints `SimpResult.safety_factor` on continuous `rho_phys` (`2.5165x` shin, `1.7612x` body), with identical SIMP compliance and VF.

### Task 5 — Verify Repaired Surrogate & Rerender Full 4-Part Fleet
- All 4 MAC parts (`mac_shin`, `mac_body`, `mac_abad`, `thigh_2mm`) ran fresh with the repaired `_ensure_connected_warm_start` surrogate pipeline and confirmed **`surrogate_path = "onnx"`** on every part (zero fallbacks, zero bridging needed).
- Rendered all 4 updated STLs (`mac_body` mirrored across `y=100 mm` to show full `600x200x130 mm` chassis) into `out/mac_full_fleet_overnight.png` (and `overnight_fleet_renders.md`), printing the verified `surrogate (onnx)` path, mass, compliance, `SF_int`, and `M_nd` in every panel title.

### Task 6 — Fewer Coarse & Polish Iterations Study (`out/fewer_iters_study.json`, `OMP_NUM_THREADS=12`)
- Initial launch failed inside `eval_binary_quality()` on `audit_stl_file` dict attribute lookup (`AttributeError: 'dict' object has no attribute 'boundary_edges'`). Fixed to read `audited["watertight"]`, smoke-tested on `cantilever_2mm`, and completed all 16 runs cleanly (`28m 50s`, GPU temp `45.78 °C`, `100.9 GB` free).
- Every single run across all budgets used **`surrogate_path = "onnx"`** (`0` fallbacks) and exported **watertight, 1-component STLs**:

#### `mac_shin` (292x64x40 mm @ 2.0 mm, `OMP=12`)
| Budget (Coarse/Polish) | Coarse It/Time (`M_nd`) | Mode (`path`) | Total Wall (s) | Polish (s) | Mass (g) | `M_nd` (%) | Mean Bin `c` | `SF_int` | Watertight |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `35 / 15` | `140` / `89.03s` (`3.16%`) | `trilinear` | `143.86` | `54.82` | `282.4` | `1.106` | `416.43` | `2.396x` | Yes |
| `35 / 15` | `140` / `89.03s` (`3.16%`) | `onnx` | `145.59` | `55.41` | `282.8` | `1.254` | `404.94` | `2.563x` | Yes |
| `18 / 12` | `72` / `46.07s` (`3.27%`) | `trilinear` | `90.77` | `44.69` | `282.4` | `1.193` | `428.24` | `2.249x` | Yes |
| `18 / 12` | `72` / `46.07s` (`3.27%`) | `onnx` | `96.74` | `49.48` | `282.7` | `1.347` | `418.32` | `2.399x` | Yes |
| `12 / 10` | `48` / `34.07s` (`3.45%`) | `trilinear` | `73.43` | `39.36` | `282.1` | `1.272` | `436.27` | `2.177x` | Yes |
| `12 / 10` | `48` / `34.07s` (`3.45%`) | `onnx` | `79.06` | `43.80` | `282.5` | `1.453` | `421.17` | `2.387x` | Yes |
| `10 / 8` | `40` / `28.70s` (`3.75%`) | `trilinear` | `62.57` | `33.86` | `281.7` | `1.383` | `441.33` | `2.161x` | Yes |
| `10 / 8` | `40` / `28.70s` (`3.75%`) | `onnx` | `67.74` | `37.91` | `282.7` | `1.604` | `425.07` | `2.372x` | Yes |

#### `mac_body` (600x200x130 mm mirrored @ 2.5 mm, `OMP=12`)
| Budget (Coarse/Polish) | Coarse It/Time (`M_nd`) | Mode (`path`) | Total Wall (s) | Polish (s) | Full Mass (g) | `M_nd` (%) | Mean Bin `c` | `SF_int` | Watertight |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `35 / 15` | `140` / `115.16s` (`2.49%`) | `trilinear` | `215.90` | `100.72` | `4643.2` | `2.522` | `190.91` | `1.813x` | Yes |
| `35 / 15` | `140` / `115.16s` (`2.49%`) | `onnx` | `234.78` | `115.67` | `4621.4` | `2.235` | `218.82` | `1.788x` | Yes |
| `18 / 12` | `72` / `64.74s` (`2.79%`) | `trilinear` | `147.10` | `82.34` | `4661.9` | `2.554` | `202.40` | `1.705x` | Yes |
| `18 / 12` | `72` / `64.74s` (`2.79%`) | `onnx` | `170.81` | `102.18` | `4617.0` | `2.432` | `231.43` | `1.699x` | Yes |
| `12 / 10` | `48` / `44.36s` (`2.99%`) | `trilinear` | `117.43` | `73.05` | `4657.3` | `2.827` | `212.47` | `1.606x` | Yes |
| `12 / 10` | `48` / `44.36s` (`2.99%`) | `onnx` | `148.86` | `100.60` | `4617.0` | `2.747` | `217.87` | `1.708x` | Yes |
| `10 / 8` | `40` / `36.72s` (`3.25%`) | `trilinear` | `97.85` | `61.11` | `4653.3` | `2.917` | `219.72` | `1.540x` | Yes |
| `10 / 8` | `40` / `36.72s` (`3.25%`) | `onnx` | `143.49` | `102.84` | `4615.3` | `2.747` | `228.45` | `1.677x` | Yes |

- **Verdict:** Fewer coarse iterations hold up strongly when paired with ONNX:
  - On `mac_shin`, `12/10` + ONNX drops runtime **46%** (`145.6s -> 79.1s`) while keeping `SF_int = 2.387x` (~identical to full `35/15` Trilinear `2.396x`) and outperforming Trilinear at every reduced budget (`SF_int +0.15x..+0.21x`, binary compliance `-2.3%..-3.7%`).
  - On `mac_body`, ONNX holds `SF_int` above `1.67x–1.71x` even down to `12/10` and `10/8` while Trilinear drops to `1.606x` and `1.540x` (note polish takes slightly longer on ONNX body because sharper predicted boundaries need more MGCG PCG iterations to polish).

### Task 7 — `mac_body` Lateral Load & Clamp Check (`1.79x` Binary `SF_int`)
- **Is the `3x` design factor in `mac_body` loads?** **No.** From `MCFD/gen/topopt_body.py:27` (`F_Z, F_X, M_Y = 500.0, 150.0, 60.0`) and `specs/mac_body.toml:48-68`, `F_Z = 500 N` is ~1.35x nominal peak leg load and `M_Y = 60 Nm` is the 1x joint actuator cap (no 3x safety multiplier applied).
- **Exact lateral load (`group = "lateral"`):** `rear_hip_lateral` (`[50, 87.5, 65]`) and `front_hip_lateral` (`[550, 87.5, 65]`) act **simultaneously**, each applying `force_n = [0.0, -200.0, 500.0] N` and `moment_nm = [40.0, 60.0, 0.0] Nm` on a `20.0 mm` radius bore (`y = 75.0..100.0 mm`).
- **Exact clamp (`[boundary]`):** `fixed_face = "y_min"` rigid 3-DOF box clamp `box_min_mm = [160.0, 0.0, 15.0]` to `box_max_mm = [440.0, 0.0, 25.0]` along the battery-tray centerline wall (much stiffer/more concentrated than MCFD's free `y=0` roller + distributed tray inertia).









