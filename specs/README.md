# Built-in Specs & M.C.F.D. Load Cases

Quick map of what lives in `specs/`, especially the 17 independent FEA load cases for [M.C.F.D.](https://github.com/Madis-O/M.C.F.D.).

## M.C.F.D. Robot Dog Fleet

All four M.C.F.D. specs target `Al6061-T6` (`E = 68,900 MPa`, `yield = 276 MPa`). Every `[[loads]]` entry carries the 3x dynamic design factor already baked into the joint/foot forces and moments.

| Spec | Grid (voxel) | Support / BCs | Independent FEA cases (total 17) | Notes / Envelopes |
|---|---|---|---|---|
| `mac_thigh.toml` | `84x28x12` (`4 mm` default; `2 mm` in fine runs) | `z_max` bolt ring `r = 30..45 mm` at `[54, 56, 48]` | **4** bores: `stand`, `side` (out-of-plane + twist), `crouch`, `knock` | Run `python specs/mac_thigh_envelope.py` first (`../out/mac_thigh_envelope.stl`); solid CalculiX verified (`<= 0.0000%` gap, `2.69x` SF) |
| `mac_shin.toml` | `146x32x20` (`2 mm`) | `z` knee bore `r = 10 mm` at `[26, 32, 20]` | **5** coupled (`foot + rod` groups): `stand`, `brake`, `push`, `side`, `crouch` | Run `python specs/mac_shin_envelope.py` first (`../out/mac_shin_envelope.stl`); solid CalculiX verified (`<= 0.0002%` gap, `2.56x` SF) |
| `mac_abad.toml` | `64x52x60` (`2 mm`) | `x_min` bolt ring `r = 30..45 mm` at `[0, 57, 60]` | **6** bores: `stand`, `brake`, `push`, `side_out`, `side_in`, `crouch` | Hip motor stack keep-out (`r = 50 mm`); solid CalculiX verified (`0.0000%` gap, `6.51x` SF) |
| `mac_body.toml` | `240x40x52` (`2.5 mm`) | `y_min` tray centerline box `[160, 0, 15]..[440, 0, 25]` | **2** coupled rear+front hip pairs: `brake`, `lateral` | Half-model (`y >= 0`, mirrored chassis); solid CalculiX verified (`0.0000%` gap, `1.79x` SF) |

Verify any spec's mesh, passive masks, and load groups without solving:

```bash
hephaestus inspect specs/mac_shin.toml
```

## Benchmark & Multiphysics Specs

| Spec | Physics | Purpose |
|---|---|---|
| `cantilever.toml` / `_2mm.toml` / `_1mm.toml` | Structural (`C3D8`) | Standard 4 mm / 2 mm / 1 mm cantilever scaling benchmarks |
| `cantilever_am.toml` | Structural (`C3D8`) | 45 deg self-supporting `+y` overhang filter + `z` symmetry |
| `bracket_multiload.toml` | Structural (`C3D8`) | Opposing `+-800 N` shear cases (`up_shear`, `down_shear`) + center bore cutout |
| `l_bracket_stress.toml` | Structural (`C3D8`, MMA) | Re-entrant 90 deg corner `min_stress` test |
| `mac_leg_link.toml` | Structural (`C3D8`, `min_mass`) | Early 4 mm leg link prototype with closed-loop RSI stress reinforcement (`stance_impact`, `trot_brake`) |
| `heat_sink_3d.toml` | Thermal (`DC3D8`) | `Cu110` 100 W spreader heat sink with 45 deg `+y` overhang + X/Z symmetry |
| `hot_bracket_tm.toml` | Thermomechanical (`DC3D8 -> C3D8`) | Coupled `Ti6Al4V` `-1500 N` shear + `40 W` thruster heat flux (`MMA` adjoint) |
