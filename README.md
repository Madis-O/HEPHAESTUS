# HEPHAESTUS

open-source generative engineering engine built from scratch in python (hot loops ported later when it actually hurts). aiming straight at LEAP 71's Noyron down the line, not strapped on top of PicoGK.

same ethic as CVEngine: build it, torture test it, find where it snaps, fix right there, repeat. honest numbers against real tools (CalculiX, Fusion, Noyron), zero spin.

## v0.1 target
cantilever beam end-to-end, no shortcuts:
1. TOML spec (design space, clamp, load, material, volume fraction, min thickness)
2. 3D hex voxel FEA solver from scratch
3. validation gate against CalculiX (`C3D8`) + beam theory — fail loud if it drifts, no optimising until the physics is proven
4. SIMP topology optimisation (solid or gone, no grey spaghetti)
5. watertight STL export (fail loud if it leaks or volume drifts)

structural module first (`core` + `modules/structural`), kept clean so thermal and fluids can drop in later without ripping the guts out.

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
