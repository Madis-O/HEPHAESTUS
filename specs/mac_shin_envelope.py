#mac_shin_envelope.py  Builds the design envelope STL for specs/mac_shin.toml from MCFD topopt_shin.py + linkage.py
# Run: python specs/mac_shin_envelope.py -> out/mac_shin_envelope.stl

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from skimage import measure

from hephaestus.core.stl import write_binary_stl

# Exact constants from Madis-O/M.C.F.D. (gen/linkage.py + gen/topopt_shin.py)
L_SHIN_M = 0.25
R_LEVER_M = 0.040
Q_MIN = -2.3
Q_MAX = -0.6
ALPHA = 0.5 * (Q_MIN + Q_MAX)  # -1.45 rad

BOX = (292.0, 64.0, 40.0)
KNEE = np.array([26.0, 32.0])
L_MM = L_SHIN_M * 1000.0
FOOT = KNEE + np.array([L_MM, 0.0])  # [276.0, 32.0]
R_KNEE = 24.0
R_FOOT = 16.0
HUB_Y = 8.0      # half-width inside thigh slot (~16 mm around z=20)
HUB_D = 90.0     # stay hub-width within 90 mm of knee
PIN_SEAT_OUT = 9.0
ROD_GAP = 4.0    # half-width of rod eye slot in clevis
CLEAR = 8.0      # rod clearance radius
H = 1.0          # envelope sample pitch (mm)


def rot_xz(q: float, v: np.ndarray) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]], dtype=np.float64)


def to_ours_mm(v_m: np.ndarray) -> np.ndarray:
    """MCFD shin (x_m, z_m) m -> HEPHAESTUS (x_h, y_h) mm with knee at (26, 32)."""
    return np.array([KNEE[0] - v_m[1] * 1000.0, KNEE[1] - v_m[0] * 1000.0], dtype=np.float64)


def seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    t = np.clip(((p - a) @ d) / (d @ d), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1)


def main() -> None:
    nx, ny, nz = (int(round(s / H)) for s in BOX)
    xs = (np.arange(nx) + 0.5) * H
    ys = (np.arange(ny) + 0.5) * H
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    p = np.column_stack([X.ravel(), Y.ravel()])

    rk = np.linalg.norm(p - KNEE, axis=1)
    rf = np.linalg.norm(p - FOOT, axis=1)

    # Outline: straight shin body + rounded knee + rounded foot (exact topopt_shin.py)
    inside_2d = ((p[:, 0] >= KNEE[0]) & (p[:, 0] <= FOOT[0])) | (rk <= R_KNEE) | (rf <= R_FOOT)

    pin_m = R_LEVER_M * np.array([math.cos(ALPHA), math.sin(ALPHA)], dtype=np.float64)
    pin_h = to_ours_mm(pin_m)
    rp = np.linalg.norm(p - pin_h, axis=1)

    # Swept linkage rod cutout across knee angles Q_MIN..Q_MAX
    rod_sweep = np.zeros(len(p), dtype=bool)
    for q in np.linspace(Q_MIN, Q_MAX, 25):
        up_m = rot_xz(-float(q), np.array([0.0, 1.0]))
        b_h = to_ours_mm(pin_m + 0.12 * up_m)
        rod_sweep |= seg_dist(p, pin_h, b_h) < CLEAR
    rod_slot = (rod_sweep & (rp > PIN_SEAT_OUT)) | (rp <= PIN_SEAT_OUT)

    inside_2d = inside_2d.reshape(nx, ny)
    rk_2d = rk.reshape(nx, ny)
    rod_slot_2d = rod_slot.reshape(nx, ny)

    zs = (np.arange(nz) + 0.5) * H
    z_mid = BOX[2] * 0.5
    in_hub = np.abs(zs - z_mid) <= HUB_Y
    in_rod_gap = np.abs(zs - z_mid) < ROD_GAP

    vol = np.repeat(inside_2d[:, :, None], nz, axis=2)
    # Narrow shin to hub width near knee so it swings cleanly inside the thigh slot
    vol &= (rk_2d[:, :, None] >= HUB_D) | in_hub[None, None, :]
    # Cut clevis slot for linkage rod + eye
    vol[:, :, in_rod_gap] &= ~rod_slot_2d[:, :, None]

    padded = np.pad(vol.astype(np.float32), 1)
    verts, faces, _, _ = measure.marching_cubes(padded, 0.5, spacing=(H, H, H))
    verts -= 0.5 * H
    out = Path(__file__).resolve().parents[1] / "out" / "mac_shin_envelope.stl"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_binary_stl(out, verts, faces)
    print(f"envelope -> {out}  {len(faces)} tris, fill {vol.mean():.1%}, pin={np.round(pin_h, 2)}")


if __name__ == "__main__":
    main()
