#mac_thigh_envelope.py  Builds the design envelope STL for specs/mac_thigh.toml
# straight band between hip and knee, round ends, linkage sweep cut out of the middle slot. all from MCFD gen/ (read only).
# run: python specs/mac_thigh_envelope.py  ->  out/mac_thigh_envelope.stl

import sys
from pathlib import Path

import numpy as np
from skimage import measure

sys.dont_write_bytecode = True  # MCFD is read only, no __pycache__ dumped in there
MCFD_GEN = Path(__file__).resolve().parents[2] / "MCFD" / "gen"
if not (MCFD_GEN / "linkage.py").is_file():
    raise SystemExit(f"need MCFD next to HEPHAESTUS for the linkage numbers, not found: {MCFD_GEN}")
sys.path.insert(0, str(MCFD_GEN))
import linkage as lk  # noqa: E402

from hephaestus.core.stl import write_binary_stl  # noqa: E402

# hephaestus frame (mm): x along thigh, hip at 54 / knee at 304, y fore-aft, z = joint axis (z_max = motor side)
# MCFD frame (m): hip at origin, knee at z=-L, x forward, y = joint axis. mapping x_o = 54 - z_m, y_o = 56 - x_m (proper rotation)
BOX = (336.0, 112.0, 48.0)
HIP = np.array([54.0, 56.0])
L = lk.L_THIGH * 1000.0
KNEE = HIP + [L, 0.0]
R_HIP, R_KNEE = 52.0, 24.0   # round ends, from topopt_thigh.py
SLOT = 8.0                   # slot half width around z = 24
CLEAR = 9.0                  # rod/arm half thickness + clearance
HUB = 26.0                   # shin hub turning in the slot
H = 1.0                      # sample pitch, hephaestus re-voxelizes this at whatever voxel_mm


def to_ours(v_m):
    """MCFD (x, z) in m -> hephaestus (x, y) offset from the hip, mm"""
    return np.array([-v_m[1], -v_m[0]]) * 1000.0


def seg_dist(p, a, b):
    d = b - a
    t = np.clip(((p - a) @ d) / (d @ d), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1)


def main():
    nx, ny, nz = (int(round(s / H)) for s in BOX)
    xs, ys = (np.arange(nx) + 0.5) * H, (np.arange(ny) + 0.5) * H
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    p = np.column_stack([X.ravel(), Y.ravel()])

    r_hip = np.linalg.norm(p - HIP, axis=1)
    r_knee = np.linalg.norm(p - KNEE, axis=1)
    outline = ((p[:, 0] >= HIP[0]) & (p[:, 0] <= KNEE[0])) | (r_hip <= R_HIP) | (r_knee <= R_KNEE)

    # crank arm, rod, lever arm at every knee angle in range, same 25 steps MCFD sweeps
    sweep = np.zeros(len(p), dtype=bool)
    for q in np.linspace(lk.Q_MIN, lk.Q_MAX, 25):
        c = to_ours(lk.lever_in_thigh(q))
        for a, b in [(HIP, HIP + c), (HIP + c, KNEE + c), (KNEE, KNEE + c)]:
            sweep |= seg_dist(p, a, b) < CLEAR
    slot_cut = sweep | (r_knee < HUB)

    outline = outline.reshape(nx, ny)
    slot_cut = slot_cut.reshape(nx, ny)
    zs = (np.arange(nz) + 0.5) * H
    in_slot = np.abs(zs - BOX[2] / 2) < SLOT
    vol = np.repeat(outline[:, :, None], nz, axis=2)
    vol[:, :, in_slot] &= ~slot_cut[:, :, None]

    # zero pad so the skin closes on the box faces, then MC at 0.5 on the sample centres
    padded = np.pad(vol.astype(np.float32), 1)
    verts, faces, _, _ = measure.marching_cubes(padded, 0.5, spacing=(H, H, H))
    verts -= 0.5 * H  # pad shift + cell-centre offset
    out = Path(__file__).resolve().parents[1] / "out" / "mac_thigh_envelope.stl"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_binary_stl(out, verts, faces)
    print(f"envelope -> {out}  {len(faces)} tris, fill {vol.mean():.1%} of the box")


if __name__ == "__main__":
    main()
