#calculix.py  CalculiX DC3D8 steady-state thermal conduction bridge
# exports DC3D8 .inp decks, parses NT temperatures from job.dat, and verifies solid-only conduction.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural.calculix import CalculiXError, find_ccx


@dataclass(frozen=True)
class ThermalCalculiXResult:
    T: np.ndarray
    max_temp_c: float
    delta_t_c: float
    runtime_s: float


def _write_id_set(lines: list[str], ids_1: np.ndarray, per_line: int = 12) -> None:
    vals = [str(int(v)) for v in ids_1]
    for i in range(0, len(vals), per_line):
        lines.append(", ".join(vals[i : i + per_line]))


def write_thermal_inp(
    inp_path: Path,
    grid: VoxelGrid,
    k_w_per_m_k: float,
    sink_nodes_0: np.ndarray,
    sink_temp_c: float,
    q_global: np.ndarray,
    active_elem_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """write CalculiX DC3D8 heat transfer deck (returns active_nodes_0, n_sub_elems)."""
    if active_elem_mask is None:
        active_elems = np.arange(grid.n_elem, dtype=np.int64)
        active_nodes = np.arange(grid.n_nodes, dtype=np.int64)
        remap = active_nodes
    else:
        active_elems = np.flatnonzero(active_elem_mask)
        if len(active_elems) == 0:
            raise CalculiXError("cannot run thermal CalculiX on empty solid mask")
        active_nodes = np.unique(grid.elem_nodes[active_elems])
        remap = np.full(grid.n_nodes, -1, dtype=np.int64)
        remap[active_nodes] = np.arange(len(active_nodes), dtype=np.int64)

    sink_sub = remap[sink_nodes_0[remap[sink_nodes_0] >= 0]]
    if len(sink_sub) == 0:
        raise CalculiXError("no active solid nodes remain on Dirichlet thermal sink face")

    nz_nodes = np.flatnonzero(np.abs(q_global) > 0.0)
    if len(nz_nodes) == 0:
        raise CalculiXError("zero heat loads passed to CalculiX thermal deck")
    if np.any(remap[nz_nodes] < 0):
        raise CalculiXError("some heat-loaded nodes were pruned out of the active solid mesh")

    # geometry is mm and CFLUX is Watts -> conductivity must be W / (mm * K) = SI / 1000
    k_mm = float(k_w_per_m_k) / 1000.0

    lines: list[str] = [
        "*HEADING",
        "HEPHAESTUS DC3D8 steady-state thermal deck",
        "*NODE, NSET=NALL",
    ]
    for sub_nid0, (x, y, z) in enumerate(grid.node_coords[active_nodes]):
        lines.append(f"{sub_nid0 + 1}, {x:.12g}, {y:.12g}, {z:.12g}")

    lines.append("*ELEMENT, TYPE=DC3D8, ELSET=EALL")
    sub_enodes1 = remap[grid.elem_nodes[active_elems]] + 1
    for eid0 in range(len(active_elems)):
        n = sub_enodes1[eid0]
        lines.append(
            f"{eid0 + 1}, {n[0]}, {n[1]}, {n[2]}, {n[3]}, {n[4]}, {n[5]}, {n[6]}, {n[7]}"
        )

    lines.append("*NSET, NSET=NSINK")
    _write_id_set(lines, sink_sub + 1)
    lines.extend(
        [
            "*MATERIAL, NAME=THERM_MAT",
            "*CONDUCTIVITY",
            f"{k_mm:.12g}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=THERM_MAT",
            "*STEP",
            "*HEAT TRANSFER, STEADY STATE",
            "*BOUNDARY",
            f"NSINK, 11, 11, {float(sink_temp_c):.12g}",
            "*CFLUX",
        ]
    )
    for nid0 in nz_nodes:
        sub_nid1 = int(remap[nid0]) + 1
        lines.append(f"{sub_nid1}, 11, {q_global[nid0]:.12g}")

    lines.extend(["*NODE PRINT, NSET=NALL", "NT", "*END STEP", ""])
    inp_path.write_text("\n".join(lines), encoding="utf-8")
    return active_nodes, len(active_elems)


_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?")


def parse_thermal_dat(dat_path: Path, n_nodes: int) -> np.ndarray:
    """parse nodal temperatures NT from CalculiX job.dat and fail loud on missing rows."""
    if not dat_path.is_file():
        raise CalculiXError(f"CalculiX did not produce thermal .dat file: {dat_path}")

    temps = np.full(n_nodes, np.nan, dtype=np.float64)
    in_temp = False
    for raw in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        low = raw.strip().lower()
        if not low:
            continue
        if low.startswith("temperatures"):
            in_temp = True
            continue
        if in_temp and (low.startswith("total") or low.startswith("step") or low.startswith("stresses")):
            in_temp = False
            continue
        if not in_temp:
            continue
        stripped = raw.lstrip()
        if not (stripped[0].isdigit() or stripped[0] in "+-."):
            continue
        toks = _NUM_RE.findall(raw)
        if len(toks) >= 2:
            nid0 = int(round(float(toks[0]))) - 1
            val = float(toks[1].replace("D", "E").replace("d", "e"))
            if 0 <= nid0 < n_nodes:
                temps[nid0] = val

    if np.any(np.isnan(temps)):
        missing = int(np.sum(np.isnan(temps)))
        raise CalculiXError(f"missing {missing} nodal temperature rows in {dat_path.name}")
    return temps


def _execute_thermal_ccx(
    grid: VoxelGrid,
    k_w_per_m_k: float,
    sink_nodes_0: np.ndarray,
    sink_temp_c: float,
    q_global: np.ndarray,
    active_elem_mask: np.ndarray | None = None,
) -> ThermalCalculiXResult:
    ccx_bin = find_ccx()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="heph_therm_ccx_") as tmp:
        tmp_dir = Path(tmp)
        job = "therm_job"
        active_nodes, _ = write_thermal_inp(
            inp_path=tmp_dir / f"{job}.inp",
            grid=grid,
            k_w_per_m_k=k_w_per_m_k,
            sink_nodes_0=sink_nodes_0,
            sink_temp_c=sink_temp_c,
            q_global=q_global,
            active_elem_mask=active_elem_mask,
        )
        proc = subprocess.run(
            [str(ccx_bin), "-i", job],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-800:]
            raise CalculiXError(f"ccx thermal exited with code {proc.returncode}:\n{tail}")
        T_sub = parse_thermal_dat(tmp_dir / f"{job}.dat", len(active_nodes))

    if active_elem_mask is None:
        T_full = T_sub
    else:
        T_full = np.full(grid.n_nodes, float(sink_temp_c), dtype=np.float64)
        T_full[active_nodes] = T_sub

    max_t = float(np.max(T_sub))
    return ThermalCalculiXResult(
        T=T_full,
        max_temp_c=max_t,
        delta_t_c=max_t - float(sink_temp_c),
        runtime_s=time.perf_counter() - t0,
    )


def run_ccx_thermal(
    grid: VoxelGrid,
    k_w_per_m_k: float,
    sink_nodes_0: np.ndarray,
    sink_temp_c: float,
    q_global: np.ndarray,
) -> ThermalCalculiXResult:
    """run CalculiX DC3D8 steady-state thermal conduction on the full grid."""
    return _execute_thermal_ccx(grid, k_w_per_m_k, sink_nodes_0, sink_temp_c, q_global)


def run_ccx_thermal_subset(
    grid: VoxelGrid,
    active_elem_mask: np.ndarray,
    k_w_per_m_k: float,
    sink_nodes_0: np.ndarray,
    sink_temp_c: float,
    q_global: np.ndarray,
) -> ThermalCalculiXResult:
    """run CalculiX DC3D8 on ONLY active solid voxels (zero void conduction glue)."""
    return _execute_thermal_ccx(
        grid, k_w_per_m_k, sink_nodes_0, sink_temp_c, q_global, active_elem_mask=active_elem_mask
    )
