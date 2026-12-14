#calculix.py  CalculiX two-step DC3D8 -> C3D8 thermo-mechanical verification bridge
# solves steady-state temperatures in DC3D8, maps them into *TEMPERATURE + *EXPANSION C3D8 static step.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural.calculix import (
    CalculiXError,
    _write_id_set,
    find_ccx,
    parse_dat,
)
from hephaestus.modules.structural.element import von_mises
from hephaestus.modules.thermal.calculix import run_ccx_thermal, run_ccx_thermal_subset


@dataclass(frozen=True)
class TMCalculiXResult:
    T: np.ndarray
    max_temp_c: float
    delta_t_c: float
    tip_disp: np.ndarray
    gp_coords: np.ndarray
    gp_stress: np.ndarray
    gp_vm: np.ndarray
    max_vm_mpa: float
    runtime_s: float


def run_ccx_thermomechanical(
    grid: VoxelGrid,
    E_mpa: float,
    nu: float,
    alpha_cte: float,
    k_w_per_m_k: float,
    fixed_nodes_0: np.ndarray,
    sink_nodes_0: np.ndarray,
    sink_temp_c: float,
    f_mech_global: np.ndarray,
    q_global: np.ndarray,
    tip_nodes_0: np.ndarray,
    active_elem_mask: np.ndarray | None = None,
) -> TMCalculiXResult:
    """run sequential CalculiX DC3D8 heat transfer -> C3D8 thermal-expansion + mechanical static solve."""
    t0 = time.perf_counter()
    if active_elem_mask is None:
        th_res = run_ccx_thermal(grid, k_w_per_m_k, sink_nodes_0, sink_temp_c, q_global)
        active_elems = np.arange(grid.n_elem, dtype=np.int64)
        active_nodes = np.arange(grid.n_nodes, dtype=np.int64)
        remap = active_nodes
    else:
        th_res = run_ccx_thermal_subset(
            grid, active_elem_mask, k_w_per_m_k, sink_nodes_0, sink_temp_c, q_global
        )
        active_elems = np.flatnonzero(active_elem_mask)
        active_nodes = np.unique(grid.elem_nodes[active_elems])
        remap = np.full(grid.n_nodes, -1, dtype=np.int64)
        remap[active_nodes] = np.arange(len(active_nodes), dtype=np.int64)

    fixed_sub = remap[fixed_nodes_0[remap[fixed_nodes_0] >= 0]]
    tip_sub = remap[tip_nodes_0[remap[tip_nodes_0] >= 0]]
    if len(fixed_sub) == 0 or len(tip_sub) == 0:
        raise CalculiXError("boundary or tip nodes missing from active thermo-mechanical solid mesh")

    nz_dofs = np.flatnonzero(np.abs(f_mech_global) > 0.0)
    if np.any(remap[nz_dofs // 3] < 0):
        raise CalculiXError("loaded nodes missing from active thermo-mechanical solid mesh")

    lines: list[str] = [
        "*HEADING",
        "HEPHAESTUS coupled C3D8 thermo-mechanical deck",
        "*NODE, NSET=NALL",
    ]
    for sub_nid0, (x, y, z) in enumerate(grid.node_coords[active_nodes]):
        lines.append(f"{sub_nid0 + 1}, {x:.12g}, {y:.12g}, {z:.12g}")

    lines.append("*ELEMENT, TYPE=C3D8, ELSET=EALL")
    sub_enodes1 = remap[grid.elem_nodes[active_elems]] + 1
    for eid0 in range(len(active_elems)):
        n = sub_enodes1[eid0]
        lines.append(
            f"{eid0 + 1}, {n[0]}, {n[1]}, {n[2]}, {n[3]}, {n[4]}, {n[5]}, {n[6]}, {n[7]}"
        )

    lines.append("*NSET, NSET=NFIX")
    _write_id_set(lines, fixed_sub + 1)
    lines.append("*NSET, NSET=NTIP")
    _write_id_set(lines, tip_sub + 1)
    lines.extend(
        [
            "*MATERIAL, NAME=TM_MAT",
            "*ELASTIC",
            f"{float(E_mpa):.12g}, {float(nu):.12g}",
            f"*EXPANSION, ZERO={float(sink_temp_c):.12g}",
            f"{float(alpha_cte):.12g}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=TM_MAT",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
            f"NALL, {float(sink_temp_c):.12g}",
            "*STEP",
            "*STATIC",
            "*BOUNDARY",
            "NFIX, 1, 3, 0.0",
            "*TEMPERATURE",
        ]
    )
    T_active = th_res.T[active_nodes]
    for sub_nid0, temp_val in enumerate(T_active):
        lines.append(f"{sub_nid0 + 1}, {float(temp_val):.12g}")

    if len(nz_dofs) > 0:
        lines.append("*CLOAD")
        for dof in nz_dofs:
            sub_nid1 = int(remap[dof // 3]) + 1
            comp = int(dof % 3) + 1
            lines.append(f"{sub_nid1}, {comp}, {f_mech_global[dof]:.12g}")

    lines.extend(
        [
            "*NODE PRINT, NSET=NTIP",
            "U",
            "*EL PRINT, ELSET=EALL",
            "S",
            "*EL PRINT, ELSET=EALL",
            "COORD",
            "*END STEP",
            "",
        ]
    )

    ccx_bin = find_ccx()
    with tempfile.TemporaryDirectory(prefix="heph_tm_ccx_") as tmp:
        tmp_dir = Path(tmp)
        job = "tm_job"
        (tmp_dir / f"{job}.inp").write_text("\n".join(lines), encoding="utf-8")
        proc = subprocess.run(
            [str(ccx_bin), "-i", job],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-800:]
            raise CalculiXError(f"ccx thermomechanical exited with code {proc.returncode}:\n{tail}")
        tip_disp, gp_coords, gp_stress = parse_dat(
            tmp_dir / f"{job}.dat", len(active_elems), tip_sub, require_coords=True
        )

    gp_vm = von_mises(gp_stress)
    return TMCalculiXResult(
        T=th_res.T,
        max_temp_c=th_res.max_temp_c,
        delta_t_c=th_res.delta_t_c,
        tip_disp=tip_disp,
        gp_coords=gp_coords,
        gp_stress=gp_stress,
        gp_vm=gp_vm,
        max_vm_mpa=float(np.max(gp_vm)),
        runtime_s=time.perf_counter() - t0,
    )
