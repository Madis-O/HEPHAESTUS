#verify.py  independent post-optimisation CalculiX check on solid-only voxels
# strips out all 1e-9 void elements so CalculiX tests the real skeleton with zero ghost stiffness.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.structural.calculix import run_ccx_subset
from hephaestus.modules.structural.fea import FEASolver, build_load_vectors, fixed_dofs_for_boundary
from hephaestus.modules.structural.simp import SimpResult


class PostVerifyError(RuntimeError):
    """raised if the solid-only part diverges from SIMP predictions (void glue or busted load path)."""


@dataclass(frozen=True)
class PostVerifyReport:
    n_solid_elems: int
    heph_tip_disp_mm: float
    ccx_tip_disp_mm: float
    disp_gap_pct: float
    ccx_max_vm_mpa: float
    ccx_safety_factor: float
    ccx_runtime_s: float


def verify_optimized_with_calculix(
    spec: Spec, grid: VoxelGrid, simp_res: SimpResult, max_disp_gap_pct: float = 10.0
) -> PostVerifyReport:
    """run CalculiX on solid voxels (>= 0.5) for each load case and fail loud on void-glue drift."""
    solid_mask = simp_res.rho_phys >= 0.5
    if not np.any(solid_mask):
        raise PostVerifyError("zero solid voxels in optimised result")

    p_end = float(spec.optimize.penalty_schedule[-1])
    E0 = spec.material.E_mpa
    E_min = 1e-9 * E0
    E_final = E_min + (simp_res.rho_phys**p_end) * (E0 - E_min)

    fea = FEASolver(grid, spec.material.nu)
    fixed_nodes = grid.boundary_nodes(spec.boundary)
    fixed_dofs = fixed_dofs_for_boundary(grid, spec.boundary)
    load_pairs = build_load_vectors(grid, spec.loads)
    load_vecs = [fk for _, fk in load_pairs]
    heph_results = fea.solve_many(E_final, load_vecs, fixed_dofs, solver="auto", rtol=1e-7)

    worst_gap = -1.0
    worst_heph_disp = 0.0
    worst_ccx_disp = 0.0
    worst_vm = 0.0
    total_ccx_s = 0.0

    for (lc, fk), h_res in zip(load_pairs, heph_results):
        tip_nodes, _ = grid.region_nodes_and_weights(
            lc.face, lc.region, lc.box_min_mm, lc.box_max_mm
        )
        ccx_sub = run_ccx_subset(
            grid=grid,
            active_elem_mask=solid_mask,
            E_mpa=E0,
            nu=spec.material.nu,
            fixed_face=spec.boundary.fixed_face,
            f_global=fk,
            tip_face=lc.face,
            fixed_nodes_0=fixed_nodes,
            tip_nodes_0=tip_nodes,
        )
        total_ccx_s += ccx_sub.runtime_s

        axis = int(np.argmax(np.abs(lc.force_n)))
        # restrict comparison to active tip nodes present in the solid sub-mesh
        active_nodes = np.unique(grid.elem_nodes[solid_mask])
        active_tip = tip_nodes[np.isin(tip_nodes, active_nodes)]
        heph_disp = float(np.mean(h_res.u[3 * active_tip + axis]))
        ccx_disp = float(np.mean(ccx_sub.tip_disp[:, axis]))
        if abs(ccx_disp) == 0.0:
            raise PostVerifyError(f"CalculiX returned 0 tip disp on load {lc.name!r}")

        gap = abs(heph_disp - ccx_disp) / abs(ccx_disp) * 100.0
        if gap > worst_gap:
            worst_gap = gap
            worst_heph_disp = heph_disp
            worst_ccx_disp = ccx_disp
        worst_vm = max(worst_vm, ccx_sub.max_vm_mpa)

    if worst_gap > max_disp_gap_pct:
        raise PostVerifyError(
            f"solid-only CalculiX tip disp ({worst_ccx_disp:.4f} mm) drifted {worst_gap:.2f}% "
            f"from SIMP prediction ({worst_heph_disp:.4f} mm) — 1e-9 voids were carrying fake load!"
        )

    sf = spec.material.yield_mpa / worst_vm if worst_vm > 0.0 else float("inf")
    return PostVerifyReport(
        n_solid_elems=int(np.sum(solid_mask)),
        heph_tip_disp_mm=worst_heph_disp,
        ccx_tip_disp_mm=worst_ccx_disp,
        disp_gap_pct=worst_gap,
        ccx_max_vm_mpa=worst_vm,
        ccx_safety_factor=sf,
        ccx_runtime_s=total_ccx_s,
    )
