#verify.py  independent post-optimization CalculiX DC3D8 check on solid-only thermal paths
# strips all k_min void elements so CalculiX certifies the pure solid copper/metal heat tree.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.thermal.calculix import run_ccx_thermal_subset
from hephaestus.modules.thermal.fea import build_heat_vector
from hephaestus.modules.thermal.simp import ThermalSimpResult


class ThermalVerifyError(RuntimeError):
    """raised when pure-solid CalculiX DC3D8 thermal resistance drifts from SIMP predictions."""


@dataclass(frozen=True)
class ThermalVerifyReport:
    n_solid_elems: int
    heph_max_temp_c: float
    ccx_max_temp_c: float
    delta_t_gap_pct: float
    thermal_resistance_k_per_w: float
    ccx_runtime_s: float


def verify_thermal_with_calculix(
    spec: Spec,
    grid: VoxelGrid,
    simp_res: ThermalSimpResult,
    max_gap_pct: float = 10.0,
) -> ThermalVerifyReport:
    """run CalculiX DC3D8 on pure solid voxels (>= 0.5) and fail loud on void-conduction glue."""
    if spec.material.k_w_per_m_k is None:
        raise ThermalVerifyError("material.k_w_per_m_k missing")

    solid_mask = simp_res.rho_phys >= 0.5
    if not np.any(solid_mask):
        raise ThermalVerifyError("zero solid voxels in thermal optimization result")

    sink_nodes = grid.boundary_nodes(spec.boundary)
    sink_temp = spec.boundary.sink_temp_c
    has_vol = any(hl.kind == "volumetric" for hl in spec.heat_loads)
    q_vec = build_heat_vector(
        grid, spec.heat_loads, passive_void=(~solid_mask if has_vol else None)
    )

    ccx_res = run_ccx_thermal_subset(
        grid=grid,
        active_elem_mask=solid_mask,
        k_w_per_m_k=spec.material.k_w_per_m_k,
        sink_nodes_0=sink_nodes,
        sink_temp_c=sink_temp,
        q_global=q_vec,
    )

    heph_dt = simp_res.final_max_temp_c - sink_temp
    ccx_dt = ccx_res.delta_t_c
    if abs(ccx_dt) <= 0.0:
        raise ThermalVerifyError("CalculiX returned 0 temperature rise in solid verify")

    gap_pct = abs(heph_dt - ccx_dt) / abs(ccx_dt) * 100.0
    if gap_pct > max_gap_pct:
        raise ThermalVerifyError(
            f"solid-only CalculiX delta_T ({ccx_dt:.3f} K) drifted {gap_pct:.2f}% "
            f"from SIMP prediction ({heph_dt:.3f} K) — void conduction was faking cooling!"
        )

    r_th = ccx_dt / simp_res.total_power_w
    return ThermalVerifyReport(
        n_solid_elems=int(np.sum(solid_mask)),
        heph_max_temp_c=simp_res.final_max_temp_c,
        ccx_max_temp_c=ccx_res.max_temp_c,
        delta_t_gap_pct=gap_pct,
        thermal_resistance_k_per_w=r_th,
        ccx_runtime_s=ccx_res.runtime_s,
    )
