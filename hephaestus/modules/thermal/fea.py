#fea.py  3D hex voxel steady-state thermal conduction solver (DC3D8)
# vectorized CSR assembly + direct LU / Ruge-Stuben AMG CG for thermal compliance and T fields.

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import pyamg
from scipy import sparse
from scipy.sparse import linalg as spla

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import HeatLoad
from hephaestus.modules.thermal.element import conductivity_matrix_unit


class ThermalSolverError(RuntimeError):
    """raised when conductivity matrix K_th is singular or CG fails to converge."""


@dataclass(frozen=True)
class ThermalFEAResult:
    T: np.ndarray
    max_temp_c: float
    min_temp_c: float
    delta_t_c: float
    thermal_compliance: float  # q^T dT (W*K)
    elem_ce: np.ndarray  # dT_e^T Ke_unit dT_e per element
    solver_used: str
    solve_time_s: float
    rel_residual: float


def build_heat_vector(
    grid: VoxelGrid,
    heat_loads: tuple[HeatLoad, ...] | list[HeatLoad],
    passive_void: np.ndarray | None = None,
) -> np.ndarray:
    """assemble global nodal heat rate vector q (shape (n_nodes,), units Watts)."""
    if not heat_loads:
        raise ValueError("heat_loads cannot be empty")
    q = np.zeros(grid.n_nodes, dtype=np.float64)
    for hl in heat_loads:
        if hl.kind == "surface":
            assert hl.face is not None
            nodes, weights = grid.region_nodes_and_weights(
                hl.face, hl.region, hl.box_min_mm, hl.box_max_mm
            )
            q[nodes] += weights * hl.power_w
        elif hl.kind == "volumetric":
            active = ~passive_void if passive_void is not None else np.ones(grid.n_elem, dtype=bool)
            n_active = int(np.sum(active))
            if n_active == 0:
                raise ValueError("zero active elements for volumetric heat load")
            q_per_node = (hl.power_w / n_active) / 8.0
            np.add.at(q, grid.elem_nodes[active], q_per_node)
        else:
            raise ValueError(f"unknown heat load kind {hl.kind!r}")
    return q


class ThermalFEASolver:
    """precomputes DC3D8 sparsity indices and unit conductivity matrix once per grid."""

    DIRECT_DOF_CUTOFF = 15_000

    def __init__(self, grid: VoxelGrid):
        self.grid = grid
        self.ke_unit = conductivity_matrix_unit(grid.dx, grid.dy, grid.dz)
        self._ke_flat = self.ke_unit.ravel()

        en = grid.elem_nodes  # (n_elem, 8)
        self._rows = np.repeat(en, 8, axis=1).ravel()
        self._cols = np.tile(en, (1, 8)).ravel()

    def assemble(self, k_elem: np.ndarray) -> sparse.csr_matrix:
        """assemble global conductivity matrix K_th in CSR format (n_nodes x n_nodes)."""
        if k_elem.shape != (self.grid.n_elem,):
            raise ValueError(f"k_elem shape {k_elem.shape} != ({self.grid.n_elem},)")
        if np.any(~np.isfinite(k_elem)) or np.any(k_elem <= 0.0):
            raise ThermalSolverError("k_elem must be strictly positive and finite")

        vals = (k_elem[:, None] * self._ke_flat[None, :]).ravel()
        K = sparse.coo_matrix(
            (vals, (self._rows, self._cols)),
            shape=(self.grid.n_nodes, self.grid.n_nodes),
        ).tocsr()
        K.sum_duplicates()
        return K

    def solve(
        self,
        k_elem: np.ndarray,
        q_vec: np.ndarray,
        sink_nodes: np.ndarray,
        sink_temp_c: float = 25.0,
        solver: str = "auto",
        rtol: float = 1e-8,
    ) -> ThermalFEAResult:
        """solve steady-state conduction K_th dT = q with Dirichlet T[sink_nodes] = sink_temp_c."""
        t0 = time.perf_counter()
        if q_vec.shape != (self.grid.n_nodes,):
            raise ValueError(f"q_vec shape {q_vec.shape} != ({self.grid.n_nodes},)")

        free_mask = np.ones(self.grid.n_nodes, dtype=bool)
        free_mask[sink_nodes] = False
        free_nodes = np.flatnonzero(free_mask)
        n_free = len(free_nodes)
        if n_free == 0:
            raise ThermalSolverError("zero free thermal nodes — everything is pinned to sink")

        K = self.assemble(k_elem)
        K_ff = K[free_nodes, :][:, free_nodes]
        q_f = q_vec[free_nodes]

        mode = solver
        if mode == "auto":
            mode = "direct" if n_free <= self.DIRECT_DOF_CUTOFF else "amg"

        dT_f = np.zeros(n_free, dtype=np.float64)
        if mode == "direct":
            lu = spla.splu(K_ff.tocsc())
            dT_f = lu.solve(q_f)
            used = "direct(splu)"
        elif mode == "amg":
            ml = pyamg.ruge_stuben_solver(K_ff)
            M = ml.aspreconditioner(cycle="V")
            dT_f, info = spla.cg(K_ff, q_f, rtol=rtol, atol=0.0, maxiter=500, M=M)
            if info != 0:
                raise ThermalSolverError(f"thermal AMG-CG failed to converge (info={info})")
            used = "amg(rs)+cg"
        else:
            raise ValueError(f"unknown thermal solver {solver!r} (expected auto/direct/amg)")

        q_norm = float(np.linalg.norm(q_f))
        res_norm = float(np.linalg.norm(K_ff @ dT_f - q_f))
        rel_res = res_norm / max(q_norm, 1e-30)
        if not np.isfinite(rel_res) or rel_res > max(1e-5, rtol * 100.0):
            raise ThermalSolverError(f"thermal solver residual {rel_res:.3e} blew tolerance")

        dT = np.zeros(self.grid.n_nodes, dtype=np.float64)
        dT[free_nodes] = dT_f
        T = sink_temp_c + dT

        dT_elem = dT[self.grid.elem_nodes]  # (n_elem, 8)
        elem_ce = np.einsum("ei,ei->e", dT_elem @ self.ke_unit, dT_elem)
        comp = float(np.dot(q_vec, dT))
        if not np.isfinite(comp) or comp <= 0.0:
            raise ThermalSolverError(f"bogus thermal compliance={comp!r}")

        max_t = float(np.max(T))
        min_t = float(np.min(T))
        return ThermalFEAResult(
            T=T,
            max_temp_c=max_t,
            min_temp_c=min_t,
            delta_t_c=max_t - sink_temp_c,
            thermal_compliance=comp,
            elem_ce=elem_ce,
            solver_used=used,
            solve_time_s=time.perf_counter() - t0,
            rel_residual=rel_res,
        )
