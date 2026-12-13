#fea.py  3D hex voxel linear elasticity solver
# vectorized CSR assembly + hybrid direct (spsolve) / O(N) AMG-PCG linear solve.

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import pyamg
from scipy import sparse
from scipy.sparse import linalg as spla

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import LoadCase
from hephaestus.modules.structural.element import stiffness_matrix_unit


class SolverError(RuntimeError):
    """raised when K is busted, solver fails to converge, or residual blows past tolerance."""


@dataclass(frozen=True)
class FEAResult:
    u: np.ndarray
    compliance: float
    elem_ce: np.ndarray  # u_e^T Ke_unit u_e per element (sensitivity base)
    solver_used: str
    solve_time_s: float
    rel_residual: float


def fixed_dofs_for_face(grid: VoxelGrid, fixed_face: str) -> np.ndarray:
    """clamp all 3 translational DOFs (ux, uy, uz) on every node of fixed_face."""
    nodes = grid.face_nodes(fixed_face)
    dofs = np.empty(3 * len(nodes), dtype=np.int64)
    dofs[0::3] = 3 * nodes
    dofs[1::3] = 3 * nodes + 1
    dofs[2::3] = 3 * nodes + 2
    dofs.sort()
    return dofs


def build_load_vector(grid: VoxelGrid, loads: tuple[LoadCase, ...] | list[LoadCase]) -> np.ndarray:
    """sum all load cases into a global nodal force vector f (shape 3*n_nodes)."""
    f = np.zeros(grid.n_dof, dtype=np.float64)
    for lc in loads:
        nodes, weights = grid.region_nodes_and_weights(lc.face, lc.region)
        fx, fy, fz = lc.force_n
        f[3 * nodes + 0] += weights * fx
        f[3 * nodes + 1] += weights * fy
        f[3 * nodes + 2] += weights * fz
    return f


class FEASolver:
    """precomputes sparsity pattern and unit Ke once so SIMP loops don't rebuild indices."""

    DIRECT_DOF_CUTOFF = 15_000

    def __init__(self, grid: VoxelGrid, nu: float):
        self.grid = grid
        self.nu = float(nu)
        self.ke_unit = stiffness_matrix_unit(grid.dx, grid.dy, grid.dz, self.nu)
        self._ke_flat = self.ke_unit.ravel()

        # prebuild global COO row/col indices for every 24x24 entry of every element
        dofs = grid.elem_dofs  # (n_elem, 24)
        self._rows = np.repeat(dofs, 24, axis=1).ravel()
        self._cols = np.tile(dofs, (1, 24)).ravel()

    def assemble(self, E_elem: np.ndarray) -> sparse.csr_matrix:
        """assemble global stiffness matrix K in CSR format."""
        if E_elem.shape != (self.grid.n_elem,):
            raise ValueError(f"E_elem shape {E_elem.shape} != ({self.grid.n_elem},)")
        if np.any(~np.isfinite(E_elem)) or np.any(E_elem <= 0.0):
            raise SolverError("E_elem must be strictly positive and finite (no zero stiffness!)")

        vals = (E_elem[:, None] * self._ke_flat[None, :]).ravel()
        K = sparse.coo_matrix(
            (vals, (self._rows, self._cols)),
            shape=(self.grid.n_dof, self.grid.n_dof),
        ).tocsr()
        K.sum_duplicates()
        return K

    def solve(
        self,
        E_elem: np.ndarray,
        f: np.ndarray,
        fixed_dofs: np.ndarray,
        solver: str = "auto",
        u0: np.ndarray | None = None,
        rtol: float = 1e-8,
    ) -> FEAResult:
        """solve K u = f on free DOFs, check residual, and return compliance + u_e^T Ke u_e."""
        t0 = time.perf_counter()
        if f.shape != (self.grid.n_dof,):
            raise ValueError(f"load vector shape {f.shape} != ({self.grid.n_dof},)")

        K = self.assemble(E_elem)

        free_mask = np.ones(self.grid.n_dof, dtype=bool)
        free_mask[fixed_dofs] = False
        free_dofs = np.flatnonzero(free_mask)
        n_free = len(free_dofs)
        if n_free == 0:
            raise SolverError("zero free DOFs — everything is clamped!")

        K_ff = K[free_dofs, :][:, free_dofs].tocsr()
        f_f = f[free_dofs]
        f_norm = float(np.linalg.norm(f_f))
        if f_norm == 0.0:
            raise SolverError("free-DOF force vector is identically zero (load fell on clamp?)")

        mode = solver
        if mode == "auto":
            mode = "direct" if n_free <= self.DIRECT_DOF_CUTOFF else "amg"

        if mode == "direct":
            u_f = spla.spsolve(K_ff, f_f)
            solver_used = "direct(spsolve)"
        elif mode == "amg":
            # Smoothed Aggregation AMG + CG keeps memory O(N) on 8 GB RAM
            ml = pyamg.smoothed_aggregation_solver(K_ff)
            M = ml.aspreconditioner(cycle="V")
            x0 = None if u0 is None else u0[free_dofs]
            u_f, info = spla.cg(K_ff, f_f, x0=x0, rtol=rtol, maxiter=2000, M=M)
            if info != 0:
                raise SolverError(f"AMG-PCG failed to converge (scipy cg info={info})")
            solver_used = "amg+cg"
        else:
            raise ValueError(f"unknown solver mode {solver!r} (expected auto|direct|amg)")

        if np.any(~np.isfinite(u_f)):
            raise SolverError(f"{solver_used} returned NaN/Inf displacements")

        res = K_ff @ u_f - f_f
        rel_res = float(np.linalg.norm(res) / f_norm)
        if not np.isfinite(rel_res) or rel_res > 1e-5:
            raise SolverError(
                f"{solver_used} residual too high: {rel_res:.3e} > 1e-5 (ill-conditioned or broken BCs?)"
            )

        u = np.zeros(self.grid.n_dof, dtype=np.float64)
        u[free_dofs] = u_f

        # u_e^T Ke_unit u_e per element — needed for compliance and SIMP sensitivity
        u_elem = u[self.grid.elem_dofs]  # (n_elem, 24)
        ku_elem = u_elem @ self.ke_unit
        elem_ce = np.einsum("ei,ei->e", u_elem, ku_elem)
        compliance = float(np.dot(f, u))
        if compliance <= 0.0 or not np.isfinite(compliance):
            raise SolverError(f"bogus compliance={compliance!r} — check load vs clamp")

        dt = time.perf_counter() - t0
        return FEAResult(
            u=u,
            compliance=compliance,
            elem_ce=elem_ce,
            solver_used=solver_used,
            solve_time_s=dt,
            rel_residual=rel_res,
        )
