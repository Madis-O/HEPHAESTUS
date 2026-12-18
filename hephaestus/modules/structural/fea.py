#fea.py  3D hex voxel linear elasticity solver
# vectorized CSR assembly + direct LU / BSR(3x3) rigid-body-mode elasticity AMG + multi-load.

from __future__ import annotations

from dataclasses import dataclass, replace
import sys
import time

import numpy as np
import pyamg
from scipy import sparse
from scipy.sparse import linalg as spla

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Boundary, LoadCase, Spec
from hephaestus.modules.structural.element import stiffness_matrix_unit
from hephaestus.modules.structural.mgcg import MGCGSolver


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


@dataclass
class PreconditionerCache:
    """holds a reusable AMG preconditioner across tiny SIMP density steps."""

    M: object | None = None
    last_iters: int = 999
    age: int = 0

    def reset(self) -> None:
        self.M = None
        self.last_iters = 999
        self.age = 0


_AXIS_TO_COMP = {"x": 0, "y": 1, "z": 2}


def fixed_dofs_for_nodes(
    nodes: np.ndarray, axes: tuple[str, ...] = ("x", "y", "z")
) -> np.ndarray:
    """clamp selected translational DOFs (ux, uy, uz) on a given node array."""
    node_arr = np.asarray(nodes, dtype=np.int64)
    if len(node_arr) == 0:
        return np.empty(0, dtype=np.int64)
    comps = np.array([_AXIS_TO_COMP[a] for a in axes], dtype=np.int64)
    dofs = (3 * node_arr[:, None] + comps[None, :]).ravel()
    return np.unique(dofs)


def fixed_dofs_for_face(grid: VoxelGrid, fixed_face: str) -> np.ndarray:
    """clamp all 3 translational DOFs (ux, uy, uz) on every node of fixed_face."""
    return fixed_dofs_for_nodes(grid.face_nodes(fixed_face))


def fixed_dofs_for_boundary(grid: VoxelGrid, boundary: Boundary) -> np.ndarray:
    """clamp selected translational DOFs on boundary nodes (supports partial box clamps and rollers)."""
    return fixed_dofs_for_nodes(grid.boundary_nodes(boundary), boundary.fixed_axes)


def fixed_dofs_for_spec(grid: VoxelGrid, spec: Spec) -> np.ndarray:
    """collect unique fixed DOFs across [boundary] and any [[extra_boundaries]]."""
    parts = [fixed_dofs_for_boundary(grid, b) for b in spec.all_boundaries()]
    return np.unique(np.concatenate(parts)) if len(parts) > 1 else parts[0]


def _bore_load_vector(grid: VoxelGrid, lc: LoadCase) -> np.ndarray:
    """force + moment on a pin bore, smeared like a rigid hub (same as MCFD fem3d.ring_load).
    moment_nm is N*m, coords are mm, so x1000 to get N*mm."""
    nodes = grid.bore_nodes(lc)
    xyz = grid.node_coords[nodes]
    c = xyz.mean(axis=0)
    r = xyz - c  # around the node centroid so the twist part adds no net force
    F = np.asarray(lc.force_n, dtype=np.float64)
    M = 1000.0 * np.asarray(lc.moment_nm, dtype=np.float64) + np.cross(np.asarray(lc.center_mm) - c, F)
    inertia = (r**2).sum() * np.eye(3) - r.T @ r
    w = np.linalg.solve(inertia, M)
    fn = F / len(nodes) + np.cross(w, r)
    f = np.zeros(grid.n_dof, dtype=np.float64)
    for d in range(3):
        f[3 * nodes + d] = fn[:, d]
    return f


def _single_load_vector(grid: VoxelGrid, lc: LoadCase) -> np.ndarray:
    if lc.region == "bore":
        return _bore_load_vector(grid, lc)
    f = np.zeros(grid.n_dof, dtype=np.float64)
    nodes, weights = grid.load_nodes(lc)
    fx, fy, fz = lc.force_n
    f[3 * nodes + 0] = weights * fx
    f[3 * nodes + 1] = weights * fy
    f[3 * nodes + 2] = weights * fz
    return f


def build_load_vectors(
    grid: VoxelGrid, loads: tuple[LoadCase, ...] | list[LoadCase]
) -> list[tuple[LoadCase, np.ndarray]]:
    """build one global force vector per independent load case or grouped load set."""
    out: list[tuple[LoadCase, np.ndarray]] = []
    group_idx: dict[str, int] = {}
    for lc in loads:
        vec = _single_load_vector(grid, lc)
        if lc.group is None:
            out.append((lc, vec))
            continue
        idx = group_idx.get(lc.group)
        if idx is None:
            group_idx[lc.group] = len(out)
            out.append((replace(lc, name=lc.group), vec))
        else:
            rep_lc, acc = out[idx]
            out[idx] = (rep_lc, acc + vec)
    return out


def build_load_vector(grid: VoxelGrid, loads: tuple[LoadCase, ...] | list[LoadCase]) -> np.ndarray:
    """sum all load cases into a single combined nodal force vector (shape 3*n_nodes)."""
    f = np.zeros(grid.n_dof, dtype=np.float64)
    for _, fk in build_load_vectors(grid, loads):
        f += fk
    return f


def _rigid_body_modes(coords: np.ndarray) -> np.ndarray:
    """exact 6 rigid-body modes (3 translations + 3 rotations) for 3x3 elasticity AMG."""
    n_nodes = len(coords)
    c = coords - np.mean(coords, axis=0, keepdims=True)
    B = np.zeros((3 * n_nodes, 6), dtype=np.float64)
    B[0::3, 0] = 1.0
    B[1::3, 1] = 1.0
    B[2::3, 2] = 1.0
    B[0::3, 3] = -c[:, 1]
    B[1::3, 3] = c[:, 0]
    B[1::3, 4] = -c[:, 2]
    B[2::3, 4] = c[:, 1]
    B[2::3, 5] = -c[:, 0]
    B[0::3, 5] = c[:, 2]
    return B


class FEASolver:
    """precomputes unit Ke once per grid and lazily builds sparsity/RBM data only if needed."""

    DIRECT_DOF_CUTOFF = 8_000

    def __init__(self, grid: VoxelGrid, nu: float):
        self.grid = grid
        self.nu = float(nu)
        self.ke_unit = stiffness_matrix_unit(grid.dx, grid.dy, grid.dz, self.nu)
        self._ke_flat = self.ke_unit.ravel()
        self._rbm: np.ndarray | None = None
        self._mgcg_cache: dict[bytes, MGCGSolver] = {}
        self._direct_cache: tuple[np.ndarray, bytes, object] | None = None
        self.mgcg_fallbacks = 0
        self._fallback_warned: set[str] = set()
        self._rows: np.ndarray | None = None
        self._cols: np.ndarray | None = None

    def assemble(self, E_elem: np.ndarray) -> sparse.csr_matrix:
        """assemble global stiffness matrix K in CSR format."""
        if E_elem.shape != (self.grid.n_elem,):
            raise ValueError(f"E_elem shape {E_elem.shape} != ({self.grid.n_elem},)")
        if np.any(~np.isfinite(E_elem)) or np.any(E_elem <= 0.0):
            raise SolverError("E_elem must be strictly positive and finite (no zero stiffness!)")

        if self._rows is None or self._cols is None:
            # prebuild global COO row/col indices only when sparse assembly is actually used
            dofs = self.grid.elem_dofs  # (n_elem, 24)
            self._rows = np.repeat(dofs, 24, axis=1).ravel()
            self._cols = np.tile(dofs, (1, 24)).ravel()

        vals = (E_elem[:, None] * self._ke_flat[None, :]).ravel()
        K = sparse.coo_matrix(
            (vals, (self._rows, self._cols)),
            shape=(self.grid.n_dof, self.grid.n_dof),
        ).tocsr()
        K.sum_duplicates()
        return K

    def _build_amg_precond(
        self, K_dir: sparse.bsr_matrix, free_mask: np.ndarray
    ) -> object:
        # 3x3 nodal blocks + 6 rigid-body modes keeps AMG fast even under 1e-9 SIMP void contrast
        if self._rbm is None:
            self._rbm = _rigid_body_modes(self.grid.node_coords)
        B_bc = self._rbm.copy()
        B_bc[~free_mask, :] = 0.0
        ml = pyamg.smoothed_aggregation_solver(
            K_dir,
            B=B_bc,
            symmetry="symmetric",
            strength="symmetric",
            smooth=("energy", {"krylov": "cg"}),
        )
        return ml.aspreconditioner(cycle="V")

    def solve_many(
        self,
        E_elem: np.ndarray,
        load_vectors: list[np.ndarray] | tuple[np.ndarray, ...],
        fixed_dofs: np.ndarray,
        solver: str = "auto",
        u0_list: list[np.ndarray] | None = None,
        rtol: float = 1e-7,
        precond_cache: PreconditionerCache | None = None,
        require_positive_compliance: bool = True,
    ) -> list[FEAResult]:
        """solve K u_k = f_k for all load cases using ONE assembly and ONE setup/factorization."""
        t_all = time.perf_counter()
        if not load_vectors:
            raise ValueError("load_vectors cannot be empty")
        for idx, f in enumerate(load_vectors):
            if f.shape != (self.grid.n_dof,):
                raise ValueError(f"load_vectors[{idx}] shape {f.shape} != ({self.grid.n_dof},)")

        free_mask = np.ones(self.grid.n_dof, dtype=bool)
        free_mask[fixed_dofs] = False
        free_dofs = np.flatnonzero(free_mask)
        n_free = len(free_dofs)
        if n_free == 0:
            raise SolverError("zero free DOFs — everything is clamped!")

        mode = solver
        if mode == "auto":
            mode = "direct" if n_free <= self.DIRECT_DOF_CUTOFF else "mgcg"

        if mode == "mgcg":
            if np.any(~np.isfinite(E_elem)) or np.any(E_elem <= 0.0):
                raise SolverError("E_elem must be strictly positive and finite (no zero stiffness!)")
            key = fixed_dofs.tobytes()
            mg = self._mgcg_cache.get(key)
            if mg is None:
                mg = MGCGSolver(self.grid, self.nu, fixed_dofs)
                self._mgcg_cache[key] = mg

            if mg.supported:
                mg.prepare(E_elem)
                mg_results: list[FEAResult] = []
                mg_ok = True
                if len(load_vectors) >= 2:
                    t_b0 = time.perf_counter()
                    batch_out = mg.solve_batch(load_vectors, u0_list=u0_list, rtol=rtol)
                    dt_batch = time.perf_counter() - t_b0
                    if batch_out is None:
                        mg_ok = False
                    else:
                        per_load_s = dt_batch / len(load_vectors)
                        for k, (f, (u, _, rel_res)) in enumerate(zip(load_vectors, batch_out)):
                            if np.any(~np.isfinite(u)):
                                mg_ok = False
                                break
                            elem_ce = mg.elem_ce(u)
                            comp = float(np.dot(f, u))
                            if not np.isfinite(comp) or (require_positive_compliance and comp <= 0.0):
                                raise SolverError(f"bogus compliance={comp!r} on load {k}")
                            mg_results.append(
                                FEAResult(
                                    u=u,
                                    compliance=comp,
                                    elem_ce=elem_ce,
                                    solver_used="mgcg(c99+omp)",
                                    solve_time_s=per_load_s,
                                    rel_residual=rel_res,
                                )
                            )
                else:
                    for k, f in enumerate(load_vectors):
                        t_k = time.perf_counter() if k > 0 else t_all
                        u0 = None if u0_list is None else u0_list[k]
                        out = mg.solve_one(f, u0=u0, rtol=rtol)
                        if out is None:
                            mg_ok = False
                            break
                        u, _, rel_res = out
                        if np.any(~np.isfinite(u)):
                            mg_ok = False
                            break
                        elem_ce = mg.elem_ce(u)
                        comp = float(np.dot(f, u))
                        if not np.isfinite(comp) or (require_positive_compliance and comp <= 0.0):
                            raise SolverError(f"bogus compliance={comp!r} on load {k}")
                        mg_results.append(
                            FEAResult(
                                u=u,
                                compliance=comp,
                                elem_ce=elem_ce,
                                solver_used="mgcg(c99+omp)",
                                solve_time_s=time.perf_counter() - t_k,
                                rel_residual=rel_res,
                            )
                        )
                if mg_ok:
                    return mg_results
            if solver == "mgcg":
                raise SolverError("matrix-free MGCG unsupported or failed to converge on this grid")
            # fallback to amg, but say so. this ate most of the thigh runtime while nobody knew
            reason = (
                "didn't converge in 250 PCG its"
                if mg.supported
                else "unsupported here (needs a lib, a full-face clamp and a grid that halves)"
            )
            self.mgcg_fallbacks += 1
            if reason not in self._fallback_warned:
                self._fallback_warned.add(reason)
                print(f"[fea] WARNING mgcg {reason} -> falling back to amg (slow)", file=sys.stderr, flush=True)
            mode = "amg"

        K = self.assemble(E_elem)
        results: list[FEAResult] = []

        if mode == "direct":
            fix_key = fixed_dofs.tobytes()
            if (
                self._direct_cache is not None
                and self._direct_cache[1] == fix_key
                and np.array_equal(self._direct_cache[0], E_elem)
            ):
                lu = self._direct_cache[2]
                K_ff = None
            else:
                K_ff = K[free_dofs, :][:, free_dofs].tocsc()
                lu = spla.splu(K_ff)
                self._direct_cache = (E_elem.copy(), fix_key, lu)

            solver_used = "direct(splu)"
            for k, f in enumerate(load_vectors):
                t_k = time.perf_counter() if k > 0 else t_all
                f_f = f[free_dofs]
                f_norm = float(np.linalg.norm(f_f))
                if f_norm == 0.0:
                    if not require_positive_compliance:
                        results.append(
                            FEAResult(
                                u=np.zeros(self.grid.n_dof, dtype=np.float64),
                                compliance=0.0,
                                elem_ce=np.zeros(self.grid.n_elem, dtype=np.float64),
                                solver_used=solver_used,
                                solve_time_s=time.perf_counter() - t_k,
                                rel_residual=0.0,
                            )
                        )
                        continue
                    raise SolverError(f"load {k} has zero free-DOF force (load fell on clamp?)")
                u_f = lu.solve(f_f)
                if np.any(~np.isfinite(u_f)):
                    raise SolverError(f"{solver_used} returned NaN/Inf displacements")
                if K_ff is None:
                    K_ff = K[free_dofs, :][:, free_dofs].tocsc()
                # 1 step of iterative refinement kills 1e-9 SIMP condition-number precision loss in 0.2 ms
                res_vec = f_f - K_ff @ u_f
                u_f = u_f + lu.solve(res_vec)
                rel_res = float(np.linalg.norm(K_ff @ u_f - f_f) / f_norm)
                if not np.isfinite(rel_res) or rel_res > 1e-5:
                    raise SolverError(f"{solver_used} residual too high: {rel_res:.3e} > 1e-5")

                u = np.zeros(self.grid.n_dof, dtype=np.float64)
                u[free_dofs] = u_f
                u_elem = u[self.grid.elem_dofs]
                elem_ce = np.einsum("ei,ei->e", u_elem, u_elem @ self.ke_unit)
                comp = float(np.dot(f, u))
                if not np.isfinite(comp) or (require_positive_compliance and comp <= 0.0):
                    raise SolverError(f"bogus compliance={comp!r} on load {k}")
                results.append(
                    FEAResult(
                        u=u,
                        compliance=comp,
                        elem_ce=elem_ce,
                        solver_used=solver_used,
                        solve_time_s=time.perf_counter() - t_k,
                        rel_residual=rel_res,
                    )
                )
            return results

        if mode != "amg":
            raise ValueError(f"unknown solver mode {solver!r} (expected auto|direct|amg|mgcg)")

        # full-DOF Dirichlet matrix keeps 3x3 nodal block alignment intact for BSR AMG
        free_f = free_mask.astype(np.float64)
        D_free = sparse.diags(free_f)
        diag_fix = sparse.diags((~free_mask).astype(np.float64) * float(np.max(E_elem)))
        K_dir = (D_free @ K @ D_free + diag_fix).tobsr(blocksize=(3, 3))

        M = None
        reused = False
        if (
            precond_cache is not None
            and precond_cache.M is not None
            and precond_cache.last_iters <= 25
            and precond_cache.age < 8
        ):
            M = precond_cache.M
            reused = True
        else:
            M = self._build_amg_precond(K_dir, free_mask)
            if precond_cache is not None:
                precond_cache.M = M
                precond_cache.age = 0

        solver_used = "amg+bsr3"
        max_iters_seen = 0

        for k, f in enumerate(load_vectors):
            t_k = time.perf_counter() if k > 0 else t_all
            f_dir = f * free_f
            f_norm = float(np.linalg.norm(f_dir))
            if f_norm == 0.0:
                raise SolverError(f"load {k} has zero free-DOF force (load fell on clamp?)")

            x0 = None if u0_list is None else (u0_list[k] * free_f)
            iters = [0]

            def _cb(_: np.ndarray) -> None:
                iters[0] += 1

            maxit = 45 if reused else 400
            u, info = spla.cg(K_dir, f_dir, x0=x0, rtol=rtol, maxiter=maxit, M=M, callback=_cb)

            # if stale cached preconditioner struggled, rebuild once and finish cleanly
            if info != 0 and reused:
                M = self._build_amg_precond(K_dir, free_mask)
                reused = False
                if precond_cache is not None:
                    precond_cache.M = M
                    precond_cache.age = 0
                iters[0] = 0
                u, info = spla.cg(K_dir, f_dir, x0=x0, rtol=rtol, maxiter=400, M=M, callback=_cb)

            if info != 0:
                raise SolverError(f"BSR3-AMG PCG failed to converge on load {k} (cg info={info})")
            if np.any(~np.isfinite(u)):
                raise SolverError(f"{solver_used} returned NaN/Inf displacements")

            u[~free_mask] = 0.0
            rel_res = float(np.linalg.norm(K_dir @ u - f_dir) / f_norm)
            if not np.isfinite(rel_res) or rel_res > 1e-5:
                raise SolverError(f"{solver_used} residual too high: {rel_res:.3e} > 1e-5")

            max_iters_seen = max(max_iters_seen, iters[0])
            u_elem = u[self.grid.elem_dofs]
            elem_ce = np.einsum("ei,ei->e", u_elem, u_elem @ self.ke_unit)
            comp = float(np.dot(f, u))
            if not np.isfinite(comp) or (require_positive_compliance and comp <= 0.0):
                raise SolverError(f"bogus compliance={comp!r} on load {k}")

            results.append(
                FEAResult(
                    u=u,
                    compliance=comp,
                    elem_ce=elem_ce,
                    solver_used=solver_used,
                    solve_time_s=time.perf_counter() - t_k,
                    rel_residual=rel_res,
                )
            )

        if precond_cache is not None:
            precond_cache.last_iters = max_iters_seen
            precond_cache.age += 1

        return results

    def solve(
        self,
        E_elem: np.ndarray,
        f: np.ndarray,
        fixed_dofs: np.ndarray,
        solver: str = "auto",
        u0: np.ndarray | None = None,
        rtol: float = 1e-8,
    ) -> FEAResult:
        """solve single K u = f on free DOFs, check residual, and return compliance + u_e^T Ke u_e."""
        u0_list = None if u0 is None else [u0]
        return self.solve_many(
            E_elem=E_elem,
            load_vectors=[f],
            fixed_dofs=fixed_dofs,
            solver=solver,
            u0_list=u0_list,
            rtol=rtol,
        )[0]

    def solve_rhs(
        self,
        E_elem: np.ndarray,
        rhs: np.ndarray,
        fixed_dofs: np.ndarray,
        solver: str = "auto",
        rtol: float = 1e-7,
    ) -> np.ndarray:
        """solve K x = rhs for arbitrary RHS (e.g. adjoint sensitivity systems)."""
        return self.solve_many(
            E_elem=E_elem,
            load_vectors=[rhs],
            fixed_dofs=fixed_dofs,
            solver=solver,
            rtol=rtol,
            require_positive_compliance=False,
        )[0].u
