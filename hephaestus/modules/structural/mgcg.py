#mgcg.py  C99/OpenMP matrix-free 3D geometric multigrid PCG solver
# compiles c3d8_kernel.c once on demand and solves 12k-96k voxel systems in O(N) RAM.

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural.element import stiffness_matrix_unit

_C_DBL_PTR = ctypes.POINTER(ctypes.c_double)
_C_U8_PTR = ctypes.POINTER(ctypes.c_uint8)

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_FAILED = False
_LIB_META: dict[str, object] = {
    "available": False,
    "library_path": None,
    "openmp_enabled": False,
    "compiler": None,
}


def mgcg_status() -> dict[str, object]:
    """compile/load kernel if needed and report C99/OpenMP MGCG availability."""
    lib = _compile_and_load_lib()
    meta = dict(_LIB_META)
    if lib is not None and hasattr(lib, "c3d8_has_openmp"):
        meta["openmp_enabled"] = bool(lib.c3d8_has_openmp())
    return meta


def _compile_and_load_lib() -> ctypes.CDLL | None:
    """compile c3d8_kernel.c with OpenMP if available; cache shared lib in _build/."""
    global _LIB_CACHE, _LIB_FAILED
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if _LIB_FAILED:
        return None

    here = Path(__file__).resolve().parent
    src = here / "c3d8_kernel.c"
    build_dir = here / "_build"
    build_dir.mkdir(exist_ok=True)
    sys_name = platform.system()
    if sys_name == "Darwin":
        ext = ".dylib"
    elif sys_name == "Windows":
        ext = ".dll"
    else:
        ext = ".so"
    lib_path = build_dir / f"libc3d8{ext}"

    used_cc: str | None = None
    needs_build = (not lib_path.is_file()) or (src.stat().st_mtime > lib_path.stat().st_mtime)
    if needs_build:
        cmds: list[tuple[str, list[str]]] = []
        if sys_name == "Darwin":
            cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
            if cc:
                omp_inc = Path("/opt/homebrew/opt/libomp/include")
                omp_lib = Path("/opt/homebrew/opt/libomp/lib")
                if omp_inc.is_dir() and omp_lib.is_dir():
                    cmds.append(
                        (
                            cc,
                            [
                                cc, "-O3", "-mcpu=native", "-shared", "-fPIC",
                                "-Xpreprocessor", "-fopenmp",
                                f"-I{omp_inc}", f"-L{omp_lib}", "-lomp",
                                str(src), "-o", str(lib_path),
                            ],
                        )
                    )
                cmds.append((cc, [cc, "-O3", "-mcpu=native", "-shared", "-fPIC", str(src), "-o", str(lib_path)]))
        elif sys_name == "Windows":
            for cc_name in ("clang", "gcc"):
                cc = shutil.which(cc_name)
                if cc:
                    cmds.append((cc, [cc, "-O3", "-shared", "-fopenmp", str(src), "-o", str(lib_path)]))
                    cmds.append((cc, [cc, "-O3", "-shared", str(src), "-o", str(lib_path)]))
            cl = shutil.which("cl")
            if cl:
                cmds.append((cl, [cl, "/nologo", "/O2", "/LD", "/openmp", str(src), f"/Fe:{lib_path}"]))
                cmds.append((cl, [cl, "/nologo", "/O2", "/LD", str(src), f"/Fe:{lib_path}"]))
        else:
            cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
            if cc:
                cmds.append((cc, [cc, "-O3", "-march=native", "-shared", "-fPIC", "-fopenmp", str(src), "-o", str(lib_path)]))
                cmds.append((cc, [cc, "-O3", "-shared", "-fPIC", str(src), "-o", str(lib_path)]))

        if not cmds:
            _LIB_FAILED = True
            return None

        built = False
        for cc_used, cmd in cmds:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and lib_path.is_file():
                built = True
                used_cc = cc_used
                break
        if not built:
            _LIB_FAILED = True
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        _LIB_FAILED = True
        return None

    if hasattr(lib, "c3d8_has_openmp"):
        lib.c3d8_has_openmp.restype = ctypes.c_int

    _LIB_META["available"] = True
    _LIB_META["library_path"] = str(lib_path)
    _LIB_META["compiler"] = used_cc or "cached"

    lib.c3d8_matvec.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR,
    ]
    lib.c3d8_block_diag_inv.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_apply_dinv.argtypes = [
        ctypes.c_int, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR, _C_DBL_PTR, ctypes.c_double,
    ]
    lib.c3d8_block_jacobi_smooth.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, ctypes.c_double, ctypes.c_int,
    ]
    lib.c3d8_restrict.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR,
    ]
    lib.c3d8_prolong_add.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR,
    ]
    lib.c3d8_elem_ce.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
    ]

    _LIB_CACHE = lib
    return lib


def _dptr(arr: np.ndarray):
    return arr.ctypes.data_as(_C_DBL_PTR)


def _u8ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_C_U8_PTR)


@dataclass
class _MGLevel:
    grid: VoxelGrid
    ke_unit: np.ndarray
    free_mask: np.ndarray        # uint8 (n_dof,)
    free_dofs: np.ndarray        # int64
    stride_to_next: tuple[int, int, int] | None
    d_inv: np.ndarray | None     # float64 (9*n_nodes,)
    b_buf: np.ndarray
    x_buf: np.ndarray
    r_buf: np.ndarray
    e_elem: np.ndarray | None = None
    coarse_rows: np.ndarray | None = None
    coarse_cols: np.ndarray | None = None
    coarse_lu: object | None = None


class MGCGSolver:
    """matrix-free C99/OpenMP geometric multigrid PCG solver for regular hex voxel grids."""

    OMEGA = 0.55
    N_SMOOTH = 2

    def __init__(self, grid: VoxelGrid, nu: float, fixed_dofs: np.ndarray):
        self.grid = grid
        self.nu = float(nu)
        self.lib = _compile_and_load_lib()
        self.levels: list[_MGLevel] = []
        self.supported = False

        if self.lib is None:
            return

        fixed_face = self._infer_fixed_face(grid, fixed_dofs)
        if fixed_face is None:
            return

        # build anisotropic geometric hierarchy until small enough for instant direct coarse LU
        cur = grid
        cur_fixed = fixed_dofs
        while True:
            ke_u = np.ascontiguousarray(stiffness_matrix_unit(cur.dx, cur.dy, cur.dz, self.nu), dtype=np.float64)
            fmask = np.ones(cur.n_dof, dtype=np.uint8)
            fmask[cur_fixed] = 0
            fdofs = np.flatnonzero(fmask)

            sx = 2 if (cur.nx >= 4 and cur.nx % 2 == 0) else 1
            sy = 2 if (cur.ny >= 4 and cur.ny % 2 == 0) else 1
            sz = 2 if (cur.nz >= 4 and cur.nz % 2 == 0) else 1
            can_coarsen = (sx > 1 or sy > 1 or sz > 1) and cur.n_dof > 600

            if not can_coarsen:
                dofs = cur.elem_dofs
                rows = np.repeat(dofs, 24, axis=1).ravel()
                cols = np.tile(dofs, (1, 24)).ravel()
                self.levels.append(
                    _MGLevel(
                        grid=cur,
                        ke_unit=ke_u,
                        free_mask=fmask,
                        free_dofs=fdofs,
                        stride_to_next=None,
                        d_inv=None,
                        b_buf=np.zeros(cur.n_dof, dtype=np.float64),
                        x_buf=np.zeros(cur.n_dof, dtype=np.float64),
                        r_buf=np.zeros(cur.n_dof, dtype=np.float64),
                        coarse_rows=rows,
                        coarse_cols=cols,
                    )
                )
                break

            self.levels.append(
                _MGLevel(
                    grid=cur,
                    ke_unit=ke_u,
                    free_mask=fmask,
                    free_dofs=fdofs,
                    stride_to_next=(sx, sy, sz),
                    d_inv=np.zeros(9 * cur.n_nodes, dtype=np.float64),
                    b_buf=np.zeros(cur.n_dof, dtype=np.float64),
                    x_buf=np.zeros(cur.n_dof, dtype=np.float64),
                    r_buf=np.zeros(cur.n_dof, dtype=np.float64),
                )
            )
            cur = VoxelGrid(
                cur.nx // sx,
                cur.ny // sy,
                cur.nz // sz,
                dx=cur.dx * sx,
                dy=cur.dy * sy,
                dz=cur.dz * sz,
            )
            nodes_c = cur.face_nodes(fixed_face)
            cur_fixed = np.empty(3 * len(nodes_c), dtype=np.int64)
            cur_fixed[0::3] = 3 * nodes_c
            cur_fixed[1::3] = 3 * nodes_c + 1
            cur_fixed[2::3] = 3 * nodes_c + 2

        self.supported = len(self.levels) >= 2

    @staticmethod
    def _infer_fixed_face(grid: VoxelGrid, fixed_dofs: np.ndarray) -> str | None:
        for face in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
            nodes = grid.face_nodes(face)
            expected = np.empty(3 * len(nodes), dtype=np.int64)
            expected[0::3] = 3 * nodes
            expected[1::3] = 3 * nodes + 1
            expected[2::3] = 3 * nodes + 2
            expected.sort()
            if len(expected) == len(fixed_dofs) and np.array_equal(expected, fixed_dofs):
                return face
        return None

    def prepare(self, E_elem: np.ndarray) -> None:
        """rediscretize coarse stiffness fields, invert 3x3 smoother blocks, factorize coarse LU."""
        cur_e = np.ascontiguousarray(E_elem, dtype=np.float64)
        for lvl in self.levels:
            lvl.e_elem = cur_e
            g = lvl.grid
            if lvl.stride_to_next is None:
                vals = (cur_e[:, None] * lvl.ke_unit.ravel()[None, :]).ravel()
                K = sparse.coo_matrix((vals, (lvl.coarse_rows, lvl.coarse_cols)), shape=(g.n_dof, g.n_dof)).tocsr()
                K.sum_duplicates()
                fd = lvl.free_dofs
                K_ff = K[fd, :][:, fd].tocsc()
                lvl.coarse_lu = spla.splu(K_ff)
            else:
                self.lib.c3d8_block_diag_inv(
                    g.nx, g.ny, g.nz,
                    _dptr(lvl.ke_unit), _dptr(cur_e), _u8ptr(lvl.free_mask), _dptr(lvl.d_inv),
                )
                sx, sy, sz = lvl.stride_to_next
                cnx, cny, cnz = g.nx // sx, g.ny // sy, g.nz // sz
                e_3d = np.reshape(cur_e, (g.nx, g.ny, g.nz), order="F")
                e_blk = np.reshape(e_3d, (cnx, sx, cny, sy, cnz, sz), order="F")
                cur_e = np.ascontiguousarray(np.mean(e_blk, axis=(1, 3, 5)).reshape(-1, order="F"))

    def _v_cycle(self, lvl_idx: int, b: np.ndarray, x: np.ndarray) -> None:
        lvl = self.levels[lvl_idx]
        g = lvl.grid

        if lvl.stride_to_next is None:
            fd = lvl.free_dofs
            x.fill(0.0)
            x[fd] = lvl.coarse_lu.solve(b[fd])
            return

        # sweep 0 from x=0 skips an extra matvec: x = omega * D_inv @ b
        self.lib.c3d8_apply_dinv(
            g.n_nodes, _dptr(lvl.d_inv), _u8ptr(lvl.free_mask), _dptr(b), _dptr(x), self.OMEGA
        )
        if self.N_SMOOTH > 1:
            self.lib.c3d8_block_jacobi_smooth(
                g.nx, g.ny, g.nz,
                _dptr(lvl.ke_unit), _dptr(lvl.e_elem), _u8ptr(lvl.free_mask), _dptr(lvl.d_inv),
                _dptr(b), _dptr(x), _dptr(lvl.r_buf), self.OMEGA, self.N_SMOOTH - 1,
            )

        # residual r = b - K x
        self.lib.c3d8_matvec(
            g.nx, g.ny, g.nz,
            _dptr(lvl.ke_unit), _dptr(lvl.e_elem), _dptr(x), _dptr(lvl.r_buf), _u8ptr(lvl.free_mask),
        )
        np.subtract(b, lvl.r_buf, out=lvl.r_buf)

        # restrict -> recurse -> prolongate
        sx, sy, sz = lvl.stride_to_next
        nxt = self.levels[lvl_idx + 1]
        self.lib.c3d8_restrict(
            g.nx, g.ny, g.nz, sx, sy, sz,
            _dptr(lvl.r_buf), _dptr(nxt.b_buf), _u8ptr(nxt.free_mask),
        )
        self._v_cycle(lvl_idx + 1, nxt.b_buf, nxt.x_buf)
        self.lib.c3d8_prolong_add(
            g.nx, g.ny, g.nz, sx, sy, sz,
            _dptr(nxt.x_buf), _dptr(x), _u8ptr(lvl.free_mask),
        )

        # symmetric post-smoothing
        self.lib.c3d8_block_jacobi_smooth(
            g.nx, g.ny, g.nz,
            _dptr(lvl.ke_unit), _dptr(lvl.e_elem), _u8ptr(lvl.free_mask), _dptr(lvl.d_inv),
            _dptr(b), _dptr(x), _dptr(lvl.r_buf), self.OMEGA, self.N_SMOOTH,
        )

    def matvec(self, x: np.ndarray, y: np.ndarray) -> None:
        lvl0 = self.levels[0]
        g = lvl0.grid
        self.lib.c3d8_matvec(
            g.nx, g.ny, g.nz,
            _dptr(lvl0.ke_unit), _dptr(lvl0.e_elem), _dptr(x), _dptr(y), _u8ptr(lvl0.free_mask),
        )

    def elem_ce(self, u: np.ndarray) -> np.ndarray:
        lvl0 = self.levels[0]
        g = lvl0.grid
        out = np.empty(g.n_elem, dtype=np.float64)
        self.lib.c3d8_elem_ce(g.nx, g.ny, g.nz, _dptr(lvl0.ke_unit), _dptr(u), _dptr(out))
        return out

    def solve_one(
        self, f: np.ndarray, u0: np.ndarray | None = None, rtol: float = 1e-6, maxiter: int = 250
    ) -> tuple[np.ndarray, int, float] | None:
        """matrix-free PCG with geometric V-cycle preconditioner; returns None if not converged."""
        lvl0 = self.levels[0]
        fmask_bool = lvl0.free_mask.astype(bool)
        b = np.where(fmask_bool, f, 0.0)
        b_norm = float(np.linalg.norm(b))
        if b_norm == 0.0:
            return None

        u = np.where(fmask_bool, u0, 0.0) if u0 is not None else np.zeros_like(b)
        Ap = np.empty_like(b)
        z = np.empty_like(b)

        self.matvec(u, Ap)
        r = b - Ap
        rel = float(np.linalg.norm(r) / b_norm)
        if rel <= rtol:
            return u, 0, rel

        self._v_cycle(0, r, z)
        p = z.copy()
        rz = float(np.dot(r, z))
        if not np.isfinite(rz) or rz <= 0.0:
            return None

        tol_abs = rtol * b_norm
        for it in range(1, maxiter + 1):
            self.matvec(p, Ap)
            pAp = float(np.dot(p, Ap))
            if not np.isfinite(pAp) or pAp <= 0.0:
                return None
            alpha = rz / pAp
            u += alpha * p
            r -= alpha * Ap

            r_norm = float(np.linalg.norm(r))
            if r_norm <= tol_abs:
                # check true residual against K u - b to guard against drift
                self.matvec(u, Ap)
                true_rel = float(np.linalg.norm(b - Ap) / b_norm)
                if true_rel <= max(1e-5, 5.0 * rtol):
                    return u, it, true_rel
                r = b - Ap

            self._v_cycle(0, r, z)
            rz_new = float(np.dot(r, z))
            if not np.isfinite(rz_new) or rz_new <= 0.0:
                return None
            p = z + (rz_new / rz) * p
            rz = rz_new

        return None
