#mgcg.py  C99/OpenMP matrix-free 3D geometric multigrid PCG solver
# compiles c3d8_kernel.c once on demand and solves 12k-96k voxel systems in O(N) RAM.

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import os
import platform
import shutil
import subprocess
import time

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from hephaestus.core.grid import VoxelGrid
from hephaestus.modules.structural import galerkin
from hephaestus.modules.structural.element import stiffness_matrix_unit

_C_DBL_PTR = ctypes.POINTER(ctypes.c_double)
_C_FLT_PTR = ctypes.POINTER(ctypes.c_float)
_C_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
_C_I32_PTR = ctypes.POINTER(ctypes.c_int32)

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
            obj_path = build_dir / "c3d8_kernel.obj"
            cl = shutil.which("cl")
            if cl:
                cmds.append((cl, [cl, "/nologo", "/O2", "/LD", "/openmp", f"/Fo:{obj_path}", str(src), f"/Fe:{lib_path}"]))
                cmds.append((cl, [cl, "/nologo", "/O2", "/LD", f"/Fo:{obj_path}", str(src), f"/Fe:{lib_path}"]))
            else:
                vcvars_candidates = [
                    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
                    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
                    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
                    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
                ]
                for vcvars in vcvars_candidates:
                    if vcvars.is_file():
                        bat = build_dir / "_build_msvc.bat"
                        bat.write_text(
                            f'@echo off\r\n'
                            f'call "{vcvars}" >nul 2>&1 || exit /b 1\r\n'
                            f'cd /d "{build_dir}"\r\n'
                            f'cl /nologo /O2 /LD /openmp "/Fo:{obj_path}" "{src}" "/Fe:{lib_path}"\r\n',
                            encoding="utf-8",
                        )
                        bat_no_omp = build_dir / "_build_msvc_noomp.bat"
                        bat_no_omp.write_text(
                            f'@echo off\r\n'
                            f'call "{vcvars}" >nul 2>&1 || exit /b 1\r\n'
                            f'cd /d "{build_dir}"\r\n'
                            f'cl /nologo /O2 /LD "/Fo:{obj_path}" "{src}" "/Fe:{lib_path}"\r\n',
                            encoding="utf-8",
                        )
                        cmds.append((str(vcvars), ["cmd", "/c", str(bat)]))
                        cmds.append((str(vcvars), ["cmd", "/c", str(bat_no_omp)]))
                        break
            for cc_name in ("clang", "gcc"):
                cc = shutil.which(cc_name)
                if not cc and cc_name == "clang":
                    llvm_clang = Path(r"C:\Program Files\LLVM\bin\clang.exe")
                    if llvm_clang.is_file():
                        cc = str(llvm_clang)
                if cc:
                    cmds.append((cc, [cc, "-O3", "-shared", "-fopenmp", str(src), "-o", str(lib_path)]))
                    cmds.append((cc, [cc, "-O3", "-shared", str(src), "-o", str(lib_path)]))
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
    lib.c3d8_bsr3_residual.argtypes = [
        ctypes.c_int, _C_I32_PTR, _C_I32_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_bsr3_smooth.argtypes = [
        ctypes.c_int, _C_I32_PTR, _C_I32_PTR, _C_DBL_PTR,
        _C_U8_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
        ctypes.c_double, ctypes.c_int,
    ]
    lib.c3d8_bsr3_diag_inv.argtypes = [
        ctypes.c_int, _C_I32_PTR, _C_I32_PTR, _C_DBL_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_level0_down.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_U8_PTR,
    ]
    lib.c3d8_level0_up.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_DBL_PTR,
    ]
    lib.c3d8_bsr3_down.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_I32_PTR, _C_I32_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_U8_PTR,
    ]
    lib.c3d8_bsr3_up.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_I32_PTR, _C_I32_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_DBL_PTR,
    ]
    lib.c3d8_bsr3_lmax_est.argtypes = [
        ctypes.c_int, _C_I32_PTR, _C_I32_PTR, _C_DBL_PTR,
        _C_U8_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, ctypes.c_int,
    ]
    lib.c3d8_bsr3_lmax_est.restype = ctypes.c_double
    lib.c3d8_dot.argtypes = [ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR]
    lib.c3d8_dot.restype = ctypes.c_double
    lib.c3d8_mask_copy_norm2.argtypes = [ctypes.c_int, _C_U8_PTR, _C_DBL_PTR, _C_DBL_PTR]
    lib.c3d8_mask_copy_norm2.restype = ctypes.c_double
    lib.c3d8_sub_norm2.argtypes = [ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR]
    lib.c3d8_sub_norm2.restype = ctypes.c_double
    lib.c3d8_pcg_axpy_norm2.argtypes = [
        ctypes.c_int, ctypes.c_double, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_pcg_axpy_norm2.restype = ctypes.c_double
    lib.c3d8_pcg_xpby.argtypes = [ctypes.c_int, ctypes.c_double, _C_DBL_PTR, _C_DBL_PTR]
    lib.c3d8_ke_to_wh8.argtypes = [_C_DBL_PTR, _C_DBL_PTR]
    lib.c3d8_ke_wh8_apply.argtypes = [_C_DBL_PTR, ctypes.c_double, _C_DBL_PTR, _C_DBL_PTR]
    lib.c3d8_level0_down_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_FLT_PTR, _C_FLT_PTR, _C_U8_PTR, _C_FLT_PTR,
        _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_FLT_PTR, _C_U8_PTR,
    ]
    lib.c3d8_level0_up_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_FLT_PTR, _C_FLT_PTR, _C_U8_PTR, _C_FLT_PTR,
        _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_FLT_PTR,
    ]
    lib.c3d8_bsr3_down_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_I32_PTR, _C_I32_PTR, _C_FLT_PTR, _C_U8_PTR, _C_FLT_PTR,
        _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_FLT_PTR, _C_U8_PTR,
    ]
    lib.c3d8_bsr3_up_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_I32_PTR, _C_I32_PTR, _C_FLT_PTR, _C_U8_PTR, _C_FLT_PTR,
        _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_FLT_PTR,
    ]
    lib.c3d8_f64_to_f32_scaled.argtypes = [ctypes.c_int, ctypes.c_double, _C_DBL_PTR, _C_FLT_PTR]
    lib.c3d8_f32_to_f64_scaled.argtypes = [ctypes.c_int, ctypes.c_double, _C_FLT_PTR, _C_DBL_PTR]
    lib.c3d8_pcg_pr_dots.argtypes = [
        ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_matvec_batch_f64.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR, _C_U8_PTR,
    ]
    lib.c3d8_level0_down_batch_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_FLT_PTR, _C_FLT_PTR, _C_U8_PTR, _C_FLT_PTR,
        _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_FLT_PTR, _C_U8_PTR, _C_U8_PTR,
    ]
    lib.c3d8_level0_up_batch_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_FLT_PTR, _C_FLT_PTR, _C_U8_PTR, _C_FLT_PTR,
        _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_FLT_PTR, _C_U8_PTR,
    ]
    lib.c3d8_bsr3_down_batch_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_I32_PTR, _C_I32_PTR, _C_FLT_PTR, _C_U8_PTR, _C_FLT_PTR,
        _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_FLT_PTR, _C_U8_PTR, _C_U8_PTR,
    ]
    lib.c3d8_bsr3_up_batch_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_I32_PTR, _C_I32_PTR, _C_FLT_PTR, _C_U8_PTR, _C_FLT_PTR,
        _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, _C_FLT_PTR, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, _C_FLT_PTR, _C_U8_PTR,
    ]
    lib.c3d8_batch_sub_norm2_f64.argtypes = [
        ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_batch_dots_f64.argtypes = [
        ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_batch_pr_dots_f64.argtypes = [
        ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR, _C_DBL_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_batch_axpy_norm2_f64.argtypes = [
        ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
        _C_U8_PTR, _C_DBL_PTR,
    ]
    lib.c3d8_batch_xpby_f64.argtypes = [
        ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR, _C_U8_PTR,
    ]
    lib.c3d8_batch_f64_to_f32_scaled.argtypes = [
        ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_DBL_PTR, _C_FLT_PTR, _C_U8_PTR,
    ]
    lib.c3d8_batch_f32_to_f64_scaled.argtypes = [
        ctypes.c_int, ctypes.c_int, _C_DBL_PTR, _C_FLT_PTR, _C_DBL_PTR, _C_U8_PTR,
    ]
    if hasattr(lib, "c3d8_set_threads"):
        lib.c3d8_set_threads.argtypes = [ctypes.c_int]
        lib.c3d8_set_threads.restype = None

    _LIB_CACHE = lib
    return lib


# batch rebalance: parent writes a thread count into this file, we pick it up once per prepare().
# no env var set = nothing happens, old behaviour.
_THREADS_FILE_LAST = 0


def _poll_threads_file(lib: ctypes.CDLL) -> None:
    global _THREADS_FILE_LAST
    path = os.environ.get("HEPHAESTUS_THREADS_FILE")
    if not path or not hasattr(lib, "c3d8_set_threads"):
        return
    try:
        n = int(Path(path).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return  # file mid-write or gone, try again next iteration
    if n >= 1 and n != _THREADS_FILE_LAST:
        lib.c3d8_set_threads(n)
        _THREADS_FILE_LAST = n


def _dptr(arr: np.ndarray):
    return arr.ctypes.data_as(_C_DBL_PTR)


def _fptr(arr: np.ndarray):
    return arr.ctypes.data_as(_C_FLT_PTR)


def _u8ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_C_U8_PTR)


def _i32ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_C_I32_PTR)


def _csr_struct_matches(
    K: sparse.csr_matrix, indptr: np.ndarray | None, indices: np.ndarray | None
) -> bool:
    if indptr is None or indices is None:
        return False
    if K.indptr is indptr and K.indices is indices:
        return True
    return K.nnz == indices.size and np.array_equal(K.indptr, indptr) and np.array_equal(K.indices, indices)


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
    coarse_lu: object | None = None
    K_bc: sparse.csr_matrix | sparse.bsr_matrix | None = None    # galerkin levels (1+) only
    bsr_indptr: np.ndarray | None = None
    bsr_indices: np.ndarray | None = None
    bsr_data: np.ndarray | None = None
    bsr_dst_idx: np.ndarray | None = None
    bsr_src_idx: np.ndarray | None = None
    bsr_csr_all_valid: bool = False
    bsr_csr_nnz: int = -1
    bsr_csr_indptr: np.ndarray | None = None
    bsr_csr_indices: np.ndarray | None = None
    P: sparse.csr_matrix | None = None       # prolongation to this level from the next one
    PT: sparse.csr_matrix | None = None      # cached transpose P^T in CSR for prepare()
    ke_wh8: np.ndarray | None = None         # precomputed 8x(3x3) Walsh-Hadamard blocks (72 doubles)
    bc_mask: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None = None  # cached with_bcs indices
    lmax_bound: float = 3.5
    cheb_omegas: np.ndarray | None = None
    d_inv_f32: np.ndarray | None = None
    b_buf_f32: np.ndarray | None = None
    x_buf_f32: np.ndarray | None = None
    r_buf_f32: np.ndarray | None = None
    e_elem_f32: np.ndarray | None = None
    bsr_data_f32: np.ndarray | None = None
    ke_wh8_f32: np.ndarray | None = None
    cheb_omegas_f32: np.ndarray | None = None


def _elem_lmax_bound(ke_unit: np.ndarray) -> float:
    """Exact upper bound on lambda_max(D^{-1} K) from a single element's 3x3 block Jacobi quotient."""
    diag_blk = np.zeros_like(ke_unit)
    for a in range(8):
        sl = slice(3 * a, 3 * a + 3)
        diag_blk[sl, sl] = ke_unit[sl, sl]
    chol = np.linalg.cholesky(diag_blk)
    scaled = np.linalg.solve(chol, np.linalg.solve(chol, ke_unit.T).T)
    return float(np.linalg.eigvalsh(scaled)[-1])


def _cheb_omegas(b: float, ratio: float, deg: int) -> np.ndarray:
    """Symmetric Chebyshev polynomial smoother inverse roots over [ratio * b, b]."""
    a = ratio * b
    omegas = np.empty(deg, dtype=np.float64)
    for k in range(deg):
        xi = math.cos((2 * k + 1) * math.pi / (2 * deg))
        lam = 0.5 * (a + b) + 0.5 * (b - a) * xi
        omegas[k] = 1.0 / lam
    return omegas


class MGCGSolver:
    """matrix-free C99/OpenMP geometric multigrid PCG solver for regular hex voxel grids."""

    OMEGA = 0.55
    N_SMOOTH = 2
    CHEB_DEG = 2
    CHEB_RATIO = 0.08

    def __init__(self, grid: VoxelGrid, nu: float, fixed_dofs: np.ndarray):
        self.grid = grid
        self.nu = float(nu)
        self.lib = _compile_and_load_lib()
        self.levels: list[_MGLevel] = []
        self.supported = False

        if self.lib is None:
            return

        if len(fixed_dofs) == 0:
            return  # nothing clamped = singular, let amg/direct scream about it

        # build anisotropic geometric hierarchy until small enough for instant direct coarse LU
        cur = grid
        cur_fixed = fixed_dofs
        while True:
            ke_u = np.ascontiguousarray(stiffness_matrix_unit(cur.dx, cur.dy, cur.dz, self.nu), dtype=np.float64)
            fmask = np.ones(cur.n_dof, dtype=np.uint8)
            fmask[cur_fixed] = 0
            fdofs = np.flatnonzero(fmask)

            if len(self.levels) == 0:
                sx = 2 if (cur.nx >= 4 and cur.nx % 2 == 0) else 1
                sy = 2 if (cur.ny >= 4 and cur.ny % 2 == 0) else 1
                sz = 2 if (cur.nz >= 4 and cur.nz % 2 == 0) else 1
                dof_cutoff = 600
            else:
                sx = 2 if cur.nx >= 6 else 1
                sy = 2 if cur.ny >= 6 else 1
                sz = 2 if cur.nz >= 6 else 1
                dof_cutoff = 6500
            can_coarsen = (sx > 1 or sy > 1 or sz > 1) and cur.n_dof > dof_cutoff

            if not can_coarsen:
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
                        b_buf_f32=np.zeros(cur.n_dof, dtype=np.float32),
                        x_buf_f32=np.zeros(cur.n_dof, dtype=np.float32),
                        r_buf_f32=np.zeros(cur.n_dof, dtype=np.float32),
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
                    d_inv_f32=np.zeros(9 * cur.n_nodes, dtype=np.float32),
                    b_buf_f32=np.zeros(cur.n_dof, dtype=np.float32),
                    x_buf_f32=np.zeros(cur.n_dof, dtype=np.float32),
                    r_buf_f32=np.zeros(cur.n_dof, dtype=np.float32),
                )
            )
            fine_dims = (cur.nx, cur.ny, cur.nz)
            nx_next = (cur.nx + 1) // 2 if sx == 2 else cur.nx
            ny_next = (cur.ny + 1) // 2 if sy == 2 else cur.ny
            nz_next = (cur.nz + 1) // 2 if sz == 2 else cur.nz
            cur = VoxelGrid(
                nx_next,
                ny_next,
                nz_next,
                dx=cur.dx * sx,
                dy=cur.dy * sy,
                dz=cur.dz * sz,
            )
            cur_fixed = self._coarsen_fixed(fmask, fine_dims, (sx, sy, sz))

        self.supported = len(self.levels) >= 2
        if self.supported:
            # galerkin setup: child blocks for level 0 -> 1, coarse gather indices, sparse P below that
            l0, l1 = self.levels[0], self.levels[1]
            self._cheb_deg = max(1, int(os.environ.get("HEPHAESTUS_CHEB_DEG", str(self.CHEB_DEG))))
            self._cheb_ratio = float(os.environ.get("HEPHAESTUS_CHEB_RATIO", str(self.CHEB_RATIO)))
            if os.environ.get("HEPHAESTUS_MGCG_JACOBI") == "1":
                l0.cheb_omegas = np.full(self.N_SMOOTH, self.OMEGA, dtype=np.float64)
            else:
                l0.lmax_bound = _elem_lmax_bound(l0.ke_unit)
                l0.cheb_omegas = _cheb_omegas(l0.lmax_bound, self._cheb_ratio, self._cheb_deg)
            l0.cheb_omegas_f32 = np.ascontiguousarray(l0.cheb_omegas, dtype=np.float32)
            l0.ke_wh8 = np.empty(72, dtype=np.float64)
            self.lib.c3d8_ke_to_wh8(_dptr(l0.ke_unit), _dptr(l0.ke_wh8))
            l0.ke_wh8_f32 = np.ascontiguousarray(l0.ke_wh8, dtype=np.float32)
            l0.e_elem_f32 = np.empty(l0.grid.n_elem, dtype=np.float32)
            self._blocks = galerkin.child_blocks(l0.ke_unit, l0.stride_to_next)
            dofs = l1.grid.elem_dofs
            self._l1_rows = np.repeat(dofs, 24, axis=1).ravel()
            self._l1_cols = np.tile(dofs, (1, 24)).ravel()
            self._l1_map = galerkin.build_level1_map(self._l1_rows, self._l1_cols, l1.grid.n_dof)
            for lvl in self.levels[1:]:
                if lvl.stride_to_next is not None:
                    g = lvl.grid
                    lvl.P = galerkin.prolongation((g.nx, g.ny, g.nz), lvl.stride_to_next)
                    lvl.PT = lvl.P.T.tocsr()
            ndof0 = l0.grid.n_dof
            self._b_buf = np.zeros(ndof0, dtype=np.float64)
            self._u_buf = np.zeros(ndof0, dtype=np.float64)
            self._r_buf = np.zeros(ndof0, dtype=np.float64)
            self._z_buf = np.zeros(ndof0, dtype=np.float64)
            self._z_prev_buf = np.zeros(ndof0, dtype=np.float64)
            self._p_buf = np.zeros(ndof0, dtype=np.float64)
            self._Ap_buf = np.zeros(ndof0, dtype=np.float64)
            self._batch_cache: dict[int, tuple] = {}

    @staticmethod
    def _coarsen_fixed(fine_free: np.ndarray, fine_dims: tuple[int, int, int], stride: tuple[int, int, int]) -> np.ndarray:
        """clamp a coarse node (per dof) if any fine node in its P^T support is clamped (even or odd grids)."""
        nx, ny, nz = fine_dims
        sx, sy, sz = stride
        px = galerkin._p1d(nx, sx).T
        py = galerkin._p1d(ny, sy).T
        pz = galerkin._p1d(nz, sz).T
        fnnx, fnny, fnnz = nx + 1, ny + 1, nz + 1
        cnnx, cnny, cnnz = px.shape[0], py.shape[0], pz.shape[0]
        out = []
        for c in range(3):
            f3 = np.ascontiguousarray(np.reshape((fine_free[c::3] == 0).astype(np.float64), (fnnx, fnny, fnnz), order="F"))
            tx = (px @ f3.reshape(fnnx, -1)).reshape(cnnx, fnny, fnnz)
            ty = (py @ np.ascontiguousarray(tx.transpose(1, 0, 2)).reshape(fnny, -1)).reshape(cnny, cnnx, fnnz)
            tz = (pz @ np.ascontiguousarray(ty.transpose(2, 1, 0)).reshape(fnnz, -1)).reshape(cnnz, cnnx, cnny)
            coarse = (tz.transpose(1, 2, 0) > 0.0).reshape(-1, order="F")
            out.append(3 * np.flatnonzero(coarse) + c)
        return np.sort(np.concatenate(out))

    def prepare(self, E_elem: np.ndarray) -> None:
        """level 0: invert 3x3 smoother blocks in C. levels 1+: galerkin P^T K P, block jacobi, coarse LU."""
        _poll_threads_file(self.lib)
        e0 = np.ascontiguousarray(E_elem, dtype=np.float64)
        l0 = self.levels[0]
        g0 = l0.grid
        l0.e_elem = e0
        self.lib.c3d8_block_diag_inv(
            g0.nx, g0.ny, g0.nz,
            _dptr(l0.ke_unit), _dptr(e0), _u8ptr(l0.free_mask), _dptr(l0.d_inv),
        )
        np.copyto(l0.e_elem_f32, e0, casting="unsafe")
        np.copyto(l0.d_inv_f32, l0.d_inv, casting="unsafe")
        K = galerkin.level1_matrix(
            e0, (g0.nx, g0.ny, g0.nz), l0.stride_to_next, self._blocks,
            self._l1_rows, self._l1_cols, self.levels[1].grid.n_dof,
            level1_map=self._l1_map,
        )
        for lvl in self.levels[1:]:
            if not K.has_canonical_format:
                K = K.copy()
                K.sum_duplicates()
                K.sort_indices()
            if lvl.bc_mask is None or not _csr_struct_matches(K, lvl.bc_mask[2], lvl.bc_mask[3]):
                lvl.bc_mask = galerkin.build_bc_mask(K, lvl.free_mask)
            K_bc_csr = galerkin.with_bcs(K, lvl.free_mask, bc_mask=lvl.bc_mask)
            if lvl.stride_to_next is None:
                lvl.K_bc = K_bc_csr
                lvl.coarse_lu = spla.splu(K_bc_csr.tocsc())
                break
            if lvl.bsr_src_idx is None or not _csr_struct_matches(K_bc_csr, lvl.bsr_csr_indptr, lvl.bsr_csr_indices):
                probe = sparse.csr_matrix(
                    (np.arange(1, K_bc_csr.nnz + 1, dtype=np.float64), K_bc_csr.indices, K_bc_csr.indptr),
                    shape=K_bc_csr.shape,
                )
                probe_bsr = probe.tobsr(blocksize=(3, 3))
                probe_bsr.sort_indices()
                lvl.bsr_indptr = np.ascontiguousarray(probe_bsr.indptr, dtype=np.int32)
                lvl.bsr_indices = np.ascontiguousarray(probe_bsr.indices, dtype=np.int32)
                raw_map = np.rint(probe_bsr.data.ravel()).astype(np.int32) - 1
                lvl.bsr_csr_nnz = K_bc_csr.nnz
                lvl.bsr_csr_indptr = K_bc_csr.indptr
                lvl.bsr_csr_indices = K_bc_csr.indices
                lvl.bsr_data = np.zeros(raw_map.size, dtype=np.float64)
                lvl.bsr_data_f32 = np.zeros(raw_map.size, dtype=np.float32)
                lvl.bsr_csr_all_valid = bool(np.all(raw_map >= 0))
                if lvl.bsr_csr_all_valid:
                    lvl.bsr_dst_idx = None
                    lvl.bsr_src_idx = np.ascontiguousarray(raw_map, dtype=np.int32)
                else:
                    valid = raw_map >= 0
                    lvl.bsr_dst_idx = np.ascontiguousarray(np.flatnonzero(valid), dtype=np.int32)
                    lvl.bsr_src_idx = np.ascontiguousarray(raw_map[valid], dtype=np.int32)
                lvl.K_bc = sparse.bsr_matrix(
                    (lvl.bsr_data.reshape(-1, 3, 3), lvl.bsr_indices, lvl.bsr_indptr),
                    shape=K_bc_csr.shape,
                    copy=False,
                )
            if lvl.bsr_csr_all_valid:
                np.take(K_bc_csr.data, lvl.bsr_src_idx, out=lvl.bsr_data)
            else:
                lvl.bsr_data.fill(0.0)
                lvl.bsr_data[lvl.bsr_dst_idx] = K_bc_csr.data[lvl.bsr_src_idx]
            self.lib.c3d8_bsr3_diag_inv(
                lvl.grid.n_nodes,
                _i32ptr(lvl.bsr_indptr),
                _i32ptr(lvl.bsr_indices),
                _dptr(lvl.bsr_data),
                _dptr(lvl.d_inv),
            )
            if os.environ.get("HEPHAESTUS_MGCG_JACOBI") == "1":
                lvl.cheb_omegas = np.full(self.N_SMOOTH, self.OMEGA, dtype=np.float64)
            else:
                mu = float(
                    self.lib.c3d8_bsr3_lmax_est(
                        lvl.grid.n_nodes,
                        _i32ptr(lvl.bsr_indptr),
                        _i32ptr(lvl.bsr_indices),
                        _dptr(lvl.bsr_data),
                        _u8ptr(lvl.free_mask),
                        _dptr(lvl.d_inv),
                        _dptr(lvl.x_buf),
                        _dptr(lvl.r_buf),
                        _dptr(lvl.b_buf),
                        10,
                    )
                )
                b_est = max(2.0, 1.08 * mu)
                lvl.lmax_bound = b_est
                lvl.cheb_omegas = _cheb_omegas(b_est, self._cheb_ratio, self._cheb_deg)
            np.copyto(lvl.bsr_data_f32, lvl.bsr_data, casting="unsafe")
            np.copyto(lvl.d_inv_f32, lvl.d_inv, casting="unsafe")
            if lvl.cheb_omegas_f32 is None or lvl.cheb_omegas_f32.size != lvl.cheb_omegas.size:
                lvl.cheb_omegas_f32 = np.ascontiguousarray(lvl.cheb_omegas, dtype=np.float32)
            else:
                np.copyto(lvl.cheb_omegas_f32, lvl.cheb_omegas, casting="unsafe")
            K = (lvl.PT @ K @ lvl.P).tocsr()

    def _v_cycle_sparse(self, lvl_idx: int, b: np.ndarray, x: np.ndarray) -> None:
        """same symmetric V-cycle as level 0 but on the assembled galerkin matrices"""
        lvl = self.levels[lvl_idx]
        if lvl.stride_to_next is None:
            x[:] = lvl.coarse_lu.solve(b)
            x[lvl.free_mask == 0] = 0.0
            return

        g = lvl.grid
        sx, sy, sz = lvl.stride_to_next
        nxt = self.levels[lvl_idx + 1]

        omegas = lvl.cheb_omegas
        n_smooth = int(omegas.size)
        if os.environ.get("HEPHAESTUS_MGCG_PY_SPARSE") == "1":
            self.lib.c3d8_apply_dinv(
                g.n_nodes, _dptr(lvl.d_inv), _u8ptr(lvl.free_mask), _dptr(b), _dptr(x), float(omegas[0])
            )
            A = lvl.K_bc
            for s in range(1, n_smooth):
                r = b - A @ x
                self.lib.c3d8_apply_dinv(
                    g.n_nodes, _dptr(lvl.d_inv), _u8ptr(lvl.free_mask), _dptr(r), _dptr(lvl.r_buf), float(omegas[s])
                )
                x += lvl.r_buf

            r = b - A @ x
            self.lib.c3d8_restrict(
                g.nx, g.ny, g.nz, sx, sy, sz,
                _dptr(r), _dptr(nxt.b_buf), _u8ptr(nxt.free_mask),
            )
            self._v_cycle_sparse(lvl_idx + 1, nxt.b_buf, nxt.x_buf)
            self.lib.c3d8_prolong_add(
                g.nx, g.ny, g.nz, sx, sy, sz,
                _dptr(nxt.x_buf), _dptr(x), _u8ptr(lvl.free_mask),
            )

            for s in range(n_smooth - 1, -1, -1):
                r = b - A @ x
                self.lib.c3d8_apply_dinv(
                    g.n_nodes, _dptr(lvl.d_inv), _u8ptr(lvl.free_mask), _dptr(r), _dptr(lvl.r_buf), float(omegas[s])
                )
                x += lvl.r_buf
            return

        indptr_p = _i32ptr(lvl.bsr_indptr)
        indices_p = _i32ptr(lvl.bsr_indices)
        data_p = _dptr(lvl.bsr_data)
        dinv_p = _dptr(lvl.d_inv)
        fmask_p = _u8ptr(lvl.free_mask)
        b_p = _dptr(b)
        x_p = _dptr(x)
        r_p = _dptr(lvl.r_buf)
        w_p = _dptr(omegas)

        self.lib.c3d8_bsr3_down(
            g.n_nodes, g.nx, g.ny, g.nz,
            indptr_p, indices_p, data_p, fmask_p, dinv_p,
            b_p, x_p, r_p, w_p, n_smooth,
            sx, sy, sz, _dptr(nxt.b_buf), _u8ptr(nxt.free_mask),
        )
        self._v_cycle_sparse(lvl_idx + 1, nxt.b_buf, nxt.x_buf)
        self.lib.c3d8_bsr3_up(
            g.n_nodes, g.nx, g.ny, g.nz,
            indptr_p, indices_p, data_p, fmask_p, dinv_p,
            b_p, x_p, r_p, w_p, n_smooth,
            sx, sy, sz, _dptr(nxt.x_buf),
        )

    def _v_cycle(self, lvl_idx: int, b: np.ndarray, x: np.ndarray) -> None:
        lvl = self.levels[lvl_idx]
        g = lvl.grid

        if lvl_idx > 0:
            self._v_cycle_sparse(lvl_idx, b, x)
            return

        sx, sy, sz = lvl.stride_to_next
        nxt = self.levels[lvl_idx + 1]
        wh8_p = _dptr(lvl.ke_wh8)
        e_p = _dptr(lvl.e_elem)
        fmask_p = _u8ptr(lvl.free_mask)
        dinv_p = _dptr(lvl.d_inv)
        b_p = _dptr(b)
        x_p = _dptr(x)
        r_p = _dptr(lvl.r_buf)
        w_p = _dptr(lvl.cheb_omegas)
        n_smooth = int(lvl.cheb_omegas.size)

        self.lib.c3d8_level0_down(
            g.nx, g.ny, g.nz, wh8_p, e_p, fmask_p, dinv_p,
            b_p, x_p, r_p, w_p, n_smooth,
            sx, sy, sz, _dptr(nxt.b_buf), _u8ptr(nxt.free_mask),
        )
        self._v_cycle(lvl_idx + 1, nxt.b_buf, nxt.x_buf)
        self.lib.c3d8_level0_up(
            g.nx, g.ny, g.nz, wh8_p, e_p, fmask_p, dinv_p,
            b_p, x_p, r_p, w_p, n_smooth,
            sx, sy, sz, _dptr(nxt.x_buf),
        )

    def _v_cycle_f32_level(self, lvl_idx: int) -> None:
        lvl = self.levels[lvl_idx]
        if lvl.stride_to_next is None:
            np.copyto(lvl.b_buf, lvl.b_buf_f32, casting="unsafe")
            lvl.x_buf[:] = lvl.coarse_lu.solve(lvl.b_buf)
            lvl.x_buf[lvl.free_mask == 0] = 0.0
            np.copyto(lvl.x_buf_f32, lvl.x_buf, casting="unsafe")
            return

        g = lvl.grid
        sx, sy, sz = lvl.stride_to_next
        nxt = self.levels[lvl_idx + 1]
        omegas_f32 = lvl.cheb_omegas_f32
        n_smooth = int(omegas_f32.size)
        fmask_p = _u8ptr(lvl.free_mask)
        dinv_p = _fptr(lvl.d_inv_f32)
        b_p = _fptr(lvl.b_buf_f32)
        x_p = _fptr(lvl.x_buf_f32)
        r_p = _fptr(lvl.r_buf_f32)
        w_p = _fptr(omegas_f32)

        if lvl_idx == 0:
            wh8_p = _fptr(lvl.ke_wh8_f32)
            e_p = _fptr(lvl.e_elem_f32)
            self.lib.c3d8_level0_down_f32(
                g.nx, g.ny, g.nz, wh8_p, e_p, fmask_p, dinv_p,
                b_p, x_p, r_p, w_p, n_smooth,
                sx, sy, sz, _fptr(nxt.b_buf_f32), _u8ptr(nxt.free_mask),
            )
            self._v_cycle_f32_level(1)
            self.lib.c3d8_level0_up_f32(
                g.nx, g.ny, g.nz, wh8_p, e_p, fmask_p, dinv_p,
                b_p, x_p, r_p, w_p, n_smooth,
                sx, sy, sz, _fptr(nxt.x_buf_f32),
            )
            return

        indptr_p = _i32ptr(lvl.bsr_indptr)
        indices_p = _i32ptr(lvl.bsr_indices)
        data_p = _fptr(lvl.bsr_data_f32)
        self.lib.c3d8_bsr3_down_f32(
            g.n_nodes, g.nx, g.ny, g.nz,
            indptr_p, indices_p, data_p, fmask_p, dinv_p,
            b_p, x_p, r_p, w_p, n_smooth,
            sx, sy, sz, _fptr(nxt.b_buf_f32), _u8ptr(nxt.free_mask),
        )
        self._v_cycle_f32_level(lvl_idx + 1)
        self.lib.c3d8_bsr3_up_f32(
            g.n_nodes, g.nx, g.ny, g.nz,
            indptr_p, indices_p, data_p, fmask_p, dinv_p,
            b_p, x_p, r_p, w_p, n_smooth,
            sx, sy, sz, _fptr(nxt.x_buf_f32),
        )

    def _apply_vcycle_f32(self, r_f64: np.ndarray, z_f64: np.ndarray, r_norm: float) -> None:
        l0 = self.levels[0]
        ndof = l0.grid.n_dof
        scale = r_norm if r_norm > 0.0 else 1.0
        inv_scale = 1.0 / scale
        self.lib.c3d8_f64_to_f32_scaled(ndof, inv_scale, _dptr(r_f64), _fptr(l0.b_buf_f32))
        self._v_cycle_f32_level(0)
        self.lib.c3d8_f32_to_f64_scaled(ndof, scale, _fptr(l0.x_buf_f32), _dptr(z_f64))

    def matvec(self, x: np.ndarray, y: np.ndarray) -> None:
        lvl0 = self.levels[0]
        g = lvl0.grid
        self.lib.c3d8_matvec(
            g.nx, g.ny, g.nz,
            _dptr(lvl0.ke_wh8), _dptr(lvl0.e_elem), _dptr(x), _dptr(y), _u8ptr(lvl0.free_mask),
        )

    def elem_ce(self, u: np.ndarray) -> np.ndarray:
        lvl0 = self.levels[0]
        g = lvl0.grid
        out = np.empty(g.n_elem, dtype=np.float64)
        self.lib.c3d8_elem_ce(g.nx, g.ny, g.nz, _dptr(lvl0.ke_wh8), _dptr(u), _dptr(out))
        return out

    def solve_one(
        self, f: np.ndarray, u0: np.ndarray | None = None, rtol: float = 1e-6, maxiter: int = 250
    ) -> tuple[np.ndarray, int, float] | None:
        """matrix-free PCG with geometric V-cycle preconditioner; returns None if not converged."""
        lvl0 = self.levels[0]
        g0 = lvl0.grid
        ndof = g0.n_dof
        wh8_p = _dptr(lvl0.ke_wh8)
        e_p = _dptr(lvl0.e_elem)
        fmask_p = _u8ptr(lvl0.free_mask)

        b = self._b_buf
        u = self._u_buf
        r = self._r_buf
        z = self._z_buf
        p = self._p_buf
        Ap = self._Ap_buf

        f_c = np.ascontiguousarray(f, dtype=np.float64)
        b_norm2 = self.lib.c3d8_mask_copy_norm2(ndof, fmask_p, _dptr(f_c), _dptr(b))
        b_norm = math.sqrt(b_norm2)
        if b_norm == 0.0:
            return None

        if u0 is not None:
            u0_c = np.ascontiguousarray(u0, dtype=np.float64)
            self.lib.c3d8_mask_copy_norm2(ndof, fmask_p, _dptr(u0_c), _dptr(u))
        else:
            u.fill(0.0)

        self.lib.c3d8_matvec(g0.nx, g0.ny, g0.nz, wh8_p, e_p, _dptr(u), _dptr(Ap), fmask_p)
        r_norm2 = self.lib.c3d8_sub_norm2(ndof, _dptr(b), _dptr(Ap), _dptr(r))
        r_norm = math.sqrt(r_norm2)
        rel = r_norm / b_norm
        if rel <= rtol:
            return u.copy(), 0, rel

        use_f32 = (
            os.environ.get("HEPHAESTUS_MGCG_FP64_VCYCLE") != "1"
            and os.environ.get("HEPHAESTUS_MGCG_PY_SPARSE") != "1"
        )
        z_prev = self._z_prev_buf
        if use_f32:
            self._apply_vcycle_f32(r, z, r_norm)
            rz_new_c = ctypes.c_double(0.0)
            r_dz_c = ctypes.c_double(0.0)
        else:
            self._v_cycle(0, r, z)

        np.copyto(p, z)
        rz = self.lib.c3d8_dot(ndof, _dptr(r), _dptr(z))
        if not math.isfinite(rz) or rz <= 0.0:
            return None

        tol_abs = rtol * b_norm
        tol_abs2 = tol_abs * tol_abs
        for it in range(1, maxiter + 1):
            self.lib.c3d8_matvec(g0.nx, g0.ny, g0.nz, wh8_p, e_p, _dptr(p), _dptr(Ap), fmask_p)
            pAp = self.lib.c3d8_dot(ndof, _dptr(p), _dptr(Ap))
            if not math.isfinite(pAp) or pAp <= 0.0:
                return None
            alpha = rz / pAp
            r_norm2 = self.lib.c3d8_pcg_axpy_norm2(ndof, alpha, _dptr(p), _dptr(Ap), _dptr(u), _dptr(r))

            if r_norm2 <= tol_abs2:
                # check true residual against K u - b to guard against drift
                self.lib.c3d8_matvec(g0.nx, g0.ny, g0.nz, wh8_p, e_p, _dptr(u), _dptr(Ap), fmask_p)
                true_norm2 = self.lib.c3d8_sub_norm2(ndof, _dptr(b), _dptr(Ap), _dptr(r))
                true_rel = math.sqrt(true_norm2) / b_norm
                if true_rel <= max(1e-5, 5.0 * rtol):
                    return u.copy(), it, true_rel
                r_norm2 = true_norm2

            if use_f32:
                z, z_prev = z_prev, z
                self._apply_vcycle_f32(r, z, math.sqrt(r_norm2))
                self.lib.c3d8_pcg_pr_dots(
                    ndof, _dptr(r), _dptr(z), _dptr(z_prev),
                    ctypes.byref(rz_new_c), ctypes.byref(r_dz_c),
                )
                rz_new = rz_new_c.value
                if not math.isfinite(rz_new) or rz_new <= 0.0:
                    return None
                beta = max(0.0, r_dz_c.value / rz)
            else:
                self._v_cycle(0, r, z)
                rz_new = self.lib.c3d8_dot(ndof, _dptr(r), _dptr(z))
                if not math.isfinite(rz_new) or rz_new <= 0.0:
                    return None
                beta = rz_new / rz

            self.lib.c3d8_pcg_xpby(ndof, beta, _dptr(z), _dptr(p))
            rz = rz_new

        return None

    def _get_batch_bufs(self, k: int) -> tuple:
        cached = self._batch_cache.get(k)
        if cached is not None:
            return cached
        ndof0 = self.levels[0].grid.n_dof
        outer = tuple(np.zeros(k * ndof0, dtype=np.float64) for _ in range(7))  # b, u, r, z, z_prev, p, Ap
        lvl_bufs = [
            (
                np.zeros(k * lvl.grid.n_dof, dtype=np.float32),
                np.zeros(k * lvl.grid.n_dof, dtype=np.float32),
                np.zeros(k * lvl.grid.n_dof, dtype=np.float32),
            )
            for lvl in self.levels
        ]
        scalars = tuple(np.zeros(k, dtype=np.float64) for _ in range(6))  # b_norm, r_norm2, rz, rz_new, r_dz, pAp
        scalars2 = tuple(np.zeros(k, dtype=np.float64) for _ in range(4))  # alpha, beta, scales, inv_scales
        masks = (np.ones(k, dtype=np.uint8), np.zeros(k, dtype=np.uint8))  # active_k, check_k
        entry = (outer, lvl_bufs, scalars, scalars2, masks)
        self._batch_cache[k] = entry
        return entry

    def _v_cycle_batch_f32_level(self, lvl_idx: int, k: int, lvl_bufs: list, active_k: np.ndarray) -> None:
        lvl = self.levels[lvl_idx]
        b_f32, x_f32, r_f32 = lvl_bufs[lvl_idx]
        if lvl.stride_to_next is None:
            n_nodes_c = lvl.grid.n_nodes
            n_dof_c = lvl.grid.n_dof
            rhs_all = np.ascontiguousarray(
                b_f32.reshape(n_nodes_c, k, 3).transpose(0, 2, 1).reshape(n_dof_c, k),
                dtype=np.float64,
            )
            act_idx = np.flatnonzero(active_k)
            x_all = np.zeros((n_dof_c, k), dtype=np.float64)
            if act_idx.size == 1:
                col = int(act_idx[0])
                x_all[:, col] = lvl.coarse_lu.solve(np.ascontiguousarray(rhs_all[:, col]))
            elif act_idx.size > 1:
                x_all[:, act_idx] = lvl.coarse_lu.solve(np.ascontiguousarray(rhs_all[:, act_idx]))
            x_all[lvl.free_mask == 0, :] = 0.0
            np.copyto(
                x_f32.reshape(n_nodes_c, k, 3),
                x_all.reshape(n_nodes_c, 3, k).transpose(0, 2, 1),
                casting="unsafe",
            )
            return

        g = lvl.grid
        sx, sy, sz = lvl.stride_to_next
        nxt = self.levels[lvl_idx + 1]
        nxt_b_f32, nxt_x_f32, _ = lvl_bufs[lvl_idx + 1]
        omegas_f32 = lvl.cheb_omegas_f32
        n_smooth = int(omegas_f32.size)
        fmask_p = _u8ptr(lvl.free_mask)
        dinv_p = _fptr(lvl.d_inv_f32)
        b_p = _fptr(b_f32)
        x_p = _fptr(x_f32)
        r_p = _fptr(r_f32)
        w_p = _fptr(omegas_f32)
        act_p = _u8ptr(active_k)

        if lvl_idx == 0:
            wh8_p = _fptr(lvl.ke_wh8_f32)
            e_p = _fptr(lvl.e_elem_f32)
            self.lib.c3d8_level0_down_batch_f32(
                g.nx, g.ny, g.nz, k, wh8_p, e_p, fmask_p, dinv_p,
                b_p, x_p, r_p, w_p, n_smooth,
                sx, sy, sz, _fptr(nxt_b_f32), _u8ptr(nxt.free_mask), act_p,
            )
            self._v_cycle_batch_f32_level(1, k, lvl_bufs, active_k)
            self.lib.c3d8_level0_up_batch_f32(
                g.nx, g.ny, g.nz, k, wh8_p, e_p, fmask_p, dinv_p,
                b_p, x_p, r_p, w_p, n_smooth,
                sx, sy, sz, _fptr(nxt_x_f32), act_p,
            )
            return

        indptr_p = _i32ptr(lvl.bsr_indptr)
        indices_p = _i32ptr(lvl.bsr_indices)
        data_p = _fptr(lvl.bsr_data_f32)
        self.lib.c3d8_bsr3_down_batch_f32(
            g.n_nodes, g.nx, g.ny, g.nz, k,
            indptr_p, indices_p, data_p, fmask_p, dinv_p,
            b_p, x_p, r_p, w_p, n_smooth,
            sx, sy, sz, _fptr(nxt_b_f32), _u8ptr(nxt.free_mask), act_p,
        )
        self._v_cycle_batch_f32_level(lvl_idx + 1, k, lvl_bufs, active_k)
        self.lib.c3d8_bsr3_up_batch_f32(
            g.n_nodes, g.nx, g.ny, g.nz, k,
            indptr_p, indices_p, data_p, fmask_p, dinv_p,
            b_p, x_p, r_p, w_p, n_smooth,
            sx, sy, sz, _fptr(nxt_x_f32), act_p,
        )

    def _apply_vcycle_batch_f32(
        self, k: int, r_f64: np.ndarray, z_f64: np.ndarray, r_norm2: np.ndarray,
        scales: np.ndarray, inv_scales: np.ndarray, lvl_bufs: list, active_k: np.ndarray,
    ) -> None:
        n_nodes0 = self.levels[0].grid.n_nodes
        l0_b_f32, l0_x_f32, _ = lvl_bufs[0]
        for idx in range(k):
            if active_k[idx]:
                s = math.sqrt(max(float(r_norm2[idx]), 0.0))
                if s <= 0.0:
                    s = 1.0
                scales[idx] = s
                inv_scales[idx] = 1.0 / s
            else:
                scales[idx] = 1.0
                inv_scales[idx] = 1.0
        self.lib.c3d8_batch_f64_to_f32_scaled(
            n_nodes0, k, _dptr(inv_scales), _dptr(r_f64), _fptr(l0_b_f32), _u8ptr(active_k),
        )
        self._v_cycle_batch_f32_level(0, k, lvl_bufs, active_k)
        self.lib.c3d8_batch_f32_to_f64_scaled(
            n_nodes0, k, _dptr(scales), _fptr(l0_x_f32), _dptr(z_f64), _u8ptr(active_k),
        )

    def _solve_chunk_batch(
        self,
        f_chunk: list[np.ndarray],
        u0_chunk: list[np.ndarray | None] | None,
        rtol: float,
        maxiter: int,
    ) -> list[tuple[np.ndarray, int, float]] | None:
        k = len(f_chunk)
        if k == 1:
            u0 = None if u0_chunk is None else u0_chunk[0]
            res = self.solve_one(f_chunk[0], u0=u0, rtol=rtol, maxiter=maxiter)
            return None if res is None else [res]

        lvl0 = self.levels[0]
        g0 = lvl0.grid
        n_nodes0 = g0.n_nodes
        wh8_p = _dptr(lvl0.ke_wh8)
        e_p = _dptr(lvl0.e_elem)
        fmask_p = _u8ptr(lvl0.free_mask)
        fmask_3d = lvl0.free_mask.reshape(n_nodes0, 3)

        (b, u, r, z, z_prev, p, Ap), lvl_bufs, scalars, scalars2, (active_k, check_k) = self._get_batch_bufs(k)
        b_norm, r_norm2, rz, rz_new, r_dz, pAp = scalars
        alpha, beta, scales, inv_scales = scalars2

        b_view = b.reshape(n_nodes0, k, 3)
        u_view = u.reshape(n_nodes0, k, 3)
        for idx, fk in enumerate(f_chunk):
            fk_c = np.ascontiguousarray(fk, dtype=np.float64).reshape(n_nodes0, 3)
            np.copyto(b_view[:, idx, :], fk_c)
        b_view *= fmask_3d[:, None, :]

        for idx in range(k):
            bn = float(np.linalg.norm(b_view[:, idx, :]))
            if bn == 0.0:
                return None
            b_norm[idx] = bn

        if u0_chunk is not None:
            any_u0 = False
            for idx, u0_k in enumerate(u0_chunk):
                if u0_k is not None:
                    any_u0 = True
                    np.copyto(u_view[:, idx, :], np.ascontiguousarray(u0_k, dtype=np.float64).reshape(n_nodes0, 3))
                else:
                    u_view[:, idx, :].fill(0.0)
            if any_u0:
                u_view *= fmask_3d[:, None, :]
        else:
            u.fill(0.0)

        active_k.fill(1)
        act_p = _u8ptr(active_k)
        chk_p = _u8ptr(check_k)

        self.lib.c3d8_matvec_batch_f64(g0.nx, g0.ny, g0.nz, k, wh8_p, e_p, _dptr(u), _dptr(Ap), fmask_p, act_p)
        self.lib.c3d8_batch_sub_norm2_f64(n_nodes0, k, _dptr(b), _dptr(Ap), _dptr(r), act_p, _dptr(r_norm2))

        results: list[tuple[np.ndarray, int, float] | None] = [None] * k
        tol_abs2 = (rtol * b_norm) ** 2
        for idx in range(k):
            rel = math.sqrt(float(r_norm2[idx])) / float(b_norm[idx])
            if rel <= rtol:
                u_k = np.ascontiguousarray(u_view[:, idx, :].reshape(-1))
                results[idx] = (u_k, 0, rel)
                active_k[idx] = 0

        if not np.any(active_k):
            return [res for res in results if res is not None]

        self._apply_vcycle_batch_f32(k, r, z, r_norm2, scales, inv_scales, lvl_bufs, active_k)
        np.copyto(p, z)
        self.lib.c3d8_batch_dots_f64(n_nodes0, k, _dptr(r), _dptr(z), act_p, _dptr(rz))
        for idx in range(k):
            if active_k[idx] and (not math.isfinite(float(rz[idx])) or rz[idx] <= 0.0):
                return None

        true_thresh = max(1e-5, 5.0 * rtol)
        for it in range(1, maxiter + 1):
            self.lib.c3d8_matvec_batch_f64(g0.nx, g0.ny, g0.nz, k, wh8_p, e_p, _dptr(p), _dptr(Ap), fmask_p, act_p)
            self.lib.c3d8_batch_dots_f64(n_nodes0, k, _dptr(p), _dptr(Ap), act_p, _dptr(pAp))
            for idx in range(k):
                if active_k[idx]:
                    pv = float(pAp[idx])
                    if not math.isfinite(pv) or pv <= 0.0:
                        return None
                    alpha[idx] = rz[idx] / pv

            self.lib.c3d8_batch_axpy_norm2_f64(
                n_nodes0, k, _dptr(alpha), _dptr(p), _dptr(Ap), _dptr(u), _dptr(r), act_p, _dptr(r_norm2),
            )

            any_cand = False
            check_k.fill(0)
            for idx in range(k):
                if active_k[idx] and r_norm2[idx] <= tol_abs2[idx]:
                    check_k[idx] = 1
                    any_cand = True

            if any_cand:
                self.lib.c3d8_matvec_batch_f64(g0.nx, g0.ny, g0.nz, k, wh8_p, e_p, _dptr(u), _dptr(Ap), fmask_p, chk_p)
                self.lib.c3d8_batch_sub_norm2_f64(n_nodes0, k, _dptr(b), _dptr(Ap), _dptr(r), chk_p, _dptr(r_norm2))
                for idx in range(k):
                    if check_k[idx]:
                        true_rel = math.sqrt(float(r_norm2[idx])) / float(b_norm[idx])
                        if true_rel <= true_thresh:
                            u_k = np.ascontiguousarray(u_view[:, idx, :].reshape(-1))
                            results[idx] = (u_k, it, true_rel)
                            active_k[idx] = 0
                if not np.any(active_k):
                    return [res for res in results if res is not None]

            z, z_prev = z_prev, z
            self._apply_vcycle_batch_f32(k, r, z, r_norm2, scales, inv_scales, lvl_bufs, active_k)
            self.lib.c3d8_batch_pr_dots_f64(
                n_nodes0, k, _dptr(r), _dptr(z), _dptr(z_prev), act_p, _dptr(rz_new), _dptr(r_dz),
            )
            for idx in range(k):
                if active_k[idx]:
                    rzn = float(rz_new[idx])
                    if not math.isfinite(rzn) or rzn <= 0.0:
                        return None
                    beta[idx] = max(0.0, float(r_dz[idx]) / float(rz[idx]))
                    rz[idx] = rzn

            self.lib.c3d8_batch_xpby_f64(n_nodes0, k, _dptr(beta), _dptr(z), _dptr(p), act_p)

        return None

    def solve_batch(
        self,
        f_list: list[np.ndarray] | tuple[np.ndarray, ...],
        u0_list: list[np.ndarray | None] | None = None,
        rtol: float = 1e-6,
        maxiter: int = 250,
    ) -> list[tuple[np.ndarray, int, float]] | None:
        """Solve multiple RHS load vectors simultaneously in chunks of <= 8 via batched C99/OpenMP MGCG."""
        n_rhs = len(f_list)
        if n_rhs == 0:
            return []
        use_batch = (
            n_rhs >= 2
            and os.environ.get("HEPHAESTUS_MGCG_FP64_VCYCLE") != "1"
            and os.environ.get("HEPHAESTUS_MGCG_PY_SPARSE") != "1"
            and os.environ.get("HEPHAESTUS_MGCG_NO_BATCH") != "1"
        )
        if not use_batch:
            out: list[tuple[np.ndarray, int, float]] = []
            for idx, fk in enumerate(f_list):
                u0 = None if u0_list is None else u0_list[idx]
                res = self.solve_one(fk, u0=u0, rtol=rtol, maxiter=maxiter)
                if res is None:
                    return None
                out.append(res)
            return out

        out_all: list[tuple[np.ndarray, int, float]] = []
        for start in range(0, n_rhs, 8):
            end = min(start + 8, n_rhs)
            f_chunk = list(f_list[start:end])
            u0_chunk = None if u0_list is None else list(u0_list[start:end])
            chunk_res = self._solve_chunk_batch(f_chunk, u0_chunk, rtol=rtol, maxiter=maxiter)
            if chunk_res is None:
                return None
            out_all.extend(chunk_res)
        return out_all
