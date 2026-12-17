#calculix.py  CalculiX (ccx) C3D8 oracle bridge
# writes matching .inp decks, runs headless ccx, and parses U + Gauss-point S/COORD from .dat.

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from hephaestus.core.grid import VoxelGrid


class CalculiXError(RuntimeError):
    """raised when ccx is missing, fails to solve, or spits out unparseable .dat output."""


@dataclass(frozen=True)
class CalculiXResult:
    tip_disp: np.ndarray        # (len(tip_nodes), 3)
    gp_coords: np.ndarray       # (n_elem, 8, 3)
    gp_stress: np.ndarray       # (n_elem, 8, 6) [sxx, syy, szz, sxy, syz, sxz]
    gp_vm: np.ndarray           # (n_elem, 8)
    runtime_s: float


@dataclass(frozen=True)
class SubsetCCXResult:
    tip_disp: np.ndarray        # (len(active_tip_nodes), 3)
    max_vm_mpa: float
    n_active_elems: int
    runtime_s: float
    active_elems: np.ndarray | None = None
    gp_vm: np.ndarray | None = None


def _ccx_install_hint() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "brew install costerwi/homebrew-calculix/calculix-ccx"
    if sys_name == "Windows":
        return "install CalculiX ccx.exe (e.g. via conda-forge or PrePoMax) and add to PATH or set HEPHAESTUS_CCX"
    return "sudo apt-get install -y calculix-ccx"


def find_ccx() -> Path:
    """locate the headless CalculiX binary across macOS, Linux, and Windows or fail loud."""
    for env_key in ("HEPHAESTUS_CCX", "CCX_PATH"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p

    for name in ("ccx", "ccx_2.23", "ccx_2.22", "ccx_2.21"):
        found = shutil.which(name)
        if found:
            return Path(found)

    if platform.system() != "Windows":
        for bindir in (Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path("/usr/bin")):
            if bindir.is_dir():
                matches = sorted(bindir.glob("ccx*"), reverse=True)
                for m in matches:
                    if m.is_file():
                        return m
    else:
        pf = Path(r"C:\Program Files")
        if pf.is_dir():
            matches = sorted(pf.glob("FreeCAD*/bin/ccx.exe"), reverse=True)
            for m in matches:
                if m.is_file():
                    return m

    raise CalculiXError(f"CalculiX (ccx) not found. Install it with: {_ccx_install_hint()}")


def has_ccx() -> bool:
    """return True if CalculiX ccx is available on this host."""
    try:
        find_ccx()
        return True
    except CalculiXError:
        return False


def ccx_version() -> str | None:
    """query CalculiX version string if installed, else None."""
    try:
        ccx_bin = find_ccx()
    except CalculiXError:
        return None
    try:
        proc = subprocess.run([str(ccx_bin), "-v"], capture_output=True, text=True, timeout=10)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        for line in out.splitlines():
            if "version" in line.lower() or "calculix" in line.lower():
                return line.strip()
        return ccx_bin.name
    except Exception:
        return ccx_bin.name


def _write_id_set(lines: list[str], ids_1based: np.ndarray) -> None:
    """CalculiX chokes on long lines, so wrap node/element IDs 8 per line."""
    arr = [str(int(x)) for x in ids_1based]
    for i in range(0, len(arr), 8):
        lines.append(", ".join(arr[i : i + 8]))


def _bc_nset_and_boundary_lines(
    fixed_nodes_0: np.ndarray, fixed_dofs_0: np.ndarray | None = None
) -> tuple[list[str], list[str]]:
    """Build *NSET and *BOUNDARY lines, supporting per-axis DOFs cleanly."""
    nset_lines: list[str] = []
    bnd_lines: list[str] = []
    if fixed_dofs_0 is None:
        nset_lines.append("*NSET, NSET=NFIX")
        _write_id_set(nset_lines, fixed_nodes_0 + 1)
        bnd_lines.append("NFIX, 1, 3, 0.0")
        return nset_lines, bnd_lines

    dofs = np.unique(np.asarray(fixed_dofs_0, dtype=np.int64))
    nodes_x = np.unique(dofs[dofs % 3 == 0] // 3)
    nodes_y = np.unique(dofs[dofs % 3 == 1] // 3)
    nodes_z = np.unique(dofs[dofs % 3 == 2] // 3)
    if len(nodes_x) > 0 and np.array_equal(nodes_x, nodes_y) and np.array_equal(nodes_x, nodes_z):
        nset_lines.append("*NSET, NSET=NFIX")
        _write_id_set(nset_lines, nodes_x + 1)
        bnd_lines.append("NFIX, 1, 3, 0.0")
        return nset_lines, bnd_lines

    for comp, nset_name, nodes in ((1, "NFIX_X", nodes_x), (2, "NFIX_Y", nodes_y), (3, "NFIX_Z", nodes_z)):
        if len(nodes) > 0:
            nset_lines.append(f"*NSET, NSET={nset_name}")
            _write_id_set(nset_lines, nodes + 1)
            bnd_lines.append(f"{nset_name}, {comp}, {comp}, 0.0")
    return nset_lines, bnd_lines


def write_inp(
    inp_path: Path,
    grid: VoxelGrid,
    E_mpa: float,
    nu: float,
    fixed_nodes_0: np.ndarray,
    f_global: np.ndarray,
    tip_nodes_0: np.ndarray,
    fixed_dofs_0: np.ndarray | None = None,
) -> None:
    """write a C3D8 CalculiX deck with identical nodes, elements, BCs, and nodal loads."""
    lines: list[str] = [
        "*HEADING",
        "HEPHAESTUS v0.1 validation deck (C3D8)",
        "*NODE",
    ]
    coords = grid.node_coords
    for nid0 in range(grid.n_nodes):
        x, y, z = coords[nid0]
        lines.append(f"{nid0 + 1}, {x:.12g}, {y:.12g}, {z:.12g}")

    lines.append("*ELEMENT, TYPE=C3D8, ELSET=EALL")
    enodes = grid.elem_nodes + 1
    for eid0 in range(grid.n_elem):
        n = enodes[eid0]
        lines.append(
            f"{eid0 + 1}, {n[0]}, {n[1]}, {n[2]}, {n[3]}, {n[4]}, {n[5]}, {n[6]}, {n[7]}"
        )

    nset_lines, bnd_lines = _bc_nset_and_boundary_lines(fixed_nodes_0, fixed_dofs_0=fixed_dofs_0)
    lines.extend(nset_lines)

    lines.append("*NSET, NSET=NTIP")
    _write_id_set(lines, tip_nodes_0 + 1)

    lines.extend(
        [
            "*MATERIAL, NAME=MAT",
            "*ELASTIC",
            f"{E_mpa:.12g}, {nu:.12g}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT",
            "*BOUNDARY",
            *bnd_lines,
            "*STEP",
            "*STATIC",
            "*CLOAD",
        ]
    )

    # emit every nonzero DOF load verbatim so there is zero ambiguity vs our solver
    nz_dofs = np.flatnonzero(np.abs(f_global) > 0.0)
    for dof in nz_dofs:
        nid1 = int(dof // 3) + 1
        comp = int(dof % 3) + 1
        lines.append(f"{nid1}, {comp}, {f_global[dof]:.12g}")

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
    inp_path.write_text("\n".join(lines), encoding="utf-8")


_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?")


def _parse_floats(line: str) -> list[float]:
    return [float(tok.replace("D", "E").replace("d", "e")) for tok in _NUM_RE.findall(line)]


def parse_dat(
    dat_path: Path, n_elem: int, tip_nodes_0: np.ndarray, require_coords: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """parse NTIP displacements, EALL Gauss stresses, and EALL Gauss coords from job.dat."""
    if not dat_path.is_file():
        raise CalculiXError(f"CalculiX did not produce .dat file: {dat_path}")

    tip_map = {int(n) + 1: idx for idx, n in enumerate(tip_nodes_0)}
    tip_disp = np.full((len(tip_nodes_0), 3), np.nan, dtype=np.float64)
    gp_stress = np.full((n_elem, 8, 6), np.nan, dtype=np.float64)
    gp_coords = np.full((n_elem, 8, 3), np.nan, dtype=np.float64)

    section: str | None = None
    for raw in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        low = raw.strip().lower()
        if not low:
            continue
        if low.startswith("displacements"):
            section = "U"
            continue
        if low.startswith("stresses"):
            section = "S"
            continue
        if low.startswith("global coordinates") or low.startswith("coordinates"):
            section = "COORD"
            continue

        # skip non-data headers or step banners
        if low.startswith("total") or low.startswith("step"):
            continue
        if not (raw.lstrip()[0].isdigit() or raw.lstrip()[0] in "+-."):
            continue

        nums = _parse_floats(raw)
        if section == "U" and len(nums) >= 4:
            nid1 = int(round(nums[0]))
            if nid1 in tip_map:
                tip_disp[tip_map[nid1]] = nums[1:4]
        elif section == "S" and len(nums) >= 8:
            eid0 = int(round(nums[0])) - 1
            gp0 = int(round(nums[1])) - 1
            if 0 <= eid0 < n_elem and 0 <= gp0 < 8:
                # CalculiX prints sxx, syy, szz, sxy, sxz, syz; reorder to [xx, yy, zz, xy, yz, xz]
                gp_stress[eid0, gp0] = [nums[2], nums[3], nums[4], nums[5], nums[7], nums[6]]
        elif section == "COORD" and len(nums) >= 5:
            eid0 = int(round(nums[0])) - 1
            gp0 = int(round(nums[1])) - 1
            if 0 <= eid0 < n_elem and 0 <= gp0 < 8:
                gp_coords[eid0, gp0] = nums[2:5]

    if np.any(np.isnan(tip_disp)):
        missing = int(np.sum(np.isnan(tip_disp[:, 0])))
        raise CalculiXError(f"missing {missing} tip displacement rows in {dat_path.name}")
    if np.any(np.isnan(gp_stress)):
        missing = int(np.sum(np.isnan(gp_stress[:, :, 0])))
        raise CalculiXError(f"missing {missing} Gauss stress rows in {dat_path.name}")
    if require_coords and np.any(np.isnan(gp_coords)):
        missing = int(np.sum(np.isnan(gp_coords[:, :, 0])))
        raise CalculiXError(f"missing {missing} Gauss coordinate rows in {dat_path.name}")

    return tip_disp, gp_coords, gp_stress


def run_ccx(
    grid: VoxelGrid,
    E_mpa: float,
    nu: float,
    fixed_face: str,
    f_global: np.ndarray,
    tip_face: str,
) -> CalculiXResult:
    """run CalculiX ccx in a temp dir on the exact same mesh/loads and return parsed fields."""
    from hephaestus.modules.structural.element import von_mises

    ccx_bin = find_ccx()
    fixed_nodes = grid.face_nodes(fixed_face)
    tip_nodes = grid.face_nodes(tip_face)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="heph_ccx_") as tmp:
        tmp_dir = Path(tmp)
        job = "gate_job"
        inp_path = tmp_dir / f"{job}.inp"
        write_inp(inp_path, grid, E_mpa, nu, fixed_nodes, f_global, tip_nodes)

        proc = subprocess.run(
            [str(ccx_bin), "-i", job],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr)[-1200:]
            raise CalculiXError(f"ccx exited with code {proc.returncode}:\n{tail}")

        tip_disp, gp_coords, gp_stress = parse_dat(tmp_dir / f"{job}.dat", grid.n_elem, tip_nodes)

    dt = time.perf_counter() - t0
    return CalculiXResult(
        tip_disp=tip_disp,
        gp_coords=gp_coords,
        gp_stress=gp_stress,
        gp_vm=von_mises(gp_stress),
        runtime_s=dt,
    )


def run_ccx_subset(
    grid: VoxelGrid,
    active_elem_mask: np.ndarray,
    E_mpa: float,
    nu: float,
    fixed_face: str,
    f_global: np.ndarray,
    tip_face: str,
    fixed_nodes_0: np.ndarray | None = None,
    tip_nodes_0: np.ndarray | None = None,
    fixed_dofs_0: np.ndarray | None = None,
) -> SubsetCCXResult:
    """run CalculiX on ONLY the active solid voxels (zero 1e-9 void elements) as a true physics audit."""
    from hephaestus.modules.structural.element import von_mises

    ccx_bin = find_ccx()
    active_elems = np.flatnonzero(active_elem_mask)
    if len(active_elems) == 0:
        raise CalculiXError("cannot verify empty active element mask in CalculiX")

    sub_elem_nodes_orig = grid.elem_nodes[active_elems]
    active_nodes = np.unique(sub_elem_nodes_orig)
    remap = np.full(grid.n_nodes, -1, dtype=np.int64)
    remap[active_nodes] = np.arange(len(active_nodes), dtype=np.int64)

    if fixed_dofs_0 is not None:
        orig_nodes = np.asarray(fixed_dofs_0, dtype=np.int64) // 3
        valid = remap[orig_nodes] >= 0
        if not np.any(valid):
            raise CalculiXError("no active solid boundary DOFs for CalculiX verify")
        sub_dofs = np.unique(3 * remap[orig_nodes[valid]] + (np.asarray(fixed_dofs_0, dtype=np.int64)[valid] % 3))
        nset_lines, bnd_lines = _bc_nset_and_boundary_lines(np.empty(0, dtype=np.int64), fixed_dofs_0=sub_dofs)
    else:
        fixed_orig = grid.face_nodes(fixed_face) if fixed_nodes_0 is None else fixed_nodes_0
        fixed_sub = remap[fixed_orig[remap[fixed_orig] >= 0]]
        if len(fixed_sub) == 0:
            raise CalculiXError("no active solid nodes on fixed_face for CalculiX verify")
        nset_lines, bnd_lines = _bc_nset_and_boundary_lines(fixed_sub, fixed_dofs_0=None)

    tip_orig = grid.face_nodes(tip_face) if tip_nodes_0 is None else tip_nodes_0
    tip_sub = remap[tip_orig[remap[tip_orig] >= 0]]
    if len(tip_sub) == 0:
        raise CalculiXError("no active solid nodes on tip_face for CalculiX verify")

    nz_dofs = np.flatnonzero(np.abs(f_global) > 0.0)
    if len(nz_dofs) == 0:
        raise CalculiXError("zero load DOFs passed to CalculiX subset verify")
    load_orig_nodes = np.unique(nz_dofs // 3)
    if np.any(remap[load_orig_nodes] < 0):
        raise CalculiXError("some loaded nodes were eroded out of active solid mesh")

    lines: list[str] = [
        "*HEADING",
        "HEPHAESTUS solid-only post-opt verification (C3D8)",
        "*NODE",
    ]
    coords = grid.node_coords[active_nodes]
    for sub_nid0, (x, y, z) in enumerate(coords):
        lines.append(f"{sub_nid0 + 1}, {x:.12g}, {y:.12g}, {z:.12g}")

    lines.append("*ELEMENT, TYPE=C3D8, ELSET=EALL")
    sub_enodes1 = remap[sub_elem_nodes_orig] + 1
    for eid0 in range(len(active_elems)):
        n = sub_enodes1[eid0]
        lines.append(
            f"{eid0 + 1}, {n[0]}, {n[1]}, {n[2]}, {n[3]}, {n[4]}, {n[5]}, {n[6]}, {n[7]}"
        )

    lines.extend(nset_lines)
    lines.append("*NSET, NSET=NTIP")
    _write_id_set(lines, tip_sub + 1)
    lines.extend(
        [
            "*MATERIAL, NAME=MAT",
            "*ELASTIC",
            f"{E_mpa:.12g}, {nu:.12g}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT",
            "*BOUNDARY",
            *bnd_lines,
            "*STEP",
            "*STATIC",
            "*CLOAD",
        ]
    )
    for dof in nz_dofs:
        sub_nid1 = int(remap[dof // 3]) + 1
        comp = int(dof % 3) + 1
        lines.append(f"{sub_nid1}, {comp}, {f_global[dof]:.12g}")

    lines.extend(["*NODE PRINT, NSET=NTIP", "U", "*EL PRINT, ELSET=EALL", "S", "*END STEP", ""])

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="heph_verify_") as tmp:
        tmp_dir = Path(tmp)
        job = "verify_job"
        (tmp_dir / f"{job}.inp").write_text("\n".join(lines), encoding="utf-8")
        proc = subprocess.run(
            [str(ccx_bin), "-i", job],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr)[-1200:]
            raise CalculiXError(f"solid-only ccx exited with code {proc.returncode}:\n{tail}")
        tip_disp, _, gp_stress = parse_dat(
            tmp_dir / f"{job}.dat", len(active_elems), tip_sub, require_coords=False
        )

    dt = time.perf_counter() - t0
    gp_vm = von_mises(gp_stress)
    return SubsetCCXResult(
        tip_disp=tip_disp,
        max_vm_mpa=float(np.max(gp_vm)),
        n_active_elems=len(active_elems),
        runtime_s=dt,
        active_elems=active_elems,
        gp_vm=gp_vm,
    )
