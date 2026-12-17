#gate.py  hard physics validation gate before any topology optimisation runs
# checks HEPHAESTUS C3D8 against CalculiX (disp <= 2%, vM <= 5%) and Euler-Bernoulli convergence.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import LoadCase, Spec
from hephaestus.modules.structural.calculix import run_ccx
from hephaestus.modules.structural.element import compute_gauss_stresses
from hephaestus.modules.structural.fea import FEASolver, build_load_vector, fixed_dofs_for_face


class ValidationGateError(RuntimeError):
    """raised when our physics solver drifts from CalculiX or beam theory — no optimising allowed."""


@dataclass(frozen=True)
class GateReport:
    passed: bool
    disp_err_pct: float
    heph_tip_disp_mm: float
    ccx_tip_disp_mm: float
    vm_rel_err_pct: float
    vm_peak_norm_err_pct: float
    interior_elem_count: int
    beam_errors_pct: tuple[tuple[str, float], ...]
    amg_parity_err: float
    ccx_runtime_s: float
    heph_runtime_s: float


def _match_gauss_points(
    heph_coords: np.ndarray,
    heph_vm: np.ndarray,
    ccx_coords: np.ndarray,
    ccx_vm: np.ndarray,
    elem_indices: np.ndarray,
    tol_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """align HEPHAESTUS and CalculiX Gauss points per element by physical (x,y,z) coord."""
    n_sub = len(elem_indices)
    h_aligned = np.empty((n_sub, 8), dtype=np.float64)
    c_aligned = np.empty((n_sub, 8), dtype=np.float64)

    for row_i, eid in enumerate(elem_indices):
        hc = heph_coords[eid]  # (8, 3)
        cc = ccx_coords[eid]  # (8, 3)
        # pairwise squared distances (8x8)
        d2 = np.sum((cc[:, None, :] - hc[None, :, :]) ** 2, axis=2)
        perm = np.argmin(d2, axis=1)
        if len(np.unique(perm)) != 8:
            raise ValidationGateError(
                f"Gauss point coordinate matching collided in elem {eid} — check C3D8 geometry"
            )
        max_dist = float(np.sqrt(np.max(d2[np.arange(8), perm])))
        if max_dist > tol_mm:
            raise ValidationGateError(
                f"Gauss point coord mismatch {max_dist:.4e} mm > {tol_mm:.4e} mm in elem {eid}"
            )
        c_aligned[row_i] = ccx_vm[eid]
        h_aligned[row_i] = heph_vm[eid, perm]

    return h_aligned, c_aligned


def _beam_refinement_check(E_mpa: float) -> list[tuple[str, float]]:
    """verify C3D8 slender cantilever deflection closes in on P*L^3 / (3*E*I) as mesh refines."""
    L, H, B = 100.0, 10.0, 10.0
    P = 100.0
    inertia = (B * (H**3)) / 12.0
    w_eb = (P * (L**3)) / (3.0 * E_mpa * inertia)

    # nu=0.0 isolates C3D8 shear locking convergence toward pure Euler-Bernoulli without Poisson stiffening
    nu_beam = 0.0
    meshes = [(20, 2, 2), (40, 4, 4), (60, 6, 6), (80, 8, 8)]
    results: list[tuple[str, float]] = []

    for nx, ny, nz in meshes:
        grid = VoxelGrid(nx, ny, nz, dx=L / nx, dy=H / ny, dz=B / nz)
        solver = FEASolver(grid, nu_beam)
        fixed = fixed_dofs_for_face(grid, "x_min")
        loads = (LoadCase(name="eb_tip", face="x_max", region="full_face", force_n=(0.0, -P, 0.0)),)
        f = build_load_vector(grid, loads)
        E_elem = np.full(grid.n_elem, E_mpa, dtype=np.float64)
        res = solver.solve(E_elem, f, fixed, solver="auto")

        tip_nodes = grid.face_nodes("x_max")
        w_fea = abs(float(np.mean(res.u[3 * tip_nodes + 1])))
        err_pct = abs(w_fea - w_eb) / w_eb * 100.0
        results.append((f"{nx}x{ny}x{nz}", err_pct))

    return results


def run_validation_gate(spec: Spec) -> GateReport:
    """run the full CalculiX C3D8 + beam-theory validation gate; raises ValidationGateError on miss."""
    # beam theory only means something for a face-clamped, face-loaded cantilever. say so, don't fake it
    if (
        spec.boundary.region == "bore"
        or spec.boundary.ring_center_mm is not None
        or spec.boundary.fixed_axes != ("x", "y", "z")
        or len(spec.extra_boundaries) > 0
        or any(lc.region == "bore" for lc in spec.loads)
    ):
        raise ValidationGateError(
            "gate is a cantilever beam check, it can't judge ring clamps, roller BCs, or bore loads. run with --skip-gate"
        )
    ds = spec.design_space
    grid = VoxelGrid(ds.nx, ds.ny, ds.nz, ds.voxel_mm)
    solver = FEASolver(grid, spec.material.nu)
    fixed_dofs = fixed_dofs_for_face(grid, spec.boundary.fixed_face)
    f = build_load_vector(grid, spec.loads)
    E_elem = np.full(grid.n_elem, spec.material.E_mpa, dtype=np.float64)

    # solve with both direct (or auto) and AMG-PCG to prove solver parity
    res_direct = solver.solve(E_elem, f, fixed_dofs, solver="direct" if grid.n_dof <= 30_000 else "auto")
    res_amg = solver.solve(E_elem, f, fixed_dofs, solver="amg")
    amg_parity_err = float(np.linalg.norm(res_direct.u - res_amg.u) / np.linalg.norm(res_direct.u))

    tip_face = spec.loads[0].face
    tip_nodes = grid.face_nodes(tip_face)

    # primary load axis (largest total force component)
    f_total = np.sum([lc.force_n for lc in spec.loads], axis=0)
    axis = int(np.argmax(np.abs(f_total)))

    heph_tip_u = np.column_stack(
        (
            res_direct.u[3 * tip_nodes + 0],
            res_direct.u[3 * tip_nodes + 1],
            res_direct.u[3 * tip_nodes + 2],
        )
    )
    heph_tip_disp = float(np.mean(heph_tip_u[:, axis]))

    ccx = run_ccx(
        grid=grid,
        E_mpa=spec.material.E_mpa,
        nu=spec.material.nu,
        fixed_face=spec.boundary.fixed_face,
        f_global=f,
        tip_face=tip_face,
    )
    ccx_tip_disp = float(np.mean(ccx.tip_disp[:, axis]))

    if abs(ccx_tip_disp) == 0.0:
        raise ValidationGateError("CalculiX returned zero tip displacement — broken deck or zero load")

    disp_err_pct = abs(heph_tip_disp - ccx_tip_disp) / abs(ccx_tip_disp) * 100.0

    # Gauss-point von Mises comparison, ignoring elements near the clamp and the load
    gp_coords, _, heph_vm = compute_gauss_stresses(grid, res_direct.u, E_elem, spec.material.nu)

    axis_char = spec.boundary.fixed_face[0]
    axis_idx = {"x": 0, "y": 1, "z": 2}[axis_char]
    n_along = (ds.nx, ds.ny, ds.nz)[axis_idx]
    margin = max(2, min(n_along // 4, int(round(0.5 * ds.height_mm / ds.voxel_mm))))
    if 2 * margin >= n_along:
        raise ValidationGateError(
            f"mesh has only {n_along} voxels along {axis_char} — too coarse to ignore clamp+load zones"
        )

    coord_idx = grid.elem_ijk[:, axis_idx]
    interior_elems = np.flatnonzero((coord_idx >= margin) & (coord_idx < n_along - margin))
    if len(interior_elems) == 0:
        raise ValidationGateError("zero interior elements selected for von Mises gate")

    h_vm, c_vm = _match_gauss_points(
        gp_coords, heph_vm, ccx.gp_coords, ccx.gp_vm, interior_elems, tol_mm=1e-3 * ds.voxel_mm
    )

    max_interior_vm = float(np.max(c_vm))
    if max_interior_vm <= 0.0:
        raise ValidationGateError("CalculiX interior von Mises is zero")

    # relative error on stressed points (>= 10% of interior peak) avoids 0/0 neutral-axis division
    sig_mask = c_vm >= 0.10 * max_interior_vm
    vm_rel_err_pct = float(np.max(np.abs(h_vm[sig_mask] - c_vm[sig_mask]) / c_vm[sig_mask]) * 100.0)
    # also check worst-case absolute error across ALL interior Gauss points normalized by peak vM
    vm_peak_norm_err_pct = float(np.max(np.abs(h_vm - c_vm)) / max_interior_vm * 100.0)

    # Euler-Bernoulli mesh refinement check
    beam_errors = _beam_refinement_check(spec.material.E_mpa)
    errs_only = [e for _, e in beam_errors]
    monotonic = all(errs_only[i + 1] < errs_only[i] for i in range(len(errs_only) - 1))
    finest_ok = errs_only[-1] < 3.0

    passed = (
        disp_err_pct <= 2.0
        and vm_rel_err_pct <= 5.0
        and vm_peak_norm_err_pct <= 5.0
        and amg_parity_err <= 1e-4
        and monotonic
        and finest_ok
    )

    report = GateReport(
        passed=passed,
        disp_err_pct=disp_err_pct,
        heph_tip_disp_mm=heph_tip_disp,
        ccx_tip_disp_mm=ccx_tip_disp,
        vm_rel_err_pct=vm_rel_err_pct,
        vm_peak_norm_err_pct=vm_peak_norm_err_pct,
        interior_elem_count=len(interior_elems),
        beam_errors_pct=tuple(beam_errors),
        amg_parity_err=amg_parity_err,
        ccx_runtime_s=ccx.runtime_s,
        heph_runtime_s=res_direct.solve_time_s,
    )

    if not passed:
        raise ValidationGateError(
            f"validation gate FAILED: disp_err={disp_err_pct:.4f}% (limit 2%), "
            f"vm_err={vm_rel_err_pct:.4f}% (limit 5%), "
            f"amg_parity={amg_parity_err:.2e}, beam={beam_errors}"
        )
    return report
