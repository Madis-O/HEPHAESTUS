#reinforce.py  closed-loop solid-only FEA stress reinforcement (RSI loop)
# strips 1e-9 voids, solves exact solid C3D8 stress, and thickens/reshapes hotspots cleanly.

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import pyamg
from scipy import sparse
from scipy.ndimage import label
from scipy.sparse import linalg as spla

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.structural.am_filter import audit_overhang_45deg
from hephaestus.modules.structural.element import compute_gauss_stresses


@dataclass(frozen=True)
class ReinforceReport:
    rho_phys: np.ndarray
    mode: str
    rounds_run: int
    voxels_added: int
    voxels_swapped: int
    initial_solid_vm_mpa: float
    final_solid_vm_mpa: float
    initial_sf: float
    final_sf: float
    target_met: bool
    runtime_s: float


def _solid_rbm(coords: np.ndarray) -> np.ndarray:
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


def solve_solid_only_vm(
    grid: VoxelGrid,
    solid_mask: np.ndarray,
    E_mpa: float,
    nu: float,
    fixed_nodes: np.ndarray,
    load_vectors: list[np.ndarray] | tuple[np.ndarray, ...],
    ke_unit: np.ndarray,
    fixed_dofs: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """solve pure-solid C3D8 FEA (zero void elements) and return max 8-GP von Mises per voxel."""
    active_elems = np.flatnonzero(solid_mask)
    if len(active_elems) == 0:
        raise ValueError("solid_mask has zero active elements")

    active_nodes = np.unique(grid.elem_nodes[active_elems])
    n_active_nodes = len(active_nodes)
    n_sub_dof = 3 * n_active_nodes

    g2l = np.full(grid.n_nodes, -1, dtype=np.int64)
    g2l[active_nodes] = np.arange(n_active_nodes, dtype=np.int64)

    local_nodes = g2l[grid.elem_nodes[active_elems]]
    local_dofs = (3 * local_nodes[:, :, None] + np.arange(3, dtype=np.int64)[None, None, :]).reshape(-1, 24)

    rows = np.repeat(local_dofs, 24, axis=1).ravel()
    cols = np.tile(local_dofs, (1, 24)).ravel()
    ke_solid = (float(E_mpa) * ke_unit).ravel()
    vals = np.tile(ke_solid, len(active_elems))

    K_sub = sparse.coo_matrix((vals, (rows, cols)), shape=(n_sub_dof, n_sub_dof)).tocsr()
    K_sub.sum_duplicates()

    if fixed_dofs is not None:
        fdofs = np.asarray(fixed_dofs, dtype=np.int64)
        orig_n = fdofs // 3
        local_n = g2l[orig_n]
        valid = local_n >= 0
        if not np.any(valid):
            raise ValueError("solid_mask contains zero clamped boundary DOFs")
        fixed_dofs_sub = np.unique(3 * local_n[valid] + (fdofs[valid] % 3))
    else:
        fix_local_nodes = g2l[fixed_nodes]
        fix_local_nodes = fix_local_nodes[fix_local_nodes >= 0]
        if len(fix_local_nodes) == 0:
            raise ValueError("solid_mask contains zero clamped boundary nodes")

        fixed_dofs_sub = np.empty(3 * len(fix_local_nodes), dtype=np.int64)
        fixed_dofs_sub[0::3] = 3 * fix_local_nodes
        fixed_dofs_sub[1::3] = 3 * fix_local_nodes + 1
        fixed_dofs_sub[2::3] = 3 * fix_local_nodes + 2
        fixed_dofs_sub.sort()

    free_mask = np.ones(n_sub_dof, dtype=bool)
    free_mask[fixed_dofs_sub] = False
    free_dofs = np.flatnonzero(free_mask)
    n_free = len(free_dofs)

    active_global_dofs = np.empty(n_sub_dof, dtype=np.int64)
    active_global_dofs[0::3] = 3 * active_nodes
    active_global_dofs[1::3] = 3 * active_nodes + 1
    active_global_dofs[2::3] = 3 * active_nodes + 2

    K_ff = K_sub[free_dofs, :][:, free_dofs]
    u_list: list[np.ndarray] = []

    if n_free <= 12_000:
        lu = spla.splu(K_ff.tocsc())
        for f_glob in load_vectors:
            f_sub = f_glob[active_global_dofs]
            u_sub = np.zeros(n_sub_dof, dtype=np.float64)
            u_sub[free_dofs] = lu.solve(f_sub[free_dofs])
            u_glob = np.zeros(grid.n_dof, dtype=np.float64)
            u_glob[active_global_dofs] = u_sub
            u_list.append(u_glob)
    else:
        # keep full 3x3 block structure for AMG with Dirichlet identity rows on clamped DOFs
        diag_scale = float(np.max(K_sub.diagonal()))
        d_mask = (~free_mask).astype(np.float64)
        K_coo = K_sub.tocoo()
        keep = free_mask[K_coo.row] & free_mask[K_coo.col]
        all_rows = np.concatenate([K_coo.row[keep], fixed_dofs_sub])
        all_cols = np.concatenate([K_coo.col[keep], fixed_dofs_sub])
        all_vals = np.concatenate([K_coo.data[keep], np.full(len(fixed_dofs_sub), diag_scale)])
        K_dir = sparse.coo_matrix((all_vals, (all_rows, all_cols)), shape=(n_sub_dof, n_sub_dof)).tobsr(
            blocksize=(3, 3)
        )
        B_bc = _solid_rbm(grid.node_coords[active_nodes])
        B_bc[d_mask > 0.0, :] = 0.0
        ml = pyamg.smoothed_aggregation_solver(
            K_dir,
            B=B_bc,
            symmetry="symmetric",
            strength="symmetric",
            smooth=("energy", {"krylov": "cg"}),
        )
        M = ml.aspreconditioner(cycle="V")
        for f_glob in load_vectors:
            f_sub = f_glob[active_global_dofs].copy()
            f_sub[~free_mask] = 0.0
            u_sub, info = spla.cg(K_dir, f_sub, rtol=1e-7, atol=0.0, maxiter=800, M=M)
            if info != 0:
                raise RuntimeError(f"solid-only CG failed to converge (info={info})")
            u_sub[~free_mask] = 0.0
            u_glob = np.zeros(grid.n_dof, dtype=np.float64)
            u_glob[active_global_dofs] = u_sub
            u_list.append(u_glob)

    E_solid = np.where(solid_mask, float(E_mpa), 0.0)
    vm_elem = np.zeros(grid.n_elem, dtype=np.float64)
    for u_glob in u_list:
        _, _, gp_vm = compute_gauss_stresses(grid, u_glob, E_solid, nu)
        vm_elem = np.maximum(vm_elem, np.max(gp_vm, axis=1))
    vm_elem[~solid_mask] = 0.0
    return vm_elem, u_list


def _symmetrize_3d_avg(arr_flat: np.ndarray, grid: VoxelGrid, symmetry: tuple[str, ...]) -> np.ndarray:
    if not symmetry:
        return arr_flat
    arr = np.reshape(arr_flat, (grid.nx, grid.ny, grid.nz), order="F").copy()
    ax_idx = {"x": 0, "y": 1, "z": 2}
    for ax in symmetry:
        i = ax_idx[ax]
        arr = 0.5 * (arr + np.flip(arr, axis=i))
    return np.ascontiguousarray(arr.reshape(-1, order="F"))


def _am_supported_void_mask(solid_mask: np.ndarray, grid: VoxelGrid, build_axis: str) -> np.ndarray:
    """void voxels whose lower layer already has at least one 45-deg solid support voxel."""
    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_idx = axis_map[build_axis[1]]
    flip_dir = build_axis[0] == "-"
    solid_3d = np.reshape(solid_mask, (grid.nx, grid.ny, grid.nz), order="F")
    lay = np.moveaxis(solid_3d, axis_idx, 0)
    if flip_dir:
        lay = lay[::-1, :, :]

    ok = np.zeros_like(lay, dtype=bool)
    ok[0] = True
    for k in range(1, lay.shape[0]):
        pad = np.pad(lay[k - 1], 1, mode="constant", constant_values=False)
        ok[k] = (
            pad[1:-1, 1:-1]
            | pad[:-2, 1:-1]
            | pad[2:, 1:-1]
            | pad[1:-1, :-2]
            | pad[1:-1, 2:]
        )

    if flip_dir:
        ok = ok[::-1, :, :]
    out_3d = np.moveaxis(ok, 0, axis_idx)
    return np.ascontiguousarray(out_3d.reshape(-1, order="F"))


def _accum_26nbr(grid: VoxelGrid, field: np.ndarray, self_weight: float) -> np.ndarray:
    """accumulate 26-neighbor weighted field across the 3D grid (face=1.0, edge=0.5, corner=0.25)."""
    f3d = np.reshape(field, (grid.nx, grid.ny, grid.nz), order="F")
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    out_3d = self_weight * f3d
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                manhattan = abs(di) + abs(dj) + abs(dk)
                if manhattan == 0:
                    continue
                w = 1.0 if manhattan == 1 else (0.5 if manhattan == 2 else 0.25)
                sx0, sx1 = max(0, -di), nx - max(0, di)
                sy0, sy1 = max(0, -dj), ny - max(0, dj)
                sz0, sz1 = max(0, -dk), nz - max(0, dk)
                dx0, dx1 = max(0, di), nx - max(0, -di)
                dy0, dy1 = max(0, dj), ny - max(0, -dj)
                dz0, dz1 = max(0, dk), nz - max(0, -dk)
                out_3d[dx0:dx1, dy0:dy1, dz0:dz1] += w * f3d[sx0:sx1, sy0:sy1, sz0:sz1]
    return np.ascontiguousarray(out_3d.reshape(-1, order="F"))


def _diffuse_through_solid(grid: VoxelGrid, field: np.ndarray, solid_mask: np.ndarray) -> np.ndarray:
    """propagate hotspot pressure 1 voxel deeper through solid so skin peaks find sub-skin void."""
    out = _accum_26nbr(grid, field, self_weight=1.0)
    out[~solid_mask] = 0.0
    return out


def _score_void_neighbors(
    grid: VoxelGrid,
    hot_excess_elem: np.ndarray,
    solid_mask: np.ndarray,
    passive_void: np.ndarray,
    symmetry: tuple[str, ...],
    am_overhang_axis: str | None,
) -> np.ndarray:
    """accumulate weighted 26-neighbor hotspot pressure onto candidate adjacent void voxels."""
    score = _accum_26nbr(grid, hot_excess_elem, self_weight=0.0)
    score[solid_mask | passive_void] = 0.0
    score = _symmetrize_3d_avg(score, grid, symmetry)
    score[solid_mask | passive_void] = 0.0

    if am_overhang_axis is not None:
        am_ok = _am_supported_void_mask(solid_mask, grid, am_overhang_axis)
        score[~am_ok] = 0.0
    return score


def _sym_group(idx_flat: int, grid: VoxelGrid, symmetry: tuple[str, ...]) -> tuple[int, ...]:
    """return sorted unique mirrored element indices for idx_flat under all symmetry axes."""
    i0, j0, k0 = (int(v) for v in grid.elem_ijk[idx_flat])
    pts = {(i0, j0, k0)}
    for ax in symmetry:
        next_pts = set(pts)
        for i, j, k in pts:
            if ax == "x":
                next_pts.add((grid.nx - 1 - i, j, k))
            elif ax == "y":
                next_pts.add((i, grid.ny - 1 - j, k))
            elif ax == "z":
                next_pts.add((i, j, grid.nz - 1 - k))
        pts = next_pts
    elems = sorted({int(i + grid.nx * (j + grid.ny * k)) for i, j, k in pts})
    return tuple(elems)


def _is_connected_and_valid(
    solid_mask: np.ndarray,
    grid: VoxelGrid,
    clamp_elems: np.ndarray,
    load_elems: np.ndarray,
    am_overhang_axis: str | None,
) -> bool:
    solid_3d = np.reshape(solid_mask, (grid.nx, grid.ny, grid.nz), order="F")
    labeled_3d, n_comp = label(solid_3d)
    if n_comp == 0:
        return False
    labeled = labeled_3d.reshape(-1, order="F")
    clamp_labels = {int(lbl) for lbl in labeled[clamp_elems] if lbl > 0}
    if not clamp_labels:
        return False
    load_labels = {int(lbl) for lbl in labeled[load_elems]}
    if 0 in load_labels or not load_labels.issubset(clamp_labels):
        return False
    # refuse swaps that pinch off stray solid islands
    if np.any((labeled > 0) & (~np.isin(labeled, list(clamp_labels)))):
        return False
    if am_overhang_axis is not None:
        bad, _ = audit_overhang_45deg(solid_mask.astype(np.float64), grid, am_overhang_axis)
        if bad > 0:
            return False
    return True


def _boundary_removable_groups(
    solid_mask: np.ndarray,
    passive_solid: np.ndarray,
    grid: VoxelGrid,
    vm_elem: np.ndarray,
    symmetry: tuple[str, ...],
) -> list[tuple[float, tuple[int, ...]]]:
    """find 6-connected skin solid symmetric groups sorted lowest-stress first."""
    s3d = np.reshape(solid_mask, (grid.nx, grid.ny, grid.nz), order="F")
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    has_void_nbr = np.zeros_like(s3d, dtype=bool)

    if nx > 1:
        has_void_nbr[1:, :, :] |= ~s3d[:-1, :, :]
        has_void_nbr[:-1, :, :] |= ~s3d[1:, :, :]
    if ny > 1:
        has_void_nbr[:, 1:, :] |= ~s3d[:, :-1, :]
        has_void_nbr[:, :-1, :] |= ~s3d[:, 1:, :]
    if nz > 1:
        has_void_nbr[:, :, 1:] |= ~s3d[:, :, :-1]
        has_void_nbr[:, :, :-1] |= ~s3d[:, :, 1:]
    # outer domain boundaries also count as exposed skin except clamped/loaded passive faces
    has_void_nbr[0, :, :] = True
    has_void_nbr[-1, :, :] = True
    has_void_nbr[:, 0, :] = True
    has_void_nbr[:, -1, :] = True
    has_void_nbr[:, :, 0] = True
    has_void_nbr[:, :, -1] = True

    skin_flat = has_void_nbr.reshape(-1, order="F") & solid_mask & (~passive_solid)
    seen: set[tuple[int, ...]] = set()
    groups: list[tuple[float, tuple[int, ...]]] = []
    for e in np.flatnonzero(skin_flat):
        grp = _sym_group(int(e), grid, symmetry)
        if grp in seen:
            continue
        seen.add(grp)
        grp_arr = np.asarray(grp, dtype=np.int64)
        if np.any(passive_solid[grp_arr]) or not np.all(solid_mask[grp_arr]):
            continue
        groups.append((float(np.max(vm_elem[grp_arr])), grp))
    groups.sort(key=lambda item: item[0])
    return groups


def reinforce_solid_hotspots(
    spec: Spec,
    grid: VoxelGrid,
    rho_phys: np.ndarray,
    passive_solid: np.ndarray,
    passive_void: np.ndarray,
    clamp_elems: np.ndarray,
    load_elems: np.ndarray,
    stress_mask: np.ndarray,
    ke_unit: np.ndarray,
    fixed_nodes: np.ndarray,
    load_vectors: list[np.ndarray] | tuple[np.ndarray, ...],
    fixed_dofs: np.ndarray | None = None,
) -> ReinforceReport:
    """closed-loop solid-only FEA stress reinforcement (add for min_mass, monotone swap for fixed volume)."""
    t0 = time.perf_counter()
    opt = spec.optimize
    max_rounds = int(opt.reinforce_max_rounds)
    allowable = opt.allowable_stress_mpa
    am_axis = opt.am_overhang_axis
    symmetry = opt.symmetry
    E0 = spec.material.E_mpa
    nu = spec.material.nu
    yield_mpa = spec.material.yield_mpa

    solid = (rho_phys >= 0.5).copy()
    vm_elem, _ = solve_solid_only_vm(
        grid, solid, E0, nu, fixed_nodes, load_vectors, ke_unit, fixed_dofs=fixed_dofs
    )

    init_global_vm = float(np.max(vm_elem[solid]))
    init_sf = yield_mpa / init_global_vm if init_global_vm > 0.0 else float("inf")

    mode = "add" if (opt.objective == "min_mass" and allowable is not None) else "swap"
    added_mask = np.zeros(grid.n_elem, dtype=bool)
    removed_mask = np.zeros(grid.n_elem, dtype=bool)
    rounds_run = 0
    voxels_added = 0
    voxels_swapped = 0
    target_met = False

    if mode == "add":
        assert allowable is not None
        # leave a 6% buffer under allowable so both SIMP grey boundaries and solid-only ccx clear target SF
        target_vm = allowable * 0.94
        peak_vm = init_global_vm
        if peak_vm <= target_vm:
            target_met = True
        else:
            for rnd in range(1, max_rounds + 1):
                if peak_vm <= target_vm:
                    target_met = True
                    break

                excess = np.where(
                    solid & (vm_elem > allowable * 0.92),
                    (vm_elem - allowable * 0.92) ** 2,
                    0.0,
                )
                score = _score_void_neighbors(grid, excess, solid, passive_void, symmetry, am_axis)
                # if an outer-fiber skin peak sits >= 1 voxel away from any void, diffuse inward through solid
                hot_field = excess
                for _hop in range(8):
                    if float(np.max(score)) > 0.0:
                        break
                    hot_field = _diffuse_through_solid(grid, hot_field, solid)
                    score = _score_void_neighbors(grid, hot_field, solid, passive_void, symmetry, am_axis)
                if float(np.max(score)) <= 0.0:
                    widen = np.where(solid & (vm_elem >= 0.85 * peak_vm), vm_elem**2, 0.0)
                    score = _score_void_neighbors(grid, widen, solid, passive_void, symmetry, am_axis)
                    if float(np.max(score)) <= 0.0:
                        break

                budget = max(2, min(12, int(round(0.015 * int(np.sum(solid))))))
                cand_idx = np.flatnonzero(score > 0.0)
                cand_idx = cand_idx[np.argsort(score[cand_idx])[::-1]]

                picked: list[int] = []
                seen_grp: set[tuple[int, ...]] = set()
                for idx in cand_idx:
                    grp = _sym_group(int(idx), grid, symmetry)
                    if grp in seen_grp:
                        continue
                    seen_grp.add(grp)
                    grp_arr = np.asarray(grp, dtype=np.int64)
                    if np.any(solid[grp_arr]) or np.any(passive_void[grp_arr]):
                        continue
                    if am_axis is not None:
                        am_ok = _am_supported_void_mask(solid, grid, am_axis)
                        if not np.all(am_ok[grp_arr]):
                            continue
                    if picked and len(picked) + len(grp) > budget:
                        continue
                    picked.extend(grp)
                    if len(picked) >= budget:
                        break

                if not picked:
                    break

                picked_arr = np.asarray(picked, dtype=np.int64)
                solid[picked_arr] = True
                added_mask[picked_arr] = True
                voxels_added += len(picked_arr)
                rounds_run = rnd

                vm_elem, _ = solve_solid_only_vm(
                    grid, solid, E0, nu, fixed_nodes, load_vectors, ke_unit, fixed_dofs=fixed_dofs
                )
                peak_vm = float(np.max(vm_elem[solid]))
                if peak_vm <= target_vm:
                    target_met = True
                    break
    else:
        int_mask = solid & stress_mask
        peak_vm = float(np.max(vm_elem[int_mask])) if np.any(int_mask) else init_global_vm

        if allowable is not None and peak_vm <= allowable * 0.985:
            target_met = True
        else:
            for rnd in range(1, max_rounds + 1):
                if allowable is not None and peak_vm <= allowable * 0.985:
                    target_met = True
                    break

                excess = np.where(
                    solid & stress_mask & (vm_elem >= 0.88 * peak_vm),
                    (vm_elem - 0.80 * peak_vm) ** 2,
                    0.0,
                )
                score = _score_void_neighbors(grid, excess, solid, passive_void, symmetry, am_axis)
                if float(np.max(score)) <= 0.0:
                    break

                cand_idx = np.flatnonzero(score > 0.0)
                cand_idx = cand_idx[np.argsort(score[cand_idx])[::-1]]

                top_add_groups: list[tuple[int, ...]] = []
                seen_add: set[tuple[int, ...]] = set()
                for idx in cand_idx:
                    grp = _sym_group(int(idx), grid, symmetry)
                    if grp in seen_add:
                        continue
                    seen_add.add(grp)
                    grp_arr = np.asarray(grp, dtype=np.int64)
                    if np.any(solid[grp_arr]) or np.any(passive_void[grp_arr]):
                        continue
                    if am_axis is not None:
                        am_ok = _am_supported_void_mask(solid, grid, am_axis)
                        if not np.all(am_ok[grp_arr]):
                            continue
                    top_add_groups.append(grp)
                    if len(top_add_groups) >= 3:
                        break

                if not top_add_groups:
                    break

                rem_groups = _boundary_removable_groups(solid, passive_solid, grid, vm_elem, symmetry)
                accepted = False

                for add_grp in top_add_groups:
                    add_arr = np.asarray(add_grp, dtype=np.int64)
                    need = len(add_arr)
                    matching_rems = [grp for _, grp in rem_groups if len(grp) == need]

                    for rem_grp in matching_rems[:8]:
                        rem_arr = np.asarray(rem_grp, dtype=np.int64)
                        trial = solid.copy()
                        trial[add_arr] = True
                        trial[rem_arr] = False

                        if not _is_connected_and_valid(trial, grid, clamp_elems, load_elems, am_axis):
                            continue

                        trial_vm, _ = solve_solid_only_vm(
                            grid, trial, E0, nu, fixed_nodes, load_vectors, ke_unit, fixed_dofs=fixed_dofs
                        )
                        trial_int = trial & stress_mask
                        new_peak = float(np.max(trial_vm[trial_int])) if np.any(trial_int) else float(np.max(trial_vm[trial]))

                        if new_peak < peak_vm - 1e-3:
                            solid = trial
                            vm_elem = trial_vm
                            peak_vm = new_peak
                            added_mask[add_arr] = True
                            removed_mask[rem_arr] = True
                            voxels_swapped += need
                            rounds_run = rnd
                            accepted = True
                            break
                    if accepted:
                        break

                if not accepted:
                    break

            if allowable is not None and peak_vm <= allowable * 0.985:
                target_met = True

    if mode == "add":
        rho_out = np.where(solid, 1.0, 0.0)
    else:
        rho_out = rho_phys.copy()
        rho_out[added_mask] = 1.0
        rho_out[removed_mask] = 0.0

    final_global_vm = float(np.max(vm_elem[solid]))
    final_sf = yield_mpa / final_global_vm if final_global_vm > 0.0 else float("inf")

    return ReinforceReport(
        rho_phys=rho_out,
        mode=mode,
        rounds_run=rounds_run,
        voxels_added=voxels_added,
        voxels_swapped=voxels_swapped,
        initial_solid_vm_mpa=init_global_vm,
        final_solid_vm_mpa=final_global_vm,
        initial_sf=init_sf,
        final_sf=final_sf,
        target_met=target_met,
        runtime_s=time.perf_counter() - t0,
    )
