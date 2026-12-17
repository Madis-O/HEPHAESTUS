#infer.py  zero-PyTorch ONNX Runtime 3D sliding-tile surrogate inference
# converts coarse SIMP density + strain energy into fine warm-start density fields.

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import label

from hephaestus.core.grid import VoxelGrid
from hephaestus.core.spec import Spec
from hephaestus.modules.structural.filter import DensityFilter, heaviside_project
from hephaestus.modules.structural.simp import SimpResult, _build_passive_masks
from hephaestus.surrogate.features import (
    DEFAULT_TILE_SIZE,
    build_fine_input_tensor,
    make_cosine_blend_window,
    make_tile_starts,
    pad_tensor_to_min_size,
)
from hephaestus.surrogate.grid_ops import channel_first_to_flat, normalize_strain_energy

DEFAULT_MODEL_FILENAMES = (
    Path("out") / "surrogate_models" / "surrogate_v1.onnx",
    Path(__file__).resolve().parent / "models" / "surrogate_v1.onnx",
)


class SurrogateError(RuntimeError):
    """Raised when the ONNX surrogate runtime or model artifact is unavailable or invalid."""


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve an explicit .onnx path or search default model locations when None/'auto'."""
    if model_path is None or str(model_path).strip().lower() in ("", "auto"):
        for cand in DEFAULT_MODEL_FILENAMES:
            if cand.is_file():
                return cand
        searched = ", ".join(str(p) for p in DEFAULT_MODEL_FILENAMES)
        raise SurrogateError(
            f"no ONNX surrogate model found in default locations ({searched}); "
            "pass an explicit .onnx path or train one with `python -m hephaestus.surrogate.train`"
        )

    p = Path(model_path)
    if not p.is_file():
        raise SurrogateError(f"ONNX surrogate model not found: {p}")
    return p


def _import_onnxruntime() -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SurrogateError(
            "onnxruntime is required for ML surrogate inference; install with `pip install onnxruntime`"
        ) from exc
    return ort


def _select_providers(ort: Any, provider: str) -> list[str]:
    avail = list(ort.get_available_providers())
    key = provider.strip().lower()
    if key == "auto":
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if key == "cpu":
        return ["CPUExecutionProvider"]
    if key == "cuda":
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        raise SurrogateError(f"CUDAExecutionProvider requested but available providers are {avail}")
    return [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]


def _match_volume_fraction(
    rho: np.ndarray,
    target_vf: float,
    passive_void: np.ndarray,
    passive_solid: np.ndarray,
) -> np.ndarray:
    """Adjust free-voxel densities via logit bisection so full-grid volume matches target_vf."""
    out = np.clip(np.asarray(rho, dtype=np.float64), 0.0, 1.0).copy()
    if np.any(passive_void):
        out[passive_void] = 0.0
    if np.any(passive_solid):
        out[passive_solid] = 1.0

    free = (~passive_void) & (~passive_solid)
    if not np.any(free):
        return out

    vf_min = float(np.mean(passive_solid))
    vf_max = 1.0 - float(np.mean(passive_void))
    target = float(np.clip(target_vf, vf_min + 1e-4, max(vf_min + 1e-4, vf_max - 1e-4)))
    if abs(float(np.mean(out)) - target) <= 1e-4:
        return out

    p = np.clip(out[free], 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p))
    solid_sum = float(np.sum(passive_solid))
    n_tot = float(out.size)
    lo, hi = -12.0, 12.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        s_free = float(np.sum(1.0 / (1.0 + np.exp(-np.clip(logits + mid, -40.0, 40.0)))))
        if (solid_sum + s_free) / n_tot < target:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi)
    out[free] = 1.0 / (1.0 + np.exp(-np.clip(logits + shift, -40.0, 40.0)))
    return out


def _check_well_conditioned_topology(
    rho_phys: np.ndarray,
    grid: VoxelGrid,
    clamp_elems: np.ndarray,
    load_elems: np.ndarray,
    passive_solid: np.ndarray,
    thresh: float = 0.45,
) -> tuple[bool, np.ndarray]:
    """Check clamp->load+keep_in connectivity and return mask of detached floating islands."""
    shape = (grid.nx, grid.ny, grid.nz)
    labeled = label((rho_phys >= thresh).reshape(shape, order="F"))[0].reshape(-1, order="F")
    if clamp_elems.size == 0:
        return True, np.zeros_like(passive_solid, dtype=bool)
    clamp_labels = {int(lbl) for lbl in labeled[clamp_elems] if lbl > 0}
    if not clamp_labels:
        return False, np.zeros_like(passive_solid, dtype=bool)

    if load_elems.size > 0:
        load_labels = {int(lbl) for lbl in labeled[load_elems]}
        if 0 in load_labels or not load_labels.issubset(clamp_labels):
            return False, np.zeros_like(passive_solid, dtype=bool)

    ps_idx = np.flatnonzero(passive_solid)
    if ps_idx.size > 0:
        ps_labels = {int(lbl) for lbl in labeled[ps_idx]}
        if 0 in ps_labels or not ps_labels.issubset(clamp_labels):
            return False, np.zeros_like(passive_solid, dtype=bool)

    # Also catch semi-solid (>0.25) floating islands outside clamp component
    labeled_lo = label((rho_phys >= 0.25).reshape(shape, order="F"))[0].reshape(-1, order="F")
    clamp_lo = {int(lbl) for lbl in labeled_lo[clamp_elems] if lbl > 0}
    detached = (labeled_lo > 0) & (~np.isin(labeled_lo, list(clamp_lo))) & (~passive_solid)
    return True, detached


def _preinvert_filter_and_project(
    rho_target: np.ndarray,
    dens_filter: DensityFilter,
    passive_void: np.ndarray,
    passive_solid: np.ndarray,
    beta: float = 16.0,
    eta: float = 0.5,
    n_iters: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert DensityFilter + Heaviside(beta) so simp.py warm-start reproduces sharp predicted struts."""
    rho = np.clip(rho_target, 0.0, 1.0).copy()
    if np.any(passive_void):
        rho[passive_void] = 0.0
    if np.any(passive_solid):
        rho[passive_solid] = 1.0

    for _ in range(int(n_iters)):
        rho_tilde = dens_filter.apply(rho)
        rho_proj, _ = heaviside_project(rho_tilde, beta, eta)
        if np.any(passive_void):
            rho_proj[passive_void] = 0.0
        if np.any(passive_solid):
            rho_proj[passive_solid] = 1.0
        rho = np.clip(rho + 0.65 * (rho_target - rho_proj), 0.0, 1.0)
        if np.any(passive_void):
            rho[passive_void] = 0.0
        if np.any(passive_solid):
            rho[passive_solid] = 1.0

    rho_tilde = dens_filter.apply(rho)
    rho_phys, _ = heaviside_project(rho_tilde, beta, eta)
    if np.any(passive_void):
        rho_phys[passive_void] = 0.0
    if np.any(passive_solid):
        rho_phys[passive_solid] = 1.0
    return rho, rho_phys


def _ensure_connected_warm_start(
    rho_ml: np.ndarray,
    rho_tri: np.ndarray,
    dens_filter: DensityFilter,
    grid: VoxelGrid,
    clamp_elems: np.ndarray,
    load_elems: np.ndarray,
    target_vf: float,
    passive_void: np.ndarray,
    passive_solid: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Calibrate volume, pre-invert filter/projection, prune floating islands, and verify connectivity."""
    candidates: list[tuple[str, np.ndarray]] = [
        ("onnx", _match_volume_fraction(rho_ml, target_vf, passive_void, passive_solid))
    ]
    for alpha in (0.5, 0.75, 1.0):
        candidates.append(
            (
                f"onnx+tri(alpha={alpha:.2f})",
                _match_volume_fraction(
                    np.maximum(rho_ml, alpha * rho_tri),
                    target_vf,
                    passive_void,
                    passive_solid,
                ),
            )
        )

    last_ok = False
    last_det = 0
    last_vf = 0.0
    for label_name, cand_target in candidates:
        rho_design, rho_phys = _preinvert_filter_and_project(
            cand_target, dens_filter, passive_void, passive_solid, beta=16.0, n_iters=4
        )
        ok, detached = _check_well_conditioned_topology(
            rho_phys, grid, clamp_elems, load_elems, passive_solid, thresh=0.45
        )
        n_pruned = 0
        if ok and np.any(detached):
            n_pruned = int(np.sum(detached))
            cand_clean = cand_target.copy()
            cand_clean[detached] = 0.0
            cand_clean = _match_volume_fraction(cand_clean, target_vf, passive_void, passive_solid)
            rho_design, rho_phys = _preinvert_filter_and_project(
                cand_clean, dens_filter, passive_void, passive_solid, beta=16.0, n_iters=4
            )
            ok, detached = _check_well_conditioned_topology(
                rho_phys, grid, clamp_elems, load_elems, passive_solid, thresh=0.45
            )
        vf_phys = float(np.mean(rho_phys))
        healthy_vol = vf_phys >= 0.85 * target_vf
        last_ok = ok
        last_det = int(np.sum(detached))
        last_vf = vf_phys
        if ok and not np.any(detached) and healthy_vol:
            print(
                f"[surrogate] used {label_name} (pruned={n_pruned}, vf_phys={vf_phys:.4f})",
                file=sys.stderr,
                flush=True,
            )
            return rho_design, label_name

    print(
        f"[surrogate] FALLBACK to trilinear (last: ok={last_ok}, detached={last_det}, vf_phys={last_vf:.4f} vs target={target_vf:.4f})",
        file=sys.stderr,
        flush=True,
    )
    return rho_tri, "trilinear_fallback"


class OnnxSurrogateUpsampler:
    """Sliding-window 3D ONNX super-resolution upsampler with zero PyTorch runtime dependency."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        provider: str = "auto",
        tile_size: int = DEFAULT_TILE_SIZE,
        stride: int = 16,
        batch_size: int = 8,
        num_threads: int | None = None,
    ) -> None:
        self.model_path = resolve_model_path(model_path)
        self.tile_size = int(tile_size)
        self.stride = int(stride)
        self.batch_size = max(1, int(batch_size))
        if self.tile_size < 4 or self.stride < 1:
            raise ValueError(f"invalid tile_size={self.tile_size}, stride={self.stride}")

        ort = _import_onnxruntime()
        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        default_intra = min(22, max(1, (os.cpu_count() or 4) // 2))
        sess_opts.intra_op_num_threads = default_intra if num_threads is None else max(1, int(num_threads))

        providers = _select_providers(ort, provider)
        self._session = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)
        self._active_providers: list[str] = list(self._session.get_providers())
        self._input_name: str = self._session.get_inputs()[0].name
        self._output_name: str = self._session.get_outputs()[0].name
        self._blend: np.ndarray = make_cosine_blend_window(self.tile_size)
        self.last_path: str = ""

    @property
    def providers(self) -> list[str]:
        return list(self._active_providers)

    def predict_tensor(self, x_cdhw: np.ndarray) -> np.ndarray:
        """Run overlapping 3D cosine-blended inference on a (6, D, H, W) tensor -> (D, H, W) float64."""
        t = self.tile_size
        x_pad, _, orig_dhw = pad_tensor_to_min_size(x_cdhw, (t, t, t))
        d_pad, h_pad, w_pad = int(x_pad.shape[1]), int(x_pad.shape[2]), int(x_pad.shape[3])

        d_starts = make_tile_starts(d_pad, t, self.stride)
        h_starts = make_tile_starts(h_pad, t, self.stride)
        w_starts = make_tile_starts(w_pad, t, self.stride)

        coords: list[tuple[int, int, int]] = [
            (d0, h0, w0)
            for d0 in d_starts
            for h0 in h_starts
            for w0 in w_starts
        ]

        pred_acc = np.zeros((d_pad, h_pad, w_pad), dtype=np.float64)
        weight_acc = np.zeros((d_pad, h_pad, w_pad), dtype=np.float64)
        blend = self._blend.astype(np.float64)

        for start in range(0, len(coords), self.batch_size):
            batch_coords: Sequence[tuple[int, int, int]] = coords[start : start + self.batch_size]
            batch_x = np.stack(
                [x_pad[:, d0 : d0 + t, h0 : h0 + t, w0 : w0 + t] for (d0, h0, w0) in batch_coords],
                axis=0,
            ).astype(np.float32, copy=False)
            out = self._session.run([self._output_name], {self._input_name: batch_x})[0]
            if out.ndim != 5 or out.shape[1] != 1:
                raise SurrogateError(f"unexpected ONNX output shape {out.shape}")
            for bi, (d0, h0, w0) in enumerate(batch_coords):
                tile_pred = np.asarray(out[bi, 0], dtype=np.float64)
                pred_acc[d0 : d0 + t, h0 : h0 + t, w0 : w0 + t] += tile_pred * blend
                weight_acc[d0 : d0 + t, h0 : h0 + t, w0 : w0 + t] += blend

        merged = pred_acc / np.maximum(weight_acc, 1e-12)
        od, oh, ow = orig_dhw
        return np.clip(merged[:od, :oh, :ow], 0.0, 1.0)

    def __call__(
        self,
        coarse_res: SimpResult,
        coarse_grid: VoxelGrid,
        fine_spec: Spec,
        fine_grid: VoxelGrid,
    ) -> np.ndarray:
        """Predict fine-grid initial density field (flat Fortran order) from coarse SIMP output."""
        if coarse_res.elem_ce is None:
            raise SurrogateError("coarse SimpResult is missing elem_ce required by ONNX surrogate")

        ce_c_norm = normalize_strain_energy(coarse_res.elem_ce, coarse_res.rho_phys >= 0.5)
        passive_solid, passive_void, clamp_elems, load_elems, _ = _build_passive_masks(fine_grid, fine_spec)
        h_min = min(fine_grid.dx, fine_grid.dy, fine_grid.dz)
        r_min_mm = max(1.5 * h_min, 0.5 * float(fine_spec.optimize.min_thickness_mm))
        r_min_voxels = r_min_mm / float(fine_spec.design_space.voxel_mm)
        target_vf = (
            float(coarse_res.volume_fraction)
            if fine_spec.optimize.objective == "min_mass"
            else float(fine_spec.optimize.volume_fraction)
        )

        x_cdhw = build_fine_input_tensor(
            rho_c=coarse_res.rho_phys,
            ce_c_norm=ce_c_norm,
            coarse_dims=(coarse_grid.nx, coarse_grid.ny, coarse_grid.nz),
            fine_dims=(fine_grid.nx, fine_grid.ny, fine_grid.nz),
            passive_void=passive_void,
            passive_solid=passive_solid,
            volume_fraction=target_vf,
            r_min_voxels=r_min_voxels,
        )
        pred_dhw = self.predict_tensor(x_cdhw)
        rho_ml = np.clip(channel_first_to_flat(pred_dhw), 0.0, 1.0)
        rho_tri = np.clip(channel_first_to_flat(x_cdhw[0]), 0.0, 1.0)
        dens_filter = DensityFilter(fine_grid, fine_spec.optimize.min_thickness_mm)
        rho_out, self.last_path = _ensure_connected_warm_start(
            rho_ml=rho_ml,
            rho_tri=rho_tri,
            dens_filter=dens_filter,
            grid=fine_grid,
            clamp_elems=clamp_elems,
            load_elems=load_elems,
            target_vf=target_vf,
            passive_void=passive_void,
            passive_solid=passive_solid,
        )
        return rho_out


def make_onnx_upsampler(
    model_path: str | Path | None = None,
    provider: str = "auto",
    stride: int = 16,
    batch_size: int = 8,
    num_threads: int | None = None,
) -> OnnxSurrogateUpsampler:
    """Create a callable ONNX surrogate upsampler for run_coarse_to_fine_simp."""
    return OnnxSurrogateUpsampler(
        model_path=model_path,
        provider=provider,
        stride=stride,
        batch_size=batch_size,
        num_threads=num_threads,
    )
