#__init__.py  lightweight coarse-to-fine & ONNX surrogate utilities (zero PyTorch dependency at runtime)

from __future__ import annotations

from hephaestus.surrogate.coarse_to_fine import (
    CoarseToFineReport,
    build_coarse_spec,
    run_coarse_to_fine_simp,
)
from hephaestus.surrogate.features import build_fine_input_tensor
from hephaestus.surrogate.grid_ops import (
    channel_first_to_flat,
    flat_to_3d,
    flat_to_channel_first,
    grid_3d_to_flat,
    normalize_strain_energy,
    upsample_field_trilinear,
)
from hephaestus.surrogate.infer import (
    OnnxSurrogateUpsampler,
    SurrogateError,
    make_onnx_upsampler,
    resolve_model_path,
)

__all__ = [
    "CoarseToFineReport",
    "OnnxSurrogateUpsampler",
    "SurrogateError",
    "build_coarse_spec",
    "build_fine_input_tensor",
    "channel_first_to_flat",
    "flat_to_3d",
    "flat_to_channel_first",
    "grid_3d_to_flat",
    "make_onnx_upsampler",
    "normalize_strain_energy",
    "resolve_model_path",
    "run_coarse_to_fine_simp",
    "upsample_field_trilinear",
]
