#__init__.py  lightweight coarse-to-fine & ONNX surrogate utilities (zero PyTorch dependency at runtime)

from __future__ import annotations

from hephaestus.surrogate.coarse_to_fine import (
    CoarseToFineReport,
    build_coarse_spec,
    run_coarse_to_fine_simp,
)
from hephaestus.surrogate.grid_ops import (
    channel_first_to_flat,
    flat_to_3d,
    flat_to_channel_first,
    grid_3d_to_flat,
    normalize_strain_energy,
    upsample_field_trilinear,
)

__all__ = [
    "CoarseToFineReport",
    "build_coarse_spec",
    "channel_first_to_flat",
    "flat_to_3d",
    "flat_to_channel_first",
    "grid_3d_to_flat",
    "normalize_strain_energy",
    "run_coarse_to_fine_simp",
    "upsample_field_trilinear",
]
