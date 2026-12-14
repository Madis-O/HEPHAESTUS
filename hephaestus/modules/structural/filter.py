#filter.py  backward-compatible shim re-exporting shared geometry filters from core
# structural, thermal, and future modules share DensityFilter and heaviside_project via core/filter.py.

from hephaestus.core.filter import (
    DensityFilter,
    discreteness_mnd,
    heaviside_project,
    symmetrize_field,
)

__all__ = ["DensityFilter", "discreteness_mnd", "heaviside_project", "symmetrize_field"]
