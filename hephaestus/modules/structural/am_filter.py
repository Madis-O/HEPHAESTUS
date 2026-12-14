#am_filter.py  backward-compatible shim re-exporting 45-deg AM overhang filter from core
# shared by structural and thermal modules without coupling them to each other.

from hephaestus.core.am_filter import (
    OverhangCache,
    am_overhang_adjoint,
    am_overhang_filter,
    audit_overhang_45deg,
)

__all__ = [
    "OverhangCache",
    "am_overhang_adjoint",
    "am_overhang_filter",
    "audit_overhang_45deg",
]
