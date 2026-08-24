"""Concrete research methods with cycle-safe lazy public exports.

Backends depend on the leaf utilities in :mod:`flow_objectives`. Importing that leaf must not
eagerly construct the CDM program package, which in turn imports those backends.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cdm import CDMProgram

__all__ = ["CDMProgram"]

_EXPORT_MODULES = {"CDMProgram": ".cdm"}


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
