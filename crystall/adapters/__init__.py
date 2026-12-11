"""crystall.adapters — Individual calculator adapter implementations.

All public adapter classes are lazily re-exported here (PEP 562) so downstream
code only imports the adapter module it actually touches::

    from crystall.adapters import MLIPAdapter
    from crystall.calculators import AlignnAdapter
    from crystall.adapters.alignn import AlignnAdapter
"""

import importlib
from typing import Any

_LAZY_ADAPTERS: dict[str, tuple[str, str]] = {
    "AlignnAdapter": ("crystall.adapters.alignn", "AlignnAdapter"),
    "DeePAWAdapter": ("crystall.adapters.deepaw", "DeePAWAdapter"),
    "MatGLAdapter": ("crystall.adapters.matgl", "MatGLAdapter"),
    "MLIPAdapter": ("crystall.adapters.mlips", "MLIPAdapter"),
    "PhonaxAdapter": ("crystall.adapters.phonax", "PhonaxAdapter"),
    "UPETDosAdapter": ("crystall.adapters.upetdos", "UPETDosAdapter"),
    "discover_mlip_adapters": ("crystall.adapters.mlips", "discover_mlip_adapters"),
}

__all__ = list(_LAZY_ADAPTERS)


def __getattr__(name: str) -> Any:
    if name in _LAZY_ADAPTERS:
        module_name, attr_name = _LAZY_ADAPTERS[name]
        value = getattr(importlib.import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
