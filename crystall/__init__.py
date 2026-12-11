"""crystALL — Top-level package metadata and lazy public exports (PEP 562)."""

import importlib
import importlib.metadata
import re
from typing import Any

# ── Package Metadata ──────────────────────────────────────────────────────────
try:
    try:
        _meta = importlib.metadata.metadata("crystall-search")
    except importlib.metadata.PackageNotFoundError:
        _meta = importlib.metadata.metadata("crystall")
    _urls = {
        k.strip().lower(): v.strip()
        for k, v in (
            u.split(", ", 1) for u in _meta.get_all("Project-URL", []) if ", " in u
        )
    }
    _PACKAGE_NAME = _meta.get("Name")
    __version__ = _meta.get("Version")
    __release__ = _urls.get("release")
    __authors__ = _meta.get("Author") or ", ".join(
        re.sub(r"\s*<.*?>", "", a) for a in _meta.get_all("Author-email", [])
    )
    _DOC_URL = _urls.get("documentation")
    __rep__ = _urls.get("repository")
    __doi__ = _urls.get("doi")
except importlib.metadata.PackageNotFoundError:
    _PACKAGE_NAME = "crystall"
    __version__ = "X.X.X"
    __release__ = "YYYY-MM"
    __authors__ = "Ricardo Amaral, Adam Krajewski, Jonathan Siegel"
    _DOC_URL = "crystALL.mpdd.org"
    __rep__ = "github.com/PhasesResearchLab/crystALL"
    __doi__ = "doi.org/10.xxxx/xxxxx"

__bibtex__ = "@software{amaral-krajewski2026crystall, title={crystALL: A data-driven materials discovery platform}, author={{Amaral, R.} and {Krajewski, A. M.}}, journal={npj Computational Materials}, volume={X}, number={1}, pages={1-10}, year={2026}, publisher={Nature Publishing Group}, doi={10.xxxx.xxxxx-xxxx}}"

# ── PEP 562 Lazy Public Exports ───────────────────────────────────────────────
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CrystALLSearch": ("crystall.core", "CrystALLSearch"),
    "MLIPAdapter": ("crystall.adapters.mlips", "MLIPAdapter"),
    "ObjectiveRegistry": ("crystall.calculators", "ObjectiveRegistry"),
    "load_adapters": ("crystall.calculators", "load_adapters"),
    "run_local": ("crystall.prototypes", "run_local"),
    "run_MPDD": ("crystall.prototypes", "run_MPDD"),
    "run_MPDD_devs": ("crystall.prototypes", "run_MPDD_devs"),
    "run_optimade": ("crystall.prototypes", "run_optimade"),
}

__all__ = [
    *_LAZY_EXPORTS,
    "__version__",
    "__release__",
    "__authors__",
    "__rep__",
    "__doi__",
    "__bibtex__",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'crystall' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
