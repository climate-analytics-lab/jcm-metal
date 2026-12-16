"""This package's mirrors: the registry every kernel module adds itself to."""

from __future__ import annotations

from pathlib import Path

from jcm_metal.mirror.lock import Lock
from jcm_metal.mirror.registry import Registry, Selection, TermMirror

#: Environment variable holding the stale-mirror policy (``fallback``/``warn``).
STALE_VARIABLE = "JCM_METAL_STALE"

REGISTRY = Registry(Lock(Path(__file__).with_name("reference.lock.json")),
                    STALE_VARIABLE)
register = REGISTRY.register


def load_all() -> Registry:
    """Import every kernel module, which registers its mirrors."""
    import importlib
    import pkgutil

    from jcm_metal import kernels, radiation

    for package in (kernels, radiation):
        for module in pkgutil.iter_modules(package.__path__):
            importlib.import_module(f"{package.__name__}.{module.name}")
    return REGISTRY


__all__ = ["REGISTRY", "Selection", "TermMirror", "load_all", "register"]
