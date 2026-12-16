"""Hash the jcm code that a computation runs.

A mirror copies the behaviour of some jcm functions. :func:`record` finds those
functions by running the reference and watching which ones execute, so nobody
keeps the list by hand, and :func:`current` hashes each as it stands now. A
difference from the hash recorded when the two last agreed is the signal that
the mirror may be out of date.

The hash covers what a function computes, not how it is written down: comments,
docstrings, formatting, annotations and position in the file do not change it.
It also covers the values of the module-level data a function names (tables,
coefficients), since a changed coefficient is as much a changed formula as a
changed operator.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import importlib
import sys
import types
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

#: Hash recorded for a function that no longer exists.
MISSING = "missing"


def _without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        return body[1:]
    return body


def _canonical(node: Any) -> Any:
    """Return ``node`` as nested tuples that only behaviour changes.

    Written out rather than ``ast.dump`` because the dump's format differs
    between Python versions, and the lock is shared between them: empty fields
    are dropped, which is where the versions' trees differ.
    """
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if name in ("annotation", "returns", "type_comment", "type_params",
                        "kind", "ctx"):
                continue
            if name == "body" and isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                value = _without_docstring(value)
            if value is None or value == []:
                continue
            fields.append((name, _canonical(value)))
        return (type(node).__name__, tuple(fields))
    if isinstance(node, list):
        return tuple(_canonical(item) for item in node)
    return repr(node)


def _digest(value: Any) -> str:
    return hashlib.sha256(repr(value).encode()).hexdigest()[:12]


@functools.lru_cache(maxsize=None)
def _definitions(path: str) -> dict[str, ast.AST]:
    """Return a file's functions and methods by qualified name."""
    found: dict[str, ast.AST] = {}

    def visit(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found[prefix + node.name] = node
            elif isinstance(node, ast.ClassDef):
                visit(node.body, f"{prefix}{node.name}.")
            elif isinstance(node, (ast.If, ast.Try)):
                visit(node.body, prefix)
                visit(node.orelse, prefix)

    visit(ast.parse(Path(path).read_text()).body, "")
    return found


def _data_digest(value: Any) -> str | None:
    """Hash module-level data; ``None`` for anything that is not data."""
    if isinstance(value, (bool, int, float, str, bytes, type(None))):
        return _digest(value)
    if isinstance(value, (frozenset, set)):
        parts = [_data_digest(v) for v in value]
        return None if None in parts else _digest(sorted(parts))
    if isinstance(value, (tuple, list)):
        parts = [_data_digest(v) for v in value]
        return None if None in parts else _digest(parts)
    if isinstance(value, dict):
        parts = [(_data_digest(k), _data_digest(v)) for k, v in value.items()]
        return None if any(None in p for p in parts) else _digest(sorted(parts))
    if isinstance(value, np.ndarray) or type(value).__name__ == "ArrayImpl":
        array = np.asarray(value)
        return _digest((array.shape, str(array.dtype), array.tobytes()))
    return None


def _named_data(node: ast.AST, module: types.ModuleType) -> dict[str, str]:
    """Hash the module-level data ``node`` names, keyed ``module:NAME``."""
    found = {}
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            if not hasattr(module, child.id):
                continue
            digest = _data_digest(getattr(module, child.id))
            if digest is not None:
                found[f"{module.__name__}:{child.id}"] = digest
    return found


def _split(name: str) -> tuple[types.ModuleType, str]:
    module, _, qualname = name.partition(":")
    return importlib.import_module(module), qualname


def current(names: Iterable[str]) -> dict[str, str]:
    """Return the present hash of each ``module:qualname``.

    Hashes are of the source on disk for functions and of the live value for
    module-level data.
    """
    result = {}
    for name in names:
        try:
            module, qualname = _split(name)
        except ImportError:
            result[name] = MISSING
            continue
        node = _definitions(module.__file__).get(qualname)
        if node is not None:
            result[name] = _digest(_canonical(node))
        elif hasattr(module, qualname):
            result[name] = _data_digest(getattr(module, qualname)) or MISSING
        else:
            result[name] = MISSING
    return result


def _enclosing(qualname: str) -> str:
    """Return the function or method holding a nested function or lambda."""
    return qualname.split(".<locals>")[0]


@contextlib.contextmanager
def watch(packages: Iterable[str] = ("jcm",)) -> Iterator[set[str]]:
    """Collect ``module:qualname`` of the ``packages``' functions that run.

    JAX only runs a function's Python when it traces it, so the caller clears
    JAX's caches first (``jax.clear_caches()``) and traces inside.
    """
    roots = {str(Path(importlib.import_module(p).__file__).parent) + "/": p
             for p in packages}
    prefixes = tuple(roots)
    codes: set[types.CodeType] = set()

    def profile(frame, event, _arg):
        if event == "call" and frame.f_code.co_filename.startswith(prefixes):
            codes.add(frame.f_code)

    names: set[str] = set()
    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        yield names
    finally:
        sys.setprofile(previous)
        for code in codes:
            root = next(r for r in roots if code.co_filename.startswith(r))
            relative = Path(code.co_filename).relative_to(root).with_suffix("")
            parts = [p for p in relative.parts if p != "__init__"]
            module = ".".join([roots[root], *parts])
            qualname = _enclosing(code.co_qualname)
            if qualname in _definitions(code.co_filename):
                names.add(f"{module}:{qualname}")


def record(names: Iterable[str]) -> dict[str, str]:
    """Hash ``names`` and the module-level data they refer to."""
    names = sorted(names)
    result = current(names)
    for name in names:
        module, qualname = _split(name)
        node = _definitions(module.__file__).get(qualname)
        if node is not None:
            result.update(_named_data(node, module))
    return dict(sorted(result.items()))
