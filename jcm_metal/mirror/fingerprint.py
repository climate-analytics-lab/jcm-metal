"""Hash the jcm code that a computation runs.

A mirror copies the behaviour of some jcm functions. :func:`record` finds those
functions by running the reference and watching which ones execute, so nobody
keeps the list by hand, and :func:`current` hashes each as it stands now. A
difference from the hash recorded when the two last agreed is the signal that
the mirror may be out of date.

The hash covers what a function computes, not how it is written down: comments,
docstrings, formatting, annotations and position in the file do not change it.
It also covers the values of the constants a function reads from modules and
classes (``RATE``, ``constants.RATE``, ``self.RATE``), since a changed
coefficient is as much a changed formula as a changed operator. What the function
gets from its arguments, or from attributes set when the model was built, is not
part of it: the mirror is given the same values.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import enum
import functools
import gc
import hashlib
import importlib
import inspect
import sys
import types
from pathlib import Path
from typing import Any, Iterable, Iterator

import jax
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
    """Return a file's functions and methods by qualified name.

    A lambda given a name by a module-level assignment counts as a function.
    """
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
            elif isinstance(node, ast.Assign) and any(
                    isinstance(n, ast.Lambda) for n in ast.walk(node.value)):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        found[prefix + target.id] = node

    visit(ast.parse(Path(path).read_text()).body, "")
    return found


def _data_digest(value: Any) -> str | None:
    """Hash module-level data; ``None`` for anything that is not data."""
    if isinstance(value, enum.Enum):
        return _digest(str(value))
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
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _data_digest({f.name: getattr(value, f.name)
                             for f in dataclasses.fields(value)})
    if isinstance(value, (np.ndarray, np.generic)) or type(value).__name__ == "ArrayImpl":
        array = np.asarray(value)
        return _digest((array.shape, str(array.dtype), array.tobytes()))
    return None


def _named_data(node: ast.AST, module: types.ModuleType,
                owner: type | None) -> dict[str, str]:
    """Hash the constants ``node`` reads, keyed ``module:NAME``.

    ``owner`` is the class ``node`` is a method of. Data of packages outside
    the function's own is left out: a constant of numpy is not a reference.
    """
    package = module.__name__.split(".")[0]
    namespace = dict(vars(module))
    for child in ast.walk(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            namespace.update(_imported(child, package))

    found: dict[str, str] = {}

    def add(key: str, value: Any) -> None:
        digest = _data_digest(value)
        if digest is not None and not key.endswith("__"):
            found[key] = digest

    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in namespace:
            value = namespace[child.id]
            if isinstance(value, _Imported):
                add(value.origin, value.value)
            else:
                add(f"{module.__name__}:{child.id}", value)
        if not (isinstance(child, ast.Attribute)
                and isinstance(child.value, ast.Name)):
            continue
        holder = namespace.get(child.value.id)
        if isinstance(holder, _Imported):
            holder = holder.value
        if child.value.id in ("self", "cls"):
            holder = owner
        if isinstance(holder, types.ModuleType):
            if holder.__name__.split(".")[0] == package:
                add(f"{holder.__name__}:{child.attr}",
                    getattr(holder, child.attr, None))
        elif (isinstance(holder, type)
              and holder.__module__.split(".")[0] == package):
            # Keyed by the class it is read from, not the one that defines it,
            # so that a subclass that starts to override it shows.
            key = f"{holder.__module__}:{holder.__qualname__}.{child.attr}"
            with contextlib.suppress(AttributeError):
                add(key, inspect.getattr_static(holder, child.attr))
    return found


@dataclasses.dataclass(frozen=True)
class _Imported:
    """A name imported inside a function, and where it lives."""

    value: Any
    origin: str


def _imported(node: ast.Import | ast.ImportFrom, package: str) -> dict[str, Any]:
    """Return what an absolute import of ``package``'s own modules binds."""
    bound: dict[str, Any] = {}
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.asname and alias.name.split(".")[0] == package:
                bound[alias.asname] = importlib.import_module(alias.name)
        return bound
    if node.level or (node.module or "").split(".")[0] != package:
        return bound
    source = importlib.import_module(node.module)
    for alias in node.names:
        value = getattr(source, alias.name, None)
        bound[alias.asname or alias.name] = (
            value if isinstance(value, (types.ModuleType, type))
            else _Imported(value, f"{node.module}:{alias.name}"))
    return bound


def _split(name: str) -> tuple[types.ModuleType, str]:
    module, _, qualname = name.partition(":")
    return importlib.import_module(module), qualname


def _lookup(module: types.ModuleType, qualname: str) -> Any:
    """Return ``module``'s attribute, or a constant of a class as it is defined."""
    owner, _, name = qualname.rpartition(".")
    if not owner:
        return getattr(module, name)
    return inspect.getattr_static(
        functools.reduce(getattr, owner.split("."), module), name)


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
            continue
        try:
            result[name] = _data_digest(_lookup(module, qualname)) or MISSING
        except AttributeError:
            result[name] = MISSING
    return result


def _enclosing(qualname: str) -> str:
    """Return the function or method holding a nested function or lambda."""
    return qualname.split(".<locals>")[0]


def clear_caches(packages: Iterable[str]) -> None:
    """Forget cached results, so that everything runs, and is seen, again.

    JAX runs a function's Python only the first time it traces it, and a
    ``functools.lru_cache`` function runs once for each set of arguments.
    """
    jax.clear_caches()
    roots = set(packages)
    for item in gc.get_objects():
        if (type(item) is functools._lru_cache_wrapper
                and (item.__module__ or "").split(".")[0] in roots):
            item.cache_clear()


@contextlib.contextmanager
def watch(packages: Iterable[str] = ("jcm",)) -> Iterator[set[str]]:
    """Collect ``module:qualname`` of the ``packages``' functions that run.

    Call :func:`clear_caches` first, and trace inside.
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
            definitions = _definitions(code.co_filename)
            if qualname == "<lambda>":
                qualname = next(
                    (name for name, node in definitions.items()
                     if isinstance(node, ast.Assign)
                     and node.lineno <= code.co_firstlineno <= node.end_lineno),
                    qualname)
            if qualname in definitions:
                names.add(f"{module}:{qualname}")


def record(names: Iterable[str]) -> dict[str, str]:
    """Hash ``names`` and the constants they read."""
    names = sorted(names)
    result = current(names)
    for name in names:
        module, qualname = _split(name)
        node = _definitions(module.__file__).get(qualname)
        if node is None:
            continue
        owner = functools.reduce(
            lambda holder, part: getattr(holder, part, None),
            qualname.split(".")[:-1], module)
        result.update(_named_data(
            node, module, owner if isinstance(owner, type) else None))
    return dict(sorted(result.items()))
