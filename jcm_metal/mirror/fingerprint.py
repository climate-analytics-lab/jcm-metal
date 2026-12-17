"""Hash the jcm code that a computation runs.

A mirror copies the behaviour of some jcm functions. :func:`record` finds those
functions by running the reference and watching which ones execute, so nobody
keeps the list by hand, and :func:`current` hashes each as it stands now. A
difference from the hash recorded when the two last agreed is the signal that
the mirror may be out of date.

The hash covers what a function computes, not how it is written down: comments,
docstrings, formatting, annotations and position in the file do not change it.
It also covers what the names in the function stand for. The constants it reads
from modules and classes (``RATE``, ``constants.RATE``, ``self.RATE``) have
entries of their own, hashed by value, since a changed coefficient is as much a
changed formula as a changed operator. For any other module-level name, the
statement that binds it counts as part of the function: an import, a
``functools.partial``, a table of functions. What the function gets from its
arguments, or from attributes set when the model was built, is not covered: the
mirror is given the same values (see :mod:`~jcm_metal.mirror.settings`).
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


@functools.lru_cache(maxsize=None)
def _bindings(path: str) -> dict[str, tuple[ast.AST, ...]]:
    """Return what binds each module-level name of a file, in file order.

    An import is reduced to the one name it binds, so that importing something
    else beside it changes nothing. What a function does is left out, and so are
    the methods of a class, because each is fingerprinted where it runs.
    """
    found: dict[str, list[ast.AST]] = {}

    def visit(body):
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    origin = (*(getattr(node, "module", None) or "").split("."),
                              alias.name)
                    found.setdefault(name, []).append(ast.Constant(origin))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.setdefault(node.name, []).append(ast.Constant("def"))
            elif isinstance(node, ast.ClassDef):
                fields = [n for n in node.body if not isinstance(
                    n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                found.setdefault(node.name, []).append(ast.ClassDef(
                    node.name, node.bases, node.keywords, fields,
                    node.decorator_list))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                function = any(isinstance(n, ast.Lambda) for n in ast.walk(node))
                for target in getattr(node, "targets", None) or [node.target]:
                    for child in ast.walk(target):
                        if isinstance(child, ast.Name):
                            found.setdefault(child.id, []).append(
                                ast.Constant("def") if function else node)
            for part in ("body", "orelse", "finalbody", "handlers"):
                if isinstance(node, (ast.If, ast.Try, ast.With,
                                     ast.ExceptHandler)):
                    visit(getattr(node, part, []))

    visit(ast.parse(Path(path).read_text()).body)
    return {name: tuple(nodes) for name, nodes in found.items()}


@functools.lru_cache(maxsize=None)
def _filled_in_running(path: str) -> frozenset[str]:
    """Return a file's module-level names that hold what its functions put there.

    Those are the containers that start empty, and the names that start as ``None``
    and that a function declares ``global``: caches, whose content is no part of the
    code. A name that starts with a value and is declared ``global`` is a setting,
    such as jcm's physical constants, and is hashed like any other data.
    """
    tree = ast.parse(Path(path).read_text())
    rebound = {name for node in ast.walk(tree) if isinstance(node, ast.Global)
               for name in node.names}

    def starts_empty(name, node):
        value = getattr(node, "value", None)
        if isinstance(value, ast.Constant) and value.value is None:
            return name in rebound
        if isinstance(value, ast.Call):
            return (isinstance(value.func, ast.Name)
                    and value.func.id in ("dict", "list", "set")
                    and not (value.args or value.keywords))
        return (isinstance(value, (ast.Dict, ast.List))
                and not (getattr(value, "keys", None) or getattr(value, "elts", None)))

    return frozenset(name for name, nodes in _bindings(path).items()
                     if all(starts_empty(name, node) for node in nodes))


def _is_filled_in_running(module: types.ModuleType | None, name: str) -> bool:
    path = getattr(module, "__file__", None)
    return bool(path) and path.endswith(".py") and name in _filled_in_running(path)


def _bound(node: ast.AST, module: types.ModuleType,
           seen: frozenset[str] = frozenset()) -> tuple:
    """Return how the module-level names in ``node`` are bound, all the way down.

    Names of plain data are left out, as they are hashed by value.
    """
    result = []
    for name in sorted({child.id for child in ast.walk(node)
                        if isinstance(child, ast.Name)} - seen):
        nodes = _bindings(module.__file__).get(name)
        if nodes is None or (
                _data_digest(getattr(module, name, None)) is not None
                and not _is_filled_in_running(module, name)):
            continue
        result.append((name, *(
            (_canonical(n), _bound(n, module, seen | {name})) for n in nodes)))
    return tuple(result)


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


def _named_data(node: ast.AST, module: types.ModuleType, owner: type | None,
                packages: frozenset[str]) -> dict[str, str]:
    """Hash the constants ``node`` reads, keyed ``module:NAME``.

    ``owner`` is the class ``node`` is a method of. Data of modules outside
    ``packages`` is left out: a constant of numpy is not a reference.
    """
    namespace = dict(vars(module))
    for child in ast.walk(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            namespace.update(_imported(child, packages))

    def watched(holder: Any) -> bool:
        name = (holder.__name__ if isinstance(holder, types.ModuleType)
                else holder.__module__)
        return name.split(".")[0] in packages

    def holder_of(value: ast.expr) -> Any:
        """Return the module or class that ``value`` names, if it names one."""
        if isinstance(value, ast.Name):
            if value.id in ("self", "cls"):
                return owner
            found = namespace.get(value.id)
            found = found.value if isinstance(found, _Imported) else found
        elif isinstance(value, ast.Attribute):
            found = getattr(holder_of(value.value), value.attr, None)
        else:
            return None
        return found if isinstance(found, (types.ModuleType, type)) else None

    found: dict[str, str] = {}

    def add(key: str, value: Any) -> None:
        home, name = key.split(":")
        if name.endswith("__") or _is_filled_in_running(sys.modules.get(home), name):
            return
        digest = _data_digest(value)
        if digest is not None:
            found[key] = digest

    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in namespace:
            value = namespace[child.id]
            if isinstance(value, _Imported):
                add(value.origin, value.value)
            else:
                add(f"{module.__name__}:{child.id}", value)
        if not isinstance(child, ast.Attribute):
            continue
        holder = holder_of(child.value)
        if holder is None or not watched(holder):
            continue
        if isinstance(holder, types.ModuleType):
            add(f"{holder.__name__}:{child.attr}",
                getattr(holder, child.attr, None))
        else:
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


def _imported(node: ast.Import | ast.ImportFrom,
              packages: frozenset[str]) -> dict[str, Any]:
    """Return what an absolute import of the ``packages``' modules binds."""
    bound: dict[str, Any] = {}
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(".")[0] in packages:
                imported = importlib.import_module(alias.name)
                root = alias.name.split(".")[0]
                bound[alias.asname or root] = (
                    imported if alias.asname else sys.modules[root])
        return bound
    if node.level or (node.module or "").split(".")[0] not in packages:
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

    Functions are hashed by their source on disk. Module-level data is hashed by
    its live value, so a physical constant overridden for a run counts as a
    change: no check says whether a mirror follows it.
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
            result[name] = _digest((_canonical(node), _bound(node, module)))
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


def record(names: Iterable[str],
           packages: Iterable[str] = ("jcm",)) -> dict[str, str]:
    """Hash ``names`` and the constants of ``packages`` they read."""
    names, packages = sorted(names), frozenset(packages)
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
            node, module, owner if isinstance(owner, type) else None, packages))
    return dict(sorted(result.items()))
