"""What a term is configured with, in a form the lock can hold.

A fingerprint says that the reference's code is the code a mirror was compared
with. It says nothing about the options and coefficients the comparison used,
and a mirror may be right for those and wrong for others. So the lock keeps them
too, and at run time anything that differs has to be something the mirror is
known to follow.

Arrays that are not parameters (tables, the grid) are left out. A mirror reads
them from the term it is given, and they differ between resolutions.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
from typing import Any, Iterator

import jax
import numpy as np
from flax import nnx

#: Longest parameter or option to write out; a longer one is hashed.
_SHOWN = 16


def _rounded(value: float) -> float:
    """Return ``value`` as float32 holds it, whichever precision it came in."""
    with np.errstate(over="ignore"):
        return float(np.float32(value))


def _contents(value: Any) -> Any:
    """Return what can be compared in ``value``, as nested lists."""
    if isinstance(value, enum.Enum):
        return str(value)
    if isinstance(value, (bool, int, str, type(None))):
        return value
    if isinstance(value, (float, np.floating)):
        return _rounded(value)
    if isinstance(value, (tuple, list)):
        return [_contents(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_contents(item) for item in value), key=repr)
    if isinstance(value, dict):
        return sorted(([_contents(k), _contents(v)] for k, v in value.items()),
                      key=repr)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [type(value).__qualname__,
                *([f.name, _contents(getattr(value, f.name))]
                  for f in dataclasses.fields(value))]
    return getattr(value, "__qualname__", type(value).__qualname__)


def _shown(contents: Any) -> Any:
    """Return ``contents``, or its hash if it is too long to read."""
    def size(item):
        return sum(map(size, item)) if isinstance(item, list) else 1

    if size(contents) <= _SHOWN:
        return contents
    return "sha256:" + hashlib.sha256(repr(contents).encode()).hexdigest()[:12]


def parameters(term: Any) -> Iterator[tuple[str, Any]]:
    """Yield the name and value of each of ``term``'s parameters.

    These are the leaves of its ``nnx.Param`` attributes, the set jcm
    differentiates with respect to, in the order of ``nnx.state``.
    """
    if not isinstance(term, nnx.Module):
        return
    for path, leaf in jax.tree_util.tree_flatten_with_path(
            nnx.state(term, nnx.Param))[0]:
        yield _parameter_name(term, path), leaf


def _parameter_name(term: Any, path: Any) -> str:
    """Return the dotted name of one leaf, with fields named and not numbered."""
    parts, holder = [], term
    for key in path:
        if getattr(key, "name", None) == "value":  # flax's own level
            continue
        name = jax.tree_util.keystr((key,), simple=True)
        if isinstance(key, jax.tree_util.FlattenedIndexKey) and (
                dataclasses.is_dataclass(holder)):
            name = dataclasses.fields(holder)[key.key].name
        parts.append(name)
        holder = getattr(holder, name, None)
        if isinstance(holder, nnx.Variable):
            holder = holder.get_value()
    return ".".join(parts)


def _options(term: Any) -> Iterator[tuple[str, Any]]:
    """Yield the attributes of ``term`` that are not parameters or arrays."""
    for name, value in vars(term).items():
        if name.startswith("_pytree__"):
            continue
        if isinstance(value, nnx.Variable):
            value = value.get_value()
            if dataclasses.is_dataclass(value):
                # The fields that choose between code paths are not leaves.
                yield from (
                    (f"{name}.{f.name}", getattr(value, f.name))
                    for f in dataclasses.fields(value)
                    if not f.metadata.get("pytree_node", True))
        elif not isinstance(value, (np.ndarray, jax.Array)):
            yield name, value


def settings(term: Any) -> dict[str, Any]:
    """Return everything ``term`` is configured with, by name."""
    found = {name: _shown(_contents(value)) for name, value in _options(term)}
    for name, leaf in parameters(term):
        found[name] = _shown(_contents(np.asarray(leaf).tolist()))
    return dict(sorted(found.items()))
