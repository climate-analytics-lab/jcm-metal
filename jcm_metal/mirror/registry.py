"""Which mirror stands for which jcm term, and when it may be used.

A mirror is registered for one jcm class by that class's import path. It is
used for a term only if all of these hold, and otherwise the term runs as jcm
wrote it:

1. the term is an instance of exactly that class, since a subclass may override
   anything;
2. the mirror says it supports the term's configuration;
3. the jcm code it copies is what it was last compared with
   (:mod:`~jcm_metal.mirror.lock`);
4. the parameters it was not seen to follow have the values it was compared at;
5. the mirrors whose output it takes over directly are in use too.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import weakref
from typing import Any, ClassVar, Iterable, Iterator

import jax
import numpy as np
from flax import nnx

from jcm_metal.mirror import lock as lock_module

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Accepted:
    """A difference from jcm that a mirror declares to be rounding.

    ``stray`` columns and a mean difference of ``bias`` are accepted where they
    are more than the disturbed runs allow.
    """

    why: str
    stray: int = 0
    bias: float = 0.0


class TermMirror:
    """A second implementation of one jcm ``PhysicsTerm`` class.

    One instance is made per term and model, so an instance is the place for
    compiled kernels, tables and anything else derived from ``self.term``.
    """

    #: ``"module:Class"`` of the term this stands for.
    reference: ClassVar[str]
    #: Name in the lock file and in logs; set by :meth:`Registry.register`.
    name: ClassVar[str]
    #: Names of mirrors whose results this one reads in their own layout, which
    #: the jcm term would not have produced.
    needs: ClassVar[tuple[str, ...]] = ()
    #: Output fields this mirror leaves different on purpose, as patterns, with
    #: the reason. They are not compared while it is in use, and the lock says so.
    not_compared: ClassVar[dict[str, str]] = {}
    #: Output fields, as patterns, where the kernel's rounding is larger than what
    #: disturbed inputs do to jcm, with what is accepted instead and why. Show
    #: that it is rounding first, by comparing both with jcm in float64.
    accepted: ClassVar[dict[str, Accepted]] = {}

    def __init__(self, term: Any) -> None:
        self.term = term

    @classmethod
    def unsupported(cls, term: Any) -> str | None:
        """Return why ``term``'s configuration is not covered, else ``None``."""
        return None


def parameter_values(term: Any) -> dict[str, np.ndarray]:
    """Return ``term``'s numeric parameters by path.

    These are the leaves of its ``nnx.Param`` attributes, the set jcm
    differentiates with respect to.
    """
    if not isinstance(term, nnx.Module):
        return {}
    leaves = jax.tree_util.tree_flatten_with_path(nnx.state(term, nnx.Param))[0]
    return {parameter_name(path): np.asarray(leaf) for path, leaf in leaves}


def parameter_name(path: Any) -> str:
    """Return the dotted name of one leaf of ``nnx.state(term, nnx.Param)``."""
    # flax puts each parameter's leaves under a ``value`` attribute.
    return ".".join(jax.tree_util.keystr((key,), simple=True) for key in path
                    if getattr(key, "name", None) != "value")


@dataclasses.dataclass(frozen=True, eq=False)
class Selection:
    """The mirrors in use for one physics object.

    Compared and hashed by identity, so it can key whatever is derived from
    the choice (compiled code, stage plans) for as long as the choice lives.
    """

    mirrors: dict[int, TermMirror]
    #: Why each registered mirror whose term is present is not in use.
    skipped: dict[str, str]
    #: ``None`` compiles neighbouring jcm terms into one function. With a dict,
    #: each is compiled by itself and kept there, so that many selections of one
    #: physics can share them (the parity check tries some fifty).
    term_code: dict | None = None

    def get(self, term: Any) -> TermMirror | None:
        """Return the mirror standing in for ``term``, if any."""
        return self.mirrors.get(id(term))

    def name_of(self, term: Any) -> str | None:
        """Return the name of the mirror standing in for ``term``, if any."""
        mirror = self.get(term)
        return None if mirror is None else mirror.name

    @property
    def complete(self) -> bool:
        """Whether every term that has a mirror runs as one.

        Only then may a mirror keep a result to itself on the grounds that the
        terms known to read it are mirrors too.
        """
        return not self.skipped

    def uses(self, name: str) -> bool:
        """Return whether the mirror ``name`` is in use."""
        return any(mirror.name == name for mirror in self.mirrors.values())

    @property
    def term_names(self) -> frozenset[str]:
        """The names of the terms that run as mirrors."""
        return frozenset(m.term.name for m in self.mirrors.values())


class Registry:
    """The mirrors of one package."""

    def __init__(self, lock: lock_module.Lock, stale_variable: str) -> None:
        self.lock = lock
        self.stale_variable = stale_variable
        self.mirrors: dict[str, type[TermMirror]] = {}
        #: jcm code the package relies on without replacing it, by lock name:
        #: ``"module:Class"`` of a term, or ``None`` if it is not a term.
        self.relied_on: dict[str, str | None] = {}
        self._selections: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._reported: set[str] = set()

    def register(self, cls: type[TermMirror]) -> type[TermMirror]:
        """Class decorator: use ``cls`` for the jcm class it names."""
        if cls.reference in self.mirrors:
            raise ValueError(f"{cls.reference} already has a mirror: "
                             f"{self.mirrors[cls.reference].__name__}")
        cls.name = cls.reference.partition(":")[2]
        self.mirrors[cls.reference] = cls
        return cls

    def rely_on(self, name: str, reference: str | None = None) -> str:
        """Keep a lock entry for jcm code this package makes assumptions about.

        Ask :meth:`usable` with ``name`` before acting on the assumption.
        """
        self.relied_on[name] = reference
        return name

    def for_term(self, term: Any) -> type[TermMirror] | None:
        """Return the mirror registered for exactly ``term``'s class."""
        kind = type(term)
        return self.mirrors.get(f"{kind.__module__}:{kind.__qualname__}")

    def stale_reason(self, name: str) -> str | None:
        """Return how ``name``'s reference differs from its lock entry."""
        changed = self.lock.changed(name)
        if changed is None:
            return "it has never been compared with jcm"
        if changed:
            shown = ", ".join(changed[:4])
            more = f" and {len(changed) - 4} more" if len(changed) > 4 else ""
            return f"not the jcm it was compared with: {shown}{more}"
        return None

    def _pinned_reason(self, name: str, term: Any) -> str | None:
        pinned = self.lock.entries.get(name, {}).get("pinned", {})
        if not pinned:
            return None
        values = parameter_values(term)
        for key, locked in pinned.items():
            if key not in values:
                return f"its parameter {key} no longer exists"
            if not np.array_equal(np.asarray(values[key], np.float32),
                                  np.asarray(locked, np.float32)):
                return (f"{key} differs from {locked}, and the mirror was not "
                        "seen to follow it")
        return None

    def usable(self, name: str) -> tuple[bool, str | None]:
        """Apply the stale policy: ``(use it, what to tell the user)``."""
        reason = self.stale_reason(name)
        if reason is None:
            return True, None
        return (lock_module.policy(self.stale_variable) == lock_module.WARN,
                reason)

    def select(self, physics: Any, disabled: Iterable[str] = (),
               verified: bool = True) -> Selection:
        """Return the mirrors to use for ``physics``, decided once per object.

        The parity check isolates a mirror by naming the others in
        ``disabled``, and takes them whatever the lock says with
        ``verified=False``, since it is what writes the lock.
        """
        key = (frozenset(disabled), verified)
        cached = self._selections.setdefault(physics, {})
        if key not in cached:
            cached[key] = self._select(physics, *key)
        return cached[key]

    @contextlib.contextmanager
    def using(self, physics: Any, selection: Selection) -> Iterator[None]:
        """Have :meth:`select` answer ``selection`` for ``physics`` meanwhile."""
        choices, default = self._selections.setdefault(physics, {}), (frozenset(), True)
        previous = choices.pop(default, None)
        choices[default] = selection
        try:
            yield
        finally:
            del choices[default]
            if previous is not None:
                choices[default] = previous

    def _select(self, physics: Any, disabled: frozenset[str],
                verified: bool) -> Selection:
        chosen: dict[str, tuple[type[TermMirror], Any]] = {}
        skipped: dict[str, str] = {}
        for term in physics.terms:
            cls = self.for_term(term)
            if cls is None:
                continue
            if cls.name in disabled:
                skipped[cls.name] = "disabled"
                continue
            reason = cls.unsupported(term)
            if reason is None and verified:
                reason = self._pinned_reason(cls.name, term)
            if reason is not None:
                skipped[cls.name] = reason
                self._report(logging.INFO, cls.name, reason)
                continue
            use, stale = self.usable(cls.name) if verified else (True, None)
            if stale is not None:
                self._report(logging.WARNING, cls.name, stale, used=use)
            if use:
                chosen[cls.name] = (cls, term)
            else:
                skipped[cls.name] = stale
        # Leaving one out can leave out another that needs it, so repeat until
        # nothing changes.
        while missing := {
                name: next(n for n in cls.needs if n not in chosen)
                for name, (cls, _) in chosen.items()
                if any(n not in chosen for n in cls.needs)}:
            for name, needed in missing.items():
                del chosen[name]
                skipped[name] = f"it needs {needed}, which is not in use"
                self._report(logging.INFO, name, skipped[name])
        return Selection({id(term): cls(term) for cls, term in chosen.values()},
                         skipped)

    def _report(self, level: int, name: str, reason: str,
                used: bool = False) -> None:
        if name not in self._reported:
            self._reported.add(name)
            logger.log(level, "%s %s: %s", name,
                       "is used although" if used else "runs as jcm's own code",
                       reason)
