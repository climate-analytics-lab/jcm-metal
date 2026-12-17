"""Which mirror stands for which jcm term, and when it may be used.

A mirror is registered for one jcm class by that class's import path. It is
used for a term only if all of these hold, and otherwise the term runs as jcm
wrote it:

1. the term is an instance of exactly that class, since a subclass may override
   anything;
2. the mirror says it supports the term's configuration;
3. the jcm code it copies is what it was last compared with
   (:mod:`~jcm_metal.mirror.lock`);
4. the term is configured as it was then, except for settings the mirror is
   known to follow (:mod:`~jcm_metal.mirror.settings`);
5. the mirrors whose output it takes over directly are in use too.

The terms without a mirror matter too. Mirrors may keep results from them, and
which results they can do without is known only for terms that were there when the
mirrors were compared with jcm. So the lock has an entry for each of those.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fnmatch
import logging
import weakref
from typing import Any, ClassVar, Iterable, Iterator

from jcm_metal.mirror import lock as lock_module
from jcm_metal.mirror.settings import settings

logger = logging.getLogger(__name__)

_ASIDE = "runs as jcm's own code"


def class_path(term: Any) -> str:
    """Return the import path of ``term``'s class, as ``"module:Class"``."""
    return f"{type(term).__module__}:{type(term).__qualname__}"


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
    #: Settings of the term, as patterns, that this mirror is right for at any
    #: value, with the reason. Only for what the parameter audit cannot find out:
    #: it varies the parameters that are real numbers, and not options, indices
    #: or what was worked out from the grid.
    follows: ClassVar[dict[str, str]] = {}

    def __init__(self, term: Any) -> None:
        self.term = term

    @classmethod
    def unsupported(cls, term: Any) -> str | None:
        """Return why ``term``'s configuration is not covered, else ``None``."""
        return None


@dataclasses.dataclass(frozen=True, eq=False)
class Selection:
    """The mirrors in use for one physics object.

    Compared and hashed by identity, so it can key whatever is derived from
    the choice (compiled code, stage plans) for as long as the choice lives.
    """

    mirrors: dict[int, TermMirror]
    #: Why each registered mirror whose term is present is not in use.
    skipped: dict[str, str]
    #: Why nothing is known of what these terms, which have no mirror, read.
    unfamiliar: dict[str, str] = dataclasses.field(default_factory=dict)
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
        """Whether this is a set of terms whose needs are known.

        That takes every term that has a mirror to run as one, and every other to
        be as it was when they were compared. Only then may a mirror keep a result
        to itself on the grounds that the terms that read it are mirrors too.
        """
        return not (self.skipped or self.unfamiliar)

    def uses(self, name: str) -> bool:
        """Return whether the mirror ``name`` is in use."""
        return any(mirror.name == name for mirror in self.mirrors.values())


class Registry:
    """The mirrors of one package."""

    def __init__(self, lock: lock_module.Lock, stale_variable: str) -> None:
        self.lock = lock
        self.stale_variable = stale_variable
        self.mirrors: dict[str, type[TermMirror]] = {}
        #: Lock names of jcm code outside any term that the package copies.
        self.relied_on: set[str] = set()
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

    def rely_on(self, name: str) -> str:
        """Keep a lock entry for jcm code this package copies outside any term.

        Ask :meth:`usable` with ``name`` before using the copy.
        """
        self.relied_on.add(name)
        return name

    def for_term(self, term: Any) -> type[TermMirror] | None:
        """Return the mirror registered for exactly ``term``'s class."""
        return self.mirrors.get(class_path(term))

    def lock_name(self, term: Any) -> str:
        """Return the name of ``term``'s entry in the lock file."""
        mirror = self.for_term(term)
        return class_path(term) if mirror is None else mirror.name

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

    def settings_reason(self, cls: type[TermMirror], term: Any) -> str | None:
        """Return which setting of ``term`` the mirror was not compared at."""
        entry = self.lock.entries.get(cls.name)
        if entry is None:  # usable() has more to say about that
            return None
        compared, followed = entry.get("settings", {}), entry.get("follows", ())
        now = settings(term)
        for name in sorted(compared.keys() | now.keys()):
            if name in followed or any(
                    fnmatch.fnmatch(name, pattern) for pattern in cls.follows):
                continue
            if name not in now:
                return f"the term no longer has {name}"
            if name not in compared:
                return f"it was never compared with {name} set"
            if now[name] != compared[name]:
                return (f"{name} is {now[name]}; it was compared with jcm at "
                        f"{compared[name]} and is not known to follow a change")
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

        A parameter changed after that is not noticed. jcm is the same: it
        compiles a physics object's parameters into its first run.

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
        unfamiliar: dict[str, str] = {}
        for term in physics.terms:
            cls = self.for_term(term)
            if cls is None:
                known, reason = (self.usable(class_path(term)) if verified
                                 else (True, None))
                if reason is not None:
                    self._report(logging.INFO, class_path(term), reason,
                                 "is taken to read the same results although"
                                 if known else
                                 "gets every result handed back from the GPU")
                if not known:
                    unfamiliar[class_path(term)] = reason
                continue
            if cls.name in disabled:
                skipped[cls.name] = "disabled"
                continue
            reason = cls.unsupported(term)
            if reason is None and verified:
                reason = self.settings_reason(cls, term)
            if reason is not None:
                skipped[cls.name] = reason
                self._report(logging.INFO, cls.name, reason)
                continue
            use, stale = self.usable(cls.name) if verified else (True, None)
            if stale is not None:
                self._report(logging.WARNING, cls.name, stale,
                             "is used although" if use else _ASIDE)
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
                         skipped, unfamiliar)

    def _report(self, level: int, name: str, reason: str,
                outcome: str = _ASIDE) -> None:
        if name not in self._reported:
            self._reported.add(name)
            logger.log(level, "%s %s: %s", name, outcome, reason)
