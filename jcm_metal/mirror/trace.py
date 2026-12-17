"""Find out which jcm functions a model run consists of, term by term."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from jcm_metal.mirror import fingerprint


def functions_by_term(
        terms: Iterable[Any], runs: Iterable[Callable[[], Any]],
        name_of: Callable[[Any], str], packages: Iterable[str],
) -> tuple[dict[str, set[str]], set[str]]:
    """Trace ``runs`` and say which of the ``packages``' functions each term ran.

    Each of ``runs`` should do no more than trace a model run in jcm (``lower``
    a jitted function). Returns the names by ``name_of(term)``, and those of the
    functions that ran outside every term.
    """
    packages = tuple(packages)
    by_term: dict[str, set[str]] = {}
    outside: set[str] = set()
    originals = {}

    def record_calls(kind):
        original = originals[kind] = kind.__call__

        def recorded(self, *args, **kwargs):
            # A nested watch hides the term from the one around the run.
            with fingerprint.watch(packages) as names:
                out = original(self, *args, **kwargs)
            by_term.setdefault(name_of(self), set()).update(names)
            return out

        kind.__call__ = recorded

    for kind in {type(term) for term in terms}:
        record_calls(kind)
    try:
        for run in runs:
            fingerprint.clear_caches(packages)
            with fingerprint.watch(packages) as names:
                run()
            outside |= names
    finally:
        for kind, original in originals.items():
            kind.__call__ = original
    return by_term, outside
