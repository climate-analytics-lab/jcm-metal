"""The record of which jcm each mirror was last compared with.

The lock file holds, for every mirror, the fingerprint of the jcm code it
copies (:mod:`~jcm_metal.mirror.fingerprint`) and how closely the two agreed.
Only the parity check writes it, and only for mirrors that pass, so an entry is
evidence rather than a claim. At run time :meth:`Lock.changed` compares the
entry with the jcm that is installed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from jcm_metal.mirror import fingerprint

#: What to do with a mirror whose reference has changed.
FALLBACK, WARN = "fallback", "warn"


def policy(variable: str) -> str:
    """Return the stale-mirror policy set in environment ``variable``.

    ``fallback`` (the default) runs jcm's own code in place of the mirror, so a
    mismatch costs speed and never correctness. ``warn`` uses the mirror anyway,
    for working on one.
    """
    value = os.environ.get(variable, FALLBACK)
    if value not in (FALLBACK, WARN):
        raise ValueError(f"{variable} must be {FALLBACK!r} or {WARN!r}, "
                         f"not {value!r}")
    return value


class Lock:
    """A lock file, read on first use."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._entries: dict[str, Any] | None = None

    @property
    def entries(self) -> dict[str, Any]:
        """The mirrors' entries by name."""
        if self._entries is None:
            self._entries = (json.loads(self.path.read_text())["mirrors"]
                             if self.path.exists() else {})
        return self._entries

    @property
    def compared_with(self) -> Any:
        """What the last writer said the mirrors were compared with."""
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text()).get("compared_with")

    def changed(self, name: str) -> tuple[str, ...] | None:
        """Return the jcm names that differ from ``name``'s entry.

        Empty means the reference is what the mirror was compared with;
        ``None`` means the mirror has never been compared. Not cached, because
        constants are compared by their live value and a user may override one.
        """
        entry = self.entries.get(name)
        if entry is None:
            return None
        reference = entry["reference"]
        now = fingerprint.current(reference)
        return tuple(key for key, value in reference.items() if now[key] != value)

    def write(self, updates: dict[str, Any], **header: Any) -> None:
        """Merge ``updates`` into the file. ``header`` says what wrote them."""
        mirrors = dict(sorted({**self.entries, **updates}.items()))
        self.path.write_text(
            json.dumps({**header, "mirrors": mirrors}, indent=1) + "\n")
        self._entries = mirrors
