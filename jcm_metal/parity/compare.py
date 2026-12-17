"""Decide whether two results of the model are the same but for rounding.

The physics is full of thresholds: where a plume stops, which side of freezing a
cell is on. Disturb the inputs of jcm's own step in their last digit and hundreds of
columns change in the third digit and a few altogether. A tolerance
wide enough for that would hide a wrong coefficient, so a field is judged against
what jcm itself does when its inputs are disturbed (:class:`Noise`), in two ways:

* **Stray columns.** A column strays if it is further from jcm's than
  :data:`TOLERANCE` of the field's RMS and than ``Limits.margin`` times the
  furthest any disturbed run went there. Three times as many may stray as do among
  the disturbed runs themselves, plus ``Limits.spare`` of all columns. This finds
  an error that is large somewhere.
* **Bias.** The signed difference averaged over the other columns, level by level,
  relative to the field's mean size. Rounding errors cancel there, so that an error
  far too small to see in any one column shows. Columns that could move by more than
  :data:`TIPPED` and still not stray are left out: they sit on a threshold, and one
  of them switching from shallow to deep convection outweighs all the others.
  ``Limits.bias_margin`` times what rounding makes of it is allowed. That is the
  largest bias among the disturbed runs or, as a few sums of random signs can all
  come out small by luck, the standard deviation of such a sum.

The limits come from counting false alarms; ``docs/design.md`` has the numbers.
"""

from __future__ import annotations

import dataclasses
import fnmatch
from typing import Any, Sequence

import jax
import numpy as np

from jcm_metal.mirror.registry import Accepted

#: Difference, relative to a field's RMS, that counts as none.
TOLERANCE = 1e-4
#: Difference, relative to a field's RMS, that takes more than rounding: the column
#: crossed a threshold.
TIPPED = 3e-2


@dataclasses.dataclass(frozen=True)
class Limits:
    """How much more than the disturbed runs a result may differ.

    The defaults are for a single physics step.
    """

    #: Multiple of the furthest a disturbed run went in a column.
    margin: float = 3.0
    #: Multiple of the bias that rounding makes.
    bias_margin: float = 8.0
    #: Fraction of the columns that may stray in any case.
    spare: float = 0.01
    #: Bias that counts as none: float32 sums of terms in another order, in a step
    #: where some twenty kernels add to the same tendency.
    bias: float = 2e-5


@dataclasses.dataclass(frozen=True)
class Field:
    """How one output field compares."""

    name: str
    stray: int = 0
    stray_allowed: int = 0
    bias: float = 0.0
    bias_allowed: float = Limits.bias
    problem: str = ""

    @property
    def severity(self) -> float:
        """How far from acceptable the field is; more than 1 is not."""
        if self.problem:
            return np.inf
        return max(self.stray / (self.stray_allowed + 0.5),
                   self.bias / self.bias_allowed)

    def __str__(self) -> str:
        if self.problem:
            return f"{self.name}: {self.problem}"
        return (f"{self.name}: {self.stray} stray columns ({self.stray_allowed} "
                f"allowed), bias {self.bias:.1e} ({self.bias_allowed:.1e} allowed)")


def named(tree: Any) -> dict[str, np.ndarray]:
    """Return every leaf of ``tree`` by its path, dataclass fields by name."""
    def as_dicts(node):
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            return {f.name: as_dicts(getattr(node, f.name))
                    for f in dataclasses.fields(node)}
        if hasattr(node, "_asdict"):
            return as_dicts(node._asdict())
        if isinstance(node, dict):
            return {key: as_dicts(value) for key, value in node.items()}
        if isinstance(node, (tuple, list)):
            return {str(i): as_dicts(value) for i, value in enumerate(node)}
        return node

    return {jax.tree_util.keystr(path, simple=True, separator="."):
            np.asarray(leaf) for path, leaf in
            jax.tree_util.tree_flatten_with_path(as_dicts(tree))[0]}


def _by_column(field: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Return ``field`` as ``(columns, everything else)``.

    The horizontal is one axis inside the physics and two outside it. A field
    without it counts as one column.
    """
    shape, columns = field.shape, grid[0] * grid[1]
    for axis in range(len(shape)):
        if shape[axis:axis + 2] == grid:
            field = np.moveaxis(field, (axis, axis + 1), (0, 1))
            break
        if shape[axis] == columns:
            field = np.moveaxis(field, axis, 0)
            break
    else:
        return field.reshape(1, -1)
    return field.reshape(columns, -1)


class Noise:
    """What rounding alone does to a result, from disturbed runs of jcm."""

    def __init__(self, reference: Any, disturbed: Sequence[Any],
                 grid: tuple[int, int], limits: Limits = Limits()) -> None:
        self.grid, self.limits = grid, limits
        self.reference = named(reference)
        runs = [named(run) for run in disturbed]
        self.reach: dict[str, np.ndarray] = {}
        self.stray: dict[str, int] = {}
        self.bias: dict[str, float] = {}
        for name, field in self.reference.items():
            if field.dtype.kind not in "biuf":
                continue
            offs = [self._difference(field, run[name]) for run in runs]
            if any(off is None for off in offs):
                continue
            far = np.stack([off[0] for off in offs])
            self.reach[name] = far.max(0)
            # Each disturbed run judged against the others.
            judged = [self._judge(off, np.delete(far, i, 0).max(0))
                      for i, off in enumerate(offs)]
            self.stray[name] = max(stray for stray, _, _ in judged)
            self.bias[name] = max(max(bias, chance) for _, bias, chance in judged)

    def _difference(self, want: np.ndarray, got: np.ndarray):
        """Return the distance per column, the differences and the total size."""
        want = _by_column(want.astype(np.float64), self.grid)
        got = _by_column(got.astype(np.float64), self.grid)
        finite = np.isfinite(want)
        if not np.array_equal(finite, np.isfinite(got)):
            return None
        want, got = np.where(finite, want, 0.0), np.where(finite, got, 0.0)
        off = got - want
        furthest = np.abs(off).max(axis=1, initial=0.0)
        rms = np.sqrt(np.mean(want**2)) if want.size else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.where(furthest > 0, furthest / rms, 0.0)
        return far, off, np.abs(want).sum()

    def _judge(self, difference, reach: np.ndarray) -> tuple[int, float, float]:
        """Return the stray columns, the bias, and the bias chance would make.

        The last is of the same differences with a random sign in each column.
        """
        far, off, size = difference
        margin = self.limits.margin
        stray = far > np.maximum(TOLERANCE, margin * reach)
        off = off[~stray & (margin * reach <= TIPPED)]
        size = size or np.inf
        return (int(stray.sum()), float(np.abs(off.sum(0)).sum() / size),
                float(np.sqrt((off**2).sum(0)).sum() / size))

    def compare(self, result: Any, skip: Sequence[str] = (),
                accepted: Sequence[tuple[str, Accepted]] = (),
                reference: dict[str, np.ndarray] | None = None) -> list[Field]:
        """Compare ``result`` with jcm's, or with ``reference``; worst field first.

        ``skip`` are patterns of field names to leave out, and ``accepted``
        raises the limits of those that match. Several may match one field.
        """
        found, fields = named(result), []
        for name, want in (reference or self.reference).items():
            if any(fnmatch.fnmatch(name, pattern) for pattern in skip):
                continue
            got = found.get(name)
            if got is None:
                fields.append(Field(name, problem="missing"))
            elif got.shape != want.shape:
                fields.append(Field(
                    name, problem=f"shape {got.shape}, not {want.shape}"))
            elif want.dtype.kind not in "biuf":
                if not np.array_equal(want, got):
                    fields.append(Field(name, problem=f"{got}, not {want}"))
            elif name not in self.reach:
                fields.append(Field(
                    name, problem="no reference: rounding moves jcm's NaN or inf"))
            else:
                difference = self._difference(want, got)
                if difference is None:
                    fields.append(Field(name, problem="NaN or inf in other places"))
                    continue
                stray, bias, _ = self._judge(difference, self.reach[name])
                wider = [limit for pattern, limit in accepted
                         if fnmatch.fnmatch(name, pattern)]
                limits = self.limits
                fields.append(Field(
                    name, stray,
                    max([int(limits.spare * len(difference[0]))
                         + 3 * self.stray[name],
                         *(limit.stray for limit in wider)]),
                    bias, max([limits.bias, limits.bias_margin * self.bias[name],
                               *(limit.bias for limit in wider)])))
        return sorted(fields, key=lambda f: -f.severity)
