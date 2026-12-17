"""Compare each mirror with the jcm code it stands for, and record the result.

One physics step of the synthetic world (:mod:`jcm_metal.parity.world`) is run
twice: by jcm, and by this package's staged loop with a single mirror in use
(plus those it needs). Every tendency and every diagnostic must agree. Running the
mirror inside the loop, rather than calling it by hand, means the hand-offs
between kernels and JAX are checked with it, and that a new mirror gets its check
by being registered. The same step with every mirror in use is what a model run
does, and with every mirror but one is what it does once jcm has outrun that one.

A mirror that passes has its reference fingerprinted: a model step is traced with
:func:`jcm_metal.mirror.fingerprint.watch` on, and the hashes of the functions
that ran inside the mirror's jcm term go into the lock with the measured errors.
The functions that ran outside every term are what the run loop and the dynamics
copy, so they are recorded from the same trace.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable

import jax
import numpy as np

from jcm_metal.loop import staged
from jcm_metal.mirror import fingerprint
from jcm_metal.mirrors import REGISTRY, load_all

#: Packages whose code this one copies.
PACKAGES = ("jcm", "rrtmgp", "m7_jax", "dinosaur")

#: Lock names of what is copied outside the terms.
RUN_LOOP = REGISTRY.rely_on("RunLoop")
DYNAMICS = REGISTRY.rely_on("SemiLagrangianStep")

#: Largest accepted relative RMS difference of any field. Both sides are float32
#: and add the same terms in different orders.
TOLERANCE = 1e-4


@dataclasses.dataclass(frozen=True)
class Field:
    """How one output field compares."""

    name: str
    error: float  # RMS difference over the reference's RMS
    largest: float  # largest difference over the reference's largest value

    def __str__(self) -> str:
        return f"{self.name:60s} rms {self.error:.1e}  max {self.largest:.1e}"


def compare(reference: Any, candidate: Any) -> list[Field]:
    """Compare two pytrees leaf by leaf; the fields that differ, worst first."""
    wanted = jax.tree_util.tree_flatten_with_path(reference)[0]
    found = dict(jax.tree_util.tree_flatten_with_path(candidate)[0])
    fields = []
    for path, want in wanted:
        name = jax.tree_util.keystr(path, simple=True, separator=".")

        def bad(why, name=name):
            fields.append(Field(f"{name} ({why})", np.inf, np.inf))

        if path not in found:
            bad("missing")
            continue
        a, b = np.asarray(want), np.asarray(found[path])
        if a.shape != b.shape:
            bad(f"{b.shape}, not {a.shape}")
            continue
        a, b = a.astype(np.float64), b.astype(np.float64)
        finite = np.isfinite(a)
        if not np.array_equal(finite, np.isfinite(b)):
            bad("not finite where jcm is" if finite.all() else "finite elsewhere")
            continue
        difference = np.abs(np.where(finite, a, 0) - np.where(finite, b, 0))
        if not difference.any():
            continue
        rms, top = np.sqrt(np.mean(a[finite]**2)), np.abs(a[finite]).max()
        fields.append(Field(
            name, float(np.sqrt(np.mean(difference**2)) / rms) if rms else np.inf,
            float(difference.max() / top) if top else np.inf))
    return sorted(fields, key=lambda f: -f.error)


class Reference:
    """One physics step of the world and jcm's own result for it."""

    def __init__(self, world: Any) -> None:
        from jcm_metal.parity.world import physics_inputs

        load_all()
        self.world = world
        self.physics = world.model.physics
        self.inputs = physics_inputs(world)
        self.result = jax.device_get(
            jax.jit(self.physics.compute_tendencies)(**self.inputs))
        #: Mirrors whose term is in this composition.
        self.present = {cls.name: cls for cls in map(
            REGISTRY.for_term, self.physics.terms) if cls is not None}

    def with_needs(self, names: Iterable[str]) -> set[str]:
        """Return ``names`` and every mirror they need, directly or not."""
        wanted: set[str] = set()
        todo = set(names)
        while todo:
            wanted |= todo
            todo = {n for name in todo for n in self.present[name].needs} - wanted
        return wanted

    def without(self, *names: str) -> set[str]:
        """Return the mirrors left in use when ``names`` step aside."""
        left = set(self.present) - set(names)
        while True:
            fewer = {n for n in left if set(self.present[n].needs) <= left}
            if fewer == left:
                return left
            left = fewer

    def run(self, names: Iterable[str]) -> Any:
        """Run the staged step with the mirrors ``names`` and those they need."""
        wanted = self.with_needs(names)
        selection = REGISTRY.select(
            self.physics, disabled=set(self.present) - wanted, verified=False)
        left_out = wanted.intersection(selection.skipped)
        if left_out:
            raise RuntimeError("; ".join(f"{name}: {selection.skipped[name]}"
                                         for name in sorted(left_out)))
        return jax.device_get(staged.compute_tendencies(
            self.physics, self.inputs["state"], self.inputs["forcing"],
            self.inputs["terrain"], self.inputs["prev_physics_data"],
            selection=selection))

    def check(self, names: Iterable[str]) -> list[Field]:
        """Return how that step's outputs compare with jcm's, worst first."""
        return compare(self.result, self.run(names))


def references(world: Any) -> dict[str, dict[str, str]]:
    """Fingerprint all jcm code this package copies or relies on, by lock name."""
    from jcm.model import Model
    from jcm.output_selection import OutputSelection
    from jcm.run_backends import RunRequest

    load_all()
    watched = {cls.reference: cls.name for cls in REGISTRY.mirrors.values()}
    watched |= {ref: name for name, ref in REGISTRY.relied_on.items() if ref}
    seen: dict[str, set[str]] = {}
    originals = {}

    def record_calls(kind):
        original = originals[kind] = kind.__call__
        name = watched.get(f"{kind.__module__}:{kind.__qualname__}")

        def recorded(self, *args, **kwargs):
            # A nested watch hides the term from the one around the model step.
            with fingerprint.watch(PACKAGES) as names:
                out = original(self, *args, **kwargs)
            if name is not None:
                seen.setdefault(name, set()).update(names)
            return out

        kind.__call__ = recorded

    model, state = world.model, world.run_state
    step = f"{int(model.dt_si.m)} seconds"
    outside: set[str] = set()
    for kind in {type(term) for term in model.physics.terms}:
        record_calls(kind)
    try:
        for averages in (True, False):
            fingerprint.clear_caches(PACKAGES)
            request = RunRequest(
                state.dynamics, state.physics, state.time, state.step,
                world.forcing, step, step, averages, (), 0, (), OutputSelection())
            with fingerprint.watch(PACKAGES) as names:
                Model._run_from_state.lower(model, *request.run_args())
            # What a run writes down about itself is not something to copy.
            outside |= {n for n in names if not n.startswith("jcm.provenance:")}
    finally:
        for kind, original in originals.items():
            kind.__call__ = original
    dynamics = {n for n in outside if n.startswith(("dinosaur.", "jcm.dycore."))}
    seen[DYNAMICS], seen[RUN_LOOP] = dynamics, outside - dynamics
    return {name: fingerprint.record(names) for name, names in seen.items()}
