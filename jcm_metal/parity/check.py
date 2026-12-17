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
from pathlib import Path
from typing import Any, Callable, Iterable

import jax
import numpy as np
from jcm.predictions import physics_output_fields

from jcm_metal.loop import staged
from jcm_metal.mirror import fingerprint
from jcm_metal.mirrors import DYNAMICS, REGISTRY, RUN_LOOP, load_all
from jcm_metal.parity.compare import Field, Noise

#: Packages whose code this one copies.
PACKAGES = ("jcm", "rrtmgp", "m7_jax", "dinosaur")

#: The window: two means of six steps, which contain two radiation solves.
WINDOW = {"save_interval": "72 minutes", "total_time": "144 minutes"}

#: How many times jcm's own step is repeated with disturbed inputs, to learn what
#: rounding does to each field, and by how many units in the last place at most.
#: One would be the rounding of the inputs alone; the two implementations also
#: round differently at every operation in between.
DISTURBED, UNITS = 4, 4

#: Limits for the window, where rounding has a dozen steps to grow and four runs
#: sample it poorly: between two runs with no kernel but the dynamics, the mean
#: difference of some fields is seven times that of the disturbed runs.
WINDOW_MARGIN, WINDOW_BIAS = 10.0, 1e-4


class Reference:
    """One physics step of the world and jcm's own result for it."""

    def __init__(self, world: Any) -> None:
        from jcm.output_selection import OutputSelection
        from jcm.run_backends import RunRequest

        from jcm_metal.parity.world import physics_inputs

        load_all()
        self.world = world
        self.physics = world.model.physics
        self.inputs = physics_inputs(world)
        #: Mirrors whose term is in this composition.
        self.present = {cls.name: cls for cls in map(
            REGISTRY.for_term, self.physics.terms) if cls is not None}
        self._term_code: dict = {}
        self._selections: dict[tuple, Any] = {}
        self._window = None
        state = world.run_state
        self.request = RunRequest(
            state.dynamics, state.physics, state.time, state.step, world.forcing,
            WINDOW["save_interval"], WINDOW["total_time"], True, (), 0, (),
            OutputSelection())
        step = jax.jit(self.physics.compute_tendencies)

        def run_jcm(state):
            tendencies, diagnostics = jax.device_get(
                step(**{**self.inputs, "state": state}))
            return {"tendency": tendencies, **diagnostics}

        self.noise = self._noise(run_jcm, self.inputs["state"])

    def _noise(self, run: Callable[[Any], Any], state: Any,
               **limits: float) -> Noise:
        rng = np.random.default_rng(0)

        def disturb(x):
            x = np.asarray(x)
            if x.dtype != np.float32:
                return x
            return x + np.spacing(x) * rng.integers(
                -UNITS, UNITS + 1, x.shape).astype(np.float32)

        host = jax.device_get(state)
        return Noise(run(state), [run(jax.tree.map(disturb, host))
                                  for _ in range(DISTURBED)],
                     self.world.model.coords.horizontal.nodal_shape, **limits)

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

    def selection(self, names: Iterable[str], as_run: bool = False) -> Any:
        """Return the choice of the mirrors ``names`` and those they need.

        The jcm terms are compiled one by one and shared between selections,
        unless ``as_run`` asks for the blocks a model run compiles.
        """
        wanted = frozenset(self.with_needs(names))
        if (wanted, as_run) in self._selections:
            return self._selections[wanted, as_run]
        selection = REGISTRY.select(
            self.physics, disabled=set(self.present) - wanted, verified=False)
        left_out = wanted.intersection(selection.skipped)
        if left_out:
            raise RuntimeError("; ".join(f"{name}: {selection.skipped[name]}"
                                         for name in sorted(left_out)))
        if not as_run:
            selection = dataclasses.replace(selection, term_code=self._term_code)
        self._selections[wanted, as_run] = selection
        return selection

    def run(self, selection: Any) -> Any:
        """Run the staged step with the mirrors of ``selection``."""
        tendencies, diagnostics = jax.device_get(staged.compute_tendencies(
            self.physics, self.inputs["state"], self.inputs["forcing"],
            self.inputs["terrain"], self.inputs["prev_physics_data"],
            selection=selection))
        return {"tendency": tendencies, **diagnostics}

    def check(self, names: Iterable[str], as_run: bool = False) -> list[Field]:
        """Compare one physics step with jcm's, worst field first."""
        return self.noise.compare(self.run(self.selection(names, as_run)),
                                  **self._declared(names))

    def _declared(self, names: Iterable[str]) -> dict[str, Any]:
        """Return what the mirrors in use say about fields they change."""
        used = [self.present[name] for name in self.with_needs(names)]
        return {
            "skip": [pattern for cls in used for pattern in cls.not_compared],
            "accepted_bias": {pattern: limit for cls in used for pattern, (limit, _)
                              in cls.accepted_bias.items()}}

    def check_window(self, names: Iterable[str],
                     as_run: bool = False) -> list[Field]:
        """Compare a window of steps of the run loop with jcm's.

        This is what sees a result handed from one step to the next. Rounding
        grows over the steps, so it is a coarser check than :meth:`check`.
        """
        from jcm.model import Model

        from jcm_metal.loop import run

        model = self.world.model
        if self._window is None:
            def run_jcm(state):
                request = dataclasses.replace(self.request, initial_state=state)
                return _window_result(
                    model, Model._run_from_state(model, *request.run_args()))

            self._window = self._noise(
                run_jcm, self.request.initial_state,
                margin=WINDOW_MARGIN, least_bias=WINDOW_BIAS)
        with REGISTRY.using(self.physics, self.selection(names, as_run)):
            return self._window.compare(
                _window_result(model, run.run(model, self.request)),
                **self._declared(names))


def release_compiled_code() -> None:
    """Drop compiled code if the process is running out of memory maps.

    Linux allows a process some 65000, and each compiled function takes several.
    What is needed again is compiled again, or read from the compile cache.
    """
    try:
        limit = int(Path("/proc/sys/vm/max_map_count").read_text())
        with open("/proc/self/maps") as maps:
            used = sum(1 for _ in maps)
    except OSError:
        return
    if used > limit // 3:
        jax.clear_caches()


def _window_result(model: Any, returned: tuple) -> dict[str, Any]:
    """Return what a loop returned by name: state, carry and what would be written."""
    dynamics, carry, _, step, predictions, _, _ = returned
    return jax.device_get({
        # On the grid, where an error has a place.
        "state": model.dycore.to_physics_state(dynamics),
        "carry": carry, "step": step, "mean_state": predictions.dynamics,
        # A loop may leave out of the frames what jcm does not write.
        "mean": physics_output_fields(predictions.physics, model.physics,
                                      predictions.dynamics.temperature.shape[1:])})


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
