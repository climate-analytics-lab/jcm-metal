"""Compare each mirror with the jcm code it stands for, and record the result.

One physics step of the synthetic world (:mod:`jcm_metal.parity.world`) is run
twice: by jcm, and by this package's staged loop with a single mirror in use
(plus those it needs). Every tendency and every diagnostic must agree. Running the
mirror inside the loop, rather than calling it by hand, means the hand-offs
between kernels and JAX are checked with it, and that a new mirror gets its check
by being registered. The same step with every mirror in use is what a model run
does, and with every mirror but one is what it does once jcm has outrun that one.

A mirror that passes has its reference fingerprinted: jcm's run loop is traced, and
the hashes of the functions that ran inside the mirror's jcm term go into the lock
with the measured errors. The functions that ran outside every term are what the run
loop and the dynamics copy, so they are recorded from the same trace.
"""

from __future__ import annotations

import copy
import ctypes
import dataclasses
import gc
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

import jax
import numpy as np
from jcm.predictions import physics_output_fields

from jcm_metal.loop import staged
from jcm_metal.mirror import fingerprint
from jcm_metal.mirror.trace import functions_by_term
from jcm_metal.mirrors import DYNAMICS, REGISTRY, RUN_LOOP, load_all
from jcm_metal.parity.compare import Field, Noise, named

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
WINDOW_MARGIN, WINDOW_SPARE, WINDOW_BIAS = 10.0, 0.01, 1e-4

#: Resident memory above which the check drops the code it has compiled.
MOST_RESIDENT_BYTES = 8e9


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
        self._without: dict[frozenset[str], dict[str, np.ndarray]] = {}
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
                                  **self.declared(self.with_needs(names)))

    def check_alone(self, name: str) -> list[Field]:
        """Compare one physics step with and without the mirror ``name``.

        If it needs others, both steps have those, so that what they declare as
        accepted does not cover for this one. They are checked by themselves.
        """
        needed = frozenset(self.with_needs([name]) - {name})
        if needed and needed not in self._without:
            self._without[needed] = named(self.run(self.selection(needed)))
        return self.noise.compare(
            self.run(self.selection([name])), **self.declared([name]),
            reference=self._without.get(needed))

    def declared(self, names: Iterable[str]) -> dict[str, Any]:
        """Return what the mirrors ``names`` say about fields they change."""
        used = [self.present[name] for name in names]
        return {
            "skip": [pattern for cls in used for pattern in cls.not_compared],
            "accepted": [declared for cls in used
                         for declared in cls.accepted.items()]}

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

            # Compiling jcm's whole loop takes some 10 GB on its own.
            release_memory(most=0)
            self._window = self._noise(
                run_jcm, self.request.initial_state,
                margin=WINDOW_MARGIN, spare=WINDOW_SPARE,
                least_bias=WINDOW_BIAS)
            release_memory()
        with REGISTRY.using(self.physics, self.selection(names, as_run)):
            return self._window.compare(
                _window_result(model, run.run(model, self.request)),
                **self.declared(self.with_needs(names)))


def release_memory(most: float = MOST_RESIDENT_BYTES) -> None:
    """Return freed memory to the system, and drop compiled code above ``most`` bytes.

    A step's temporary arrays leave several gigabytes with the allocator, and a CI
    machine has 16. Each compiled function takes several memory maps, of which Linux
    allows a process some 65000. What is needed again is compiled again, or read from
    the compile cache.
    """
    if sys.platform != "linux":
        return
    allocator = ctypes.CDLL(None)
    allocator.malloc_trim(0)
    limit = int(Path("/proc/sys/vm/max_map_count").read_text())
    with open("/proc/self/maps") as maps:
        used = sum(1 for _ in maps)
    resident = int(Path("/proc/self/statm").read_text().split()[1])
    if (used > limit // 4
            or resident * os.sysconf("SC_PAGE_SIZE") > most):
        jax.clear_caches()
        gc.collect()
        allocator.malloc_trim(0)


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
    """Fingerprint all jcm code this package copies or relies on, by lock name.

    The terms without a mirror are included, because which results may stay on
    the GPU depends on what they read.
    """
    terms, runs = _loop_variants(world)
    by_term, outside = functions_by_term(
        terms, runs, REGISTRY.lock_name, PACKAGES)
    # What a run writes down about itself is not something to copy.
    outside = {n for n in outside if not n.startswith("jcm.provenance:")}
    dynamics = {n for n in outside if n.startswith(("dinosaur.", "jcm.dycore."))}
    return {name: fingerprint.record(names, PACKAGES) for name, names in {
        **by_term, DYNAMICS: dynamics, RUN_LOOP: outside - dynamics}.items()}


def _loop_variants(world: Any) -> tuple[list[Any], list[Callable[[], Any]]]:
    """Return traces of jcm's run loop that between them use all of its options.

    With them come the terms that take part. ``tests/test_run_loop.py`` compares
    those options with jcm one by one.
    """
    from jcm.model import Model
    from jcm.observers import TrackObserver
    from jcm.output_selection import OutputSelection
    from jcm.physics.diagnostics.state_sampler import StateSampler
    from jcm.run_backends import RunRequest

    model, state = world.model, world.run_state
    window = f"{2 * int(model.dt_si.m)} seconds"
    # What Model(observers=...) does, with the world's own physics.
    observing = copy.copy(model)
    observing.observers = (TrackObserver.stations(
        [0.0], [0.0], variables=("temperature",), vertical="profile"),)
    observing.observers[0].cache_grid(model.coords)
    observing.physics = model.physics + StateSampler()
    observing.physics.cache_coords(model.coords)
    carry = {**observing.physics.get_empty_data(model.coords), **state.physics}

    def variant(model, averages, **options):
        request = RunRequest(**{
            "initial_state": state.dynamics, "initial_physics_state": state.physics,
            "initial_time": state.time, "initial_step": state.step,
            "forcing": world.forcing, "save_interval": window, "total_time": window,
            "output_averages": averages, "observer_xs": (), "snapshot_stride": 0,
            "snapshot_fields": (), "output_selection": OutputSelection(), **options})
        return lambda: Model._run_from_state.lower(model, *request.run_args())

    return observing.physics.terms, [
        variant(observing, True, initial_physics_state=carry,
                snapshot_stride=1, snapshot_fields=("radiation.toa_sw_up",),
                output_selection=OutputSelection(drop=("radiation",)),
                observer_xs=observing.prepare_observers(
                    state.time, window, window)),
        variant(model, False)]
