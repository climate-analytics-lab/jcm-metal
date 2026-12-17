"""The Metal run loop against jcm's own, on a small semi-Lagrangian model.

Each test takes the request jcm builds for a window and integrates it twice,
with :func:`jcm_metal.loop.run.run` and with ``Model._run_from_state``, then
compares everything they return. The physics is one toy term (no kernel
mirrors exist for it), so the loop runs it as a JAX block; what is checked is
what the loop owns: the clock, forcing selection, averaging, snapshots,
observers, the carry, the positivity limiter and the post-physics anchor.
"""

import dataclasses
import re
import sys
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dinosaur import spherical_harmonic

from jcm.model import Model
from jcm.observers import TrackObserver
from jcm.physics.composable_physics import ComposablePhysics
from jcm.physics.echam.echam_levels import get_echam_levels
from jcm.physics.physics_term import PhysicsTerm, TracerSpec
from jcm.physics_interface import PhysicsTendency
from jcm.terrain import TerrainData
from jcm.utils import get_coords
from jcm_metal.loop import run as metal_run

pytestmark = pytest.mark.slow

_DT = 60.0  # seconds
_SAVE = "6 minutes"


class _Toy(PhysicsTerm):
    """Tendencies that exercise the limiter, the carry and the dycore fields."""

    name: ClassVar[str] = "toy"
    category: ClassVar[str] = "test"
    provides: ClassVar[tuple] = ("toy_column", "toy_surface")
    requires_dycore_fields: ClassVar[tuple] = ("omega",)
    requires_post_physics_fields: ClassVar[tuple] = ("temperature", "qc")

    @classmethod
    def required_tracers(cls):
        return (TracerSpec("qc", initial_value=1e-6),
                TracerSpec("qi", initial_value=1e-6),
                TracerSpec("dust", initial_value=1e-9, conserved=False))

    def __call__(self, state, diagnostics, forcing, terrain):
        temperature, humidity = state.temperature, state.specific_humidity
        qc, qi = state.tracers["qc"], state.tracers["qi"]
        tend = PhysicsTendency.zeros(temperature.shape)
        tend = tend.copy(
            u_wind=-state.u_wind / 3600.0,
            temperature=-(temperature - 260.0) / 86400.0,
            # Faster than the step can remove: the positivity cap acts.
            specific_humidity=-humidity / (0.5 * _DT),
            tracers={**tend.tracers,
                     "qc": (2e-6 - qc) / 600.0,
                     "qi": -qi / (0.5 * _DT),
                     "dust": 1e-12 - state.tracers["dust"] / 1e5},
        )
        omega = diagnostics.get("_dycore_fields", {}).get(
            "omega", jnp.zeros_like(temperature))
        return tend, {**diagnostics,
                      "toy_column": temperature * 1e-3 + omega,
                      "toy_surface": temperature[0] + humidity[0]}


def _model(observers=(), vectorize_columns=True):
    coords = get_coords(get_echam_levels(47), spectral_truncation=21)
    physics = ComposablePhysics(terms=[_Toy()], vectorize_columns=vectorize_columns)
    return Model(coords=coords, terrain=TerrainData.aquaplanet(coords),
                 physics=physics, time_step=_DT / 60.0, observers=observers)


def _moving_state(model):
    """A state with winds, temperature and humidity structure to advect."""
    state = model.initial_state()
    grid = model.coords.horizontal
    rng = np.random.default_rng(0)

    def modal(shape, kmax, amp):
        m = np.zeros(shape)
        m[..., : min(2 * kmax, shape[-2]), :kmax] = rng.standard_normal(
            shape[:-2] + (min(2 * kmax, shape[-2]), kmax))
        m = m * np.asarray(grid.spherical_harmonics.mask)
        return amp * jnp.asarray(grid.clip_wavenumbers(jnp.asarray(m)),
                                 dtype=state.vorticity.dtype)

    vor, div = modal(state.vorticity.shape, 8, 1.0), modal(state.divergence.shape, 8, 0.2)
    u, v = spherical_harmonic.vor_div_to_uv_nodal(grid, vor, div)
    # Winds of about one grid cell per step.
    scale = (2 * np.pi / grid.longitude_nodes) * grid.radius / _DT / float(
        jnp.max(jnp.hypot(u, v)))
    tracers = dict(state.tracers)
    for name, value in tracers.items():
        field = rng.uniform(0.5, 1.5, value.shape)
        amp = 5e-3 if name == "specific_humidity" else 1e-6
        tracers[name] = jnp.asarray(amp * field, dtype=value.dtype)
    return state.replace(
        vorticity=vor * scale, divergence=div * scale,
        temperature_variation=state.temperature_variation
        + modal(state.temperature_variation.shape, 6, 1e-2),
        tracers=tracers)


class _Window:
    """Runs jcm's loop and records the request it was given."""

    def __init__(self, model):
        self.model = model
        self.requests: list = []
        integrate = model._integrate

        def spy(request):
            self.requests.append(request)
            return integrate(request)

        model._integrate = spy


@pytest.fixture(scope="module")
def plain():
    model = _model()
    return model, _Window(model), _moving_state(model)


def _flat(tree):
    return {jax.tree_util.keystr(path): np.asarray(leaf)
            for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]}


def _floors(request):
    """Largest initial magnitude of each tracer, the scale for fields that decay to zero."""
    return {name: float(np.max(np.abs(np.asarray(value))))
            for name, value in request.initial_state.tracers.items()}


def _assert_same(reference, result, request, rtol=5e-3):
    """Every returned leaf agrees, and what the Metal loop drops is only carry plumbing."""
    floors = _floors(request)
    (ref_state, ref_carry, ref_time, ref_step, ref_preds, ref_obs,
     ref_snaps) = reference
    (state, carry, time, step, preds, obs, snaps) = result
    assert int(ref_step) == int(step)
    for a, b in zip(jax.tree_util.tree_leaves(ref_time),
                    jax.tree_util.tree_leaves(time)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    pairs = [("state", ref_state, state), ("carry", ref_carry, carry),
             ("predictions", ref_preds, preds), ("observations", ref_obs, obs),
             ("snapshots", ref_snaps, snaps)]
    internal = ComposablePhysics._EXCLUDED_OUTPUT_KEYS | {
        "_prev_step", "_dycore_fields"}
    for label, expected, got in pairs:
        flat_ref, flat_got = _flat(expected), _flat(got)
        assert set(flat_got) <= set(flat_ref), (label, set(flat_got) - set(flat_ref))
        if label != "predictions":
            assert set(flat_got) == set(flat_ref), label
        for path in set(flat_ref) - set(flat_got):
            keys = re.findall(r"\['([^']+)'\]", path)
            assert any(k in internal or k.startswith("_") for k in keys), path
        for path, a in flat_ref.items():
            if path not in flat_got:
                continue
            b = flat_got[path]
            assert a.shape == b.shape, (label, path)
            if a.dtype.kind != "f":
                np.testing.assert_array_equal(a, b, err_msg=f"{label}{path}")
                continue
            scale = max(float(np.max(np.abs(a))), 1e-30)
            for name, floor in floors.items():
                if f"['{name}']" in path or path.endswith(f".{name}"):
                    scale = max(scale, floor)
            assert float(np.max(np.abs(a - b))) <= rtol * scale, (
                label, path, float(np.max(np.abs(a - b))), scale)


def _compare(window, **kwargs):
    """Run a window on jcm's loop, then on the Metal loop, and compare."""
    model = window.model
    n = len(window.requests)
    model.run(**kwargs)
    request = window.requests[n]
    reference = model._run_from_state(*request.run_args())
    assert metal_run.unsupported_reason(model, request) is None
    _assert_same(reference, metal_run.run(model, request), request)
    return request


def test_averaged_output_over_two_save_intervals(plain):
    model, window, state = plain
    _compare(window, initial_state=state, save_interval=_SAVE,
             total_time="12 minutes", output_averages=True)


def test_instantaneous_output(plain):
    model, window, state = plain
    _compare(window, initial_state=state, save_interval=_SAVE,
             total_time="12 minutes", output_averages=False)


def test_snapshots_alongside_averages(plain):
    model, window, state = plain
    request = _compare(window, initial_state=state, save_interval=_SAVE,
                       total_time="12 minutes", output_averages=True,
                       snapshot_interval="2 minutes",
                       snapshot_variables=("toy_surface",))
    assert request.snapshot_stride == 2


def test_a_resumed_window_continues_from_the_carry_and_clock(plain):
    model, window, state = plain
    model.run(initial_state=state, save_interval=_SAVE, total_time=_SAVE,
              output_averages=True)
    # The next request starts from the first window's final carry and clock.
    n = len(window.requests)
    model.resume(save_interval=_SAVE, total_time=_SAVE, output_averages=True)
    request = window.requests[n]
    assert int(request.initial_step) > 0
    reference = model._run_from_state(*request.run_args())
    _assert_same(reference, metal_run.run(model, request), request)


def test_output_selection(plain):
    model, window, state = plain
    request = _compare(window, initial_state=state, save_interval=_SAVE,
                       total_time=_SAVE, output_averages=True,
                       output_drop=("toy_column",))
    assert not request.output_selection.is_default


def test_observers_sample_every_step():
    model = _model()
    lat = np.degrees(np.asarray(model.coords.horizontal.latitudes))
    lon = np.degrees(np.asarray(model.coords.horizontal.longitudes)) % 360.0
    station = TrackObserver.stations([lat[6]], [lon[9]], variables=("temperature",),
                                     vertical="profile")
    model = _model(observers=(station,))
    window = _Window(model)
    request = _compare(window, initial_state=_moving_state(model),
                       save_interval=_SAVE, total_time=_SAVE, output_averages=True)
    assert request.observer_xs


def test_the_interval_errors_are_jcms(plain):
    model, window, state = plain
    model.run(initial_state=state, save_interval=_SAVE, total_time=_SAVE)
    request = window.requests[-1]
    interval = sys.getswitchinterval()
    for changes in ({"save_interval": "45 seconds"}, {"total_time": "7 minutes"}):
        bad = dataclasses.replace(request, **changes)
        with pytest.raises(ValueError) as expected:
            model._run_from_state(*bad.run_args())
        with pytest.raises(ValueError) as got:
            metal_run.run(model, bad)
        assert str(got.value) == str(expected.value)
    assert sys.getswitchinterval() == interval


def test_a_model_the_loop_cannot_take_is_declined_in_words(plain):
    _, window, state = plain
    model = _model(vectorize_columns=False)
    request = window.requests[-1]
    reason = metal_run.unsupported_reason(model, request)
    assert reason is not None and "vectorize_columns" in reason


def test_the_loops_cache_refers_to_the_model_only_weakly(plain):
    # jcm's own compiled-run cache keeps a model alive, so what is checked is
    # that the Metal loop's per-model state adds no strong reference of its own.
    model, window, _ = plain
    metal_run.run(model, window.requests[-1])
    context = metal_run._CONTEXTS[model]
    held = {id(v) for v in vars(context).values()}
    for obj in (model, model.physics, model.dycore):
        assert id(obj) not in held
    assert context.current(model)
