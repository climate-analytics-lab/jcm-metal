"""The Metal semi-Lagrangian dycore step: which dycores it takes and how it is cached.

The numerical agreement of the step with ``DinosaurDycore.step`` is checked by
running whole windows against jcm in ``test_run_loop.py``; here are the gate
(:func:`jcm_metal.dycore.sl_fast.unsupported_reason`) and the per-dycore
cache of the derived step functions (:func:`jcm_metal.dycore.sl_fast.step_bundle`).
"""

import gc
import weakref

import pytest

from jcm.dycore.dinosaur.dycore import DinosaurDycore
from jcm.physics.echam.echam_levels import get_echam_levels
from jcm.physics.physics_term import TracerSpec
from jcm.terrain import TerrainData
from jcm.utils import get_coords
from jcm_metal.dycore import sl_fast

_TRACERS = ("qc", "qi", "dust")


def _dycore(**overrides):
    coords = get_coords(get_echam_levels(47), spectral_truncation=21)
    specs = {n: TracerSpec(name=n) for n in _TRACERS}
    kwargs = dict(
        coords=coords, terrain=TerrainData.aquaplanet(coords), dt_seconds=720.0,
        advection="semi_lagrangian", tracer_specs=specs,
        sl_options={"vertical_coordinate": "log_pressure",
                    "vertical_interpolation_order": "cubic"},
    )
    kwargs.update(overrides)
    return DinosaurDycore(**kwargs)


def test_a_semi_lagrangian_dycore_is_supported():
    assert sl_fast.unsupported_reason(_dycore(), _TRACERS) is None


def test_state_tracers_must_be_the_dycores_tracers():
    reason = sl_fast.unsupported_reason(_dycore(), _TRACERS[:2])
    assert reason is not None and "tracer" in reason


def test_linear_vertical_interpolation_is_declined():
    dycore = _dycore(sl_options={"vertical_coordinate": "log_pressure",
                                 "vertical_interpolation_order": "linear"})
    reason = sl_fast.unsupported_reason(dycore, _TRACERS)
    assert reason is not None and "cubic" in reason


def test_step_bundle_is_built_once_per_dycore_and_tracer_set():
    dycore = _dycore()
    first = sl_fast.step_bundle(dycore, _TRACERS)
    assert sl_fast.step_bundle(dycore, _TRACERS) is first


def test_step_bundle_follows_a_reassignment_of_the_tracer_specs():
    dycore = _dycore()
    first = sl_fast.step_bundle(dycore, _TRACERS)
    dycore.tracer_specs = {**dycore.tracer_specs,
                           "dust": TracerSpec(name="dust", conserved=False)}
    second = sl_fast.step_bundle(dycore, _TRACERS)
    assert second is not first
    assert sl_fast.step_bundle(dycore, _TRACERS) is second


def test_step_bundle_declines_what_the_gate_declines():
    with pytest.raises(ValueError, match="cannot advance"):
        sl_fast.step_bundle(_dycore(), _TRACERS[:2])


def test_the_cache_does_not_keep_the_dycore_alive():
    dycore = _dycore()
    sl_fast.step_bundle(dycore, _TRACERS)
    ref = weakref.ref(dycore)
    del dycore
    gc.collect()
    assert ref() is None
