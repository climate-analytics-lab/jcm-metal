"""Every term of the parity world does real work.

The parity check compares each Metal kernel with jcm on the test world of
:mod:`jcm_metal.parity.world`. A term that returns nothing there, or a branch
of a term that no cell takes, is a kernel the comparison cannot test. These
tests run jcm's own term loop over the world, with each term wrapped to
record what it returns, and require every term that has a mirror, and every
branch listed in :data:`BRANCHES`, to be active.

Run with ``-s`` to see the activity table. ``JCM_METAL_WORLD_CACHE`` names a
directory that keeps the spun-up world between runs.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm_metal import mirrors
from jcm_metal.parity import world as world_module

pytestmark = pytest.mark.slow

#: A term or branch is active when at least this many columns (or cells, for a
#: field with a vertical axis) take part.
MIN_ACTIVE = 3

#: Terms whose full tendencies the branch checks read.
_KEEP_TENDENCY = ("jam_wet_deposition",)
#: Terms whose inputs the branch checks re-run with changed parameters.
_KEEP_INPUTS = ("lott_miller_sso",)


@dataclasses.dataclass
class TermRecord:
    """What one term returned on the world's step."""

    name: str
    #: Tendency leaf -> largest absolute value.
    tendency_max: dict[str, float]
    #: Number of columns with a non-zero tendency in any leaf.
    tendency_columns: int
    #: Diagnostic key -> (largest change, largest spread over columns).
    diagnostics: dict[str, tuple[float, float]]
    #: Full tendencies (numpy), for the terms in ``_KEEP_TENDENCY``.
    tendency: dict[str, np.ndarray] | None = None

    @property
    def varying_diagnostics(self) -> int:
        """Diagnostics the term changed that differ from column to column."""
        return sum(1 for change, spread in self.diagnostics.values()
                   if change > 0.0 and spread > 0.0)

    @property
    def peak_tendency(self) -> tuple[str, float]:
        """Leaf with the largest tendency, and its value."""
        if not self.tendency_max:
            return "-", 0.0
        leaf = max(self.tendency_max, key=self.tendency_max.get)
        return leaf, self.tendency_max[leaf]

    @property
    def acts(self) -> bool:
        """Whether the term changes the state or a diagnostic of the world."""
        return self.tendency_columns >= MIN_ACTIVE or self.varying_diagnostics > 0


@dataclasses.dataclass
class Profile:
    """The world's step, term by term, and its final diagnostics."""

    terms: list[TermRecord]
    diagnostics: dict[str, Any]
    inputs: dict[str, Any]
    #: ``(state, diagnostics)`` entering the terms in ``_KEEP_INPUTS``.
    term_inputs: dict[str, tuple]

    def record(self, name: str) -> TermRecord:
        return next(t for t in self.terms if t.name == name)


def _tendency_leaves(tendency) -> dict[str, jax.Array]:
    leaves = {name: getattr(tendency, name)
              for name in ("u_wind", "v_wind", "temperature", "specific_humidity")}
    leaves.update({f"tracer:{k}": v for k, v in tendency.tracers.items()})
    return leaves


def _diagnostic_stats(before: dict, after: dict) -> dict[str, tuple]:
    """Per diagnostic: largest change and largest spread over the last axis."""
    stats = {}
    for key, value in after.items():
        if key.startswith("_"):
            continue
        new = [x for x in jax.tree_util.tree_leaves(value)
               if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)]
        old = jax.tree_util.tree_leaves(before.get(key))
        if not new:
            continue
        change = jnp.zeros(())
        spread = jnp.zeros(())
        for i, leaf in enumerate(new):
            previous = old[i] if len(old) == len(new) and hasattr(old[i], "shape") \
                and old[i].shape == leaf.shape else None
            delta = leaf if previous is None else leaf - previous
            change = jnp.maximum(change, jnp.max(jnp.abs(delta)))
            if leaf.ndim >= 1 and leaf.shape[-1] > 1:
                spread = jnp.maximum(spread, jnp.max(jnp.std(leaf, axis=-1)))
        stats[key] = (change, spread)
    return stats


def profile_world(world) -> Profile:
    """Run the composition on :func:`~jcm_metal.parity.world.physics_inputs`.

    jcm's loop calls each term through ``ComposablePhysics._call_term``; the
    wrapper records what the term returns and leaves the loop as it is.
    """
    physics = world.model.physics
    inputs = world_module.physics_inputs(world)
    names: list[str] = []
    records: list[tuple] = []
    captured: dict[str, tuple] = {}
    original = physics._call_term

    def call_term(term, state, diagnostics, forcing, terrain):
        tendency, after = original(term, state, diagnostics, forcing, terrain)
        leaves = _tendency_leaves(tendency)
        nonzero = jnp.zeros(leaves["temperature"].shape[1:], dtype=bool)
        for leaf in leaves.values():
            nonzero |= jnp.any((leaf != 0.0) & jnp.isfinite(leaf),
                               axis=tuple(range(leaf.ndim - len(nonzero.shape))))
        names.append(term.name)
        records.append((
            {k: jnp.max(jnp.abs(v)) for k, v in leaves.items()},
            jnp.sum(nonzero),
            _diagnostic_stats(diagnostics, after),
            leaves if term.name in _KEEP_TENDENCY else None))
        if term.name in _KEEP_INPUTS:
            captured[term.name] = (state, {
                k: diagnostics[k] for k in
                ("pressure_full", "pressure_half", "height_full")})
        return tendency, after

    def run(kwargs):
        names.clear()
        records.clear()
        tendency, diagnostics = physics.compute_tendencies(**kwargs)
        return records[:], diagnostics, dict(captured)

    physics._call_term = call_term
    try:
        recs, diagnostics, term_inputs = jax.device_get(jax.jit(run)(inputs))
    finally:
        del physics._call_term
    terms = [
        TermRecord(name, {k: float(v) for k, v in tmax.items()}, int(cols),
                   {k: (float(c), float(s)) for k, (c, s) in stats.items()},
                   None if full is None else {k: np.asarray(v) for k, v in full.items()})
        for name, (tmax, cols, stats, full) in zip(names, recs)]
    return Profile(terms, diagnostics, inputs, term_inputs)


@pytest.fixture(scope="module")
def world(request):
    cache = os.environ.get("JCM_METAL_WORLD_CACHE")
    if cache is None:
        cache = request.config.cache.mkdir("parity_world")
    return world_module.build(cache_dir=Path(cache))


@pytest.fixture(scope="module")
def profile(world) -> Profile:
    return profile_world(world)


# ---------------------------------------------------------------------------
# Branch checks
# ---------------------------------------------------------------------------

def _np(x) -> np.ndarray:
    return np.asarray(x)


def _flat(x) -> np.ndarray:
    """A level-major field as ``(nlev, ncols)``, as the diagnostics are."""
    x = _np(x)
    return x.reshape(x.shape[0], -1)


def _count(mask) -> int:
    return int(np.sum(mask))


def _sso_branch(profile: Profile, world, **parameters) -> int:
    """Columns with SSO drag when only the branch ``parameters`` leave on."""
    from jcm.physics.gravity_waves.sso.lott_miller import SSOParameters
    from flax import nnx

    term = copy.copy(next(t for t in world.model.physics.terms
                          if t.name == "lott_miller_sso"))
    term.params = nnx.Param(SSOParameters.default(**parameters))
    state, diagnostics = profile.term_inputs["lott_miller_sso"]
    diagnostics = {**diagnostics, "_dt_seconds": world.model.dt_si.m}
    forcing = profile.inputs["forcing"]
    tendency, _ = jax.jit(lambda s, d: term(s, d, forcing, profile.inputs["terrain"]))(
        state, diagnostics)
    drag = np.abs(_np(tendency.u_wind)) + np.abs(_np(tendency.v_wind))
    return _count(np.any(drag > 0.0, axis=0))


def _wet_cells(profile: Profile) -> np.ndarray:
    """Cells where wet deposition removes any tracer."""
    leaves = profile.record("jam_wet_deposition").tendency
    nlev = next(iter(leaves.values())).shape[0]
    cells = np.zeros((nlev, int(np.prod(next(iter(leaves.values())).shape[1:]))), dtype=bool)
    for name, value in leaves.items():
        if name.startswith("tracer:") and not name.startswith(("tracer:q", "tracer:g_")):
            cells |= _np(value).reshape(nlev, -1) != 0.0
    return cells


@dataclasses.dataclass
class Branch:
    """A branch of a term that the world has to exercise."""

    term: str
    name: str
    #: ``(profile, world) -> count`` of active columns or cells.
    count: Callable[[Profile, Any], int]
    #: ``"columns"`` or ``"cells"``.
    unit: str = "columns"


def _diag(profile, *path):
    value = profile.diagnostics[path[0]]
    for attribute in path[1:]:
        value = getattr(value, attribute)
    return _np(value)


def _forcing(profile, name):
    """A forcing field of this step, one value per column."""
    return _np(getattr(profile.inputs["forcing"], name)).reshape(-1)


def _east_asian_soil(profile) -> np.ndarray:
    """Columns with any of the East-Asian soil textures (types 13 to 17)."""
    types = profile.inputs["forcing"].dust_soil_types
    return np.any([_np(types[f"type{i}"]).reshape(-1) > 0 for i in range(13, 18)], axis=0)


def _fraction(profile, tile: int) -> np.ndarray:
    return _diag(profile, "vertical_diffusion", "surface_fraction")[:, tile]


BRANCHES: tuple[Branch, ...] = (
    # --- radiation: day and night
    Branch("rrtmgp_radiation", "day (sun above the horizon)",
           lambda p, w: _count(_diag(p, "radiation", "cos_zenith") > 0)),
    Branch("rrtmgp_radiation", "night",
           lambda p, w: _count(_diag(p, "radiation", "cos_zenith") <= 0)),
    # --- Tiedtke-Nordeng convection
    Branch("tiedtke_convection", "deep convection (ktype 1)",
           lambda p, w: _count(_diag(p, "convection", "ktype") == 1)),
    Branch("tiedtke_convection", "shallow convection (ktype 2)",
           lambda p, w: _count(_diag(p, "convection", "ktype") == 2)),
    Branch("tiedtke_convection", "midlevel convection (ktype 3)",
           lambda p, w: _count(_diag(p, "convection", "ktype") == 3)),
    Branch("tiedtke_convection", "convective downdraft",
           lambda p, w: _count(_diag(p, "convection", "mass_flux_down") != 0), "cells"),
    Branch("tiedtke_convection", "convective rain at the surface",
           lambda p, w: _count((_diag(p, "convection", "precip_conv") > 0)
                               & (_diag(p, "convection", "precip_conv_snow") == 0))),
    Branch("tiedtke_convection", "convective snow at the surface",
           lambda p, w: _count(_diag(p, "convection", "precip_conv_snow") > 0)),
    Branch("tiedtke_convection", "convective ice in the plume",
           lambda p, w: _count(_diag(p, "convection", "qi_conv") > 0), "cells"),
    # --- Lohmann two-moment microphysics
    Branch("lohmann_2m_microphysics", "stratiform liquid cloud",
           lambda p, w: _count(_diag(p, "clouds", "incloud_liquid") > 0), "cells"),
    Branch("lohmann_2m_microphysics", "ice cloud (no liquid)",
           lambda p, w: _count((_diag(p, "clouds", "qi") > 0)
                               & (_diag(p, "clouds", "qc") <= 0)), "cells"),
    Branch("lohmann_2m_microphysics", "mixed-phase cloud",
           lambda p, w: _count((_diag(p, "clouds", "qi") > 0)
                               & (_diag(p, "clouds", "qc") > 0)), "cells"),
    Branch("lohmann_2m_microphysics", "cirrus (ice above 400 hPa, below 238 K)",
           lambda p, w: _count((_diag(p, "clouds", "qi") > 0)
                               & (_diag(p, "pressure_full") < 40000.0)
                               & (_flat(p.inputs["state"].temperature) < 238.0)), "cells"),
    Branch("lohmann_2m_microphysics", "warm rain formation",
           lambda p, w: _count(_diag(p, "clouds", "rain_formation_warm") > 0)),
    Branch("lohmann_2m_microphysics", "snow formation",
           lambda p, w: _count(_diag(p, "clouds", "incloud_snow_formation") > 0), "cells"),
    Branch("lohmann_2m_microphysics", "riming (freezing of cloud liquid)",
           lambda p, w: _count(_diag(p, "clouds", "incloud_riming") > 0), "cells"),
    Branch("lohmann_2m_microphysics", "melting of snow",
           lambda p, w: _count(_diag(p, "clouds", "rain_from_melt") > 1e-12)),
    Branch("lohmann_2m_microphysics", "evaporation of precipitation",
           lambda p, w: _count(_diag(p, "clouds", "precip_evaporation_rate") > 0), "cells"),
    Branch("lohmann_2m_microphysics", "rain reaching the surface",
           lambda p, w: _count(_diag(p, "clouds", "precip_rain") > 0)),
    Branch("lohmann_2m_microphysics", "snow reaching the surface",
           lambda p, w: _count(_diag(p, "clouds", "precip_snow") > 0)),
    # --- surface tiles and land
    Branch("echam_surface", "open-water tile",
           lambda p, w: _count(_fraction(p, 0) > 0)),
    Branch("echam_surface", "sea-ice tile",
           lambda p, w: _count(_fraction(p, 1) > 0)),
    Branch("echam_surface", "land tile",
           lambda p, w: _count(_fraction(p, 2) > 0)),
    Branch("echam_surface", "sea-ice conduction",
           lambda p, w: _count(_diag(p, "surface", "ice_conductive_heat_flux") != 0)),
    Branch("slim_land", "snow-covered land",
           lambda p, w: _count(_diag(p, "slim_land", "snow") > 0)),
    Branch("slim_land", "snow melt",
           lambda p, w: _count(_diag(p, "slim_land", "snow_melt") > 0)),
    Branch("slim_land", "glacier",
           lambda p, w: _count(_diag(p, "slim_land", "glacier_supply") > 0)),
    Branch("slim_land", "frozen soil",
           lambda p, w: _count(_diag(p, "slim_land", "soil_ice") > 0), "cells"),
    # --- Lott-Miller sub-grid orography
    Branch("lott_miller_sso", "blocked-flow drag",
           lambda p, w: _sso_branch(p, w, wave_drag_coeff=0.0)),
    Branch("lott_miller_sso", "gravity-wave drag",
           lambda p, w: _sso_branch(p, w, blocked_flow_drag_coeff=0.0)),
    # --- emissions
    Branch("jam_dust_emissions", "dust emission",
           lambda p, w: _count(_diag(p, "emi_du") > 0)),
    Branch("jam_dust_emissions", "dust, 10 m wind above 10 m/s",
           lambda p, w: _count((_diag(p, "emi_du") > 0)
                               & (_diag(p, "vertical_diffusion", "wind_10m") >= 10.0))),
    Branch("jam_dust_emissions", "dust, 10 m wind below 10 m/s",
           lambda p, w: _count((_diag(p, "emi_du") > 0)
                               & (_diag(p, "vertical_diffusion", "wind_10m") < 10.0))),
    Branch("jam_dust_emissions", "dust from paleolake sources",
           lambda p, w: _count((_diag(p, "emi_du") > 0) & (_forcing(p, "dust_preferential") > 0))),
    Branch("jam_dust_emissions", "dust from MSG-activated sources",
           lambda p, w: _count((_diag(p, "emi_du") > 0) & (_forcing(p, "dust_msg") > 0))),
    Branch("jam_dust_emissions", "dust of East-Asian soil textures",
           lambda p, w: _count((_diag(p, "emi_du") > 0)
                               & _east_asian_soil(p))),
    Branch("jam_seasalt_emissions", "sea salt over open water",
           lambda p, w: _count(_diag(p, "emi_ss") > 0)),
    Branch("jam_seasalt_emissions", "sea salt at the ice edge",
           lambda p, w: _count((_diag(p, "emi_ss") > 0) & (_fraction(p, 1) > 0))),
    Branch("jam_dms_emissions", "DMS emission",
           lambda p, w: _count(_diag(p, "emi_dms") > 0)),
    Branch("jam_anthropogenic_emissions", "anthropogenic emission",
           lambda p, w: p.record("jam_anthropogenic_emissions").tendency_columns),
    Branch("jam_anthropogenic_emissions", "biomass-burning emission",
           lambda p, w: _count(_diag(p, "emi_bb_oc") > 0)),
    Branch("jam_volcanic_emissions", "volcanic emission",
           lambda p, w: p.record("jam_volcanic_emissions").tendency_columns),
    # --- wet scavenging
    Branch("jam_wet_deposition", "in-cloud scavenging by stratiform precipitation",
           lambda p, w: _count(_wet_cells(p) & (_diag(p, "clouds", "cloud_fraction") > 0)
                               & (_diag(p, "clouds", "precip_formation_rate") > 0)), "cells"),
    Branch("jam_wet_deposition", "below-cloud scavenging by rain",
           lambda p, w: _count(_wet_cells(p) & (_diag(p, "clouds", "cloud_fraction") <= 0)
                               & (_diag(p, "pfrain") > 0)), "cells"),
    Branch("jam_wet_deposition", "below-cloud scavenging by snow",
           lambda p, w: _count(_wet_cells(p) & (_diag(p, "clouds", "cloud_fraction") <= 0)
                               & (_diag(p, "pfsnow") > 0)), "cells"),
    Branch("jam_wet_deposition", "convective scavenging",
           lambda p, w: _count(_wet_cells(p) & (_diag(p, "convection", "precip_flux") > 0)), "cells"),
)


@pytest.fixture(scope="module")
def branch_counts(world, profile) -> dict[tuple[str, str], int]:
    return {(b.term, b.name): int(b.count(profile, world)) for b in BRANCHES}


def _print_tables(world, profile, branch_counts) -> str:
    registry = mirrors.load_all()
    lines = [f"{'term':30s} {'mirror':6s} {'peak |tendency|':>28s} {'columns':>8s} {'diagnostics':>12s}"]
    for term, record in zip(world.model.physics.terms, profile.terms):
        leaf, peak = record.peak_tendency
        lines.append(
            f"{record.name:30s} {'yes' if registry.for_term(term) else '':6s} "
            f"{peak:12.3e} {leaf[:15]:>15s} {record.tendency_columns:8d} "
            f"{record.varying_diagnostics:12d}")
    lines.append("")
    lines.append(f"{'term':28s} {'branch':52s} {'active':>7s}")
    for branch in BRANCHES:
        lines.append(f"{branch.term:28s} {branch.name:52s} "
                     f"{branch_counts[(branch.term, branch.name)]:7d} {branch.unit}")
    return "\n".join(lines)


def test_term_finiteness(profile):
    for record in profile.terms:
        assert all(np.isfinite(v) for v in record.tendency_max.values()), record.name
        assert all(np.isfinite(c) and np.isfinite(s)
                   for c, s in record.diagnostics.values()), record.name


def test_mirrored_terms_act(world, profile, branch_counts, capsys):
    with capsys.disabled():
        print("\n" + _print_tables(world, profile, branch_counts))
    registry = mirrors.load_all()
    idle = [record.name for term, record in zip(world.model.physics.terms, profile.terms)
            if registry.for_term(term) is not None and not record.acts]
    assert not idle, f"mirrored terms that do nothing on the world: {idle}"


@pytest.mark.parametrize("branch", BRANCHES, ids=lambda b: f"{b.term}:{b.name}")
def test_branch_active(branch, branch_counts):
    count = branch_counts[(branch.term, branch.name)]
    reason = world_module.IDLE_BRANCHES.get((branch.term, branch.name))
    if reason is not None:
        assert count < MIN_ACTIVE, (
            f"{branch.name} is now active ({count}): remove it from IDLE_BRANCHES")
        pytest.skip(f"idle by construction: {reason}")
    assert count >= MIN_ACTIVE, f"{branch.name}: {count} {branch.unit}"


def test_next_step_solves_radiation(world):
    assert world_module.is_radiation_step(world)
    carry = world_module.physics_inputs(world)["prev_physics_data"]
    cadence = world_module.radiation_cadence(world.model)
    assert int(carry["radiation"].step) % cadence == 0


def test_inputs_carry_dycore_fields(world):
    inputs = world_module.physics_inputs(world)
    if world.model._dycore_field_names:
        assert "omega" in inputs["prev_physics_data"]["_dycore_fields"]
    assert set(inputs) == {"state", "forcing", "terrain", "prev_physics_data"}
