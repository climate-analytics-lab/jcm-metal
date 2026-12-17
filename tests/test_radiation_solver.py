"""The Metal radiation solver against jax-rrtmgp's own column-minor solve.

Both are handed the same prepared inputs: the ``lib_in`` that jcm's
``column_minor_prep`` forms for 64 columns of a 47-level atmosphere, clear and
cloudy, some of them in the dark. jax-rrtmgp solves them in JAX; the Metal
solver solves them with the fused kernels (in the emulator off a Mac). Every
flux, heating rate and diagnostic of the library's output dictionary is
compared, with the clear-sky and aerosol-free twins solved.

The solver mirrors the library's gas optics and two-stream cells, so a change
to the library that this test does not tolerate is a change to mirror.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm.physics.radiation import rrtmgp as jcm_rrtmgp
from jcm.physics.radiation.radiation_types import RadiationParameters
from jcm_metal import runtime
from jcm_metal.radiation.rrtmgp import ColumnMinorSolver

NLEV = 47
NCOLS = 64

pytestmark = pytest.mark.skipif(
    runtime.unavailable_reason() is not None,
    reason=runtime.unavailable_reason() or "")


def _solar_noon_at_longitude_zero():
    from datetime import datetime

    import jax_datetime as jdt
    from jax_solar import OrbitalTime

    from jcm.forcing import SolarGeometry

    orbital = OrbitalTime.from_datetime(
        jdt.Datetime.from_pydatetime(datetime(2024, 6, 21, 12, 0)))
    return SolarGeometry(
        tyear=jnp.asarray(orbital.orbital_phase / (2.0 * jnp.pi), jnp.float32),
        orbital_phase=jnp.asarray(orbital.orbital_phase, jnp.float32),
        synodic_phase=jnp.asarray(orbital.synodic_phase, jnp.float32))


def prepared_inputs(*, aerosol: bool = True, cloud: bool = True):
    """Return the ``lib_in`` of ``column_minor_prep`` for the test atmosphere.

    jcm solves a dark column at a floored zenith, so the columns on the night
    side are set to a zenith of pi/2 afterwards, which is how a column is
    presented to the library when its shortwave is to be skipped.
    """
    rng = np.random.default_rng(3)
    ones = jnp.ones((NLEV, NCOLS))
    # TOA-first, 1 to 1000 hPa on a log-pressure grid.
    p_half = jnp.asarray(np.geomspace(1.0e2, 1.0e5, NLEV + 1))
    p_full = jnp.sqrt(p_half[1:] * p_half[:-1])
    height = jnp.linspace(0.0, 1.0, NLEV)[:, None]          # 0 at TOA, 1 at the surface
    temperature = ones * (215.0 + 75.0 * height) + jnp.asarray(
        rng.uniform(-4.0, 4.0, (NLEV, NCOLS)))
    humidity = ones * jnp.geomspace(3e-6, 1.6e-2, NLEV)[:, None] * jnp.asarray(
        rng.uniform(0.6, 1.2, (1, NCOLS)))
    rho = p_full[:, None] / (287.04 * temperature)
    dz = (p_half[1:] - p_half[:-1])[:, None] / (rho * 9.81)
    lats = jnp.linspace(-80.0, 80.0, NCOLS)
    # 360 degrees of longitude with the sun at longitude 0: half the columns
    # are dark.
    lons = jnp.linspace(0.0, 360.0, NCOLS, endpoint=False)
    # Every fourth column is clear, the others partly cloudy at all levels.
    cloudy = (np.arange(NCOLS) % 4 != 0) & cloud
    fraction = jnp.asarray(
        np.where(cloudy[None, :], rng.uniform(0.0, 0.9, (NLEV, NCOLS)), 0.0)
        * ((np.arange(NLEV) > 20)[:, None]))
    water = fraction * 2e-4 * (height > 0.6)
    ice = fraction * 8e-5 * (height < 0.5)
    r_liq = ones * 11.0
    r_ice = ones * 40.0
    albedo = jnp.asarray(rng.uniform(0.05, 0.5, (NCOLS,)))
    n_sw, n_lw = 14, 16
    scale = jnp.asarray(rng.uniform(0.02, 1.0, (1, 1, 1))) if aerosol else 0.0
    aerosol_sw = dict(
        optical_depth=jnp.asarray(rng.uniform(0, 0.02, (n_sw, NLEV, NCOLS))) * scale,
        ssa=jnp.asarray(rng.uniform(0.6, 0.98, (n_sw, NLEV, NCOLS))),
        asymmetry_factor=jnp.asarray(rng.uniform(0.4, 0.75, (n_sw, NLEV, NCOLS))))
    aerosol_lw = dict(
        optical_depth=jnp.asarray(rng.uniform(0, 0.01, (n_lw, NLEV, NCOLS))) * scale,
        ssa=jnp.asarray(rng.uniform(0.1, 0.6, (n_lw, NLEV, NCOLS))),
        asymmetry_factor=jnp.asarray(rng.uniform(0.1, 0.7, (n_lw, NLEV, NCOLS))))
    prep = jcm_rrtmgp.column_minor_prep(
        temperature=temperature,
        specific_humidity=humidity,
        pressure_levels=p_full[:, None] * jnp.ones((1, NCOLS)),
        pressure_interfaces=p_half[:, None] * jnp.ones((1, NCOLS)),
        layer_thickness=dz,
        air_density=rho,
        cloud_water=water,
        cloud_ice=ice,
        cloud_fraction=fraction,
        surface_temperature=temperature[-1] + 2.0,
        surface_albedo_vis=albedo,
        surface_albedo_nir=albedo + 0.1,
        surface_emissivity=0.97 - 0.02 * albedo,
        solar=_solar_noon_at_longitude_zero(),
        latitude=lats,
        longitude=lons,
        parameters=RadiationParameters.default(),
        aerosol_sw=aerosol_sw,
        aerosol_lw=aerosol_lw,
        column_index=jnp.arange(NCOLS, dtype=jnp.int32),
        model_step=jnp.int32(5),
        ozone_vmr=ones * 1e-6 * (1.0 + 8.0 * (1.0 - height)),
        co2_vmr=ones * 4.2e-4,
        ch4_vmr=ones * 1.8e-6,
        n2o_vmr=ones * 3.3e-7,
        r_eff_liq_um=r_liq,
        r_eff_ice_um=r_ice,
        convection_type=jnp.zeros((NCOLS,)),
        cloud_fraction_raw=fraction,
        surface_albedo_vis_dir=albedo,
        surface_albedo_vis_dif=albedo + 0.02,
        surface_albedo_nir_dir=albedo + 0.1,
        surface_albedo_nir_dif=albedo + 0.12,
        base_seed=0,
        solve_geometry=True)
    night = jnp.asarray((np.asarray(lons) > 90.0) & (np.asarray(lons) < 270.0))
    zenith = jnp.where(night, jnp.float32(0.5 * np.pi), prep.lib_in["zenith"])
    return {**prep.lib_in, "zenith": zenith}


def _with_mlx_masks(lib_in):
    import mlx.core as mx

    return {
        **lib_in,
        **{k: mx.array(np.asarray(lib_in[k]).astype(np.uint8))
           for k in ("cloud_mask_lw_per_gpt", "cloud_mask_sw_per_gpt")}}


@pytest.mark.parametrize(
    "cloud, aerosol, clear_sky, aerosol_free",
    [(True, True, True, True),
     (True, False, False, False),
     (False, True, True, False)],
    ids=["all-problems", "cloud-only", "clear-sky-and-aerosol"])
def test_solver_matches_the_library_solve(cloud, aerosol, clear_sky, aerosol_free):
    lib_in = prepared_inputs(aerosol=aerosol, cloud=cloud)
    rrtmgp = jcm_rrtmgp._ensure_rrtmgp()
    if not aerosol:
        lib_in = {**lib_in, "aerosol_optics_sw": None, "aerosol_optics_lw": None}
    options = dict(clear_sky_fluxes=clear_sky, aerosol_free_fluxes=aerosol_free)

    with jax.enable_x64(False):
        want = rrtmgp.compute_heating_rate_zc(**lib_in, **options)
    got = ColumnMinorSolver(rrtmgp)(**_with_mlx_masks(lib_in), **options)

    assert set(got) == set(want)
    # Not vacuous: sunlit and dark columns, clear and cloudy ones.
    toa_down = np.asarray(want["toa_sw_flux_incoming_2d_xy"])
    assert (toa_down > 1.0).any() and (toa_down < 1.0).any()
    cloudy = np.asarray(lib_in["cloud_mask_sw_per_gpt"]).any(axis=(0, 1))
    assert bool(cloudy.any()) == cloud and not cloudy.all()
    for key in sorted(want):
        a, b = np.asarray(got[key]), np.asarray(want[key])
        assert a.shape == b.shape, key
        # Fluxes of a few hundred W m-2 in float32; a heating rate is a flux
        # difference over a thin layer, so it carries the flux rounding amplified
        # (K s-1).
        atol = 2e-7 if "heat" in key else 5e-3
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=atol, err_msg=key)


def test_problem_plan_orders_and_deduplicates_the_problems():
    from rrtmgp.rte import two_stream

    from jcm_metal.radiation import two_stream_metal

    clear, free = two_stream._CLEAR_PREFIX, two_stream._AEROSOL_FREE_PREFIX
    prefixes = [free + clear, clear, "", free]
    specs, index = two_stream_metal._problem_plan(prefixes, True, True)
    assert specs == ((False, False), (False, True), (True, True), (True, False))
    assert index == {free + clear: 0, clear: 1, "": 2, free: 3}
    # Without aerosol the aerosol-free problems are the plain ones.
    specs, index = two_stream_metal._problem_plan(prefixes, True, False)
    assert specs == ((False, False), (True, False))
    assert index[free + clear] == index[clear] == 0
    assert index[""] == index[free] == 1


def test_solver_with_every_column_dark_has_no_shortwave():
    lib_in = prepared_inputs()
    lib_in = {**lib_in, "zenith": jnp.full_like(lib_in["zenith"], 0.5 * np.pi)}
    rrtmgp = jcm_rrtmgp._ensure_rrtmgp()
    with jax.enable_x64(False):
        want = rrtmgp.compute_heating_rate_zc(**lib_in)
    got = ColumnMinorSolver(rrtmgp)(**_with_mlx_masks(lib_in))
    for key in sorted(want):
        np.testing.assert_allclose(
            np.asarray(got[key]), np.asarray(want[key]), rtol=2e-4,
            atol=2e-7 if "heat" in key else 5e-3, err_msg=key)
    assert np.all(np.asarray(got["rad_heat_sw_3d"]) == 0.0)


def test_every_accepted_mask_layout_reaches_the_kernel_layout():
    import mlx.core as mx

    from jcm_metal.radiation import two_stream_metal

    nz, n_gpt, nc = 5, 7, 3
    mask = np.random.default_rng(0).random((nz, n_gpt, nc)) > 0.5
    with_halos = np.pad(mask, ((1, 1), (0, 0), (0, 0)))
    for arr, per_gpt_axis in (
            (mask, 1), (with_halos, 1),
            (np.swapaxes(mask, 0, 1), 0), (np.swapaxes(with_halos, 0, 1), 0)):
        for dtype in (np.bool_, np.uint8):
            staged = two_stream_metal.stage_cloud_mask(
                mx.array(arr.astype(dtype)), nz, n_gpt, nc, per_gpt_axis)
            assert staged.dtype == mx.uint8
            np.testing.assert_array_equal(np.array(staged), mask.astype(np.uint8))


def test_a_mask_of_the_wrong_shape_is_refused():
    import mlx.core as mx

    from jcm_metal.radiation import two_stream_metal

    with pytest.raises(ValueError, match="g-points"):
        two_stream_metal.stage_cloud_mask(
            mx.zeros((5, 6, 3), dtype=mx.uint8), 5, 7, 3, 1)


def test_masks_with_halos_and_leading_gpoint_axis_give_the_same_fluxes():
    import mlx.core as mx

    lib_in = prepared_inputs()
    rrtmgp = jcm_rrtmgp._ensure_rrtmgp()
    solver = ColumnMinorSolver(rrtmgp)
    base = solver(**_with_mlx_masks(lib_in))

    def leading_with_halos(mask):
        return np.swapaxes(np.pad(np.asarray(mask), ((1, 1), (0, 0), (0, 0))), 0, 1)

    got = solver(**{
        **lib_in,
        **{k: mx.array(leading_with_halos(lib_in[k]).astype(np.uint8))
           for k in ("cloud_mask_lw_per_gpt", "cloud_mask_sw_per_gpt")},
        "per_gpt_axis": 0})
    for key in sorted(base):
        np.testing.assert_allclose(
            np.asarray(got[key]), np.asarray(base[key]), rtol=1e-6, atol=1e-6,
            err_msg=key)
