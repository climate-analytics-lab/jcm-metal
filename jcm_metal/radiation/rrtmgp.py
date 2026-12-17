"""The RRTMGP radiation term on Apple Metal.

jcm's :class:`~jcm.physics.radiation.rrtmgp.RRTMGPRadiation` solves its columns
with jax-rrtmgp's column-minor entry point
(:func:`~jcm.physics.radiation.rrtmgp.column_minor_prep`, the library's solve,
:func:`~jcm.physics.radiation.rrtmgp.column_minor_post`). This module keeps the
two ends and runs the solve itself on the GPU:

- :class:`ColumnMinorSolver` is the library's ``compute_heating_rate_zc`` with
  the fused Metal kernels of :mod:`jcm_metal.radiation.two_stream_metal` as the
  two-stream solve. It is a function from the prepared inputs to the library's
  flux dictionary and can be compared with the library's own solve directly.
- The McICA sub-columns are drawn by :mod:`jcm_metal.radiation.mcica_metal` and
  stay in GPU memory, where the solver reads them.
- :class:`RRTMGPRadiationMirror` runs a radiation step: a solve on the steps
  jcm solves on, a replay of the carried transmissivities on the others.

The step counter that decides when to solve is kept on the host, so the loop
never waits for a device scalar.
"""

from __future__ import annotations

import dataclasses
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax_solar import OrbitalTime, get_solar_sin_altitude
from rrtmgp.optics import optics as rrtmgp_optics
from rrtmgp.rrtmgp import _air_molecules_per_area, _fill_halo
from rrtmgp.rte import two_stream

from jcm.physics.radiation import (
    _DAYS_PER_YEAR,
    _SECONDS_PER_DAY,
    SURFACE_OPTICS_KEY,
    apply_insolation,
    cached_radiation_tendency,
    hold_land_albedo,
    radiation_should_compute,
    solve_solar_geometry,
    sw_solve_to_transmissivity,
    surface_optics_bands_for_solve,
    surface_optics_for_solve,
)
from jcm.physics.clouds.cloud_data import radiation_cloud_fields
from jcm.physics.radiation import mcica as jcm_mcica
from jcm.physics.radiation import rrtmgp as jcm_rrtmgp
from jcm.physics.radiation.aerosol_free import (
    NOA_KEYS,
    hold_all,
    update_effect_fraction,
)
from jcm.physics.radiation.cloud_optics import (
    host_effective_radii,
    radiation_effective_radii,
)
from jcm.physics.radiation.radiation_types import (
    cloud_overlap_name,
    lagged_convection_type,
)
from jcm_metal.mirrors import Accepted, TermMirror, register
from jcm_metal.radiation import mcica_metal, two_stream_metal

#: Deepest atmosphere the Metal solver handles; its kernels keep a column's
#: vertical state in registers.
MAX_LEVELS = 128

#: Sine of the solar elevation below which the sun is taken to be down for
#: good. A column this far below the horizon at every step it will be replayed
#: for has no shortwave to compute.
_DARK_SIN_ALTITUDE = -1.0e-3

#: Names of the diagnostics the front half of a solve reads.
_FRONT_DIAGNOSTICS = (
    "pressure_full", "pressure_half", "layer_thickness", "air_density",
    "clouds", "chemistry", "surface", "radiation", "aerosol", "convection",
    SURFACE_OPTICS_KEY,
)


class ColumnMinorSolver:
    """jax-rrtmgp's column-minor solve with the Metal kernels as its solver.

    Calls take the arguments of ``RRTMGP.compute_heating_rate_zc`` that a
    prepared ``lib_in`` holds and return the same dictionary. The McICA masks
    are MLX ``uint8`` arrays of shape ``(nz, n_gpt, nc)``, which is how
    :func:`jcm_metal.radiation.mcica_metal.generate_mcica_masks_mlx` leaves
    them, and cloud paths are given directly rather than derived from
    ``rho_zc * q_liq * dz_zc``.
    """

    def __init__(self, rrtmgp: Any) -> None:
        if not isinstance(rrtmgp.optics_lib, rrtmgp_optics.RRTMOptics):
            raise TypeError("the Metal solver needs the RRTMOptics scheme")
        self.rrtmgp = rrtmgp
        self.tables = two_stream_metal.Tables(rrtmgp.optics_lib)
        self._prepare = jax.jit(self._prepare_impl)
        self._outputs = jax.jit(
            self._outputs_impl,
            static_argnames=("with_clear_sky", "with_aerosol_free"),
        )

    def _prepare_impl(self, temperature, q_t, q_c, p_ref_zc, vmr_fields):
        """Fill the temperature halos; form the gas amounts and molecule counts."""
        temperature = _fill_halo(temperature, 0)
        q_t = jnp.clip(q_t, 0.0, None)
        q_c = jnp.zeros_like(q_t) if q_c is None else jnp.clip(q_c, 0.0, None)
        vmr = self.rrtmgp._vmr_fields(  # pylint: disable=protected-access
            self.rrtmgp.atmospheric_state, p_ref_zc, vmr_fields, q_t, q_c)
        molecules = _air_molecules_per_area(p_ref_zc, vmr["h2o"], 0)
        return temperature, q_t - q_c, vmr, molecules

    def _outputs_impl(self, lw, sw, p_ref_zc, q_v, *, with_clear_sky,
                      with_aerosol_free):
        return self.rrtmgp._outputs(  # pylint: disable=protected-access
            lw, sw, p_ref_zc, q_v, with_clear_sky, with_aerosol_free, 0)

    def __call__(
        self,
        q_t,
        cloud_r_eff_liq,
        cloud_r_eff_ice,
        temperature,
        sfc_temperature,
        p_ref_zc,
        *,
        q_c=None,
        per_gpt_axis=1,
        cloud_path_liq=None,
        cloud_path_ice=None,
        cloud_mask_lw_per_gpt=None,
        cloud_mask_sw_per_gpt=None,
        vmr_fields=None,
        aerosol_optics_lw=None,
        aerosol_optics_sw=None,
        zenith=None,
        irrad=None,
        sfc_alb=None,
        sfc_emis=None,
        cloud_tau_scale_liq=None,
        cloud_tau_scale_ice=None,
        sfc_alb_dir=None,
        sfc_alb_dif=None,
        clear_sky_fluxes=False,
        aerosol_free_fluxes=False,
    ):
        """Return ``RRTMGP.compute_heating_rate_zc``'s outputs for these inputs."""
        nz = temperature.shape[0] - 2
        if not 1 <= nz <= MAX_LEVELS:
            raise ValueError(
                f"the Metal radiation solver handles 1 to {MAX_LEVELS} "
                f"levels, not {nz}")
        rrtmgp = self.rrtmgp
        with jax.enable_x64(False):
            atm_state = rrtmgp._atmospheric_state(  # pylint: disable=protected-access
                zenith, irrad, sfc_alb, sfc_emis)
            with_clear_sky = rrtmgp._do_clear_sky or clear_sky_fluxes  # pylint: disable=protected-access
            temperature, q_v, vmr, molecules = self._prepare(
                temperature, q_t, q_c, p_ref_zc, vmr_fields)
            lw, sw = two_stream_metal.solve_lw_sw_zc_metal(
                self.tables, p_ref_zc, temperature, molecules, atm_state, vmr,
                sfc_temperature, cloud_r_eff_liq, cloud_path_liq,
                cloud_r_eff_ice, cloud_path_ice, aerosol_optics_lw,
                aerosol_optics_sw, cloud_tau_scale_liq, cloud_tau_scale_ice,
                sfc_alb_dir, sfc_alb_dif, with_clear_sky, aerosol_free_fluxes,
                cloud_mask_lw_per_gpt, cloud_mask_sw_per_gpt, per_gpt_axis)
            return self._outputs(
                lw, sw, p_ref_zc, q_v, with_clear_sky=with_clear_sky,
                with_aerosol_free=aerosol_free_fluxes)


class _Front(NamedTuple):
    """What the front half of a solve hands to the McICA kernel and the solver."""

    lib_in: dict
    needs_rev: jax.Array
    cos_zenith: jax.Array
    #: ``(cloud_fraction, overlap_alpha | None, optical_depth, key_words)``.
    mcica: tuple
    #: The radii (um) the solve is made with.
    radii: tuple
    #: ``(vis, nir, emissivity, vis_dir, vis_dif, nir_dir, nir_dif)``, in
    #: the order ``column_minor_post`` takes them.
    surface: tuple


@register
class RRTMGPRadiationMirror(TermMirror):
    """RRTMGP radiation: the solve and the McICA draws run on the GPU.

    The inputs, the gas and surface set-up and the packaging of the fluxes are
    jcm's own code (``column_minor_prep`` and ``column_minor_post``), run as
    jitted JAX. A solve takes place on the steps jcm's radiation gate selects,
    chosen from a host-side step counter; every other step replays the carried
    transmissivities under the sun of that step.
    """

    reference = "jcm.physics.radiation.rrtmgp:RRTMGPRadiation"
    follows = {"params.defaults_truncation": (
        "names the resolution whose defaults were filled in; the values "
        "themselves are followed")}
    not_compared = {
        "*radiation.*_trans": (
            "columns that stay dark until the next solve are left out of the "
            "shortwave solve, so they carry no transmissivity, where jcm "
            "carries one it never multiplies by any sunlight; the fluxes the "
            "steps in between make of it are compared"),
    }
    accepted = {field: Accepted(stray=400, bias=5e-5, why=(
        "flux differences across the thin layers at the top: against a float64 "
        "solve the rms error of the shortwave heating is 3.5e-8 K/s here and "
        "3.2e-8 K/s in jcm, and its mean error 4e-5 and 3e-6 of the mean"))
        for field in ("*radiation.?w_heating_rate", "tendency.temperature")}

    def __init__(self, term: Any) -> None:
        super().__init__(term)
        self.solver = ColumnMinorSolver(jcm_rrtmgp._ensure_rrtmgp())  # pylint: disable=protected-access
        self._front_jit = jax.jit(
            self._front, static_argnames=("overlap_code", "window_steps"))
        self._finish_jit = jax.jit(
            self._finish, static_argnames=("aerosol_free_mode",))
        self._replay_jit = jax.jit(self._replay, static_argnames=("temp_shape",))
        self._static_params: tuple[Any, tuple] | None = None
        self._dt: tuple[float, jax.Array] | None = None

    @classmethod
    def unsupported(cls, term: Any) -> str | None:
        """Return why the Metal solve does not cover ``term``, if it does not."""
        if term._lw_solver != two_stream.LW_SOLVER_TWO_STREAM:  # pylint: disable=protected-access
            return f"the Metal solve is two-stream, not {term._lw_solver!r}"  # pylint: disable=protected-access
        if (term._gas_optics_mode != "all_gpts" or not term._use_scan  # pylint: disable=protected-access
                or term._gpt_chunk <= 1):  # pylint: disable=protected-access
            return ("jcm solves these library options per column; the Metal "
                    "solve is column-minor")
        if term._column_shards != 1:  # pylint: disable=protected-access
            return "the column axis is sharded over several devices"
        if not jax.config.jax_threefry_partitionable:
            return "the McICA kernel needs jax_threefry_partitionable"
        if jax.random.key_impl(jax.random.PRNGKey(term._base_seed)) != "threefry2x32":  # pylint: disable=protected-access
            return "the McICA kernel draws threefry2x32 numbers"
        return None

    # -- parameters read on the host -------------------------------------

    def _host_parameters(self, params: Any) -> tuple[str, int, float, float]:
        """Return ``(overlap, overlap_code, interval, tau_threshold)`` of ``params``.

        Read from the device once per parameter object; they select programs
        and the solve cadence, so each step would otherwise wait for them.
        """
        if self._static_params is None or self._static_params[0] is not params:
            code = int(params.cloud_overlap)
            self._static_params = (params, (
                cloud_overlap_name(code), code,
                float(np.asarray(params.radiation_interval)),
                float(np.asarray(params.tau_threshold))))
        return self._static_params[1]

    def _dt_array(self, dt_seconds: float) -> jax.Array:
        if self._dt is None or self._dt[0] != dt_seconds:
            self._dt = (dt_seconds, jnp.asarray(dt_seconds, jnp.float32))
        return self._dt[1]

    # -- the front half of a solve ---------------------------------------

    def _front(self, state, diagnostics, forcing, terrain, params, *,
               overlap_code, window_steps):
        """Form jcm's prepared solver inputs and what the McICA kernel needs.

        This is the first half of ``RRTMGPRadiation._compute_full`` followed by
        ``column_minor_prep`` with the cloud masks left out (the McICA kernel
        draws them), and the cloud-cover inputs those masks and the covers are
        computed from. ``window_steps > 0`` presents a column whose sun stays
        down for that many steps from now as night, which skips its shortwave.
        """
        term = self.term
        rrtmgp = self.solver.rrtmgp
        nlev, ncols = state.temperature.shape
        solar = solve_solar_geometry(
            forcing.solar, diagnostics["_dt_seconds"], params)
        cloud_water, cloud_ice, cloud_fraction = radiation_cloud_fields(
            state, diagnostics)
        cloud_fraction_raw = diagnostics["clouds"].cloud_fraction
        if term._use_host_effective_radii:  # pylint: disable=protected-access
            r_eff_liq_um, r_eff_ice_um = host_effective_radii(
                diagnostics["clouds"], cloud_water, cloud_ice, cloud_fraction,
                params.cld_frac_min, cloud_fraction_raw=cloud_fraction_raw)
        else:
            r_eff_liq_um, r_eff_ice_um = radiation_effective_radii(
                state, diagnostics, forcing, terrain,
                cloud_water, cloud_ice, cloud_fraction, params.cld_frac_min,
                cloud_fraction_raw=cloud_fraction_raw)
        ozone_vmr, ch4_vmr, co2_vmr, n2o_vmr = (
            jcm_rrtmgp._greenhouse_gas_mole_fractions(  # pylint: disable=protected-access
                diagnostics["chemistry"], forcing))
        surface_temperature = diagnostics["surface"].surface_temperature.reshape(ncols)
        vis, nir, emissivity = surface_optics_for_solve(diagnostics, ncols)
        vis_dir, vis_dif, nir_dir, nir_dif = surface_optics_bands_for_solve(
            diagnostics, ncols)
        aerosol = diagnostics["aerosol"]
        n_sw = aerosol.aod_sw_per_band.shape[0]
        n_lw = aerosol.aod_lw_per_band.shape[0]
        aerosol_sw = dict(
            optical_depth=aerosol.aod_sw_per_band.reshape(n_sw, nlev, ncols),
            ssa=aerosol.ssa_sw_per_band.reshape(n_sw, nlev, ncols),
            asymmetry_factor=aerosol.asy_sw_per_band.reshape(n_sw, nlev, ncols))
        aerosol_lw = dict(
            optical_depth=aerosol.aod_lw_per_band.reshape(n_lw, nlev, ncols),
            ssa=aerosol.ssa_lw_per_band.reshape(n_lw, nlev, ncols),
            asymmetry_factor=aerosol.asy_lw_per_band.reshape(n_lw, nlev, ncols),
        ) if n_lw > 0 else None
        column_indices = jnp.arange(ncols, dtype=jnp.int32)
        model_step = diagnostics["radiation"].step
        pressure_full = diagnostics["pressure_full"]
        layer_thickness = diagnostics["layer_thickness"]
        # ``column_minor_prep`` reads the overlap rule as a Python value.
        static_params = dataclasses.replace(params, cloud_overlap=overlap_code)

        prep = jcm_rrtmgp.column_minor_prep(
            temperature=state.temperature,
            specific_humidity=state.specific_humidity,
            pressure_levels=pressure_full,
            pressure_interfaces=diagnostics["pressure_half"],
            layer_thickness=layer_thickness,
            air_density=diagnostics["air_density"],
            cloud_water=cloud_water,
            cloud_ice=cloud_ice,
            cloud_fraction=cloud_fraction,
            surface_temperature=surface_temperature,
            surface_albedo_vis=vis,
            surface_albedo_nir=nir,
            surface_emissivity=emissivity,
            solar=solar,
            latitude=term._lats.get_value(),  # pylint: disable=protected-access
            longitude=term._lons.get_value(),  # pylint: disable=protected-access
            parameters=static_params,
            aerosol_sw=aerosol_sw,
            aerosol_lw=aerosol_lw,
            column_index=column_indices,
            model_step=model_step,
            ozone_vmr=ozone_vmr,
            co2_vmr=jnp.broadcast_to(co2_vmr, (nlev, ncols)),
            ch4_vmr=jnp.broadcast_to(ch4_vmr, (nlev, ncols)),
            n2o_vmr=jnp.broadcast_to(n2o_vmr, (nlev, ncols)),
            r_eff_liq_um=r_eff_liq_um,
            r_eff_ice_um=r_eff_ice_um,
            convection_type=lagged_convection_type(diagnostics, ncols),
            cloud_fraction_raw=cloud_fraction_raw,
            surface_albedo_vis_dir=vis_dir,
            surface_albedo_vis_dif=vis_dif,
            surface_albedo_nir_dir=nir_dir,
            surface_albedo_nir_dif=nir_dif,
            base_seed=term._base_seed,  # pylint: disable=protected-access
            solve_geometry=True,
        )
        # The masks and covers ``prep`` draws in JAX are not returned, so they
        # are never computed; the McICA kernel draws the same ones.
        lib_in = {k: v for k, v in prep.lib_in.items()
                  if not k.startswith("cloud_mask_")}
        if window_steps > 0:
            lib_in["zenith"] = self._skip_dark_columns(
                lib_in["zenith"], forcing.solar, diagnostics["_dt_seconds"],
                window_steps)

        # What ``column_minor_prep`` draws its masks from.
        cloud_fraction_rad = jcm_mcica.effective_cloud_fraction_with_mask_gradient(
            cloud_fraction, cloud_fraction_raw, eps=params.cld_frac_min)
        water_in_cloud = jcm_mcica.in_cloud_condensate_with_mask_gradient(
            cloud_water, cloud_fraction, cloud_fraction_raw,
            eps=params.cld_frac_min)
        ice_in_cloud = jcm_mcica.in_cloud_condensate_with_mask_gradient(
            cloud_ice, cloud_fraction, cloud_fraction_raw,
            eps=params.cld_frac_min)
        air_mass = diagnostics["air_density"] * layer_thickness
        tau_layer = jcm_rrtmgp._visible_cloud_optical_depth(  # pylint: disable=protected-access
            rrtmgp, r_eff_liq_um, r_eff_ice_um,
            jcm_mcica.resolvable_path(jnp.maximum(water_in_cloud, 0.0) * air_mass),
            jcm_mcica.resolvable_path(jnp.maximum(ice_in_cloud, 0.0) * air_mass))
        step_eff = jnp.where(params.mcica_freeze_step != 0.0,
                             jnp.zeros_like(model_step), model_step)
        base_key = jax.random.PRNGKey(term._base_seed)  # pylint: disable=protected-access
        keys = jax.vmap(lambda col: jcm_mcica.column_key(
            base_key, model_step=step_eff, column_index=col))(column_indices)
        split = jax.vmap(jax.random.split)(keys)
        words_lw = jcm_mcica._default_key_words(split[:, 0])  # pylint: disable=protected-access
        words_sw = jcm_mcica._default_key_words(split[:, 1])  # pylint: disable=protected-access
        key_words = jnp.stack(
            [words_lw[0], words_lw[1], words_sw[0], words_sw[1]], axis=0)
        overlap = cloud_overlap_name(overlap_code)
        alpha = (None if overlap == "maximum_random" else
                 jcm_mcica._alpha_from_overlap(  # pylint: disable=protected-access
                     cloud_fraction_rad, layer_thickness, overlap,
                     params.cloud_decorrelation_km).astype(jnp.float32))
        return _Front(
            lib_in, prep.needs_rev, prep.cos_zenith,
            (cloud_fraction_rad.astype(jnp.float32), alpha,
             tau_layer.astype(jnp.float32), key_words),
            (r_eff_liq_um, r_eff_ice_um),
            (vis, nir, emissivity, vis_dir, vis_dif, nir_dir, nir_dif))

    def _skip_dark_columns(self, zenith, solar, dt_seconds, steps):
        """Return ``zenith`` with the columns that stay dark for ``steps`` steps at night.

        A column whose sun is below the horizon at every step the solve will be
        replayed for has no shortwave at any of them, so presenting it as night
        (zenith of pi/2) skips its shortwave solve. A column that sees the sun
        at any of the steps keeps its zenith.
        """
        term = self.term
        offset = (jnp.arange(steps, dtype=jnp.float32)[:, jnp.newaxis]
                  * jnp.asarray(dt_seconds, jnp.float32))
        two_pi = jnp.float32(2.0 * np.pi)
        synodic = (jnp.asarray(solar.synodic_phase, jnp.float32)
                   + two_pi * offset / jnp.float32(_SECONDS_PER_DAY))
        orbital = (jnp.asarray(solar.orbital_phase, jnp.float32)
                   + two_pi * offset
                   / jnp.float32(_SECONDS_PER_DAY * _DAYS_PER_YEAR))
        sin_altitude = get_solar_sin_altitude(
            OrbitalTime(orbital, synodic),
            jnp.asarray(term._lons.get_value(), jnp.float32)[jnp.newaxis, :],  # pylint: disable=protected-access
            jnp.asarray(term._lats.get_value(), jnp.float32)[jnp.newaxis, :])  # pylint: disable=protected-access
        all_dark = jnp.max(sin_altitude, axis=0) <= jnp.float32(_DARK_SIN_ALTITUDE)
        return jnp.where(all_dark, jnp.float32(0.5 * np.pi), zenith)

    # -- the back half of a solve ----------------------------------------

    def _finish(self, rrtmgp_output, needs_rev, cos_zenith, covers, surface,
                radii, radiation_in, *, aerosol_free_mode):
        """Package a solve as jcm's ``RadiationData`` with transmissivities.

        ``column_minor_post`` followed by the rest of ``_compute_full``: the
        aerosol-free fluxes of a companion call or the held aerosol effect, and
        the shortwave stored as transmissivities. ``aerosol_free_mode`` is
        ``"off"``, ``"every"`` (the twins are solved on every call), or
        ``"companion"`` / ``"held"`` for a call that is or is not one of the
        every-Nth companions.
        """
        term = self.term
        prep = jcm_rrtmgp.ColumnMinorPrep({}, needs_rev, cos_zenith, *covers)
        _tend, rad = jcm_rrtmgp.column_minor_post(
            rrtmgp_output, prep, *surface, *radii,
            compute_cre=term._compute_cre,  # pylint: disable=protected-access
            aerosol_free=aerosol_free_mode in ("every", "companion"))
        ncols = rad.toa_sw_up.shape[0]
        if aerosol_free_mode != "off":
            fresh = tuple(getattr(rad, k) for k in NOA_KEYS)
            fractions = [f"noa_frac_{k}" for k in NOA_KEYS]
            solved = tuple(getattr(rad, f"{k}_noa") for k in NOA_KEYS)
            previous = tuple(getattr(radiation_in, f) for f in fractions)
            if aerosol_free_mode == "every":
                values, frac = solved, tuple(
                    jnp.zeros((ncols,)) for _ in NOA_KEYS)
            elif aerosol_free_mode == "companion":
                # The twins of this call: refresh the stored fractions.
                frac = tuple(
                    update_effect_fraction(fresh[i], solved[i], previous[i]
                                           ).astype(previous[i].dtype)
                    for i in range(len(NOA_KEYS)))
                values = tuple(v.astype(f.dtype) for v, f in zip(solved, fresh))
            else:
                # Re-apply the stored aerosol effect to the fresh all-sky flux.
                held = hold_all(fresh, previous)
                values = tuple(h.astype(f.dtype) for h, f in zip(held, fresh))
                frac = previous
            rad = rad.copy(
                **{f"{k}_noa": v for k, v in zip(NOA_KEYS, values)},
                **dict(zip(fractions, frac)))
        rad = sw_solve_to_transmissivity(rad.copy(step=jnp.int32(0)))
        rad = jax.tree.map(lambda n, o: n.astype(o.dtype), rad, radiation_in)
        radii = jax.tree.map(
            lambda n, o: n.reshape(o.shape).astype(o.dtype), radii,
            (radiation_in.r_eff_liq_at_solve, radiation_in.r_eff_ice_at_solve))
        return rad, radii

    # -- one step -----------------------------------------------------------

    @staticmethod
    def _replay(acc_t, radiation, prev_step, clouds_in, r_eff_liq, r_eff_ice,
                solar, lons, lats, solar_constant, *, temp_shape):
        """Apply this step's sun to the carried transmissivities.

        Returns the temperature accumulator with the step's heating added, the
        radiation carry with its step counter ``prev_step + 1``, and the clouds
        diagnostic with the TOA fluxes and radii.
        """
        new = apply_insolation(radiation, solar, lons, lats, solar_constant)
        heating = cached_radiation_tendency(new, temp_shape).temperature
        new_acc_t = acc_t + heating.astype(acc_t.dtype)
        new = new.copy(step=prev_step + 1)
        clouds = clouds_in.copy(
            toa_sw_up_all=new.toa_sw_up,
            toa_sw_up_clear=new.toa_sw_up_clear,
            toa_lw_up_all=new.toa_lw_up,
            toa_lw_up_clear=new.toa_lw_up_clear,
            r_eff_liq=r_eff_liq,
            r_eff_ice=r_eff_ice,
        )
        return new_acc_t, new, clouds

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        """Advance the radiation carry by one step and add its heating to ``acc_t``."""
        del state_tr_mx, stale_in_jax, tr_idx_map, mps_dev
        term = self.term
        params = term.params.get_value()
        radiation = dyn_diag["radiation"]
        clouds_in = dyn_diag["clouds"]
        overlap, overlap_code, interval, tau_threshold = self._host_parameters(
            params)
        radii = (radiation.r_eff_liq_at_solve, radiation.r_eff_ice_at_solve)
        if term._use_host_effective_radii and (  # pylint: disable=protected-access
                not hasattr(clouds_in, "r_eff_liq")
                or not hasattr(clouds_in, "r_eff_ice")):
            # Raises jcm's message for a host that supplies no radii.
            host_effective_radii(
                clouds_in, vec_state.temperature, vec_state.temperature,
                vec_state.temperature, params.cld_frac_min)

        step = int(mlx_ctx["rad_step_int"])
        steps_per_call = int(round(interval / float(dt_seconds))) if interval > 0 else 1
        if steps_per_call > 0:
            solved = step % steps_per_call == 0
        else:
            solved = bool(radiation_should_compute(
                {**dyn_diag, "_dt_seconds": jnp.asarray(dt_seconds, jnp.float32)},
                params))

        if solved:
            window = max(1, steps_per_call)
            if term._aerosol_free and term._aerosol_free_interval > 1:  # pylint: disable=protected-access
                window *= int(term._aerosol_free_interval)  # pylint: disable=protected-access
            new_radiation, radii = self._solve(
                vec_state, dyn_diag, forcing, terrain, params,
                overlap=overlap, overlap_code=overlap_code,
                tau_threshold=tau_threshold, dt_seconds=dt_seconds, step=step,
                steps_per_call=max(steps_per_call, 1), window_steps=window)
        else:
            new_radiation = radiation

        new_acc_t, new_radiation, clouds = self._replay_jit(
            acc_t, new_radiation, radiation.step, clouds_in, *radii,
            forcing.solar, term._lons.get_value(), term._lats.get_value(),  # pylint: disable=protected-access
            params.solar_constant, temp_shape=vec_state.temperature.shape)
        out_diag = hold_land_albedo(
            {**dyn_diag, "radiation": new_radiation, "clouds": clouds}, solved)
        return acc_u, acc_v, new_acc_t, acc_q, acc_tr_mx, out_diag

    def _solve(self, state, dyn_diag, forcing, terrain, params, *, overlap,
               overlap_code, tau_threshold, dt_seconds, step, steps_per_call,
               window_steps):
        """Solve the radiation of ``state``; return ``(RadiationData, radii)``."""
        term = self.term
        radiation = dyn_diag["radiation"]
        diagnostics = {k: dyn_diag[k] for k in _FRONT_DIAGNOSTICS if k in dyn_diag}
        diagnostics["_dt_seconds"] = self._dt_array(dt_seconds)
        diagnostics["radiation"] = radiation.copy(step=jnp.int32(step))
        front = self._front_jit(
            state, diagnostics, forcing, terrain, params,
            overlap_code=overlap_code, window_steps=window_steps)
        nlev, ncols = state.temperature.shape
        rrtmgp = self.solver.rrtmgp
        cloud_fraction, alpha, tau, key_words = front.mcica
        mask_lw, mask_sw, cover, cover_tau = mcica_metal.generate_mcica_masks_mlx(
            cloud_fraction_rad=cloud_fraction, alpha=alpha, tau_layer=tau,
            needs_rev=front.needs_rev, keys_u32=key_words,
            n_gpt_lw=rrtmgp.optics_lib.n_gpt_lw,
            n_gpt_sw=rrtmgp.optics_lib.n_gpt_sw,
            is_max_rand=overlap == "maximum_random",
            tau_threshold=tau_threshold, out_dtype=state.temperature.dtype)
        output = self.solver(
            **front.lib_in, cloud_mask_lw_per_gpt=mask_lw,
            cloud_mask_sw_per_gpt=mask_sw,
            clear_sky_fluxes=term._compute_cre,  # pylint: disable=protected-access
            aerosol_free_fluxes=self._solves_twins(step, steps_per_call))
        return self._finish_jit(
            output, front.needs_rev, front.cos_zenith, (cover, cover_tau),
            front.surface, front.radii, radiation,
            aerosol_free_mode=self._aerosol_free_mode(step, steps_per_call))

    def _aerosol_free_mode(self, step: int, steps_per_call: int) -> str:
        term = self.term
        if not term._aerosol_free:  # pylint: disable=protected-access
            return "off"
        interval = term._aerosol_free_interval  # pylint: disable=protected-access
        if interval <= 1:
            return "every"
        is_companion = (step // steps_per_call) % interval == 0
        return "companion" if is_companion else "held"

    def _solves_twins(self, step: int, steps_per_call: int) -> bool:
        return self._aerosol_free_mode(step, steps_per_call) in (
            "every", "companion")
