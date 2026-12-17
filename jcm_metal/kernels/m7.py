"""Metal mirror of ``M7JaxMicrophysics``, and what the JAM mirrors share.

The M7 kernel is written for the seven-mode M7 population only
(:data:`M7_CLASSES`). Every JAM mirror that reads its output in the kernel's
layout (``mlx_ctx["jam_mx"]``, shape ``(6, 7, nlev, ncols)``: dry radius, wet
radius, wet density, kappa, dry mass and number per mode) therefore rejects a
population with other modes through :func:`unsupported_population`, and lists
``M7JaxMicrophysics`` in ``needs``.

Fields passed between kernels in ``mlx_ctx``
--------------------------------------------

=========================  ==========================  =====================
key                        written by                  read by
=========================  ==========================  =====================
``jam_mx``                 M7JaxMicrophysics           HamActivation,
                                                       IceNucleation,
                                                       HamLutOpticsTerm
                                                       (optional),
                                                       WetScavenging,
                                                       SlinnDryDeposition,
                                                       CAMDryDeposition,
                                                       StokesSedimentation
``jam_act_frac_mx``        HamActivation               IceNucleation,
                                                       WetScavenging
                                                       (``scheme="ham"``)
``cdncact_mx``             HamActivation               IceNucleation,
                                                       WetScavenging
                                                       (``scheme="ham"``)
``act_number_scale``       HamActivation               IceNucleation
``ice_nuc_mx``             IceNucleation               (the cloud scheme)
``tp_mx``                  M7JaxMicrophysics,          HamActivation,
                           StokesSedimentation         HamLutOpticsTerm,
                           (whichever runs first)      WetScavenging, both
                                                       dry depositions
``q_mx``                   M7JaxMicrophysics,          M7JaxMicrophysics,
                           HamActivation               HamActivation
``geop_mx``                M7JaxMicrophysics           M7JaxMicrophysics
``cloud_frac_prev_mx``     M7JaxMicrophysics           M7JaxMicrophysics
``omega_mx``               HamActivation               HamActivation
``air_density_mx``,        IceNucleation,              IceNucleation,
``dz_mx``                  WetScavenging               WetScavenging
``_sedi_final_map_mx``     StokesSedimentation         SlinnDryDeposition,
                                                       CAMDryDeposition
=========================  ==========================  =====================

Also read, written by kernels of other processes or by the loop:
``cld_out3d_mx``, ``conv_out3d_mx``, ``conv_ktype_mx``, ``conv_scav_pack_mx``,
``tke_mx``, ``rad_step_int``, ``solar_host``, ``flux_reset_done``,
``materialize_final_carry``, ``mlx_out3d_accum``, ``mlx_out3d_placeholders``
and the ``*_jax_readers`` tuples.

A mirror needs another only where the key has no other source: all the
consumers of ``jam_mx`` need M7JaxMicrophysics, and everything that reads
``jam_act_frac_mx`` or ``cdncact_mx`` needs HamActivation. The cloud and
convection keys are optional (the mirror then builds the same inputs from the
JAX diagnostics), so they are not in ``needs``.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.aerosol.jam.jam_state import JamAerosolState
from jcm.physics.aerosol.jam.tracer_layout import gas_name
from jcm_metal.kernels import m7_metal
from jcm_metal.loop.staged import get_col_diag_mlx, jax_to_mx
from jcm_metal.mirrors import Accepted, TermMirror, register
from jcm_metal.runtime import mx

#: M7's class order (HAM's ``inucs`` .. ``icoai``), the layout of ``jam_mx``.
M7_CLASSES: tuple[str, ...] = ("ns", "ks", "as", "cs", "ki", "ai", "ci")


def unsupported_population(spec: Any) -> str | None:
    """Return why ``spec`` is not the M7 population the JAM kernels assume."""
    if tuple(spec.mode_shorts) != M7_CLASSES:
        return (f"the kernels are written for the seven M7 modes {M7_CLASSES}, "
                f"not {tuple(spec.mode_shorts)}")
    if spec.cloud_borne:
        return "M7 has no explicit cloud-borne phase, which this population carries"
    return None


@jax.jit
def unpack_state(jam_6x7):
    """Return ``jam_mx``, as a JAX array, as jcm's ``_jam_state``."""
    return JamAerosolState(
        r_dry=jam_6x7[0], r_wet=jam_6x7[1], rho=jam_6x7[2],
        kappa=jam_6x7[3], mass=jam_6x7[4], number=jam_6x7[5])


@jax.jit
def _jam_ice_only_unpack(jam_2x7):
    z = jnp.zeros((1,), dtype=jam_2x7.dtype)
    return JamAerosolState(
        r_dry=z, r_wet=jam_2x7[0], rho=z, kappa=z, mass=z, number=jam_2x7[1])


@register
class M7JaxMicrophysicsMirror(TermMirror):
    """The whole M7 step on the GPU: unit conversions, core and tendencies.

    Fills ``mlx_ctx["jam_mx"]``. jcm writes ``_jam_state`` to its output. Where
    the run loop averages output on the GPU the state is added up there, and
    each step gives JAX only what terms that run as jcm's own code read:
    nothing, or the wet radius and number for ``jam_ice_nucleation`` alone.
    Everywhere else, and on the last step, JAX gets the whole state.
    """

    reference = ("jcm.physics.aerosol.jam.microphysics.m7_jax:"
                 "M7JaxMicrophysics")
    follows = {field: "size or range of a table, handed over with the table"
               for field in ("_kappa_bounds", "_kappa_dims", "_kazil_strides")}
    accepted = {field: Accepted(stray=400, bias=2e-4, why=(
        "jcm's own float32 error: against M7 in float64 the rms error of these "
        "tendencies is 2e-5 to 1.4e-3 in jcm and 2e-6 to 4e-5 here, their bias "
        "2e-5 to 1.2e-4 in jcm and below 8e-6 here, and no other field is more "
        "than 1.3 times further off here than in jcm"))
        for field in (*(f"tendency.tracers.{name}" for name in (
            "m_bc_as", "m_bc_ks", "m_oc_as", "m_oc_ks", "m_so4_as", "m_so4_ks",
            "m_so4_ns", "n_as", "n_ks")),
            "_jam_state.kappa")}

    def __init__(self, term):
        super().__init__(term)
        spec = term.spec
        sp_order = ("so4", "bc", "oc", "ss", "du")
        kappa_so4 = term._sulfate_kwargs.get("sulfate_kappa")
        self._all_names = (*term._aerosol_names, gas_name("h2so4"))
        self._spec_props_np = np.array(
            [*(spec.species_props(sp).density for sp in sp_order)]
            + [float(kappa_so4) if (sp == "so4" and kappa_so4 is not None)
               else float(spec.species_props(sp).hygroscopicity)
               for sp in sp_order],
            dtype=np.float32)
        self._so4_kappa_core = float(
            term._sulfate_kwargs.get("sulfate_kappa", 0.60))
        self._coat_thresh = float(
            term._sulfate_kwargs.get("so4_coating_threshold", 1.0))

        self._spec_mx = m7_metal.upload_spec_props(self._spec_props_np)
        self._kappa_mx = m7_metal.upload_kappa_table(term._kappa_growth_flat_np)
        nuc_scheme = term._options["nucleation_scheme"]
        if nuc_scheme == 2:
            self._kl_axes_mx, self._kl_pfr_mx, self._kl_lens = (
                m7_metal.upload_kazil_table(
                    term._kazil_table_np[:5], term._kazil_flat_np))
            self._gcr_vcr_np, self._gcr_tab_mx = m7_metal.upload_gcr_table(
                term._gcr_table_np)
        else:
            self._kl_axes_mx, self._kl_pfr_mx, self._kl_lens = (
                m7_metal.upload_kazil_table(None, None))
        # Per-column constants and the date-dependent geomagnetic indices are
        # converted once and reused while they are the same arrays / the same
        # date.
        self._columns: dict[str, tuple[Any, Any]] = {}
        self._gcr_columns: dict[tuple[float, float], tuple[Any, Any]] = {}

    @classmethod
    def unsupported(cls, term):
        if not term._core_f32:
            return "its core runs in float64; the kernel computes in float32"
        if term._chunk_size is not None:
            return "its core runs in chunks of cells, which the kernel does not"
        return unsupported_population(term.spec)

    def reads_in_jax(self):
        """Return the previous step's cloud fraction, read as a JAX array."""
        return frozenset({"clouds"} & set(self.term.optional_requires))

    def _column(self, tag: str, arr: Any, ncols: int) -> Any:
        """Return ``arr`` as an MLX column vector, converted again only if it changes."""
        cached = self._columns.get(tag)
        if cached is not None and cached[0] is arr:
            return cached[1]
        arr_mx = m7_metal.column_vector_mx(arr, ncols)
        self._columns[tag] = (arr, arr_mx)
        return arr_mx

    def _gcr_for(self, year_f: float, doy_f: float, ncols: int):
        key = (year_f, doy_f)
        cached = self._gcr_columns.get(key)
        if cached is None:
            if len(self._gcr_columns) >= 8:
                self._gcr_columns.clear()
            cached = m7_metal.gcr_geomagnetic_columns(
                self.term._lat, self.term._lon, year_f, doy_f,
                self._gcr_vcr_np, ncols)
            self._gcr_columns[key] = cached
        return cached

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        term = self.term
        missing = [nm for nm in self._all_names if nm not in tr_idx_map]
        if missing:
            raise RuntimeError(
                f"M7 needs the tracers {missing}, which the model does not carry.")
        if term._coriolis is None:
            raise RuntimeError(
                "M7JaxMicrophysics needs cache_coords (the Coriolis "
                "parameter of ECHAM's PBL-top diagnostic).")
        nuc_scheme = term._options["nucleation_scheme"]
        if nuc_scheme == 2:
            if term._lat is None or term._lon is None:
                raise RuntimeError(
                    "M7JaxMicrophysics needs cache_coords (lat/lon for "
                    "the GCR-ionisation geomagnetic coordinate transform).")
            if forcing is None or getattr(forcing, "solar", None) is None:
                raise RuntimeError(
                    "nucleation_scheme=2 needs forcing.solar (calendar_year/"
                    "day_of_year/tyear) for the GCR ionisation date dependence.")

        has_clouds = dyn_diag.get("clouds") is not None
        has_vdiff = dyn_diag.get("vertical_diffusion") is not None
        has_orog = terrain is not None and getattr(terrain, "orog", None) is not None
        forest_raw = (getattr(forcing, "forest_fraction", None)
                      if forcing is not None else None)
        aer_idx = tuple(tr_idx_map[nm] for nm in term._aerosol_names)
        h2_idx = tr_idx_map[gas_name("h2so4")]
        ncols = int(state_tr_mx.shape[2])

        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is None:
            t_mx = jax_to_mx(vec_state.temperature)
            p_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")
            tp_mx = mx.stack([t_mx, p_mx], axis=0)
            mlx_ctx["tp_mx"] = tp_mx
        q_mx = mlx_ctx.get("q_mx")
        if q_mx is None:
            q_mx = jax_to_mx(vec_state.specific_humidity)
            mlx_ctx["q_mx"] = q_mx
        geop_mx = mlx_ctx.get("geop_mx")
        if geop_mx is None:
            geop_mx = jax_to_mx(vec_state.geopotential)
            mlx_ctx["geop_mx"] = geop_mx
        rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
        if has_clouds:
            cloud_mx = mlx_ctx.get("cloud_frac_prev_mx")
            if cloud_mx is None:
                cloud_mx = jax_to_mx(dyn_diag["clouds"].cloud_fraction)
                mlx_ctx["cloud_frac_prev_mx"] = cloud_mx
        else:
            cloud_mx = None

        if nuc_scheme == 2:
            solar_host = mlx_ctx.get("solar_host")
            if solar_host is not None:
                year_f, doy_f, tyear_f = (float(v) for v in solar_host)
            else:
                solar = forcing.solar
                year_f = float(np.asarray(solar.calendar_year))
                doy_f = float(np.asarray(solar.day_of_year))
                tyear_f = float(np.asarray(solar.tyear))
            psolact_f = math.cos(
                2.0 * math.pi * (1991.0 - (year_f + tyear_f)) / 11.0)
            gcr_ivcr0_mx, gcr_zv_mx = self._gcr_for(year_f, doy_f, ncols)
            gcr_tab_mx = self._gcr_tab_mx
        else:
            psolact_f = 0.0
            gcr_tab_mx = gcr_ivcr0_mx = gcr_zv_mx = None

        acc_tr_mx, jam_mx = m7_metal.run_m7_step_fused_mlx(
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            aer_idx=aer_idx,
            h2_idx=h2_idx,
            tp_mx=tp_mx,
            q_mx=q_mx,
            geop_mx=geop_mx,
            rho_mx=rho_mx,
            cloud_mx=cloud_mx,
            ustar_in=(dyn_diag["vertical_diffusion"].surface_friction_velocity
                      if has_vdiff else None),
            orog_mx=(self._column("orog", terrain.orog, ncols)
                     if has_orog else None),
            forest_mx=(self._column("forest", forest_raw, ncols)
                       if forest_raw is not None else None),
            coriolis_mx=self._column("coriolis", term._coriolis, ncols),
            gcr_tab_mx=gcr_tab_mx,
            gcr_ivcr0_mx=gcr_ivcr0_mx,
            gcr_zv_mx=gcr_zv_mx,
            psolact_f=psolact_f,
            dt_f=float(dt_seconds),
            mw_so4_g=term._mw_so4_g,
            mw_h2so4_g=term._mw_h2so4_g,
            so4_kappa_core=self._so4_kappa_core,
            coat_thresh=self._coat_thresh,
            kappa_bounds=term._kappa_bounds,
            spec_mx=self._spec_mx,
            kappa_mx=self._kappa_mx,
            kappa_dims=term._kappa_dims,
            kl_axes_mx=self._kl_axes_mx,
            kl_pfr_mx=self._kl_pfr_mx,
            kl_lens=self._kl_lens,
            coag_on=term._options["coagulation"],
            cond_on=term._options["condensation"],
            nuc_scheme=nuc_scheme,
            org_scheme=term._options["organic_scheme"],
            thermo_consts=(float(c.grav), float(c.cpd), float(c.vtmpc2),
                           float(c.rd / c.rv), float(c.vtmpc1)),
        )
        stale_in_jax.update((*aer_idx, h2_idx))
        mlx_ctx["jam_mx"] = jam_mx
        jam_readers = mlx_ctx.get("jam_jax_readers")
        averages = mlx_ctx.get("mlx_out3d_accum")
        if averages is not None:
            averages["jam"] = (
                averages["jam"] + jam_mx if "jam" in averages else jam_mx)
        if averages is None or mlx_ctx.get("materialize_final_carry", False):
            jam_readers = None
        if jam_readers == ():
            jam_state = mlx_ctx["mlx_out3d_placeholders"]["jam_state"]
        elif jam_readers == ("jam_ice_nucleation",):
            jam_sub_mx = mx.stack([jam_mx[1], jam_mx[5]], axis=0)
            mx.eval(acc_tr_mx, jam_mx, jam_sub_mx)
            jam_state = _jam_ice_only_unpack(
                jax.device_put(np.array(jam_sub_mx, copy=False), mps_dev))
        else:
            mx.eval(acc_tr_mx, jam_mx)
            jam_state = unpack_state(
                jax.device_put(np.array(jam_mx, copy=False), mps_dev))
        return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                {**dyn_diag, "_jam_state": jam_state})
