"""Metal mirror of ``TteTkeVerticalDiffusion``."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.forcing import ForcingData
from jcm.physics.radiation import SURFACE_OPTICS_KEY
from jcm.physics.surface.echam import jsbach_land
from jcm.physics.surface.slim.slim_term import SLIM_LAND_KEY, SlimLandData
from jcm.physics.vertical_diffusion.tte_tke.closure import closure_constants
from jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion_types import (
    VDiffSurfaceFluxes,
    VerticalDiffusionData,
)
from jcm_metal.kernels import tte_tke_metal
from jcm_metal.loop.staged import accum_tracer_dq_mlx, get_col_diag_mlx, jax_to_mx
from jcm_metal.mirrors import Accepted, TermMirror, register
from jcm_metal.runtime import mx

#: The closure kernel keeps one column's levels in registers.
_MIN_NLEV, _MAX_NLEV = 3, 128


def _scalar_float(x: Any) -> float:
    return float(np.asarray(x))


def _scalar_bool(x: Any) -> bool:
    return bool(np.asarray(x))


@register
class TteTkeVerticalDiffusionMirror(TermMirror):
    """The TTE-TKE closure and the tridiagonal solves on the GPU, the surface in JAX.

    The closure (stability, mixing length, TKE, exchange coefficients) and the
    forward and backward sweeps of the implicit solve run as kernels on fields
    that stay in ``mlx_ctx``; the surface-tile coupling between the two sweeps
    is jcm's own JAX code, jitted.
    """

    reference = ("jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion:"
                 "TteTkeVerticalDiffusion")
    takes_pending_cloud_water = True
    accepted = {
        "tendency.temperature": Accepted(bias=5e-4, why=(
            "the heating is a small difference of energies of order 1000 K, so "
            "its rounding adds up: in float32 jcm is 5e-4 from its own float64, "
            "this kernel 1e-4")),
    }

    def __init__(self, term):
        super().__init__(term)
        self._params_cache: dict[tuple, tuple] = {}
        self._coriolis_cache: dict[int, tuple] = {}

    def _coriolis_mx(self, coriolis: Any, ncols: int):
        """Return the Coriolis parameter of each column on the GPU (zero without one)."""
        key = 0 if coriolis is None else id(coriolis)
        cached = self._coriolis_cache.get(key)
        if cached is not None and cached[0] is coriolis:
            return cached[1]
        if coriolis is None:
            arr_mx = mx.zeros((ncols,), dtype=mx.float32)
        else:
            arr_mx = mx.array(np.array(coriolis, copy=False).reshape(ncols)
                              .astype(np.float32, copy=False))
        mx.eval(arr_mx)
        self._coriolis_cache = {key: (coriolis, arr_mx)}
        return arr_mx

    def _packed_parameters(self, dt_f: float, params: Any) -> tuple[Any, Any, int]:
        """Return the closure and solver parameter vectors and the ``lrce`` flag."""
        raw_refs = (
            params.lrce,
            params.closure_h1,
            params.closure_h2,
            params.closure_m1,
            params.closure_m2,
            params.closure_m4,
            params.totte_min,
            params.mixing_length_asymptote,
            params.pbl_dynamic_height_factor,
            params.louis_cb,
            params.louis_cc,
            params.tpfac1,
            params.tpfac2,
            params.tpfac3,
            c.physical_constants,
        )
        key = (dt_f, *(id(v) for v in raw_refs))
        cached = self._params_cache.get(key)
        if cached is not None and all(a is b for a, b in zip(cached[0], raw_refs)):
            return cached[1], cached[2], cached[3]
        lrce_flag = 1 if _scalar_bool(params.lrce) else 0
        constants = closure_constants(params)
        shn, smn, da1 = (float(np.asarray(x)) for x in
                         (constants.shn, constants.smn, constants.da1))
        totte_min_f = _scalar_float(params.totte_min)
        params_c_mx = mx.array(
            [
                dt_f,
                _scalar_float(params.mixing_length_asymptote),
                _scalar_float(params.pbl_dynamic_height_factor),
                _scalar_float(params.louis_cb),
                _scalar_float(params.louis_cc),
                shn,
                smn,
                da1,
                totte_min_f,
                float(c.p0),
                float(c.rd),
                float(c.rv),
                float(c.cpd),
                float(c.vtmpc1),
                float(c.vtmpc2),
                float(c.alhc),
                float(c.alhs),
                float(c.tmelt),
                float(c.grav),
                float(c.karman_const),
                _scalar_float(params.tpfac1),
                _scalar_float(params.tpfac2),
            ],
            dtype=mx.float32,
        )
        params_mx = mx.array(
            [
                dt_f,
                _scalar_float(params.tpfac1),
                _scalar_float(params.tpfac2),
                _scalar_float(params.tpfac3),
                totte_min_f,
                float(c.cpd),
                float(c.vtmpc2),
            ],
            dtype=mx.float32,
        )
        mx.eval(params_c_mx, params_mx)
        if len(self._params_cache) >= 8:
            self._params_cache.clear()
        self._params_cache[key] = (raw_refs, params_c_mx, params_mx, lrce_flag)
        return params_c_mx, params_mx, lrce_flag

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        term = self.term
        nlev = int(vec_state.temperature.shape[0])
        if not _MIN_NLEV <= nlev <= _MAX_NLEV:
            raise ValueError(f"the TTE-TKE kernels run on {_MIN_NLEV} to "
                             f"{_MAX_NLEV} levels, not {nlev}")
        if "qc" not in tr_idx_map or "qi" not in tr_idx_map:
            raise ValueError("the TTE-TKE kernels mix cloud water and ice, so "
                             "the model must carry the tracers qc and qi")
        qc_idx = tr_idx_map["qc"]
        qi_idx = tr_idx_map["qi"]
        nlev, ncols = (int(d) for d in vec_state.temperature.shape)
        params = term.params.get_value()
        land_p = term.land_params.get_value()
        ice_p = term.ice_params.get_value()
        slim_p = None if term.slim_params is None else term.slim_params.get_value()
        prescribed_land = (
            jsbach_land.check_land_temperature_mode(land_p) == "prescribed"
        )
        prev_vdiff = dyn_diag.get(
            "vertical_diffusion", VerticalDiffusionData.zeros((ncols,), nlev)
        )
        surface_in = dyn_diag["surface"]
        radiation = dyn_diag.get("radiation")
        has_radiation = radiation is not None
        optics = dyn_diag.get(SURFACE_OPTICS_KEY)
        cor_var = getattr(term, "_coriolis", None)
        coriolis = None if cor_var is None else cor_var.get_value()
        north_var = getattr(term, "_northern", None)
        northern = None if north_var is None else north_var.get_value()
        use_slim = slim_p is not None
        slim_carry = None
        if use_slim:
            slim_carry = dyn_diag.get(SLIM_LAND_KEY)
            if slim_carry is None:
                slim_carry = SlimLandData.zeros((ncols,))

        uv_mx = mlx_ctx.get("uv_wind_mx")
        if uv_mx is None:
            uv_mx = (
                jax_to_mx(vec_state.u_wind),
                jax_to_mx(vec_state.v_wind),
            )
            mlx_ctx["uv_wind_mx"] = uv_mx
        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is None:
            tp_mx = mx.stack(
                [
                    jax_to_mx(vec_state.temperature),
                    get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full"),
                ],
                axis=0,
            )
            mlx_ctx["tp_mx"] = tp_mx
        qv_mx = mlx_ctx.get("q_mx")
        if qv_mx is None:
            qv_mx = jax_to_mx(vec_state.specific_humidity)
            mlx_ctx["q_mx"] = qv_mx
        geop_mx = mlx_ctx.get("geop_mx")
        if geop_mx is None:
            geop_mx = jax_to_mx(vec_state.geopotential)
            mlx_ctx["geop_mx"] = geop_mx
        cf_mx = mlx_ctx.get("cf_mx")
        if cf_mx is None:
            cf_mx = jax_to_mx(dyn_diag["clouds"].cloud_fraction)
            mlx_ctx["cf_mx"] = cf_mx
        p_half_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_half")

        prev_tke_thv_mx = mlx_ctx.get("prev_tke_thv_mx")
        if prev_tke_thv_mx is None:
            prev_tke_thv_mx = mx.stack(
                [
                    jax_to_mx(prev_vdiff.tke).reshape(nlev, ncols).astype(mx.float32),
                    jax_to_mx(prev_vdiff.thv_variance).reshape(nlev, ncols).astype(mx.float32),
                ],
                axis=0,
            )

        ustar_1d_mx = jax_to_mx(prev_vdiff.surface_friction_velocity).reshape(ncols)
        if ustar_1d_mx.dtype != mx.float32:
            ustar_1d_mx = ustar_1d_mx.astype(mx.float32)
        cor_1d_mx = self._coriolis_mx(coriolis, ncols)
        ustar_cor_mx = mx.stack([ustar_1d_mx, cor_1d_mx], axis=0)

        dt_f = float(dt_seconds)
        params_c_mx, params_mx, lrce_flag = self._packed_parameters(dt_f, params)
        meta_c_mx = mx.array(
            [ncols, lrce_flag, qc_idx, qi_idx], dtype=mx.int32
        )
        gx = ((ncols + 63) // 64) * 64
        cond_int_mx, vars_mx, km_kh_mx, pbl_19_mx = tte_tke_metal._get_closure_mlx_kernel(nlev)(
            inputs=[
                meta_c_mx,
                params_c_mx,
                uv_mx[0],
                uv_mx[1],
                tp_mx,
                qv_mx,
                geop_mx,
                state_tr_mx,
                cf_mx,
                p_half_mx,
                prev_tke_thv_mx,
                ustar_cor_mx,
            ],
            grid=(gx, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[
                (4, nlev - 1, ncols),
                (8, nlev, ncols),
                (2, nlev, ncols),
                (19, ncols),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        )
        mx.eval(pbl_19_mx)
        pbl_19_j = jax.device_put(np.array(pbl_19_mx, copy=False), mps_dev)

        dt_f32 = jnp.asarray(dt_f, dtype=jnp.float32)
        rad_sw_down = None if radiation is None else radiation.surface_sw_down
        rad_lw_down = None if radiation is None else radiation.surface_lw_down
        forcing_lite = ForcingData(
            alb0=forcing.alb0,
            sice_am=forcing.sice_am,
            snowc_am=forcing.snowc_am,
            soilw_am=forcing.soilw_am,
            soilw_rel=forcing.soilw_rel,
            forest_fraction=forcing.forest_fraction,
            glacier_fraction=forcing.glacier_fraction,
            stl_am=forcing.stl_am,
            sea_surface_temperature=forcing.sea_surface_temperature,
            co2_vmr=None,
            ch4_vmr=None,
            n2o_vmr=None,
            aerosol_year_weight=None,
            aerosol_ann_cycle=None,
            solar=None,
            ozone_climatology=None,
            ocean_u=forcing.ocean_u,
            ocean_v=forcing.ocean_v,
            land_skin_temperature=forcing.land_skin_temperature,
            slim_properties=forcing.slim_properties,
        )
        prep_sfc_fn = tte_tke_metal._get_prep_sfc_jit(
            couple_surface=bool(term.couple_surface),
            land_mode=term.land_model,
            prescribed_land=prescribed_land,
            has_radiation=has_radiation,
            has_optics_land=bool(optics is not None and "land_albedo" in optics),
            has_optics_ice=bool(optics is not None and "ice_albedo" in optics),
            has_coriolis=coriolis is not None,
            has_northern=northern is not None,
            has_glacier=forcing.glacier_fraction is not None,
            has_forest=forcing.forest_fraction is not None,
            has_soilw_rel=forcing.soilw_rel is not None,
            has_land_skin_forcing=forcing.land_skin_temperature is not None,
            has_ocean_u=forcing.ocean_u is not None,
            has_ocean_v=forcing.ocean_v is not None,
            has_carried_land=getattr(surface_in, "land_surface_temperature", None)
            is not None,
            has_carried_ice=getattr(surface_in, "ice_surface_temperature", None)
            is not None,
            has_solve_albedo=getattr(surface_in, "land_albedo_at_solve", None)
            is not None,
            has_ice_solve_albedo=getattr(surface_in, "ice_albedo_at_solve", None)
            is not None,
        )
        sfc_pack_9_j, aux_sfc = prep_sfc_fn(
            pbl_19_j,
            prev_vdiff.surface_friction_velocity_tile,
            prev_vdiff.surface_exchange_heat,
            prev_vdiff.surface_friction_velocity,
            surface_in,
            rad_sw_down,
            rad_lw_down,
            optics,
            slim_carry,
            forcing_lite,
            terrain.fmask,
            coriolis,
            northern,
            dt_f32,
            params,
            land_p,
            ice_p,
            slim_p,
        )
        sfc_mom_mx = jax_to_mx(sfc_pack_9_j)

        couple_flag = 1 if term.couple_surface else 0
        meta_mx = mx.array([ncols, couple_flag], dtype=mx.int32)
        cp_mx, dp_mx = tte_tke_metal._get_fwd_mlx_kernel(nlev)(
            inputs=[
                meta_mx,
                params_mx,
                p_half_mx,
                tp_mx,
                cond_int_mx,
                vars_mx,
                sfc_mom_mx,
            ],
            grid=(gx, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(4, nlev - 1, ncols), (8, nlev, ncols)],
            output_dtypes=[mx.float32, mx.float32],
        )

        tend_mx, tke_thv_mx, stress_mx, thvsig_mx = tte_tke_metal._get_bwd_mlx_kernel(nlev)(
            inputs=[
                meta_mx,
                params_mx,
                cp_mx,
                dp_mx,
                vars_mx,
                tp_mx,
                sfc_mom_mx,
            ],
            grid=(gx, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[
                (6, nlev, ncols),
                (2, nlev, ncols),
                (2, ncols),
                (1, ncols),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        )

        qci_idx = (qc_idx, qi_idx)
        prev_pend = mlx_ctx.get("pending_qc_qi_dq_mx")
        if prev_pend is not None and mlx_ctx.get("pending_qc_qi_idx") == qci_idx:
            mlx_ctx["pending_qc_qi_dq_mx"] = prev_pend + tend_mx[4:6]
        else:
            if prev_pend is not None:
                p_idx = mlx_ctx.pop("pending_qc_qi_idx")
                acc_tr_mx = accum_tracer_dq_mlx(
                    acc_tr_mx, mlx_ctx.pop("pending_qc_qi_dq_mx"), p_idx
                )
                stale_in_jax.update(p_idx)
                mlx_ctx["acc_tr_is_zero"] = False
            mlx_ctx["pending_qc_qi_dq_mx"] = tend_mx[4:6]
            mlx_ctx["pending_qc_qi_idx"] = qci_idx

        mlx_ctx["next_kh_mx"] = km_kh_mx[1]
        mlx_ctx["next_tke_thv_mx"] = tke_thv_mx
        mlx_ctx["tke_mx"] = tke_thv_mx[0]
        mlx_ctx["vdiff_qv_tend_mx"] = tend_mx[3]
        mlx_ctx["vdiff_thvsig_mx"] = thvsig_mx[0]

        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        vdiff_4_mx = None
        if mlx_out3d_accum is not None:
            prev_2a = mlx_out3d_accum.get("vdiff_2a")
            mlx_out3d_accum["vdiff_2a"] = (
                tke_thv_mx if prev_2a is None else (prev_2a + tke_thv_mx)
            )
            prev_2b = mlx_out3d_accum.get("vdiff_2b")
            mlx_out3d_accum["vdiff_2b"] = (
                km_kh_mx if prev_2b is None else (prev_2b + km_kh_mx)
            )
            prev_ts = mlx_out3d_accum.get("vdiff_thvsig_1d")
            mlx_out3d_accum["vdiff_thvsig_1d"] = (
                thvsig_mx if prev_ts is None else (prev_ts + thvsig_mx)
            )

        need_thermo_qci = not bool(mlx_ctx.get("skip_post_conv_thermo", False))
        ph_dict = mlx_ctx.get("mlx_out3d_placeholders", {})
        ph_3d = ph_dict.get("cld_3d")
        ph_1d = ph_dict.get("cld_1d")
        defer_3d = (
            mlx_out3d_accum is not None
            and not mlx_ctx.get("vdiff_3d_jax_readers")
            and not mlx_ctx.get("materialize_final_carry", False)
            and ph_3d is not None
        )
        tend_sub_mx = tend_mx if need_thermo_qci else tend_mx[:4]
        if defer_3d:
            mx.eval(tend_sub_mx, stress_mx)
            tend_jax = jax.device_put(np.array(tend_sub_mx, copy=False), mps_dev)
            stress_jax = jax.device_put(np.array(stress_mx, copy=False), mps_dev)
            vd4_or_ph = ph_3d
            thvsig_or_none = ph_3d[0] if ph_1d is None else ph_1d
        else:
            if vdiff_4_mx is None:
                vdiff_4_mx = mx.concatenate([tke_thv_mx, km_kh_mx], axis=0)
            mx.eval(tend_sub_mx, vdiff_4_mx, stress_mx, thvsig_mx)
            tend_jax = jax.device_put(np.array(tend_sub_mx, copy=False), mps_dev)
            vd4_or_ph = jax.device_put(np.array(vdiff_4_mx, copy=False), mps_dev)
            stress_jax = jax.device_put(np.array(stress_mx, copy=False), mps_dev)
            thvsig_or_none = jax.device_put(
                np.array(thvsig_mx[0], copy=False), mps_dev
            )

        tr_in = dyn_diag.get("thermo_run")
        if tr_in is not None:
            if need_thermo_qci:
                thermo_sub = {"thermo_run": tr_in}
            else:
                thermo_sub = {
                    "thermo_run": {
                        "temperature": tr_in["temperature"],
                        "specific_humidity": tr_in["specific_humidity"],
                    }
                }
        else:
            thermo_sub = {}

        diag_turb, surface_fraction, fluxes_dict, surface_out, slim_new = aux_sfc
        post_sfc_fn = tte_tke_metal._get_post_sfc_jit(
            couple_surface=bool(term.couple_surface),
            need_thermo_qci=need_thermo_qci,
            defer_3d=defer_3d,
        )
        (
            new_u,
            new_v,
            new_t,
            new_q,
            qv_tend,
            stress_u,
            stress_v,
            zeros_1d,
            vd_slices,
            thermo_run_out,
        ) = post_sfc_fn(
            tend_jax,
            None if defer_3d else vd4_or_ph,
            stress_jax,
            dt_f32,
            thermo_sub,
            acc_u,
            acc_v,
            acc_t,
            acc_q,
        )
        if term.couple_surface:
            sfc_fluxes = VDiffSurfaceFluxes(
                stress_u=stress_u, stress_v=stress_v, **fluxes_dict
            )
        else:
            sfc_fluxes = VDiffSurfaceFluxes(
                stress_u=stress_u,
                stress_v=stress_v,
                evaporation=zeros_1d,
                sensible_heat=zeros_1d,
                sensible_heat_dry=zeros_1d,
                latent_heat=zeros_1d,
            )
        if defer_3d:
            tke_out = vd4_or_ph
            thv_out = vd4_or_ph
            km_out = vd4_or_ph
            kh_out = vd4_or_ph
        else:
            tke_out, thv_out, km_out, kh_out = vd_slices
        vdiff_out = VerticalDiffusionData(
            km=km_out,
            kh=kh_out,
            surface_exchange_heat=diag_turb.surface_exchange_heat,
            surface_exchange_moisture=diag_turb.surface_exchange_moisture,
            surface_exchange_momentum=diag_turb.surface_exchange_momentum,
            tke=tke_out,
            thv_variance=thv_out,
            thv_sigma=thvsig_or_none,
            qv_tendency=qv_tend,
            pbl_height=diag_turb.boundary_layer_height,
            pbl_level=diag_turb.boundary_layer_level,
            surface_friction_velocity=diag_turb.friction_velocity,
            monin_obukhov_length=prev_vdiff.monin_obukhov_length,
            surface_friction_velocity_tile=diag_turb.surface_friction_velocity_tile,
            wind_10m=diag_turb.wind_10m,
            wind_10m_u=diag_turb.wind_10m_u,
            wind_10m_v=diag_turb.wind_10m_v,
            wind_10m_reduction=diag_turb.wind_10m_reduction,
            heat_2m_reduction=diag_turb.heat_2m_reduction,
            wind_10m_tile=diag_turb.wind_10m_tile,
            wind_10m_u_tile=diag_turb.wind_10m_u_tile,
            wind_10m_v_tile=diag_turb.wind_10m_v_tile,
            wind_10m_current_relative=diag_turb.wind_10m_current_relative,
            surface_fraction=surface_fraction,
            surface_evaporation=sfc_fluxes.evaporation,
            surface_sensible_heat=sfc_fluxes.sensible_heat,
            surface_sensible_heat_dry=sfc_fluxes.sensible_heat_dry,
            surface_latent_heat=sfc_fluxes.latent_heat,
            surface_stress_u=sfc_fluxes.stress_u,
            surface_stress_v=sfc_fluxes.stress_v,
        )
        out_diag = {
            **dyn_diag,
            "vertical_diffusion": vdiff_out,
            "surface": surface_out,
        }
        if thermo_run_out is not None:
            out_diag["thermo_run"] = thermo_run_out
        if use_slim and slim_new is not None:
            out_diag[SLIM_LAND_KEY] = slim_new
        return new_u, new_v, new_t, new_q, acc_tr_mx, out_diag
