"""Mirror of :class:`jcm.physics.clouds.lohmann_2m.scheme.Lohmann2MMicrophysics`."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.clouds.echam_1m import resolve_lonacc_mask
from jcm.physics.convection import record as convection_record
from jcm.physics.diagnostics.moist_air_state import advance_thermo_run
from jcm.physics_interface import POST_PHYSICS_STATE_KEY

from jcm_metal.kernels import lohmann_2m_metal
from jcm_metal.loop.staged import (
    _gather_slices_mlx,
    accum_tracer_dq_mlx,
    get_col_diag_mlx,
    jax_to_mx,
    previous_physics_state,
)
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx

#: The tracers the kernel advances, in the order it reads them.
_CLOUD_TRACERS = ("qc", "qi", "qnc", "qni")


@register
class Lohmann2MMicrophysicsMirror(TermMirror):
    """Lohmann two-moment microphysics as one fused column kernel.

    It runs on the aerosol-coupled configuration: the activation and
    ice-nucleation kernels leave the cloud-droplet activation potential
    (``cdncact_mx``) and the freezing-aerosol fields (``ice_nuc_mx``) on the
    GPU, and the kernel reads them there. When the other kernels also leave
    the thermodynamic state and the convective cloud base on the GPU the
    kernel reads them directly; otherwise a jitted JAX function packs them
    from the step's inputs first. Either way the cloud tracer tendencies go
    straight into the GPU running total.
    """

    reference = "jcm.physics.clouds.lohmann_2m.scheme:Lohmann2MMicrophysics"
    needs = ("HamActivation", "IceNucleation")
    follows = {
        "params.defaults_truncation": "names the resolution whose defaults were "
                                      "filled in; the values themselves are followed",
        "_inversion_range": "levels of the grid, handed to the kernel"}
    takes_pending_cloud_water = True

    def __init__(self, term):
        super().__init__(term)
        self._jits: dict[tuple, Any] = {}
        self._params: tuple[float, bool, tuple[Any, ...], Any] | None = None

    @classmethod
    def unsupported(cls, term) -> str | None:
        if int(term.params.get_value().nic_cirrus) != 2:
            return ("it implements the Karcher-Lohmann cirrus nucleation "
                    "(nic_cirrus == 2) only")
        return None

    def _jit(self, key: tuple, build, *args, **kwargs):
        if key not in self._jits:
            self._jits[key] = build(*args, **kwargs)
        return self._jits[key]

    def _prep_jit(self, **flags):
        return self._jit(("prep", *flags.items()), _build_prep, **flags)

    def _full_post_jit(self, pub_wetdep: bool):
        return self._jit(("full", pub_wetdep), _build_full_post, pub_wetdep)

    def _defer_post_jit(self):
        return self._jit(("defer",), _build_defer_post)

    def _params_mx(self, dt: float, params, use_carry: bool):
        leaves = lohmann_2m_metal.parameter_leaves(params)
        cached = self._params
        if (cached is None or cached[0] != dt or cached[1] != use_carry
                or not all(a is b for a, b in zip(cached[2], leaves))):
            cached = (dt, use_carry, leaves,
                      lohmann_2m_metal.pack_params_f_mlx(dt, params, use_carry))
            self._params = cached
        return cached[3]

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        params_2m = self.term.params.get_value()
        ice_nuc_mx = mlx_ctx.get("ice_nuc_mx")
        cdncact_mx = mlx_ctx.get("cdncact_mx")
        if ice_nuc_mx is None or cdncact_mx is None:
            raise RuntimeError(
                "Lohmann2MMicrophysics needs the activation and ice-nucleation "
                "kernels' GPU results in mlx_ctx (cdncact_mx, ice_nuc_mx)")

        convection = dyn_diag.get("convection")
        if convection is not None:
            convection_record.require_fields(
                convection,
                ("ktype", "cloud_base"),
                consumer=(
                    "Lohmann2MMicrophysics (the droplet number of "
                    "detrained liquid, activated at the convective "
                    "cloud base)"
                ),
            )

        has_vdiff = "vertical_diffusion" in dyn_diag
        has_conv = convection is not None
        has_inv = "inversion_level" in dyn_diag
        has_cf_prev = "cloud_fraction_prev" in dyn_diag
        has_omega = "omega" in dyn_diag.get("_dycore_fields", {})
        has_pps = POST_PHYSICS_STATE_KEY in dyn_diag
        ldyn_cdnc_min = bool(params_2m.ldyn_cdnc_min)
        pub_wetdep = bool(self.term._publish_wetdep_hydro)
        inv_range = self.term._inversion_range

        cld_indices = tuple(
            tr_idx_map[nm] for nm in _CLOUD_TRACERS
        )
        diag_rho_mx = mlx_ctx.get("air_density_mx")
        if diag_rho_mx is None:
            diag_rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
            mlx_ctx["air_density_mx"] = diag_rho_mx

        tp_mx = mlx_ctx.get("tp_mx")
        q_mx = mlx_ctx.get("q_mx")
        tke_mx = mlx_ctx.get("tke_mx")
        omega_mx = mlx_ctx.get("omega_mx")
        prev_sync_mx = mlx_ctx.get("prev_x0_sync_mx")
        prev_post_t_mx = mlx_ctx.get("prev_post_temp_mx")
        x0_pos_map = mlx_ctx.get("x0_pos_map") or {}
        conv_out3d_mx = mlx_ctx.get("conv_out3d_mx")
        conv_i32_mx = mlx_ctx.get("conv_i32_mx")
        req_sync_keys = ("specific_humidity", "qc", "qi", "qnc", "qni")
        has_mlx_pps = (
            prev_sync_mx is not None
            and prev_post_t_mx is not None
            and all(k in x0_pos_map for k in req_sync_keys)
        )
        prev_post_valid_flag = mlx_ctx.get("prev_post_valid")
        if prev_post_valid_flag is not None:
            pps_valid = bool(prev_post_valid_flag)
        elif has_pps:
            pv = dyn_diag[POST_PHYSICS_STATE_KEY]["valid"]
            pps_valid = (
                float(pv)
                if isinstance(pv, (bool, int, float, np.number, np.bool_))
                else float(np.asarray(pv))
            ) > 0.5
        else:
            pps_valid = False
        can_direct_2m = (
            tp_mx is not None
            and q_mx is not None
            and (not has_vdiff or tke_mx is not None)
            and (not has_omega or omega_mx is not None)
            and (
                not has_conv
                or (conv_out3d_mx is not None and conv_i32_mx is not None)
            )
            and (has_mlx_pps or not pps_valid)
        )
        x_cld_mx = None
        pend_qci_mx = None
        if can_direct_2m:
            if mlx_ctx.get("pending_qc_qi_dq_mx") is not None:
                if mlx_ctx.get("pending_qc_qi_idx") == cld_indices[:2]:
                    pend_qci_mx = mlx_ctx.pop("pending_qc_qi_dq_mx")
                    mlx_ctx.pop("pending_qc_qi_idx", None)
                else:
                    p_idx = mlx_ctx.pop("pending_qc_qi_idx")
                    acc_tr_mx = accum_tracer_dq_mlx(
                        acc_tr_mx, mlx_ctx.pop("pending_qc_qi_dq_mx"), p_idx
                    )
                    stale_in_jax.update(p_idx)
                    mlx_ctx["acc_tr_is_zero"] = False
            nlev_c, ncols_c = (int(d) for d in q_mx.shape)
            dz_mx = mlx_ctx.get("dz_mx")
            if dz_mx is None:
                dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")
                mlx_ctx["dz_mx"] = dz_mx
            cf_mx = mlx_ctx.get("cf_mx")
            if cf_mx is None:
                cf_mx = jax_to_mx(dyn_diag["clouds"].cloud_fraction)
                mlx_ctx["cf_mx"] = cf_mx
            cf_prev_mx = (
                jax_to_mx(dyn_diag["cloud_fraction_prev"])
                if has_cf_prev
                else cf_mx
            )
            if tke_mx is None:
                tke_mx = mx.zeros((nlev_c, ncols_c), dtype=mx.float32)
            if omega_mx is None:
                omega_mx = mx.zeros((nlev_c, ncols_c), dtype=mx.float32)
            inv_lvl_mx = (
                mx.array(
                    np.array(dyn_diag["inversion_level"], copy=False)
                    .reshape(ncols_c)
                    .astype(np.int32, copy=False)
                )
                if (has_inv and inv_range is not None)
                else None
            )
            acc_t_mx = jax_to_mx(acc_t)
            acc_q_mx = jax_to_mx(acc_q)
            sync_positions = (
                tuple(x0_pos_map[k] for k in req_sync_keys)
                if has_mlx_pps
                else (0, 0, 0, 0, 0)
            )
            out_3d_mx, out_2d_mx, live_3d_mx = (
                lohmann_2m_metal.run_lohmann_2m_direct_mlx(
                    tp_mx=tp_mx,
                    q_mx=q_mx,
                    pps_t_mx=prev_post_t_mx if pps_valid else None,
                    pps_sync_mx=prev_sync_mx if pps_valid else None,
                    cf_mx=cf_mx,
                    cf_prev_mx=cf_prev_mx,
                    diag_rho_mx=diag_rho_mx,
                    dz_mx=dz_mx,
                    tke_mx=tke_mx,
                    acc_t_mx=acc_t_mx,
                    acc_q_mx=acc_q_mx,
                    conv_out3d_mx=conv_out3d_mx if has_conv else None,
                    conv_i32_mx=conv_i32_mx if has_conv else None,
                    omega_mx=omega_mx,
                    inv_lvl_mx=inv_lvl_mx,
                    state_tr_mx=state_tr_mx,
                    acc_tr_mx=acc_tr_mx,
                    cdncact_mx=cdncact_mx,
                    ice_nuc_mx=ice_nuc_mx,
                    params_mx=self._params_mx(float(dt_seconds), params_2m, pps_valid),
                    cld_indices=cld_indices,
                    sync_positions=sync_positions,
                    has_conv=has_conv,
                    has_inv=has_inv,
                    inv_range=inv_range,
                    ldyn_cdnc_min=ldyn_cdnc_min,
                    publish_wetdep_hydro=pub_wetdep,
                    pend_qci_mx=pend_qci_mx,
                )
            )
        else:
            if mlx_ctx.get("pending_qc_qi_dq_mx") is not None:
                p_idx = mlx_ctx.pop("pending_qc_qi_idx")
                acc_tr_mx = accum_tracer_dq_mlx(
                    acc_tr_mx, mlx_ctx.pop("pending_qc_qi_dq_mx"), p_idx
                )
                stale_in_jax.update(p_idx)
                mlx_ctx["acc_tr_is_zero"] = False
            prep_fn = self._prep_jit(
                inv_range=inv_range,
                has_vdiff=has_vdiff,
                has_conv=has_conv,
                has_inv=has_inv,
                has_cf_prev=has_cf_prev,
                has_omega=has_omega,
                has_pps=has_pps,
            )
            sub_state = vec_state.copy(tracers={})
            sub_diag: dict[str, Any] = {
                "_dt_seconds": jnp.asarray(dt_seconds, jnp.float32),
                "pressure_full": dyn_diag["pressure_full"],
                "air_density": dyn_diag["air_density"],
                "layer_thickness": dyn_diag["layer_thickness"],
                "clouds": dyn_diag["clouds"],
            }
            if has_pps:
                pps = previous_physics_state(dyn_diag, mlx_ctx)
                sub_diag[POST_PHYSICS_STATE_KEY] = {
                    **pps,
                    "tracers": {
                        k: pps["tracers"][k]
                        for k in _CLOUD_TRACERS
                    },
                }
            if has_vdiff:
                sub_diag["vertical_diffusion"] = dyn_diag["vertical_diffusion"]
            if has_conv:
                sub_diag["convection"] = convection
            if has_inv:
                sub_diag["inversion_level"] = dyn_diag["inversion_level"]
            if has_cf_prev:
                sub_diag["cloud_fraction_prev"] = dyn_diag[
                    "cloud_fraction_prev"
                ]
            if has_omega:
                sub_diag["_dycore_fields"] = {
                    "omega": dyn_diag["_dycore_fields"]["omega"]
                }

            in_3d_jax, in_col, params_f = prep_fn(
                sub_state, sub_diag, acc_t, acc_q, params_2m
            )
            x_cld_mx = _gather_slices_mlx(state_tr_mx, cld_indices)
            p_cld_mx = _gather_slices_mlx(acc_tr_mx, cld_indices)
            out_3d_mx, out_2d_mx, live_3d_mx = lohmann_2m_metal.run_lohmann_2m_mlx(
                in_3d_jax,
                in_col,
                params_f,
                x_cld_mx=x_cld_mx,
                p_cld_mx=p_cld_mx,
                cdncact_mx=cdncact_mx,
                ice_nuc_mx=ice_nuc_mx,
                diag_rho_mx=diag_rho_mx,
                ldyn_cdnc_min=ldyn_cdnc_min,
                publish_wetdep_hydro=pub_wetdep,
            )
        mlx_ctx["cld_out3d_mx"] = out_3d_mx
        dq_cld_mx = out_3d_mx[2:6]
        if pend_qci_mx is not None:
            dq_cld_mx = mx.concatenate(
                [dq_cld_mx[0:2] + pend_qci_mx, dq_cld_mx[2:4]], axis=0
            )
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_cld_mx, cld_indices)
        stale_in_jax.update(cld_indices)
        mlx_ctx["acc_tr_is_zero"] = False

        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        if mlx_out3d_accum is not None and pub_wetdep:
            cld_tail_mx = out_3d_mx[7:25]
            prev_tail = mlx_out3d_accum.get("cld_tail")
            mlx_out3d_accum["cld_tail"] = (
                cld_tail_mx
                if prev_tail is None
                else (prev_tail + cld_tail_mx)
            )
            if not mlx_ctx.get("materialize_final_carry", False):
                mx.eval(
                    live_3d_mx,
                    out_2d_mx,
                )
                live_3d_j = jax.device_put(
                    np.array(live_3d_mx, copy=False), mps_dev
                )
                out_2d_j = jax.device_put(
                    np.array(out_2d_mx, copy=False), mps_dev
                )
                ph = mlx_ctx.get("mlx_out3d_placeholders", {})
                z_ph = ph.get("cld_3d")
                new_acc_t, new_acc_q, clouds_base, extra_diag = (
                    self._defer_post_jit()(
                        live_3d_j,
                        out_2d_j,
                        acc_t,
                        acc_q,
                        dyn_diag["clouds"],
                    )
                )
                ph_arr = clouds_base.rain_flux if z_ph is None else z_ph
                clouds_next = dataclasses.replace(
                    clouds_base,
                    qnc_prev=ph_arr,
                    qni_prev=ph_arr,
                    rain_flux=ph_arr,
                    snow_flux=ph_arr,
                    precip_formation_rate=ph_arr,
                    precip_evaporation_rate=ph_arr,
                    incloud_liquid=ph_arr,
                    incloud_ice=ph_arr,
                    incloud_rain_formation=ph_arr,
                    incloud_snow_formation=ph_arr,
                    incloud_riming=ph_arr,
                    process_cloud_fraction=ph_arr,
                    condensate_evaporation_rate=ph_arr,
                )
                extra_diag["reffl"] = ph_arr
                extra_diag["reffi"] = ph_arr
                if pub_wetdep:
                    extra_diag["precip_cover"] = ph_arr
                    extra_diag["pfrain"] = ph_arr
                    extra_diag["pfsnow"] = ph_arr
                out_diag = {**dyn_diag, **extra_diag, "clouds": clouds_next}
                return acc_u, acc_v, new_acc_t, new_acc_q, acc_tr_mx, out_diag

        if pub_wetdep:
            qnc_qni_prev_mx = out_3d_mx[23:25]
        elif x_cld_mx is not None:
            qnc_qni_prev_mx = x_cld_mx[2:4]
        else:
            qnc_qni_prev_mx = _gather_slices_mlx(state_tr_mx, cld_indices[2:4])
        mx.eval(out_3d_mx, out_2d_mx, live_3d_mx, qnc_qni_prev_mx)
        out_3d_j = jax.device_put(np.array(out_3d_mx, copy=False), mps_dev)
        out_2d_j = jax.device_put(np.array(out_2d_mx, copy=False), mps_dev)
        live_3d_j = jax.device_put(np.array(live_3d_mx, copy=False), mps_dev)
        qprev_j = jax.device_put(
            np.array(qnc_qni_prev_mx, copy=False), mps_dev
        )
        skip_thermo = bool(mlx_ctx.get("skip_post_conv_thermo", False))
        thermo_sub = (
            {"thermo_run": dyn_diag["thermo_run"]}
            if (not skip_thermo and "thermo_run" in dyn_diag)
            else {}
        )
        new_acc_t, new_acc_q, clouds_next, extra_diag, thermo_out = (
            self._full_post_jit(pub_wetdep)(
                out_3d_j,
                out_2d_j,
                live_3d_j,
                qprev_j,
                acc_t,
                acc_q,
                jnp.asarray(dt_seconds, jnp.float32),
                dyn_diag["clouds"],
                thermo_sub,
            )
        )
        out_diag = {**dyn_diag, **extra_diag, "clouds": clouds_next}
        if thermo_out is not None:
            out_diag["thermo_run"] = thermo_out
        return acc_u, acc_v, new_acc_t, new_acc_q, acc_tr_mx, out_diag


def _build_prep(
    *,
    inv_range: tuple[int, int] | None,
    has_vdiff: bool,
    has_conv: bool,
    has_inv: bool,
    has_cf_prev: bool,
    has_omega: bool,
    has_pps: bool,
):
    @jax.jit
    def _prep_mlx(sub_state, sub_diag, acc_t, acc_q, params_2m):
        nlev, ncols = sub_state.temperature.shape
        dt = sub_diag["_dt_seconds"]
        pressure_full = sub_diag["pressure_full"]
        t_n = sub_state.temperature
        q_n = sub_state.specific_humidity
        zeros_2d = jnp.zeros_like(t_n)

        if has_pps:
            pps = sub_diag[POST_PHYSICS_STATE_KEY]
            valid = jnp.asarray(pps["valid"], dtype=t_n.dtype)
            use_c = valid > 0.5
            anchor_t = jnp.where(use_c, pps["temperature"], t_n)
            anchor_q = jnp.where(use_c, pps["specific_humidity"], q_n)
            ptr = pps["tracers"]
            pps_qc = ptr["qc"]
            pps_qi = ptr["qi"]
            pps_qnc = ptr["qnc"]
            pps_qni = ptr["qni"]
        else:
            valid = jnp.zeros((), dtype=t_n.dtype)
            anchor_t = t_n
            anchor_q = q_n
            pps_qc = pps_qi = pps_qnc = pps_qni = zeros_2d

        dT_up = (t_n - anchor_t) + dt * acc_t
        dq_up = (q_n - anchor_q) + dt * acc_q

        clouds = sub_diag["clouds"]
        cloud_fraction = clouds.cloud_fraction
        det_qc = dt * clouds.conv_detrainment_qc
        det_qi = dt * clouds.conv_detrainment_qi
        layer_mass = sub_diag["air_density"] * sub_diag["layer_thickness"]
        tke = sub_diag["vertical_diffusion"].tke if has_vdiff else zeros_2d
        vertical_velocity = (
            sub_diag["_dycore_fields"]["omega"] if has_omega else zeros_2d
        )
        lonacc_mask = resolve_lonacc_mask(
            sub_diag, sub_state, inv_range, vertical_velocity
        )
        lonacc_f = (
            zeros_2d
            if lonacc_mask is None
            else lonacc_mask.astype(jnp.float32)
        )
        cloud_fraction_prev = (
            sub_diag["cloud_fraction_prev"] if has_cf_prev else cloud_fraction
        )

        if has_conv:
            conv = sub_diag["convection"]
            has_conv_f = (conv.ktype > 0).astype(jnp.float32)
            safe_base = jnp.clip(conv.cloud_base, 0, nlev - 1).astype(
                jnp.float32
            )
        else:
            has_conv_f = jnp.zeros((ncols,), dtype=jnp.float32)
            safe_base = jnp.zeros((ncols,), dtype=jnp.float32)

        in_3d_jax = jnp.stack(
            [
                jnp.asarray(x, jnp.float32)
                for x in (
                    anchor_t,
                    anchor_q,
                    pressure_full,
                    pps_qc,
                    pps_qi,
                    pps_qnc,
                    pps_qni,
                    cloud_fraction,
                    layer_mass,
                    tke,
                    dT_up,
                    dq_up,
                    det_qc,
                    det_qi,
                    vertical_velocity,
                    lonacc_f,
                    cloud_fraction_prev,
                )
            ],
            axis=0,
        )
        in_col = jnp.stack([safe_base, has_conv_f], axis=0)
        params_f = lohmann_2m_metal.pack_params_f(dt, params_2m, valid)
        return in_3d_jax, in_col, params_f

    return _prep_mlx


def _build_full_post(pub_wetdep: bool):
    @jax.jit
    def _post_full(
        out_3d,
        out_2d,
        live_3d,
        qprev,
        acc_t,
        acc_q,
        dt,
        clouds,
        thermo_sub,
    ):
        dtedt = live_3d[0]
        dqdt = live_3d[1]
        cf_out = live_3d[2]
        droplet_number = live_3d[3]
        clouds_next = clouds.copy(
            droplet_number=droplet_number,
            cloud_fraction=cf_out,
            qnc_prev=qprev[0],
            qni_prev=qprev[1],
            precip_rain=out_2d[0],
            precip_snow=out_2d[1],
            rain_flux=out_3d[7],
            snow_flux=out_3d[8],
            precip_formation_rate=out_3d[9],
            precip_evaporation_rate=out_3d[10],
            rain_formation_warm=out_2d[2],
            rain_from_melt=out_2d[3],
            negative_mass_repair=out_2d[4],
            incloud_liquid=out_3d[11],
            incloud_ice=out_3d[12],
            incloud_rain_formation=out_3d[13],
            incloud_snow_formation=out_3d[14],
            incloud_riming=out_3d[15],
            process_cloud_fraction=out_3d[16],
            condensate_evaporation_rate=out_3d[17],
        )
        extra: dict[str, Any] = {
            "autoconv": out_2d[5],
            "accretn": out_2d[6],
            "wbf": out_2d[7],
            "reffl": out_3d[18],
            "reffi": out_3d[19],
        }
        if pub_wetdep:
            extra["precip_cover"] = out_3d[20]
            extra["pfrain"] = out_3d[21]
            extra["pfsnow"] = out_3d[22]
        thermo_next = advance_thermo_run(
            thermo_sub,
            dt,
            d_temperature=dtedt,
            d_specific_humidity=dqdt,
            d_qc=out_3d[2],
            d_qi=out_3d[3],
        )
        return (
            acc_t + dtedt,
            acc_q + dqdt,
            clouds_next,
            extra,
            thermo_next.get("thermo_run"),
        )

    return _post_full


def _build_defer_post():
    @jax.jit
    def _post_defer(live_3d, out_2d, acc_t, acc_q, clouds):
        dtedt = live_3d[0]
        dqdt = live_3d[1]
        cf_out = live_3d[2]
        droplet_number = live_3d[3]
        clouds_base = clouds.copy(
            droplet_number=droplet_number,
            cloud_fraction=cf_out,
            precip_rain=out_2d[0],
            precip_snow=out_2d[1],
            rain_formation_warm=out_2d[2],
            rain_from_melt=out_2d[3],
            negative_mass_repair=out_2d[4],
        )
        extra: dict[str, Any] = {
            "autoconv": out_2d[5],
            "accretn": out_2d[6],
            "wbf": out_2d[7],
        }
        return acc_t + dtedt, acc_q + dqdt, clouds_base, extra

    return _post_defer
