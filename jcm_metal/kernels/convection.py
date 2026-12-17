"""Metal mirror of ``TiedtkeConvection``."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.convection.tiedtke_nordeng.half_levels import reconstruct_pressure_half
from jcm.physics.convection.tiedtke_nordeng.types import ConvectionData
from jcm.physics.diagnostics.moist_air_state import advance_thermo_run
from jcm.physics_interface import POST_PHYSICS_STATE_KEY, PhysicsTendency
from jcm_metal.kernels import convection_metal
from jcm_metal.loop.staged import (
    accum_tracer_dq_mlx,
    get_col_diag_mlx,
    previous_physics_state,
)
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx

_CONV_PREP_CACHE: dict[tuple[bool, ...], Any] = {}
_CONV_POST_FN: Any = None


@register
class TiedtkeConvectionMirror(TermMirror):
    """Tiedtke-Nordeng convection as one kernel per step, a column per thread.

    The inputs come from fields vertical diffusion left on the GPU when it ran
    as a kernel, and from the JAX diagnostics otherwise. The kernel's raw
    output stays on the GPU for the tracer kernels and the next step; the
    tendencies and the convection diagnostics are handed to JAX, with
    placeholders for the 3-D diagnostics nothing reads.
    """

    reference = ("jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng:"
                 "TiedtkeConvection")
    takes_pending_cloud_water = True

    def __init__(self, term):
        super().__init__(term)
        self._land_fraction_cache: tuple | None = None
        self._params_cache: tuple | None = None

    def _land_fraction_mx(self, fmask: Any, ncols: int):
        """Return the land fraction of each column on the GPU."""
        cached = self._land_fraction_cache
        if cached is not None and cached[0] is fmask:
            return cached[1]
        arr_mx = mx.array(
            np.array(fmask, copy=False).reshape(ncols).astype(np.float32, copy=False))
        mx.eval(arr_mx)
        self._land_fraction_cache = (fmask, arr_mx)
        return arr_mx

    def _packed_parameters(self, dt_f: float, params: Any):
        """Return the kernel's parameter vector, rebuilt when a parameter, the constants or ``dt`` change."""
        refs = (dt_f, *convection_metal.parameter_refs(params))
        cached = self._params_cache
        if cached is not None and cached[0][0] == dt_f and all(
                a is b for a, b in zip(cached[0][1:], refs[1:])):
            return cached[1]
        arr_mx = convection_metal.pack_params_f_mlx(dt_f, params)
        self._params_cache = (refs, arr_mx)
        return arr_mx

    def __call__(
        self,
        *,
        vec_state,
        state_tr_mx,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_mx,
        stale_in_jax,
        mlx_ctx,
        tr_idx_map,
        dyn_diag,
        dt_seconds,
        forcing,
        terrain,
        mps_dev,
    ):
        term = self.term
        if "qc" not in tr_idx_map or "qi" not in tr_idx_map:
            raise ValueError("the convection kernel detrains into cloud water "
                             "and ice, so the model must carry qc and qi")

        params = term.params.get_value()
        dt = jnp.asarray(dt_seconds, jnp.float32)

        thermo_run = dyn_diag.get("thermo_run")
        has_thermo = thermo_run is not None
        surface_diag = dyn_diag.get("surface")
        has_eff_evap = (
            surface_diag is not None
            and getattr(surface_diag, "effective_evaporation", None) is not None
        )
        has_evap = (
            not has_eff_evap
            and surface_diag is not None
            and hasattr(surface_diag, "evaporation")
        )
        vdiff_diag = dyn_diag.get("vertical_diffusion")
        has_qv_tend = getattr(vdiff_diag, "qv_tendency", None) is not None
        has_thvsig = getattr(vdiff_diag, "thv_sigma", None) is not None
        omega_raw = (dyn_diag.get("_dycore_fields") or {}).get("omega")
        has_omega = omega_raw is not None
        prev = dyn_diag.get("_prev_step")
        has_prev = prev is not None
        post = dyn_diag.get(POST_PHYSICS_STATE_KEY)
        has_post = post is not None
        has_p_thick = dyn_diag.get("pressure_thickness") is not None
        has_p_half = dyn_diag.get("pressure_half") is not None

        tp_mx = mlx_ctx.get("tp_mx")
        q_mx = mlx_ctx.get("q_mx")
        uv_mx = mlx_ctx.get("uv_wind_mx")
        omega_mx = mlx_ctx.get("omega_mx")
        vdiff_qv_tend_mx = mlx_ctx.get("vdiff_qv_tend_mx")
        vdiff_thvsig_mx = mlx_ctx.get("vdiff_thvsig_mx")
        prev_sync_mx = mlx_ctx.get("prev_x0_sync_mx")
        x0_pos_map = mlx_ctx.get("x0_pos_map") or {}
        prev_post_valid_flag = mlx_ctx.get("prev_post_valid")
        if prev_post_valid_flag is not None:
            post_is_valid = bool(prev_post_valid_flag)
        elif has_post:
            pv = post["valid"]
            post_is_valid = (
                float(pv)
                if isinstance(pv, (bool, int, float, np.number, np.bool_))
                else float(np.asarray(pv))
            ) > 0.5
        else:
            post_is_valid = False
        can_direct_mlx = (
            has_thermo
            and has_p_half
            and has_qv_tend
            and has_thvsig
            and has_omega
            and not mlx_ctx.get("vdiff_3d_jax_readers")
            and tp_mx is not None
            and q_mx is not None
            and uv_mx is not None
            and omega_mx is not None
            and vdiff_qv_tend_mx is not None
            and vdiff_thvsig_mx is not None
            and (
                (
                    post_is_valid
                    and prev_sync_mx is not None
                    and "specific_humidity" in x0_pos_map
                )
                or (not post_is_valid and not has_prev)
            )
        )
        if can_direct_mlx:
            ncols = int(q_mx.shape[1])
            paph_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_half")
            if has_eff_evap or has_evap:
                evap_j = (
                    surface_diag.effective_evaporation
                    if has_eff_evap
                    else surface_diag.evaporation
                )
                moist_sup_mx = mx.maximum(
                    mx.array(
                        np.array(evap_j, copy=False)
                        .reshape(ncols)
                        .astype(np.float32, copy=False)
                    ),
                    0.0,
                )
            else:
                moist_sup_mx = mx.zeros((ncols,), dtype=mx.float32)
            out_3d_mx, out_2d_mx, out_i32_mx = (
                convection_metal.run_tiedtke_convection_direct_mlx(
                    t_env_mx=thermo_run["temperature"],
                    tp_mx=tp_mx,
                    q_mx=q_mx,
                    u_mx=uv_mx[0],
                    v_mx=uv_mx[1],
                    state_tr_mx=state_tr_mx,
                    qv_tend_mx=vdiff_qv_tend_mx,
                    omega_mx=omega_mx,
                    prev_sync_mx=prev_sync_mx,
                    paph_mx=paph_mx,
                    land_frac_mx=self._land_fraction_mx(terrain.fmask, ncols),
                    moist_sup_mx=moist_sup_mx,
                    thvsig_mx=vdiff_thvsig_mx,
                    params_mx=self._packed_parameters(float(dt_seconds), params),
                    qc_idx=tr_idx_map["qc"],
                    qi_idx=tr_idx_map["qi"],
                    q_sync_pos=x0_pos_map.get("specific_humidity", 0),
                    use_post=prev_sync_mx is not None,
                    use_updraft_cover=bool(term._updraft_precip_cover),
                    conservative_downdraft=bool(
                        params.conservative_downdraft_uptake
                    ),
                )
            )
        else:
            # The diagnostic holds a placeholder where the vertical diffusion
            # kernel kept its result on the GPU.
            thvsig_in = (
                jax.device_put(np.array(vdiff_thvsig_mx, copy=False), mps_dev)
                if has_thvsig and vdiff_thvsig_mx is not None
                else (vdiff_diag.thv_sigma if has_thvsig else None)
            )
            post = previous_physics_state(dyn_diag, mlx_ctx)
            prep_fn = _get_conv_prep_jit(
                has_thermo=has_thermo,
                has_eff_evap=has_eff_evap,
                has_evap=has_evap,
                has_qv_tend=has_qv_tend,
                has_thvsig=has_thvsig,
                has_omega=has_omega,
                has_prev=has_prev,
                has_post=has_post,
                has_p_thick=has_p_thick,
                has_p_half=has_p_half,
                has_qc=True,
                has_qi=True,
            )
            in_3d, paph_in, in_col, params_f = prep_fn(
                vec_state.temperature,
                vec_state.specific_humidity,
                vec_state.u_wind,
                vec_state.v_wind,
                vec_state.tracers["qc"],
                vec_state.tracers["qi"],
                dyn_diag["pressure_full"],
                dyn_diag["pressure_thickness"] if has_p_thick else None,
                dyn_diag["pressure_half"] if has_p_half else None,
                thermo_run["temperature"] if has_thermo else None,
                thermo_run["specific_humidity"] if has_thermo else None,
                surface_diag.effective_evaporation
                if has_eff_evap
                else (surface_diag.evaporation if has_evap else None),
                vdiff_diag.qv_tendency if has_qv_tend else None,
                thvsig_in,
                omega_raw,
                prev["specific_humidity"] if has_prev else None,
                prev["q_tendency"] if has_prev else None,
                post["specific_humidity"] if has_post else None,
                post["valid"] if has_post else None,
                terrain.fmask,
                dt,
                params,
            )
            out_3d_mx, out_2d_mx, out_i32_mx = (
                convection_metal.run_tiedtke_convection_mlx(
                    in_3d,
                    paph_in,
                    in_col,
                    params_f,
                    use_updraft_cover=bool(term._updraft_precip_cover),
                    conservative_downdraft=bool(
                        params.conservative_downdraft_uptake
                    ),
                )
            )
        qc_qi_idx = (tr_idx_map["qc"], tr_idx_map["qi"])
        prev_pend = mlx_ctx.get("pending_qc_qi_dq_mx")
        if prev_pend is not None and mlx_ctx.get("pending_qc_qi_idx") == qc_qi_idx:
            mlx_ctx["pending_qc_qi_dq_mx"] = prev_pend + out_3d_mx[4:6]
        else:
            if prev_pend is not None:
                p_idx = mlx_ctx.pop("pending_qc_qi_idx")
                acc_tr_mx = accum_tracer_dq_mlx(
                    acc_tr_mx, mlx_ctx.pop("pending_qc_qi_dq_mx"), p_idx
                )
                stale_in_jax.update(p_idx)
                mlx_ctx["acc_tr_is_zero"] = False
            mlx_ctx["pending_qc_qi_dq_mx"] = out_3d_mx[4:6]
            mlx_ctx["pending_qc_qi_idx"] = qc_qi_idx

        mlx_ctx["next_conv_raw_mx"] = out_3d_mx
        mlx_ctx["conv_out3d_mx"] = out_3d_mx
        mlx_ctx["conv_ktype_mx"] = out_i32_mx[0]
        mlx_ctx["conv_i32_mx"] = out_i32_mx

        skip_thermo = bool(mlx_ctx.get("skip_post_conv_thermo", False))
        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        defer_3d = (
            mlx_out3d_accum is not None
            and not mlx_ctx.get("conv_jax_readers")
            and not mlx_ctx.get("materialize_final_carry", False)
        )
        if mlx_out3d_accum is not None:
            prev_c = mlx_out3d_accum.get("conv_3d_raw16")
            mlx_out3d_accum["conv_3d_raw16"] = (
                out_3d_mx if prev_c is None else (prev_c + out_3d_mx)
            )

        if defer_3d:
            live6_mx = out_3d_mx[0:6]
            mx.eval(
                live6_mx,
                out_2d_mx,
                out_i32_mx,
            )
            live6_j = jax.device_put(np.array(live6_mx, copy=False), mps_dev)
            out_2d_j = jax.device_put(np.array(out_2d_mx, copy=False), mps_dev)
            out_i32_j = jax.device_put(
                np.array(out_i32_mx, copy=False), mps_dev
            )
            ph = mlx_ctx.get("mlx_out3d_placeholders", {}).get("cld_3d")
            if ph is None:
                ph = dyn_diag["clouds"].qc
            clouds_in = dyn_diag["clouds"]
            (
                new_u,
                new_v,
                new_t,
                new_q,
                qc_next,
                qi_next,
                dqc,
                dqi,
                tup_2d,
                tup_i32,
            ) = _get_conv_mlx_defer_post_jit()(
                live6_j,
                out_2d_j,
                out_i32_j,
                acc_u,
                acc_v,
                acc_t,
                acc_q,
                clouds_in.qc,
                clouds_in.qi,
                dt,
            )
            convection = ConvectionData(
                mass_flux_up=ph,
                mass_flux_down=ph,
                entrain_up=ph,
                entrain_down=ph,
                cloud_base=tup_i32[1],
                cloud_top=tup_i32[2],
                cape=tup_2d[8],
                ktype=tup_i32[0],
                precip_conv=tup_2d[0],
                precip_conv_snow=tup_2d[1],
                precip_flux=ph,
                precip_floor_source=tup_2d[2],
                precip_formation=ph,
                qc_conv=ph,
                qi_conv=ph,
                precip_efficiency=ph,
                precip_evap_fraction=ph,
                heating_rate=ph,
                moistening_rate=ph,
                deep_frequency=tup_2d[3],
                shallow_frequency=tup_2d[4],
                midlevel_frequency=tup_2d[5],
                deep_top_pressure=tup_2d[6],
                deep_base_pressure=tup_2d[7],
            )
            clouds_next = clouds_in.copy(
                qc=qc_next,
                qi=qi_next,
                conv_detrainment_qc=dqc,
                conv_detrainment_qi=dqi,
            )
            out_diag = {
                **dyn_diag,
                "convection": convection,
                "clouds": clouds_next,
            }
            if not skip_thermo and "thermo_run" in out_diag:
                out_diag["thermo_run"] = _get_conv_thermo_jit()(
                    out_diag["thermo_run"], live6_j, dt
                )
            return new_u, new_v, new_t, new_q, acc_tr_mx, out_diag

        mx.eval(
            out_3d_mx,
            out_2d_mx,
            out_i32_mx,
        )
        out_3d_j = jax.device_put(np.array(out_3d_mx, copy=False), mps_dev)
        out_2d_j = jax.device_put(np.array(out_2d_mx, copy=False), mps_dev)
        out_i32_j = jax.device_put(np.array(out_i32_mx, copy=False), mps_dev)
        tendency, convection, clouds_next = _get_conv_post_jit()(
            out_3d_j, out_2d_j, out_i32_j, dyn_diag["clouds"], dt
        )
        new_u, new_v, new_t, new_q = _get_conv_accum_main_jit()(
            acc_u,
            acc_v,
            acc_t,
            acc_q,
            tendency.u_wind,
            tendency.v_wind,
            tendency.temperature,
            tendency.specific_humidity,
        )
        out_diag = {
            **dyn_diag,
            "convection": convection,
            "clouds": clouds_next,
        }
        if not skip_thermo and "thermo_run" in out_diag:
            out_diag["thermo_run"] = _get_conv_thermo_jit()(
                out_diag["thermo_run"], out_3d_j[0:6], dt
            )
        return new_u, new_v, new_t, new_q, acc_tr_mx, out_diag


def _get_conv_prep_jit(**flags: bool):
    key = tuple(flags.values())
    fn = _CONV_PREP_CACHE.get(key)
    if fn is not None:
        return fn

    has_thermo = flags["has_thermo"]
    has_eff_evap = flags["has_eff_evap"]
    has_evap = flags["has_evap"]
    has_qv_tend = flags["has_qv_tend"]
    has_thvsig = flags["has_thvsig"]
    has_omega = flags["has_omega"]
    has_prev = flags["has_prev"]
    has_post = flags["has_post"]
    has_p_thick = flags["has_p_thick"]
    has_p_half = flags["has_p_half"]
    has_qc = flags["has_qc"]
    has_qi = flags["has_qi"]

    @jax.jit
    def _prep(
        t_state,
        q_state,
        u_wind,
        v_wind,
        qc_in,
        qi_in,
        p_full,
        p_thick,
        p_half_in,
        t_thermo,
        q_thermo,
        evap_in,
        qv_tend_in,
        thvsig_in,
        omega_in,
        q_prev_in,
        qtend_prev_in,
        q_post_in,
        post_valid_in,
        fmask,
        dt,
        params,
    ):
        nlev, ncols = t_state.shape
        zeros = jnp.zeros_like(t_state)
        qc = qc_in if has_qc else zeros
        qi = qi_in if has_qi else zeros
        t_env = t_thermo if has_thermo else t_state
        q_env = q_thermo if has_thermo else q_state
        land_frac = fmask.reshape(ncols)
        if has_eff_evap or has_evap:
            moist_sup = jnp.maximum(jnp.asarray(evap_in).reshape(ncols), 0.0)
        else:
            moist_sup = jnp.zeros(ncols, dtype=jnp.float32)

        if has_thvsig:
            thvsig = jnp.broadcast_to(jnp.reshape(thvsig_in, (-1,)), (ncols,))
        else:
            thvsig = jnp.full((ncols,), params.cu_thvsig, dtype=jnp.float32)

        omega = jnp.reshape(omega_in, (nlev, ncols)) if has_omega else zeros

        if has_prev:
            qp = jnp.reshape(q_prev_in, (nlev, ncols))
            qtp = jnp.reshape(qtend_prev_in, (nlev, ncols))
            qte_dyn = jnp.where(
                jnp.any(qp > 0.0),
                (q_state - qp) / dt - qtp,
                0.0,
            )
        else:
            qte_dyn = zeros

        if has_post:
            qap = jnp.reshape(q_post_in, (nlev, ncols))
            qte_dyn = jnp.where(
                jnp.asarray(post_valid_in) > 0.5,
                (q_state - qap) / dt,
                qte_dyn,
            )

        layer_mass = (p_thick / c.grav) if has_p_thick else None
        if has_p_half:
            paph = p_half_in
        else:
            paph = reconstruct_pressure_half(p_full, layer_mass)
        if layer_mass is None:
            layer_mass = jnp.diff(paph, axis=0) / c.grav

        if has_qv_tend:
            pqte = qv_tend_in + qte_dyn
        else:
            pqte = zeros.at[-1].set(moist_sup / layer_mass[-1]) + qte_dyn

        in_3d = jnp.stack(
            [
                jnp.asarray(t_env, jnp.float32),
                jnp.asarray(q_env, jnp.float32),
                jnp.asarray(p_full, jnp.float32),
                jnp.asarray(u_wind, jnp.float32),
                jnp.asarray(v_wind, jnp.float32),
                jnp.asarray(qc, jnp.float32),
                jnp.asarray(qi, jnp.float32),
                jnp.asarray(pqte, jnp.float32),
                jnp.asarray(omega, jnp.float32),
                jnp.asarray(q_state, jnp.float32),
            ],
            axis=0,
        )
        in_col = jnp.stack(
            [
                jnp.asarray(land_frac, jnp.float32),
                jnp.asarray(moist_sup, jnp.float32),
                jnp.asarray(thvsig, jnp.float32),
            ],
            axis=0,
        )
        params_f = convection_metal.pack_params_f(dt, params)
        return in_3d, jnp.asarray(paph, jnp.float32), in_col, params_f

    _CONV_PREP_CACHE[key] = _prep
    return _prep


def _get_conv_post_jit():
    global _CONV_POST_FN  # noqa: PLW0603
    if _CONV_POST_FN is not None:
        return _CONV_POST_FN

    @jax.jit
    def _post(out_3d, out_2d, out_i32, clouds_in, dt):
        dtedt = out_3d[2]
        dqdt = out_3d[3]
        dqc = out_3d[4]
        dqi = out_3d[5]
        tendency = PhysicsTendency(
            u_wind=out_3d[0],
            v_wind=out_3d[1],
            temperature=dtedt,
            specific_humidity=dqdt,
            tracers={"qc": dqc, "qi": dqi},
        )
        convection = ConvectionData(
            mass_flux_up=out_3d[6],
            mass_flux_down=out_3d[7],
            entrain_up=out_3d[8],
            entrain_down=out_3d[9],
            cloud_base=out_i32[1],
            cloud_top=out_i32[2],
            cape=out_2d[8],
            ktype=out_i32[0],
            precip_conv=out_2d[0],
            precip_conv_snow=out_2d[1],
            precip_flux=out_3d[10],
            precip_floor_source=out_2d[2],
            precip_formation=out_3d[11],
            qc_conv=out_3d[12],
            qi_conv=out_3d[13],
            precip_efficiency=out_3d[14],
            precip_evap_fraction=out_3d[15],
            heating_rate=dtedt,
            moistening_rate=dqdt,
            deep_frequency=out_2d[3],
            shallow_frequency=out_2d[4],
            midlevel_frequency=out_2d[5],
            deep_top_pressure=out_2d[6],
            deep_base_pressure=out_2d[7],
        )
        clouds_next = clouds_in.copy(
            qc=jnp.maximum(clouds_in.qc + dqc * dt, 0.0),
            qi=jnp.maximum(clouds_in.qi + dqi * dt, 0.0),
            conv_detrainment_qc=dqc,
            conv_detrainment_qi=dqi,
        )
        return tendency, convection, clouds_next

    _CONV_POST_FN = _post
    return _post


_CONV_DEFER_POST_FN = None
_CONV_ACCUM_MAIN_FN = None


def _get_conv_mlx_defer_post_jit():
    global _CONV_DEFER_POST_FN  # noqa: PLW0603
    if _CONV_DEFER_POST_FN is not None:
        return _CONV_DEFER_POST_FN

    @jax.jit
    def _post_defer(
        live6,
        out_2d,
        out_i32,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        qc_in,
        qi_in,
        dt,
    ):
        dqc = live6[4]
        dqi = live6[5]
        new_u = acc_u + live6[0]
        new_v = acc_v + live6[1]
        new_t = acc_t + live6[2]
        new_q = acc_q + live6[3]
        qc_next = jnp.maximum(qc_in + dqc * dt, 0.0)
        qi_next = jnp.maximum(qi_in + dqi * dt, 0.0)
        tup_2d = tuple(out_2d[k] for k in range(9))
        tup_i32 = tuple(out_i32[k] for k in range(3))
        return (
            new_u,
            new_v,
            new_t,
            new_q,
            qc_next,
            qi_next,
            dqc,
            dqi,
            tup_2d,
            tup_i32,
        )

    _CONV_DEFER_POST_FN = _post_defer
    return _post_defer


def _get_conv_accum_main_jit():
    global _CONV_ACCUM_MAIN_FN  # noqa: PLW0603
    if _CONV_ACCUM_MAIN_FN is not None:
        return _CONV_ACCUM_MAIN_FN

    @jax.jit
    def _acc(au, av, at, aq, du, dv, dt_a, dq):
        return au + du, av + dv, at + dt_a, aq + dq

    _CONV_ACCUM_MAIN_FN = _acc
    return _acc


_CONV_THERMO_FN = None


def _get_conv_thermo_jit():
    global _CONV_THERMO_FN  # noqa: PLW0603
    if _CONV_THERMO_FN is not None:
        return _CONV_THERMO_FN

    @jax.jit
    def _adv(tr, live6, dt):
        return advance_thermo_run(
            {"thermo_run": tr},
            dt,
            d_temperature=live6[2],
            d_specific_humidity=live6[3],
            d_qc=live6[4],
            d_qi=live6[5],
        )["thermo_run"]

    _CONV_THERMO_FN = _adv
    return _adv
