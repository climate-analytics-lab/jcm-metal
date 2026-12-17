"""Metal mirror of ``ConvectiveTracerTransport``, alone and fused with vertical diffusion."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.convection import record as convection_record
from jcm_metal.kernels import conv_tracer_metal
from jcm_metal.loop.staged import (
    accum_tracer_dq_mlx,
    gather_working_tracers_mlx,
    get_col_diag_mlx,
    jax_to_mx,
)
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx


@functools.lru_cache(maxsize=None)
def _raw_conv_pack(has_csr: bool, with_vdiff: bool):
    """Return a jitted function stacking the convection fields the kernels read.

    The result is ``(env, raw_conv)``: ``env`` is ``[kh, air_density,
    layer_thickness]`` with ``kh``, or ``[air_density, layer_thickness]``
    without; ``raw_conv`` is mass flux up, entrainment up, mass flux down and
    entrainment down, then (with scavenging) precipitation efficiency, in-plume
    condensate and evaporated fraction.
    """
    @jax.jit
    def pack(mfu, entrain_up, mfd, entrain_down, peff, qc_conv, qi_conv,
             evap_fraction, air_density, layer_thickness, kh):
        fields = [mfu, entrain_up, mfd, entrain_down]
        if has_csr:
            fields.extend([peff, qc_conv + qi_conv, evap_fraction])
        env = ([kh, air_density, layer_thickness] if with_vdiff
               else [air_density, layer_thickness])
        return jnp.stack(env, axis=0), jnp.stack(fields, axis=0)

    return pack


@functools.lru_cache(maxsize=None)
def _scavenged_flux(names: tuple[str, ...]):
    """Return a jitted function naming the rows of the scavenged surface flux."""
    @jax.jit
    def name_them(rows):
        return {name: rows[i] for i, name in enumerate(names)}

    return name_them


def _float(x) -> float:
    return float(np.asarray(x))


@register
class ConvectiveTracerTransportMirror(TermMirror):
    """Convective tracer transport on the GPU: ledger, plume, downdraft, subsidence.

    ``__call__`` runs the transport; ``run_fused`` runs it with the
    ``TracerVerticalDiffusion`` mirror before it in one pair of kernels. The
    convection fields come from the previous step's raw kernel output when a
    kernel left it on the GPU, and from the JAX diagnostics otherwise.
    """

    reference = "jcm.physics.convection.tracer_transport:ConvectiveTracerTransport"

    def __init__(self, term):
        super().__init__(term)
        self._params_cache = None
        # The tracers that publish a scavenged surface flux, those with a
        # positive in-condensate fraction, and their rows in the kernel's
        # result. By name, which is the order the run loop finds them in.
        csr = term._csr_conv
        scavenged = {} if csr is None else {
            nm: k for k, nm in enumerate(term._tracer_names) if csr[k] > 0.0}
        self._scav_names = tuple(sorted(scavenged))
        self._scav_rows = [scavenged[nm] for nm in self._scav_names]

    def can_fuse(self, vdiff_term, mirrors) -> bool:
        """Return whether ``vdiff_term``, run just before this, may share kernels with it.

        That needs the vertical diffusion to be a mirrored
        ``TracerVerticalDiffusion`` over the same tracers.
        """
        other = mirrors.get(vdiff_term)
        return (other is not None and other.name == "TracerVerticalDiffusion"
                and vdiff_term._tracer_names == self.term._tracer_names)

    def _scalars(self, vd_params=None):
        """Return ``(diffusion_scale, transport_scale, w_mx)``, cached by parameter identity.

        ``w_mx`` is the per-tracer in-condensate fraction the plume uses,
        ``csr_conv * conv_scav_scale`` clipped to ``[0, 1]``.
        """
        params = self.term.params.get_value()
        has_csr = self.term._csr_conv is not None
        refs = (None if vd_params is None else vd_params.diffusion_scale,
                params.transport_scale,
                params.csr_conv if has_csr else None,
                params.conv_scav_scale if has_csr else None)
        cached = self._params_cache
        if cached is not None and all(a is b for a, b in zip(cached[0], refs)):
            return cached[1:]
        if has_csr:
            w = np.clip(np.asarray(params.csr_conv, dtype=np.float32)
                        * _float(params.conv_scav_scale), 0.0, 1.0)
        else:
            w = np.zeros((len(self.term._tracer_names),), dtype=np.float32)
        w_mx = mx.array(w)
        mx.eval(w_mx)
        diff_scale = None if vd_params is None else _float(vd_params.diffusion_scale)
        self._params_cache = (refs, diff_scale, _float(params.transport_scale), w_mx)
        return self._params_cache[1:]

    def _check(self, conv, tr_idx_map, nlev):
        """Raise unless the kernels can run on this model."""
        if nlev > conv_tracer_metal.MAX_NLEV:
            raise ValueError(
                f"the convective tracer kernel holds at most "
                f"{conv_tracer_metal.MAX_NLEV} levels, not {nlev}")
        missing = [nm for nm in self.term._tracer_names if nm not in tr_idx_map]
        if missing:
            raise ValueError(
                f"convective tracer transport lists tracers the model does not "
                f"carry: {', '.join(missing)}")
        fields = ("mass_flux_up", "entrain_up", "mass_flux_down", "entrain_down")
        if self.term._csr_conv is not None:
            fields += ("precip_efficiency", "qc_conv", "qi_conv",
                       "precip_evap_fraction")
        convection_record.require_fields(
            conv, fields, consumer="Convective tracer transport")

    def _publish_scavenging(self, acc_u, acc_v, acc_t, acc_q, acc_tr_mx, scav_mx,
                            dyn_diag, mlx_ctx, mps_dev):
        """Hand the scavenged surface flux on: pending on the GPU, or as JAX arrays."""
        scav_mx = mx.take(scav_mx, mx.array(self._scav_rows, dtype=mx.int32), axis=0)
        mlx_ctx["conv_scav_pack_mx"] = (self._scav_names, scav_mx)
        accum = mlx_ctx.get("mlx_out3d_accum")
        if accum is not None:
            prev = accum.get("conv_scav_1d")
            accum["conv_scav_1d"] = scav_mx if prev is None else prev + scav_mx
            if not mlx_ctx.get("materialize_final_carry", False):
                stand_in = mlx_ctx["mlx_out3d_placeholders"]["cld_1d"]
                return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                        {**dyn_diag, "_conv_scav_flux": {
                            nm: stand_in for nm in self._scav_names}})
        mx.eval(acc_tr_mx, scav_mx)
        scav_flux = jax.device_put(np.array(scav_mx, copy=False), mps_dev)
        scav = _scavenged_flux(self._scav_names)(scav_flux)
        return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                {**dyn_diag, "_conv_scav_flux": scav})

    def _without_convection(self, acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag,
                            ncols):
        """Return the step with nothing convected, as jcm's term does without ``convection``.

        The scavenged-flux entry is still published, empty, so the diagnostics
        keep the same keys from step to step.
        """
        if self.term._csr_conv is not None:
            zeros = jnp.zeros((ncols,), dtype=jnp.float32)
            dyn_diag = {**dyn_diag, "_conv_scav_flux": {
                nm: zeros for nm in self._scav_names}}
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        conv = dyn_diag.get("convection")
        nlev, ncols = vec_state.temperature.shape
        if conv is None:
            return self._without_convection(
                acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag, ncols)
        self._check(conv, tr_idx_map, nlev)

        has_csr = self.term._csr_conv is not None
        idx_tuple = tuple(tr_idx_map[nm] for nm in self.term._tracer_names)
        dt_f = float(dt_seconds)
        _, tscale_f, w_mx = self._scalars()

        prev_conv_mx = mlx_ctx.get("prev_conv_raw_mx")
        if prev_conv_mx is not None:
            raw_conv_mx = prev_conv_mx
            rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
            dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")
        else:
            env, raw_conv = _raw_conv_pack(has_csr, False)(
                conv.mass_flux_up, conv.entrain_up, conv.mass_flux_down,
                conv.entrain_down,
                conv.precip_efficiency if has_csr else None,
                conv.qc_conv if has_csr else None,
                conv.qi_conv if has_csr else None,
                conv.precip_evap_fraction if has_csr else None,
                dyn_diag["air_density"], dyn_diag["layer_thickness"], None)
            env_mx = jax_to_mx(env)
            raw_conv_mx = jax_to_mx(raw_conv)
            rho_mx, dz_mx = env_mx[0], env_mx[1]
        ledger_mx, dm_mx, cloudy_mx, col_act_mx = (
            conv_tracer_metal.build_conv_ledger_mlx(
                raw_conv_mx, rho_mx, dz_mx, dt_f=dt_f, tscale_f=tscale_f,
                has_csr=has_csr))
        q_mx = gather_working_tracers_mlx(
            state_tr_mx, acc_tr_mx, idx_tuple, dt_f, floor_zero=False)
        dq_mx, scav_mx = conv_tracer_metal.run_conv_tracer_from_mx(
            q_mx, ledger_mx, dm_mx, cloudy_mx, col_act_mx, w_mx,
            has_evap=has_csr)
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, idx_tuple)
        stale_in_jax.update(idx_tuple)
        if has_csr:
            return self._publish_scavenging(
                acc_u, acc_v, acc_t, acc_q, acc_tr_mx, scav_mx, dyn_diag,
                mlx_ctx, mps_dev)
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag

    def run_fused(self, *, vdiff_term, vec_state, state_tr_mx, acc_u, acc_v,
                  acc_t, acc_q, acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map,
                  dyn_diag, dt_seconds, forcing, terrain, mps_dev):
        """Run ``vdiff_term``'s diffusion and this transport in shared kernels."""
        vd = dyn_diag.get("vertical_diffusion")
        conv = dyn_diag.get("convection")
        keywords = dict(
            vec_state=vec_state, state_tr_mx=state_tr_mx, acc_u=acc_u,
            acc_v=acc_v, acc_t=acc_t, acc_q=acc_q, acc_tr_mx=acc_tr_mx,
            stale_in_jax=stale_in_jax, mlx_ctx=mlx_ctx, tr_idx_map=tr_idx_map,
            dyn_diag=dyn_diag, dt_seconds=dt_seconds, forcing=forcing,
            terrain=terrain, mps_dev=mps_dev)
        if vd is None or conv is None:
            # Without both fields there is nothing to share: each term does
            # what it does when its own input is missing.
            first = mlx_ctx["mirrors"].get(vdiff_term)(**keywords)
            (keywords["acc_u"], keywords["acc_v"], keywords["acc_t"],
             keywords["acc_q"], keywords["acc_tr_mx"],
             keywords["dyn_diag"]) = first
            return self(**keywords)

        nlev, _ = vec_state.temperature.shape
        self._check(conv, tr_idx_map, nlev)
        has_csr = self.term._csr_conv is not None
        idx_tuple = tuple(tr_idx_map[nm] for nm in self.term._tracer_names)
        dt_f = float(dt_seconds)
        diff_scale, tscale_f, w_mx = self._scalars(
            vdiff_term.params.get_value())

        prev_conv_mx = mlx_ctx.get("prev_conv_raw_mx")
        prev_kh_mx = mlx_ctx.get("prev_kh_mx")
        if prev_conv_mx is not None and prev_kh_mx is not None:
            rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
            dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")
            kh_mx = prev_kh_mx
            raw_conv_mx = prev_conv_mx
        else:
            env, raw_conv = _raw_conv_pack(has_csr, True)(
                conv.mass_flux_up, conv.entrain_up, conv.mass_flux_down,
                conv.entrain_down,
                conv.precip_efficiency if has_csr else None,
                conv.qc_conv if has_csr else None,
                conv.qi_conv if has_csr else None,
                conv.precip_evap_fraction if has_csr else None,
                dyn_diag["air_density"], dyn_diag["layer_thickness"], vd.kh)
            env_mx = jax_to_mx(env)
            raw_conv_mx = jax_to_mx(raw_conv)
            kh_mx, rho_mx, dz_mx = env_mx[0], env_mx[1], env_mx[2]

        mlx_ctx["air_density_mx"] = rho_mx
        mlx_ctx["dz_mx"] = dz_mx
        col_cache = mlx_ctx.setdefault("_col_diag_mx", {})
        col_cache["air_density"] = (dyn_diag["air_density"], rho_mx)
        col_cache["layer_thickness"] = (dyn_diag["layer_thickness"], dz_mx)

        acc_tr_mx, scav_mx = conv_tracer_metal.run_vdiff_and_conv_fused_mlx(
            state_tr_mx=state_tr_mx, acc_tr_mx=acc_tr_mx, idx_tuple=idx_tuple,
            kh_mx=kh_mx, rho_mx=rho_mx, dz_mx=dz_mx, raw_conv_mx=raw_conv_mx,
            w_mx=w_mx, dt_f=dt_f, diff_scale=diff_scale, tscale_f=tscale_f,
            has_csr=has_csr)
        stale_in_jax.update(idx_tuple)
        if has_csr:
            return self._publish_scavenging(
                acc_u, acc_v, acc_t, acc_q, acc_tr_mx, scav_mx, dyn_diag,
                mlx_ctx, mps_dev)
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
