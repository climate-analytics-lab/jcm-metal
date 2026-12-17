"""Metal mirror of ``WetScavenging`` (HAM's in-cloud and below-cloud scavenging).

Per-mode scavenging rates and the re-evaporation sweeps over the interstitial
tracers run in two fused passes on the GPU, over the M7 kernel's wet radius,
the activation's per-mode fractions and the cloud kernel's per-cell output. The
cell environment is built in one of three ways, by what the other kernels left
on the GPU:

* directly from the cloud and convection kernels' stacked outputs;
* from the cloud kernel's output plus a small jitted JAX preparation of the
  convective fields;
* entirely from the JAX diagnostics, when the cloud scheme runs as jcm's code.

The kernel scavenges the configurations that use HAM's activation of the
stratiform clouds (``scheme="ham"`` with ARG activation, or the other schemes
with ``stratiform_nucleation="ham"``), for the seven-mode M7 population.

The key table is in :mod:`jcm_metal.kernels.m7`.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics.aerosol.jam.wetdep.ham_below_cloud import cmedr2mmedr
from jcm.physics.aerosol.jam.wetdep.impaction import table_log_coefficients
from jcm.physics.aerosol.jam.wetdep.wetdep_term import (
    _NUMBER_FLOOR,
    conv_in_cloud_rate,
    conv_precip_cover,
    phase_split,
)
from jcm.physics.convection import record as convection_record
from jcm_metal.kernels import wetdep_metal
from jcm_metal.kernels.emissions_metal import _get_unpack_1d_jit
from jcm_metal.kernels.m7 import unsupported_population
from jcm_metal.loop.staged import (
    accum_tracer_dq_mlx,
    gather_working_tracers_mlx,
    get_col_diag_mlx,
    jax_to_mx,
)
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx, to_jax

#: The fused kernels hold one column per thread, in registers.
MAX_LEVELS = 128

_SCHEME_IDS = {"jcm": 0, "ham_below_cloud": 1, "ham": 2}
_IMPACTION_IDS = {"none": 0, "ham": 1, "ham_r7492": 2}


def _scalar(x: Any) -> float:
    return float(np.asarray(x))


def _accumulate_wet_flux(wet_diag, dep_flux, species_indices, in_plume, conv_scav):
    """Return ``wet_diag`` with the column deposition fluxes added per species."""
    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        _species_of,
    )

    horiz = dep_flux.shape[1:]
    out_wet = dict(wet_diag)
    for sp in DEPOSITED_SPECIES:
        wkey = f"wet_{sp}"
        prev = out_wet.get(wkey)
        if prev is None:
            prev = jnp.zeros(horiz, dtype=dep_flux.dtype)
        idxs = species_indices[sp]
        if idxs:
            contrib = dep_flux[idxs[0]]
            for k_i in idxs[1:]:
                contrib = contrib + dep_flux[k_i]
            out_wet[wkey] = prev + contrib
        else:
            out_wet[wkey] = prev
    if in_plume and conv_scav:
        for nm, flx in conv_scav.items():
            species = _species_of(nm)
            if species in DEPOSITED_SPECIES:
                wkey = f"wet_{species}"
                out_wet[wkey] = out_wet[wkey] + flx
    return out_wet


@register
class WetScavengingMirror(TermMirror):
    """Scavenging, re-evaporation and column deposition, one thread per column."""

    reference = ("jcm.physics.aerosol.jam.wetdep.wetdep_term:WetScavenging")
    needs = ("M7JaxMicrophysics", "HamActivation")

    def __init__(self, term):
        super().__init__(term)
        spec = term._spec
        names: list[str] = []
        slots: list[int] = []
        roles: list[int] = []
        next_slot = 0
        for mode in spec.modes:
            num_slot = next_slot
            next_slot += 1
            names.append(number_name(mode.short))
            slots.append(num_slot)
            mass_slot = -1
            if mode.species:
                mass_slot = next_slot
                next_slot += 1
                for sp in mode.species:
                    names.append(mass_name(sp, mode.short))
                    slots.append(mass_slot)
            role = {"cs": 3, "as": 2, "ks": 1}.get(mode.short, 0)
            roles.extend((role, num_slot, mass_slot))
        self._names = tuple(names)
        self._tracer_slots = tuple(slots)
        self._mode_roles = tuple(roles)
        self._n_slots = next_slot
        first = {nm: i for i, nm in enumerate(names)}
        self._ks_as_cs_idx = tuple(
            first.get(number_name(short), -1) for short in ("ks", "as", "cs"))

        self._dgnum = tuple(float(m.dgnum) for m in spec.modes)
        self._cmedr = tuple(float(cmedr2mmedr(m.geom_std_dev)) for m in spec.modes)
        self._lnsig = tuple(float(math.log(m.geom_std_dev)) for m in spec.modes)
        self._can_act = tuple(1.0 if m.can_activate else 0.0 for m in spec.modes)
        self._has_species = tuple(1.0 if m.species else 0.0 for m in spec.modes)
        self._reads_strat_ratios = (term._stratiform_nucleation == "ham"
                                    and term.scheme != "ham")

        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES,
            _species_of,
        )
        species_indices = {
            sp: tuple(k for k, nm in enumerate(names) if _species_of(nm) == sp)
            for sp in DEPOSITED_SPECIES}
        in_plume = bool(term._in_plume_convective)

        @jax.jit
        def _flux_post(dep_flux, wet_diag, conv_scav):
            return _accumulate_wet_flux(
                wet_diag, dep_flux, species_indices, in_plume, conv_scav)

        self._flux_post = _flux_post
        self._params_jit = jax.jit(self._static_arrays)
        self._env_jits: dict[tuple, Any] = {}
        self._params_cache: tuple | None = None

    @classmethod
    def unsupported(cls, term):
        if term._spec.cloud_borne:
            return "its population carries an explicit cloud-borne phase"
        reason = unsupported_population(term._spec)
        if reason is not None:
            return reason
        if term.scheme != "ham" and term._stratiform_nucleation != "ham":
            return ("the kernel scavenges with HAM's activation of the "
                    "stratiform clouds, which this scheme does not use")
        if term.scheme == "ham" and term._nucleation_activation != "ham_arg":
            return ("the kernel takes the activated droplet number from HAM's "
                    "ARG activation")
        return None

    def meta_flags(self, has_jam_act: bool) -> tuple[int, ...]:
        """Return the integer switches the kernels read."""
        term = self.term
        return (
            _SCHEME_IDS[term.scheme],
            1 if term._below_cloud_lookup == "ham_r7492" else 0,
            _IMPACTION_IDS[term._incloud_impaction],
            0 if term._stratiform_nucleation == "ham" else 1,
            1 if has_jam_act else 0,
            *self._ks_as_cs_idx,
        )

    def _static_arrays(self, params, dt):
        """Return the impaction table logs, scalar parameters and per-mode constants."""
        term = self.term
        n_modes = len(term._spec.modes)
        ln_rows = []
        for idx_m in range(n_modes):
            ln_n, ln_v = table_log_coefficients(
                term._impaction_tables[idx_m], params.mu_water_air,
                params.impact_scale)
            ln_rows.append(jnp.stack([ln_n, ln_v], axis=0))
        ln_table = jnp.stack(ln_rows, axis=0).astype(jnp.float32)
        params_f = jnp.stack([
            jnp.asarray(dt, dtype=jnp.float32),
            jnp.asarray(params.incloud_scale, dtype=jnp.float32),
            jnp.asarray(params.sol_factb, dtype=jnp.float32),
            jnp.asarray(c.tmelt, dtype=jnp.float32),
            jnp.asarray(c.tmelt - 35.0, dtype=jnp.float32),
            jnp.float32(0.0),
        ], axis=0)
        meta_rows = []
        for idx_m in range(n_modes):
            if self._reads_strat_ratios:
                cw = jnp.asarray(params.csr_strat_wat[idx_m], dtype=jnp.float32)
                cm = jnp.asarray(params.csr_strat_mix[idx_m], dtype=jnp.float32)
                ci = jnp.asarray(params.csr_strat_ice[idx_m], dtype=jnp.float32)
            else:
                cw = cm = ci = jnp.float32(0.0)
            meta_rows.append(jnp.stack([
                jnp.float32(self._dgnum[idx_m]),
                jnp.float32(self._cmedr[idx_m]),
                jnp.float32(self._lnsig[idx_m]),
                jnp.float32(self._can_act[idx_m]),
                jnp.float32(self._has_species[idx_m]),
                cw, cm, ci,
            ], axis=0))
        return ln_table, params_f, jnp.concatenate(meta_rows, axis=0)

    def _convective_fields(self, params, conv, air_density, dz, dm, zeros,
                           with_rate):
        """Return the convective evaporation, flux, cover and in-cloud rate."""
        if conv is None:
            return zeros, zeros, zeros, zeros
        conv_evap = jnp.clip(conv.precip_evap_fraction, 0.0, 1.0)
        cover = conv_precip_cover(conv.mass_flux_up, conv.ktype, dm,
                                  air_density, params.conv_updraft_velocity)
        rate = (conv_in_cloud_rate(
            conv.precip_formation, conv.qc_conv + conv.qi_conv, air_density,
            dz, params) if with_rate else zeros)
        return conv_evap, conv.precip_flux, cover, rate

    def _compact_env_jit(self, has_conv):
        """Return the jitted preparation of the convective fields for the compact env."""
        key = ("compact", has_conv)
        fn = self._env_jits.get(key)
        if fn is None:
            in_plume = bool(self.term._in_plume_convective)

            @jax.jit
            def _prep(params, temperature, air_density, dz, dt, clouds, conv):
                zeros = jnp.zeros_like(temperature)
                dm = air_density * dz
                conv_evap, conv_flux, cover, rate = self._convective_fields(
                    params, conv if has_conv else None, air_density, dz, dm,
                    zeros, with_rate=not in_plume)
                env = [temperature, dz, clouds.qc, clouds.qi, conv_evap,
                       conv_flux, cover]
                if has_conv and not in_plume:
                    env.append(rate)
                jax_env = jnp.stack(
                    [jnp.asarray(x, jnp.float32) for x in env], axis=0)
                return (jax_env, *self._params_jit(params, dt))

            fn = self._env_jits[key] = _prep
        return fn

    def _full_env_jit(self, has_conv):
        """Return the jitted cell environment built from the JAX diagnostics."""
        key = ("full", has_conv)
        fn = self._env_jits.get(key)
        if fn is None:
            term = self.term
            scheme = term.scheme
            ham_stratiform = scheme in ("ham_below_cloud", "ham")
            imp_on = _IMPACTION_IDS[term._incloud_impaction] != 0
            in_plume = bool(term._in_plume_convective)

            @jax.jit
            def _prep(params, temperature, q_cloud_j, air_density, dz, dt,
                      clouds, conv, pfrain_in, pfsnow_in, precip_cover_in,
                      activated_cdnc_in, reffl_in, reffi_in):
                zeros = jnp.zeros_like(temperature)
                dm = air_density * dz
                p_form_dm = jnp.maximum(clouds.precip_formation_rate, 0.0) * dm
                p_evap_dm = jnp.maximum(clouds.precip_evaporation_rate, 0.0) * dm
                conv_evap, conv_flux, cover, rate_conv_ic = (
                    self._convective_fields(
                        params, conv if has_conv else None, air_density, dz, dm,
                        zeros, with_rate=not in_plume))
                f_wat, f_ice, pice = phase_split(clouds, dt)
                cf_proc = jnp.clip(clouds.process_cloud_fraction, 0.0, 1.0)
                icnc = jnp.maximum(q_cloud_j[0] - _NUMBER_FLOOR, 0.0)
                pfrain = pfrain_in if ham_stratiform else zeros
                pfsnow = pfsnow_in if ham_stratiform else zeros
                precip_cover = (jnp.clip(precip_cover_in, 0.0, 1.0)
                                if ham_stratiform else zeros)
                reffl = reffl_in if imp_on else zeros
                reffi = reffi_in if imp_on else zeros
                if scheme == "ham":
                    cf_tot = clouds.cloud_fraction
                    cdnc_incloud = jnp.maximum(q_cloud_j[1], 0.0) * cf_tot
                    nuc_na = activated_cdnc_in
                else:
                    cf_tot = cdnc_incloud = nuc_na = zeros
                cell_env = jnp.stack([
                    dm, p_form_dm, conv_evap, p_evap_dm, conv_flux, cover,
                    rate_conv_ic, f_wat, f_ice, pice, cf_proc, pfrain, pfsnow,
                    precip_cover, reffl, reffi, icnc, temperature, air_density,
                    cdnc_incloud, nuc_na, cf_tot, zeros,
                ], axis=0)
                return (cell_env, *self._params_jit(params, dt))

            fn = self._env_jits[key] = _prep
        return fn

    def _static_mx(self, params, dt_f, meta_flags):
        """Return the tables and scalars as MLX, rebuilt only when ``params`` changes."""
        refs = (*jax.tree_util.tree_leaves(params), c.physical_constants)
        cached = self._params_cache
        if (cached is not None and cached[0] == (dt_f, meta_flags)
                and len(cached[1]) == len(refs)
                and all(a is b for a, b in zip(cached[1], refs))):
            return cached[2]
        ln_j, pf_j, mm_j = self._params_jit(
            params, jnp.asarray(dt_f, dtype=jnp.float32))
        ln_table = mx.array(np.asarray(ln_j, dtype=np.float32))
        params_f = mx.array(np.asarray(pf_j, dtype=np.float32))
        mode_meta_f = mx.array(np.asarray(mm_j, dtype=np.float32))
        mx.eval(ln_table, params_f, mode_meta_f)
        value = (ln_table, params_f, mode_meta_f,
                 _scalar(params.conv_updraft_velocity),
                 _scalar(params.conv_scav_ratio))
        self._params_cache = ((dt_f, meta_flags), refs, value)
        return value

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        term = self.term
        scheme = term.scheme
        nlev = int(vec_state.temperature.shape[0])
        if nlev > MAX_LEVELS:
            raise ValueError(
                f"the wet-deposition kernel is written for at most {MAX_LEVELS} "
                f"levels, not {nlev}.")
        missing = [nm for nm in (*self._names, "qni") if nm not in tr_idx_map]
        if scheme == "ham" and "qnc" not in tr_idx_map:
            missing.append("qnc")
        if missing:
            raise RuntimeError(
                f"WetScavenging needs the tracers {missing}, which the model "
                "does not carry.")
        jam_mx = mlx_ctx["jam_mx"]
        jam_act_frac_mx = mlx_ctx["jam_act_frac_mx"]
        if term._incloud_impaction != "none" and (
                "reffl" not in dyn_diag or "reffi" not in dyn_diag):
            raise RuntimeError(
                "WetScavenging with in-cloud impaction needs the cloud "
                "effective radii (reffl, reffi), which the cloud scheme did "
                "not publish.")

        has_conv = dyn_diag.get("convection") is not None
        has_jam_act = dyn_diag.get("_jam_activation") is not None
        params = term.params.get_value()
        if has_conv:
            convection_record.require_fields(
                dyn_diag["convection"],
                ("precip_evap_fraction", "precip_flux", "mass_flux_up",
                 "ktype", "qc_conv", "qi_conv")
                + (() if term._in_plume_convective else ("precip_formation",)),
                consumer="JAM wet deposition (convective scavenging)")

        dt_f = float(dt_seconds)
        mps_idx = tuple(tr_idx_map[nm] for nm in self._names)
        meta_flags = self.meta_flags(has_jam_act)
        scheme_id = meta_flags[0]
        imp_mode = meta_flags[2]
        in_plume = bool(term._in_plume_convective)
        has_rate_conv_ic = bool(has_conv and not in_plume)

        cld_out3d_mx = mlx_ctx.get("cld_out3d_mx")
        rho_mx = mlx_ctx.get("air_density_mx")
        conv_out3d_mx = mlx_ctx.get("conv_out3d_mx")
        conv_ktype_mx = mlx_ctx.get("conv_ktype_mx")
        cdncact_mx = mlx_ctx.get("cdncact_mx")
        can_mlx_env = (
            cld_out3d_mx is not None
            and (scheme not in ("ham_below_cloud", "ham")
                 or int(cld_out3d_mx.shape[0]) >= 23)
            and (scheme != "ham" or cdncact_mx is not None))
        can_direct_env = can_mlx_env and (
            not has_conv
            or (conv_out3d_mx is not None and conv_ktype_mx is not None))
        if (has_conv and not can_direct_env and conv_out3d_mx is not None
                and mlx_ctx.get("mlx_out3d_accum") is not None
                and not mlx_ctx.get("conv_jax_readers")
                and not mlx_ctx.get("materialize_final_carry", False)):
            raise RuntimeError(
                "WetScavenging reads the convection diagnostic as JAX arrays, "
                "but the convection kernel left it on the GPU: the cloud "
                "kernel's output it would read it with is absent.")

        r_wet_mx = jam_mx[1]
        if scheme == "ham":
            nuc_rad_mx = jam_mx[0]
            nuc_frac_mx = jam_act_frac_mx[0]
        else:
            nuc_rad_mx = mx.zeros((1,), dtype=mx.float32)
            nuc_frac_mx = mx.zeros((1,), dtype=mx.float32)
        alt_nuc_mx = mx.zeros((1,), dtype=mx.float32)
        ks_as_cs_tr_idx = tuple(
            mps_idx[q_i] if q_i >= 0 else -1 for q_i in self._ks_as_cs_idx)

        if can_direct_env:
            if rho_mx is None:
                rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
                mlx_ctx["air_density_mx"] = rho_mx
            dz_mx = mlx_ctx.get("dz_mx")
            if dz_mx is None:
                dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")
                mlx_ctx["dz_mx"] = dz_mx
            tp_mx = mlx_ctx.get("tp_mx")
            temp_mx = (tp_mx[0] if tp_mx is not None
                       else jax_to_mx(vec_state.temperature))
            clouds = dyn_diag["clouds"]
            qc_qi_mx = mx.stack(
                [jax_to_mx(clouds.qc), jax_to_mx(clouds.qi)], axis=0)
            (ln_table, params_f, mode_meta_f, updraft_vel_f,
             conv_scav_ratio_f) = self._static_mx(params, dt_f, meta_flags)
            cell_env = wetdep_metal.build_wetdep_cell_env_direct_mlx(
                tp_mx=temp_mx,
                dz_mx=dz_mx,
                rho_mx=rho_mx,
                qc_qi_mx=qc_qi_mx,
                cld_out3d_mx=cld_out3d_mx,
                state_tr_mx=state_tr_mx,
                acc_tr_mx=acc_tr_mx,
                qni_idx=tr_idx_map["qni"],
                qnc_idx=tr_idx_map.get("qnc", 0),
                cdncact_mx=cdncact_mx,
                conv_out3d_mx=conv_out3d_mx,
                conv_ktype_mx=conv_ktype_mx,
                dt_f=dt_f,
                updraft_vel_f=updraft_vel_f,
                conv_scav_ratio_f=conv_scav_ratio_f,
                scheme_id=scheme_id,
                imp_mode=imp_mode,
                has_conv=has_conv,
                has_rate_conv_ic=has_rate_conv_ic,
            )
            mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
            can_defer_wet = (bool(mlx_ctx.get("flux_reset_done", False))
                             and mlx_out3d_accum is not None)
            acc_tr_mx, dep_flux_res = wetdep_metal.run_wetdep_two_pass_mlx(
                state_tr_mx=state_tr_mx,
                acc_tr_mx=acc_tr_mx,
                mps_idx=mps_idx,
                ks_as_cs_tr_idx=ks_as_cs_tr_idx,
                cell_env_mx=cell_env,
                r_wet_mx=r_wet_mx,
                nuc_rad_mx=nuc_rad_mx,
                nuc_frac_mx=nuc_frac_mx,
                alt_nuc_mx=alt_nuc_mx,
                ln_table=ln_table,
                params_f=params_f,
                mode_meta_f=mode_meta_f,
                mode_roles_i=self._mode_roles,
                slot_idx=self._tracer_slots,
                meta_flags=meta_flags,
                n_modes=len(term._spec.modes),
                n_slots=self._n_slots,
                mps_dev=mps_dev,
                return_mx_flux=can_defer_wet,
            )
            stale_in_jax.update(mps_idx)
            if can_defer_wet:
                return self._deferred_flux(
                    acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dep_flux_res,
                    state_tr_mx, mlx_ctx, mlx_out3d_accum, dyn_diag, mps_dev)
            wet_updates = self._flux_post(
                dep_flux_res,
                {k: dyn_diag[k] for k in dyn_diag if k.startswith("wet_")},
                self._scavenged_in_plumes(mlx_ctx, dyn_diag))
            return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                    {**dyn_diag, **wet_updates})

        cloud_num_idx = ((tr_idx_map["qni"], tr_idx_map["qnc"])
                         if scheme == "ham" else (tr_idx_map["qni"],))
        q_mx = gather_working_tracers_mlx(
            state_tr_mx, acc_tr_mx, mps_idx, dt_f, floor_zero=True)
        q_cloud_mx = gather_working_tracers_mlx(
            state_tr_mx, acc_tr_mx, cloud_num_idx, dt_f, floor_zero=False)
        dt_j = jnp.asarray(dt_f, dtype=jnp.float32)
        if can_mlx_env:
            if rho_mx is None:
                rho_mx = jax_to_mx(dyn_diag["air_density"])
                mlx_ctx["air_density_mx"] = rho_mx
            jax_env, ln_table, params_f, mode_meta_f = (
                self._compact_env_jit(has_conv)(
                    params, vec_state.temperature, dyn_diag["air_density"],
                    dyn_diag["layer_thickness"], dt_j, dyn_diag["clouds"],
                    dyn_diag.get("convection")))
            cell_env = wetdep_metal.build_wetdep_cell_env_mlx(
                jax_env_j=jax_env,
                cld_out3d_mx=cld_out3d_mx,
                q_cloud_mx=q_cloud_mx,
                rho_mx=rho_mx,
                cdncact_mx=cdncact_mx,
                dt_f=dt_f,
                scheme_id=scheme_id,
                imp_mode=imp_mode,
                has_rate_conv_ic=1 if has_rate_conv_ic else 0,
            )
        else:
            absent = [k for k in (("pfrain", "pfsnow", "precip_cover")
                                  if scheme in ("ham_below_cloud", "ham") else ())
                      if dyn_diag.get(k) is None]
            if absent:
                raise RuntimeError(
                    f"WetScavenging needs the cloud diagnostics {absent}, which "
                    "the cloud scheme did not publish.")
            nuc_na = None
            if scheme == "ham":
                if cdncact_mx is None:
                    raise RuntimeError(
                        "WetScavenging needs the activated droplet number, "
                        "which the activation kernel did not leave on the GPU.")
                mx.eval(cdncact_mx)
                nuc_na = jax.device_put(
                    np.array(cdncact_mx, copy=False), mps_dev)
            mx.eval(q_mx, q_cloud_mx)
            q_cloud_j = jax.device_put(np.array(q_cloud_mx, copy=False), mps_dev)
            cell_env, ln_table, params_f, mode_meta_f = (
                self._full_env_jit(has_conv)(
                    params, vec_state.temperature, q_cloud_j,
                    dyn_diag["air_density"], dyn_diag["layer_thickness"], dt_j,
                    dyn_diag["clouds"], dyn_diag.get("convection"),
                    dyn_diag.get("pfrain"), dyn_diag.get("pfsnow"),
                    dyn_diag.get("precip_cover"), nuc_na,
                    dyn_diag.get("reffl"), dyn_diag.get("reffi")))

        dq_mx, dep_flux = wetdep_metal.run_wetdep_full_metal(
            q_stack=q_mx,
            cell_env=cell_env,
            r_wet=r_wet_mx,
            nuc_rad=nuc_rad_mx,
            nuc_frac=nuc_frac_mx,
            alt_nuc=alt_nuc_mx,
            ln_table=ln_table,
            params_f=params_f,
            mode_meta_f=mode_meta_f,
            mode_roles_i=self._mode_roles,
            slot_idx=self._tracer_slots,
            meta_flags=meta_flags,
            n_modes=len(term._spec.modes),
            n_slots=self._n_slots,
            return_mx=True,
        )
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, mps_idx)
        stale_in_jax.update(mps_idx)
        mx.eval(acc_tr_mx)
        wet_updates = self._flux_post(
            dep_flux,
            {k: dyn_diag[k] for k in dyn_diag if k.startswith("wet_")},
            self._scavenged_in_plumes(mlx_ctx, dyn_diag))
        return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                {**dyn_diag, **wet_updates})

    @staticmethod
    def _scavenged_in_plumes(mlx_ctx, dyn_diag):
        """Return each tracer's surface flux from convective plumes, in JAX.

        From the convective transport kernel if it ran: it may have left only a
        stand-in in the diagnostics.
        """
        pack = mlx_ctx.get("conv_scav_pack_mx")
        if pack is None:
            return dyn_diag.get("_conv_scav_flux") or {}
        names, rows = pack
        return {name: to_jax(rows[i]) for i, name in enumerate(names)}

    def _deferred_flux(self, acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                       dep_flux_res, state_tr_mx, mlx_ctx, mlx_out3d_accum,
                       dyn_diag, mps_dev):
        """Add the species deposition fluxes to the loop's GPU ledger."""
        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES,
            _species_of,
        )

        ncols = int(state_tr_mx.shape[2])
        z_1d_mx = mx.zeros((ncols,), dtype=mx.float32)
        sp_map_mx: dict[str, Any] = {}

        def add(sp, row):
            prev = sp_map_mx.get(sp)
            sp_map_mx[sp] = row if prev is None else prev + row

        for k_i, nm in enumerate(self._names):
            sp = _species_of(nm)
            if sp in DEPOSITED_SPECIES:
                add(sp, dep_flux_res[k_i])
        if self.term._in_plume_convective:
            cs_pack = mlx_ctx.get("conv_scav_pack_mx")
            if cs_pack is not None:
                cs_names, cs_mx = cs_pack
                for pos_c, nm_c in enumerate(cs_names):
                    sp_c = _species_of(nm_c)
                    if sp_c in DEPOSITED_SPECIES:
                        add(sp_c, cs_mx[pos_c])
            else:
                for nm_c, flx_j in (dyn_diag.get("_conv_scav_flux") or {}).items():
                    sp_c = _species_of(nm_c)
                    if sp_c in DEPOSITED_SPECIES:
                        add(sp_c, mx.array(
                            np.array(flx_j, copy=False).reshape(ncols)))
        wet_8_mx = mx.stack(
            [sp_map_mx.get(sp, z_1d_mx) for sp in DEPOSITED_SPECIES], axis=0)
        prev_wet = mlx_out3d_accum.get("wet_1d")
        mlx_out3d_accum["wet_1d"] = (
            wet_8_mx if prev_wet is None else (prev_wet + wet_8_mx))
        if not mlx_ctx.get("materialize_final_carry", False):
            return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
        mx.eval(acc_tr_mx, wet_8_mx)
        wet_8_j = jax.device_put(np.array(wet_8_mx, copy=False), mps_dev)
        wet_tup = _get_unpack_1d_jit(len(DEPOSITED_SPECIES))(wet_8_j)
        wet_updates = {f"wet_{sp}": wet_tup[idx]
                       for idx, sp in enumerate(DEPOSITED_SPECIES)}
        return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                {**dyn_diag, **wet_updates})
