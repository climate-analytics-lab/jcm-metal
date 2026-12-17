"""Metal mirror of ``HamLutOpticsTerm``.

The per-band nearest-neighbour Mie-table optics are computed on the GPU from
the tracer masses and the wet radius, dry radius and number of the aerosol
(the M7 kernel's ``jam_mx``, or ``_jam_state`` when the microphysics runs as
jcm's own code), on the steps the radiation cadence calls for. On the other
steps the cached fields are reused, as in jcm.

The key table is in :mod:`jcm_metal.kernels.m7`.
"""

from __future__ import annotations

import math
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.aerosol.jam.optics.optics_term import _TINY
from jcm.physics.aerosol.jam.tracer_layout import mass_name
from jcm_metal.kernels import ham_optics_metal
from jcm_metal.loop.staged import gather_working_tracers_mlx, get_col_diag_mlx
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx


def _static_meta(optics_cache: Any, spec: Any, nucleation_short: str | None) -> dict:
    """Return the per-mode, per-species and per-band tables the kernel reads."""
    all_sp = ["h2o", *sorted({sp for m in spec.modes for sp in m.species})]
    sp_to_idx = {sp: idx for idx, sp in enumerate(all_sp)}

    mass_names: list[str] = []
    tr_sp_idx: list[int] = []
    tr_inv_dens: list[float] = []
    mode_tr_range: list[int] = []

    for mode in spec.modes:
        t0 = len(mass_names)
        for sp in mode.species:
            mass_names.append(mass_name(sp, mode.short))
            tr_sp_idx.append(sp_to_idx[sp])
            tr_inv_dens.append(1.0 / float(spec.species_props(sp).density))
        t1 = len(mass_names)
        is_act = 0 if mode.short == nucleation_short else 1
        is_fine = (1 if abs(mode.geom_std_dev - 1.59)
                   <= abs(mode.geom_std_dev - 2.00) else 0)
        mode_tr_range.extend((t0, t1, is_act, is_fine))

    sw_m = np.asarray(optics_cache.sw_nm, dtype=np.float32) * np.float32(1.0e-9)
    lw_m = np.asarray(optics_cache.lw_nm, dtype=np.float32) * np.float32(1.0e-9)
    sw_lam_np = np.stack([sw_m, np.log(sw_m)], axis=-1).reshape(-1)
    lw_lam_np = np.stack([lw_m, np.log(lw_m)], axis=-1).reshape(-1)

    n_sw = int(sw_m.size)
    n_lw = int(lw_m.size)
    n_sp_all = len(all_sp)

    ri_sw_np = np.zeros((n_sw, n_sp_all, 2), dtype=np.float32)
    ri_lw_np = np.zeros((n_lw, n_sp_all, 2), dtype=np.float32)
    for sp, idx in sp_to_idx.items():
        nsw, ksw = optics_cache.ri_sw[sp]
        nlw, klw = optics_cache.ri_lw[sp]
        ri_sw_np[:, idx, 0] = np.asarray(nsw, dtype=np.float32)
        ri_sw_np[:, idx, 1] = np.asarray(ksw, dtype=np.float32)
        ri_lw_np[:, idx, 0] = np.asarray(nlw, dtype=np.float32)
        ri_lw_np[:, idx, 1] = np.asarray(klw, dtype=np.float32)

    meta = {
        "n_sw": n_sw,
        "n_lw": n_lw,
        "n_sp_all": n_sp_all,
        "n_mass_tr": len(mass_names),
        "mass_names": tuple(mass_names),
        "mode_tr_range_mx": mx.array(mode_tr_range, dtype=mx.int32),
        "tr_sp_idx_mx": mx.array(tr_sp_idx, dtype=mx.int32),
        "tr_inv_dens_mx": mx.array(tr_inv_dens, dtype=mx.float32),
        "sw_lam_mx": mx.array(sw_lam_np, dtype=mx.float32),
        "lw_lam_mx": mx.array(lw_lam_np, dtype=mx.float32),
        "ri_sw_mx": mx.array(ri_sw_np.reshape(-1), dtype=mx.float32),
        "ri_lw_mx": mx.array(ri_lw_np.reshape(-1), dtype=mx.float32),
    }
    mx.eval(*(v for v in meta.values() if isinstance(v, mx.array)))
    return meta


@cache
def _fields_from_kernel(aod_band_idx: int, ang_band_idx: int,
                        aod_band_nm: float, ang_band_nm: float):
    """Return the jitted step from the kernel's outputs to the optics fields."""

    @jax.jit
    def _post(sw_out, lw_aod_out):
        aod_sw = sw_out[0]
        ssa_sw = sw_out[1]
        asy_sw = sw_out[2]
        aod_lw = lw_aod_out
        zeros_lw = jnp.zeros_like(aod_lw)
        aod_profile = aod_sw[aod_band_idx]
        ssa_profile = ssa_sw[aod_band_idx]
        asy_profile = asy_sw[aod_band_idx]
        aod_550 = jnp.maximum(jnp.sum(aod_profile, axis=0), 0.0)
        if ang_band_idx != aod_band_idx:
            od_b = jnp.maximum(jnp.sum(aod_sw[ang_band_idx], axis=0), 0.0)
            both = (aod_550 > _TINY) & (od_b > _TINY)
            ratio = jnp.maximum(aod_550, _TINY) / jnp.maximum(od_b, _TINY)
            lam_ratio = math.log(aod_band_nm / ang_band_nm)
            angstrom = jnp.where(both, -jnp.log(ratio) / lam_ratio, 1.5)
        else:
            angstrom = jnp.full_like(aod_550, 1.5)
        return {
            "aod_sw_per_band": aod_sw,
            "ssa_sw_per_band": ssa_sw,
            "asy_sw_per_band": asy_sw,
            "aod_lw_per_band": aod_lw,
            "ssa_lw_per_band": zeros_lw,
            "asy_lw_per_band": zeros_lw,
            "aod_profile": aod_profile,
            "ssa_profile": ssa_profile,
            "asy_profile": asy_profile,
            "angstrom": angstrom,
            "aod_550": aod_550,
        }

    return _post


@register
class HamLutOpticsMirror(TermMirror):
    """Per-band HAM Mie-table optics, one thread per cell, on the radiation cadence."""

    reference = ("jcm.physics.aerosol.jam.optics.ham_lut_optics_term:"
                 "HamLutOpticsTerm")
    follows = {"_radiation_interval_s": "sets how many steps share one result"}

    def __init__(self, term):
        super().__init__(term)
        self._luts = ham_optics_metal.upload_luts(
            term._ham_packed, term._ham_tables)
        self._meta: tuple[Any, dict] | None = None

    @classmethod
    def unsupported(cls, term):
        if term._optics_diagnostics:
            return "it computes the AeroCom diagnostics, which the kernel does not"
        if term._radiation_interval_s is None:
            return "it has no radiation cadence to cache its fields over"
        if (term._cache is None or term._cache.sw_nm.size == 0
                or term._cache.lw_nm.size == 0):
            return "it has no shortwave and longwave bands"
        if term._spec.cloud_borne:
            return "its population carries an explicit cloud-borne phase"
        return None

    def _static_meta(self) -> dict:
        optics_cache = self.term._cache
        if self._meta is None or self._meta[0] is not optics_cache:
            self._meta = (optics_cache, _static_meta(
                optics_cache, self.term._spec, self.term._nucleation_short))
        return self._meta[1]

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        term = self.term
        cached = dyn_diag.get("_jam_optics")
        if cached is None or "radiation" not in dyn_diag:
            raise RuntimeError(
                "HamLutOpticsTerm needs the cached optics and the radiation "
                "step counter in the carry; the structural pass that builds "
                "them has not run.")

        steps_per_call = max(int(round(term._radiation_interval_s / dt_seconds)), 1)
        rad_step = mlx_ctx["rad_step_int"]

        if rad_step % steps_per_call == 0:
            meta = self._static_meta()
            mass_names = meta["mass_names"]
            missing = [nm for nm in mass_names if nm not in tr_idx_map]
            if missing:
                raise RuntimeError(
                    f"HamLutOpticsTerm needs the tracers {missing}, which the "
                    "model does not carry.")
            mass_mx = gather_working_tracers_mlx(
                state_tr_mx, acc_tr_mx, tuple(tr_idx_map[nm] for nm in mass_names),
                float(dt_seconds), floor_zero=True)
            has_pfull = dyn_diag.get("pressure_full") is not None
            col_fac_mx = (get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
                          * get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness"))
            if has_pfull:
                tp_mx = mlx_ctx.get("tp_mx")
                pf_mx = (tp_mx[1] if tp_mx is not None
                         else get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full"))
                env_in = mx.stack([col_fac_mx, pf_mx], axis=0)
            else:
                env_in = col_fac_mx[None]
            jam_mx = mlx_ctx.get("jam_mx")
            if jam_mx is not None:
                r_dry_in, r_wet_in, num_in = jam_mx[0], jam_mx[1], jam_mx[5]
            else:
                aer = dyn_diag["_jam_state"]
                r_dry_in, r_wet_in, num_in = aer.r_dry, aer.r_wet, aer.number
            sw_out, lw_aod_out = ham_optics_metal.run_ham_lut_optics_metal(
                mass_tr=mass_mx,
                r_wet=r_wet_in,
                r_dry=r_dry_in,
                number=num_in,
                env_in=env_in,
                has_pfull=has_pfull,
                luts=self._luts,
                static_meta=meta,
            )
            c = term._cache
            fresh = _fields_from_kernel(
                c.aod_band_idx, c.ang_band_idx, c.aod_band_nm, c.ang_band_nm,
            )(sw_out, lw_aod_out)
            fields = jax.tree.map(lambda n, o: n.astype(o.dtype), fresh, cached)
        else:
            fields = cached

        new_aerosol = dyn_diag["aerosol"].copy(
            **{k: v for k, v in fields.items()
               if k not in ("aod_550", "_optics_diag")})
        return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                {**dyn_diag, "aerosol": new_aerosol, "_jam_optics": fields})
