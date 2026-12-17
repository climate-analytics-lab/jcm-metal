"""Metal mirror of ``HamActivation`` for HAM's ARG scheme.

The Koehler coefficients, the updraft PDF and the activated fractions are
computed on the GPU from the M7 kernel's ``jam_mx``, and the per-mode fractions
and the cell-mean droplet number stay there for ``IceNucleation`` and
``WetScavenging`` (``jam_act_frac_mx``, ``cdncact_mx``). They go back to JAX as
far as the terms that run as jcm's own code read them (``act_jax_readers``,
``act_cell_jax_readers``). Lin and Leaitch activation runs as jcm's code.

The key table is in :mod:`jcm_metal.kernels.m7`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from jcm.physics.aerosol.jam.activation.arg_term import (
    UPDRAFT_MEAN_KEY,
    JamActivationData,
)
from jcm.physics.aerosol.jam.activation.ham_activation import HAM_ELECTROLYTE
from jcm.physics.aerosol.jam.tracer_layout import mass_name
from jcm.physics.thermodynamics import (
    ECHAM_TABLE_T_MAX,
    ECHAM_TABLE_T_MIN,
    WATER_COEFFICIENTS,
)
from jcm_metal.kernels import ham_activation_metal
from jcm_metal.kernels.m7 import unsupported_population
from jcm_metal.loop.staged import get_col_diag_mlx, jax_to_mx
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx

#: Smallest normal float32, jcm's floor under the saturation vapour pressure.
_FLOAT32_TINY = float(np.finfo(np.float32).tiny)


def _saturation_vapour_pressure_water(t_mx: Any) -> Any:
    """Return Sonntag's saturation vapour pressure over water, as jcm's table form."""
    a1, a2, a3, a4, a5 = WATER_COEFFICIENTS
    t = mx.clip(t_mx, ECHAM_TABLE_T_MIN, ECHAM_TABLE_T_MAX)
    ln_esw = (a1 / t + a2 + a3 * 0.01 * t + a4 * 1.0e-5 * (t * t)
              + a5 * mx.log(t))
    return mx.maximum(mx.exp(ln_esw), _FLOAT32_TINY)


@register
class HamActivationMirror(TermMirror):
    """HAM-ARG activation over the PDF of updraft velocities, one thread per cell."""

    reference = ("jcm.physics.aerosol.jam.activation.ham_activation_term:"
                 "HamActivation")
    needs = ("M7JaxMicrophysics",)

    def __init__(self, term):
        super().__init__(term)
        self._param_cache: dict[str, Any] = {}

    @classmethod
    def unsupported(cls, term):
        if term._scheme != "arg":
            return (f"only HAM's ARG activation is written, not "
                    f"{term._scheme!r}")
        if not term._active_indices:
            return "the population has no activating mode"
        return unsupported_population(term._spec)

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        term = self.term
        spec = term._spec
        jam_mx = mlx_ctx["jam_mx"]
        missing = [nm for nm in term._activating_mass_names
                   if nm not in tr_idx_map]
        if missing:
            raise RuntimeError(
                f"HamActivation needs the tracers {missing}, which the model "
                "does not carry.")

        params = term.params.get_value()
        cell_shape = vec_state.temperature.shape
        n_cells = int(cell_shape[0]) * int(cell_shape[1])

        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is not None:
            t_mx = tp_mx[0].reshape(n_cells)
            p_mx = tp_mx[1].reshape(n_cells)
        else:
            t_mx = jax_to_mx(vec_state.temperature).reshape(n_cells)
            p_mx = get_col_diag_mlx(
                mlx_ctx, dyn_diag, "pressure_full").reshape(n_cells)
        q_mx = mlx_ctx.get("q_mx")
        if q_mx is None:
            q_mx = jax_to_mx(vec_state.specific_humidity)
            mlx_ctx["q_mx"] = q_mx
        q_flat_mx = q_mx.reshape(n_cells)
        rho_flat_mx = get_col_diag_mlx(
            mlx_ctx, dyn_diag, "air_density").reshape(n_cells)

        tke_mx = mlx_ctx.get("tke_mx")
        if tke_mx is None:
            if "vertical_diffusion" in dyn_diag:
                tke_mx = jax_to_mx(
                    dyn_diag["vertical_diffusion"].tke).reshape(n_cells)
            else:
                tke_mx = mx.zeros((n_cells,), dtype=mx.float32)
        else:
            tke_mx = tke_mx.reshape(n_cells)

        omega_j = dyn_diag.get("_dycore_fields", {}).get("omega")
        if omega_j is not None:
            omega_mx = mlx_ctx.get("omega_mx")
            if omega_mx is None:
                omega_mx = jax_to_mx(omega_j)
                mlx_ctx["omega_mx"] = omega_mx
            omega_flat_mx = omega_mx.reshape(n_cells)
        else:
            omega_flat_mx = mx.zeros((n_cells,), dtype=mx.float32)

        cell_in_mx = mx.stack(
            [t_mx, p_mx, q_flat_mx, _saturation_vapour_pressure_water(t_mx),
             tke_mx, omega_flat_mx, rho_flat_mx],
            axis=0)

        mode_sp_specs = []
        for idx_m in term._active_indices:
            mode = spec.modes[idx_m]
            sp_entries = []
            for sp in mode.species:
                nion, osm = HAM_ELECTROLYTE.get(sp, (0, 0.0))
                props = spec.species_props(sp)
                top_coef = float(nion * osm / props.molar_mass) if nion > 0 else 0.0
                inv_dens = float(1.0 / props.density) if nion > 0 else 0.0
                sp_entries.append(
                    (tr_idx_map[mass_name(sp, mode.short)], top_coef, inv_dens))
            mode_sp_specs.append(tuple(sp_entries))

        mode_in_mx = ham_activation_metal.build_koehler_mode_stack_mlx(
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            jam_mx=jam_mx,
            cell_in_mx=cell_in_mx,
            dt_f=float(dt_seconds),
            active_indices=term._active_indices,
            mode_sp_specs=tuple(mode_sp_specs),
        )
        need_jax_frac = mlx_ctx.get("act_jax_readers") != ()
        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        ph_3d = mlx_ctx.get("mlx_out3d_placeholders", {}).get("cld_3d")
        defer_jax_cell = (
            mlx_out3d_accum is not None
            and not need_jax_frac
            and not mlx_ctx.get("act_cell_jax_readers")
            and not mlx_ctx.get("materialize_final_carry", False)
            and ph_3d is not None
        )
        (cdncact, activated_fraction, updraft_mean, number_frac, mass_frac,
         frac_3d_mx, cdncact_mx, scale_f, scale_j) = (
            ham_activation_metal.run_ham_arg_mlx(
                cell_in_mx=cell_in_mx,
                mode_in_mx=mode_in_mx,
                cell_shape=cell_shape,
                w_min=params.w_min,
                fact_tke=params.fact_tke,
                w_sigma_min=params.w_sigma_min,
                w_scale=params.w_scale,
                aero_scale=params.aero_scale,
                n_modes=len(spec.modes),
                active_indices=term._active_indices,
                sigma_g=term._sigma_g,
                cmedr2mmedr=term._cmedr2mmedr,
                n_pdf_bins=term._n_pdf_bins(),
                mps_dev=mps_dev,
                param_cache=self._param_cache,
                need_jax_frac=need_jax_frac,
                mlx_out3d_accum=mlx_out3d_accum,
                defer_jax_cell=defer_jax_cell,
                ph_3d=ph_3d,
            ))
        mlx_ctx["jam_act_frac_mx"] = frac_3d_mx
        mlx_ctx["cdncact_mx"] = cdncact_mx
        mlx_ctx["act_number_scale"] = scale_f
        out_diag = {
            **dyn_diag,
            "activated_cdnc": cdncact,
            "activation_potential": cdncact,
            "activated_fraction": activated_fraction,
            "_jam_activation": JamActivationData(
                number_frac=number_frac,
                mass_frac=mass_frac,
                number_scale=scale_j,
            ),
            UPDRAFT_MEAN_KEY: updraft_mean,
        }
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag
