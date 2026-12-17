"""Metal mirror of ``IceNucleation``.

HAM's mixed-phase freezing inputs (dust and soot fractions of the activated
droplets and of the insoluble aerosol, the insoluble wet radii and the cirrus
aerosol number) are computed on the GPU from the M7 kernel's ``jam_mx`` and the
activation's per-mode fractions. ``freezing_aerosol`` goes back to JAX only
when it is not deferred to the cloud scheme's kernel (``mlx_out3d_accum``).

The key table is in :mod:`jcm_metal.kernels.m7`.
"""

from __future__ import annotations

from typing import Any

from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm_metal.kernels import ice_nuc_metal
from jcm_metal.kernels.m7 import unsupported_population
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx
import numpy as np


@register
class IceNucleationMirror(TermMirror):
    """The freezing-aerosol partition, one thread per cell."""

    reference = ("jcm.physics.aerosol.jam.ice_nucleation.ice_term:"
                 "IceNucleation")
    needs = ("M7JaxMicrophysics", "HamActivation")

    def __init__(self, term):
        super().__init__(term)
        self._kernel_cache: dict[str, Any] = {}

    @classmethod
    def unsupported(cls, term):
        return unsupported_population(term._spec)

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        spec = self.term._spec
        classes = self.term._classes
        named = set(classes.soluble) | {
            s for s in (classes.insoluble_aitken,
                        classes.insoluble_accumulation,
                        classes.insoluble_coarse) if s is not None}
        needed_tr = [mass_name(sp, short) for short in named
                     for sp in spec.mode(short).species] + [
            number_name(m.short) for m in spec.modes if not m.soluble]
        missing = [nm for nm in needed_tr if nm not in tr_idx_map]
        if missing:
            raise RuntimeError(
                f"IceNucleation needs the tracers {missing}, which the model "
                "does not carry.")

        rho_mx = mlx_ctx.get("air_density_mx")
        if rho_mx is None:
            rho_mx = mx.array(np.array(dyn_diag["air_density"], copy=False))
            mlx_ctx["air_density_mx"] = rho_mx
        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        defer_out = (mlx_out3d_accum is not None
                     and not mlx_ctx.get("materialize_final_carry", False))

        out_ice_mx, fa, papnx = ice_nuc_metal.run_ice_nucleation_mlx(
            spec=spec,
            classes=classes,
            tr_idx_map=tr_idx_map,
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            jam_mx=mlx_ctx["jam_mx"],
            num_frac_mx=mlx_ctx["jam_act_frac_mx"][0],
            rho_mx=rho_mx,
            cdnc_mx=mlx_ctx["cdncact_mx"],
            dt_f=float(dt_seconds),
            num_scale_f=float(mlx_ctx.get("act_number_scale", 1.0)),
            mps_dev=mps_dev,
            kernel_cache=self._kernel_cache,
            skip_jax_unpack=defer_out,
        )
        mlx_ctx["ice_nuc_mx"] = out_ice_mx
        if mlx_out3d_accum is not None:
            prev_acc = mlx_out3d_accum.get("ice_nuc")
            mlx_out3d_accum["ice_nuc"] = (
                out_ice_mx if prev_acc is None else (prev_acc + out_ice_mx))
        if defer_out:
            ph = mlx_ctx.get("mlx_out3d_placeholders", {})
            fa_ph = ph.get("freezing_aerosol") or dyn_diag.get("freezing_aerosol")
            out_diag = {**dyn_diag, "freezing_aerosol": fa_ph}
            if spec.cirrus_aerosol_modes is not None:
                pap_ph = ph.get("cirrus_aerosol_number")
                if pap_ph is None:
                    pap_ph = dyn_diag.get("cirrus_aerosol_number")
                out_diag["cirrus_aerosol_number"] = pap_ph
            return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag

        out_diag = {**dyn_diag, "freezing_aerosol": fa}
        if papnx is not None:
            out_diag["cirrus_aerosol_number"] = papnx
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag
