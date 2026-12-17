"""Metal mirrors of the JAM prescribed oxidants and sulfur chemistry terms.

Oxidants are computed on the GPU and stay there (``ox_mx``, ``tp_mx`` in the
step's ``mlx_ctx``); the gas-phase and aqueous sulfur kernels read them from
there. When the oxidants mirror is not in use they are packed from the
``oxidants`` diagnostic instead, so each of the three mirrors works on its own.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

import jcm.constants as c
from jcm.physics.aerosol.jam.chemistry import aqueous as _aq
from jcm.physics.aerosol.jam.chemistry.oxidants import OxidantField
from jcm.physics.aerosol.jam.cloud_borne_store import carry_mode
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name

from jcm_metal.kernels.sulfur_metal import (
    _get_aqueous_kernel,
    _get_ox_proxy_kernel,
    _get_ox_vmr_kernel,
    _get_pack_vmr4,
    _get_sulfur_gas_kernel,
    _get_unpack_ox_jit,
    _pack_tp_jit,
)
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx

_PACK_CACHE_SIZE = 16


def _scalar_f(x: Any) -> float:
    return float(np.asarray(x))


class _ChemistryMirror(TermMirror):
    """Common state of the chemistry mirrors: kernel parameter buffers."""

    def __init__(self, term: Any) -> None:
        super().__init__(term)
        # Parameter buffers, rebuilt only when a parameter leaf (or the
        # constants singleton) is a new object; an entry keeps the leaves its
        # key's ids refer to.
        self._packs: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any]] = {}

    def _pack(self, tag: Any, refs: tuple[Any, ...], build_fn: Any) -> Any:
        """Return ``build_fn()``, rebuilt only when one of ``refs`` is a new object."""
        key = (tag, *(id(v) for v in refs))
        cached = self._packs.get(key)
        if cached is not None and all(a is b for a, b in zip(cached[0], refs)):
            return cached[1]
        val = build_fn()
        if len(self._packs) >= _PACK_CACHE_SIZE:
            self._packs.clear()
        self._packs[key] = (refs, val)
        return val


def _temperature_pressure_mx(mlx_ctx, vec_state, dyn_diag):
    """Return ``(2, nlev, ncols)`` temperature and pressure, shared through ``mlx_ctx``."""
    from jcm_metal.loop.staged import jax_to_mx

    tp_mx = mlx_ctx.get("tp_mx")
    if tp_mx is None:
        tp_mx = jax_to_mx(_pack_tp_jit(vec_state.temperature,
                                       dyn_diag["pressure_full"]))
        mlx_ctx["tp_mx"] = tp_mx
    return tp_mx


def _oxidants_mx(mlx_ctx, dyn_diag, nlev, ncols):
    """Return the ``(4, nlev, ncols)`` oxidants (OH, NO3, O3, H2O2) on the GPU."""
    from jcm_metal.loop.staged import jax_to_mx

    ox_mx = mlx_ctx.get("ox_mx")
    if ox_mx is None:
        ox = dyn_diag["oxidants"]
        ox_mx = jax_to_mx(_get_pack_vmr4(nlev, ncols)(ox.oh, ox.no3, ox.o3, ox.h2o2))
    return ox_mx


@register
class PrescribedOxidantsMirror(_ChemistryMirror):
    """OH, NO3, O3 and H2O2 number densities, from the climatology or the proxies.

    The result stays on the GPU in ``mlx_ctx``. The ``oxidants`` diagnostic is
    a placeholder while the output means are accumulated on the GPU, and the
    evaluated fields otherwise.
    """

    reference = "jcm.physics.aerosol.jam.chemistry.oxidants:PrescribedOxidants"

    def __init__(self, term: Any) -> None:
        super().__init__(term)
        # The packed climatology and the fields it was packed from.
        self._vmr: tuple[tuple[Any, ...], Any] | None = None

    def reads_in_jax(self):
        """Return the diagnostics the proxy path reads: ozone and the zenith angle."""
        return frozenset({"chemistry", "radiation"})

    def __call__(self, *, vec_state, acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                 mlx_ctx, dyn_diag, forcing, mps_dev, **_):
        from jcm_metal.loop.staged import jax_to_mx

        nlev, ncols = (int(d) for d in vec_state.temperature.shape)
        ncell = nlev * ncols
        tp_mx = _temperature_pressure_mx(mlx_ctx, vec_state, dyn_diag)
        inv_kb_cm3 = float(1.0e-6 / c.ak)
        ox_vmr = getattr(forcing, "oxidant_vmr", None) if forcing is not None else None
        gx = ((ncell + 255) // 256) * 256

        if ox_vmr is not None:
            refs = (ox_vmr["oh"], ox_vmr["no3"], ox_vmr["o3"], ox_vmr["h2o2"])
            if (self._vmr is not None
                    and all(a is b for a, b in zip(self._vmr[0], refs))):
                vmr_mx = self._vmr[1]
            else:
                vmr_mx = jax_to_mx(_get_pack_vmr4(nlev, ncols)(*refs))
                mx.eval(vmr_mx)
                self._vmr = (refs, vmr_mx)

            kern = _get_ox_vmr_kernel()
            (ox_mx,) = kern(
                inputs=[mx.array([ncell], dtype=mx.int32),
                        mx.array([inv_kb_cm3], dtype=mx.float32), tp_mx, vmr_mx],
                grid=(gx, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(4, nlev, ncols)],
                output_dtypes=[mx.float32],
            )
        else:
            params = self.term.params.get_value()
            chem = dyn_diag.get("chemistry")
            rad = dyn_diag.get("radiation")
            has_chem = 1 if chem is not None else 0
            has_rad = 1 if rad is not None else 0
            kern = _get_ox_proxy_kernel(has_chem, has_rad)

            def _build():
                arr = mx.array(
                    [inv_kb_cm3,
                     _scalar_f(params.oh_ref),
                     _scalar_f(params.h2o2_ref_vmr),
                     _scalar_f(params.no3_ref_vmr),
                     _scalar_f(params.o3_fallback_vmr) * 1.0e6,
                     _scalar_f(params.cos_zenith_fallback)],
                    dtype=mx.float32)
                mx.eval(arr)
                return arr

            params_f = self._pack(
                ("proxy", inv_kb_cm3),
                (params.oh_ref, params.h2o2_ref_vmr, params.no3_ref_vmr,
                 params.o3_fallback_vmr, params.cos_zenith_fallback,
                 c.physical_constants),
                _build)
            inputs = [mx.array([ncell, ncols], dtype=mx.int32), params_f, tp_mx]
            if has_chem:
                inputs.append(jax_to_mx(chem.ozone_vmr))
            if has_rad:
                inputs.append(jax_to_mx(rad.cos_zenith).reshape(ncols))
            (ox_mx,) = kern(
                inputs=inputs,
                grid=(gx, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(4, nlev, ncols)],
                output_dtypes=[mx.float32],
            )

        mlx_ctx["ox_mx"] = ox_mx
        out3d = mlx_ctx.get("mlx_out3d_accum")
        if out3d is not None:
            prev = out3d.get("oxidants")
            out3d["oxidants"] = ox_mx if prev is None else (prev + ox_mx)
            placeholder = mlx_ctx.get("mlx_out3d_placeholders", {}).get("cld_3d")
            if (placeholder is not None
                    and not mlx_ctx.get("materialize_final_carry", False)):
                field = OxidantField(oh=placeholder, no3=placeholder,
                                     o3=placeholder, h2o2=placeholder)
                return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, {
                    **dyn_diag, "oxidants": field}

        mx.eval(ox_mx)
        ox_j = jax.device_put(np.array(ox_mx, copy=False), mps_dev)
        return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                {**dyn_diag, "oxidants": _get_unpack_ox_jit()(ox_j)})


@register
class SulfurGasChemistryMirror(_ChemistryMirror):
    """DMS and SO2 gas-phase oxidation, one thread per cell.

    Reads the step-start tracers plus the tendencies accumulated so far (the
    operator-split view jcm's term takes) and adds its tendencies to
    ``acc_tr_mx``.
    """

    reference = "jcm.physics.aerosol.jam.chemistry.sulfur_gas:SulfurGasChemistry"

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, **_):
        from jcm_metal.loop.staged import accum_tracer_dq_mlx

        n_tr, nlev, ncols = state_tr_mx.shape
        ncell = nlev * ncols
        tp_mx = _temperature_pressure_mx(mlx_ctx, vec_state, dyn_diag)
        ox_mx = _oxidants_mx(mlx_ctx, dyn_diag, nlev, ncols)

        params = self.term.params.get_value()
        dt_f = float(dt_seconds)

        def _build():
            soag = _scalar_f(params.soag_production)
            arr = mx.array(
                [dt_f, float(1.0e-6 / c.ak), soag, _scalar_f(params.so2_oh_scale)],
                dtype=mx.float32)
            mx.eval(arr)
            return soag, arr

        soag_prod, params_f = self._pack(
            ("sulfur_gas", dt_f),
            (params.soag_production, params.so2_oh_scale, c.physical_constants),
            _build)
        dms_idx = tr_idx_map["g_dms"]
        so2_idx = tr_idx_map["g_so2"]
        h2_idx = tr_idx_map["g_h2so4"]
        has_soag = "g_soag" in tr_idx_map and soag_prod != 0.0
        soag_idx = tr_idx_map["g_soag"] if has_soag else -1
        upd_idx = ((dms_idx, so2_idx, h2_idx, soag_idx) if has_soag
                   else (dms_idx, so2_idx, h2_idx))

        kern = _get_sulfur_gas_kernel(n_tr, dms_idx, so2_idx, h2_idx, soag_idx)
        gx = ((ncell + 255) // 256) * 256
        (dq_mx,) = kern(
            inputs=[mx.array([ncell], dtype=mx.int32), params_f, state_tr_mx,
                    acc_tr_mx, tp_mx, ox_mx],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(len(upd_idx), nlev, ncols)],
            output_dtypes=[mx.float32],
        )
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, upd_idx)
        stale_in_jax.update(upd_idx)
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag


@register
class AqueousSulfurMirror(_ChemistryMirror):
    """In-cloud SO2 oxidation to sulfate, for a population with no cloud-borne phase.

    The sulfate goes to the interstitial modes, split by number as
    ``ham_wet_chemistry`` does for M7's accumulation and coarse classes, or
    onto the fallback mode. A population that prognoses a cloud-borne phase
    (``cloud_borne`` or carry mode) needs the cloud-borne reservoirs and is not
    covered.
    """

    reference = "jcm.physics.aerosol.jam.chemistry.aqueous:AqueousSulfur"

    @classmethod
    def unsupported(cls, term):
        """Return why a population with a cloud-borne phase is not covered."""
        if term._spec.cloud_borne or carry_mode(term._spec):
            return "its population carries a cloud-borne phase"
        return None

    def reads_in_jax(self):
        """Return the cloud diagnostic, whose water is read as a JAX array."""
        return frozenset({"clouds"})

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, **_):
        from jcm_metal.loop.staged import accum_tracer_dq_mlx, jax_to_mx

        term = self.term
        no_op = (acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag)
        if "g_so2" not in tr_idx_map:
            # With no SO2 tracer jcm's term has no SO2 to oxidise.
            return no_op

        ph_names = tuple(mass_name("so4", m) for m in term._ph_modes)
        has_aq_pair = term._aqueous_modes is not None
        if has_aq_pair:
            as_short, cs_short = term._aqueous_modes
            num_names = (number_name(as_short), number_name(cs_short))
            req_out = ("g_so2", mass_name("so4", as_short),
                       mass_name("so4", cs_short), number_name(cs_short))
            needed = (*ph_names, *req_out, *num_names)
        else:
            fallback = mass_name("so4", term._fallback_interstitial)
            req_out = ("g_so2", fallback)
            needed = (*ph_names, fallback)
        missing = [nm for nm in needed if nm not in tr_idx_map]
        if missing:
            raise ValueError(
                f"AqueousSulfur's Metal kernel needs the tracers {missing}, "
                "which the model does not carry.")
        as_num_idx = tr_idx_map[num_names[0]] if has_aq_pair else -1
        cs_num_idx = tr_idx_map[num_names[1]] if has_aq_pair else -1

        _, nlev, ncols = state_tr_mx.shape
        ncell = nlev * ncols
        tp_mx = _temperature_pressure_mx(mlx_ctx, vec_state, dyn_diag)

        rho_mx = mlx_ctx.get("air_density_mx")
        if rho_mx is None:
            rho_mx = jax_to_mx(dyn_diag["air_density"])
            mlx_ctx["air_density_mx"] = rho_mx
        ox_mx = _oxidants_mx(mlx_ctx, dyn_diag, nlev, ncols)

        clouds = dyn_diag["clouds"]
        cld_out3d_mx = mlx_ctx.get("cld_out3d_mx")
        if cld_out3d_mx is not None:
            cf_src_mx, cf_ch = cld_out3d_mx, 6
        else:
            cf_src_mx, cf_ch = jax_to_mx(clouds.cloud_fraction)[None], 0
        qc_mx = jax_to_mx(clouds.qc)

        params = term.params.get_value()
        inv_cs_mass = float(1.0 / (_aq._ZSO4_MASSC * (term._mw_so4 / _aq._MW_S)))
        dt_f = float(dt_seconds)

        kern = _get_aqueous_kernel(
            is_simple=(term._scheme == "simple"),
            has_aq_pair=has_aq_pair,
            so2_idx=tr_idx_map["g_so2"],
            ph_so4_indices=tuple(tr_idx_map[nm] for nm in ph_names),
            as_num_idx=as_num_idx,
            cs_num_idx=cs_num_idx,
        )

        def _build():
            arr = mx.array(
                [dt_f, _scalar_f(params.rate_scale), float(term._mw_so4),
                 float(term._conv_so2_so4), float(term._conv_so4_so2),
                 float(c.m_air * 1000.0), inv_cs_mass],
                dtype=mx.float32)
            mx.eval(arr)
            return arr

        params_f = self._pack(
            ("aqueous", dt_f, float(term._mw_so4), float(term._conv_so2_so4),
             float(term._conv_so4_so2), inv_cs_mass),
            (params.rate_scale, c.physical_constants),
            _build)
        gx = ((ncell + 255) // 256) * 256
        (dq_mx,) = kern(
            inputs=[mx.array([ncell, cf_ch], dtype=mx.int32), params_f,
                    state_tr_mx, acc_tr_mx, tp_mx, rho_mx, ox_mx, cf_src_mx,
                    qc_mx],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(len(req_out), nlev, ncols)],
            output_dtypes=[mx.float32],
        )
        upd_idx = tuple(tr_idx_map[nm] for nm in req_out)
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, upd_idx)
        stale_in_jax.update(upd_idx)
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
