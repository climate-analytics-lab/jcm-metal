"""Metal kernels of the prescribed-oxidant and sulfur chemistry mirrors.

One thread per cell for ``PrescribedOxidants``, ``SulfurGasChemistry`` and
``AqueousSulfur``. Constants that jcm names in its chemistry modules are read
from there and written into the kernel source, so a kernel is built with
jcm's own values. The mirrors that launch them are in
:mod:`jcm_metal.kernels.chemistry`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from jcm.physics.aerosol.jam.chemistry import aqueous as _aq
from jcm.physics.aerosol.jam.chemistry import oxidants as _ox
from jcm.physics.aerosol.jam.chemistry import sulfur_gas as _sg
from jcm.physics.aerosol.jam.chemistry.oxidants import OxidantField

from jcm_metal.runtime import metal_kernel

_KERNEL_CACHE: dict[Any, Any] = {}
_UNPACK_OX_FN: Any = None

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float phi_decay_f32(float x) {
    float ax = abs(x);
    if (ax < 0.25f) {
        float p = -1.0f / 720.0f;
        p = fma(p, x, 1.0f / 120.0f);
        p = fma(p, x, -1.0f / 24.0f);
        p = fma(p, x, 1.0f / 6.0f);
        p = fma(p, x, -0.5f);
        p = fma(p, x, 1.0f);
        return p;
    }
    if (x > 88.0f) return 1.0f / x;
    return (1.0f - exp(-x)) / x;
}

inline float neg_expm1_neg_f32(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x < 0.25f) {
        float p = 1.0f / 5040.0f;
        p = fma(p, x, -1.0f / 720.0f);
        p = fma(p, x, 1.0f / 120.0f);
        p = fma(p, x, -1.0f / 24.0f);
        p = fma(p, x, 1.0f / 6.0f);
        p = fma(p, x, -0.5f);
        p = fma(p, x, 1.0f);
        return x * p;
    }
    if (x > 88.0f) return 1.0f;
    return 1.0f - exp(-x);
}
"""



def _f(x: float) -> str:
    """Return ``x`` as a Metal float literal."""
    return f"{float(x):.9e}f"



def _get_unpack_ox_jit():
    global _UNPACK_OX_FN  # noqa: PLW0603
    if _UNPACK_OX_FN is None:

        @jax.jit
        def _unpack(ox_4):
            return OxidantField(
                oh=ox_4[0], no3=ox_4[1], o3=ox_4[2], h2o2=ox_4[3]
            )

        _UNPACK_OX_FN = _unpack
    return _UNPACK_OX_FN


@jax.jit
def _pack_tp_jit(temperature, pressure):
    return jnp.stack(
        [
            jnp.asarray(temperature, dtype=jnp.float32),
            jnp.asarray(pressure, dtype=jnp.float32),
        ],
        axis=0,
    )


_PACK_VM4_CACHE: dict[tuple[int, int], Any] = {}


def _get_pack_vmr4(nlev: int, ncols: int):
    key = (nlev, ncols)
    fn = _PACK_VM4_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _fn(oh, no3, o3, h2o2):
            return jnp.stack(
                [
                    jnp.reshape(jnp.asarray(oh, jnp.float32), (nlev, ncols)),
                    jnp.reshape(jnp.asarray(no3, jnp.float32), (nlev, ncols)),
                    jnp.reshape(jnp.asarray(o3, jnp.float32), (nlev, ncols)),
                    jnp.reshape(jnp.asarray(h2o2, jnp.float32), (nlev, ncols)),
                ],
                axis=0,
            )

        _PACK_VM4_CACHE[key] = _fn
        fn = _fn
    return fn


def _get_ox_vmr_kernel():
    key = ("ox_vmr",)
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        src = """
            uint idx = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (idx >= ncell) return;
            float inv_kb_cm3 = params_f[0];
            float t = tp_in[0 * ncell + idx];
            float p = tp_in[1 * ncell + idx];
            float n_air = (p * inv_kb_cm3) / t;
            ox_out[0 * ncell + idx] = max(vmr_in[0 * ncell + idx], 0.0f) * n_air;
            ox_out[1 * ncell + idx] = max(vmr_in[1 * ncell + idx], 0.0f) * n_air;
            ox_out[2 * ncell + idx] = max(vmr_in[2 * ncell + idx], 0.0f) * n_air;
            ox_out[3 * ncell + idx] = max(vmr_in[3 * ncell + idx], 0.0f) * n_air;
        """
        kern = metal_kernel(
            name="jam_ox_from_vmr",
            input_names=["meta_i", "params_f", "tp_in", "vmr_in"],
            output_names=["ox_out"],
            header=_HEADER,
            source=src,
        )
        _KERNEL_CACHE[key] = kern
    return kern


def _get_ox_proxy_kernel(has_chem: int, has_rad: int):
    key = ("ox_proxy", has_chem, has_rad)
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        o3_expr = (
            "o3_in[idx]" if has_chem else "params_f[4]"
        )
        cosz_expr = (
            "cosz_in[idx % ncols]" if has_rad else "params_f[5]"
        )
        src = f"""
            uint idx = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            uint ncols = uint(meta_i[1]);
            if (idx >= ncell) return;

            float inv_kb_cm3 = params_f[0];
            float oh_ref = params_f[1];
            float h2o2_ref = params_f[2];
            float no3_ref = params_f[3];

            float t = tp_in[0 * ncell + idx];
            float p = tp_in[1 * ncell + idx];
            float n_air = (p * inv_kb_cm3) / t;

            float o3_vmr_ppmv = {o3_expr};
            float o3_mf = max(o3_vmr_ppmv * 1.0e-6f, 0.0f);
            float n_o3 = max(o3_mf * n_air, 0.0f);
            float cosz = clamp({cosz_expr}, 0.0f, 1.0f);
            float o3_ratio = clamp(o3_mf / {_f(_ox._O3_REF)}, 0.0f, 5.0f);
            float p_weight = clamp(p / {_f(_ox._P_REF)}, 0.0f, 1.0f);

            float oh = max(oh_ref * cosz * o3_ratio, 0.0f);
            float n_h2o2 = max(h2o2_ref * p_weight * n_air, 0.0f);
            float n_no3 = max(no3_ref * (1.0f - cosz) * o3_ratio * n_air, 0.0f);

            ox_out[0 * ncell + idx] = oh;
            ox_out[1 * ncell + idx] = n_no3;
            ox_out[2 * ncell + idx] = n_o3;
            ox_out[3 * ncell + idx] = n_h2o2;
        """
        in_names = ["meta_i", "params_f", "tp_in"]
        if has_chem:
            in_names.append("o3_in")
        if has_rad:
            in_names.append("cosz_in")
        kern = metal_kernel(
            name=f"jam_ox_proxy_c{has_chem}_r{has_rad}",
            input_names=in_names,
            output_names=["ox_out"],
            header=_HEADER,
            source=src,
        )
        _KERNEL_CACHE[key] = kern
    return kern








def _get_sulfur_gas_kernel(
    n_tr: int,
    dms_idx: int,
    so2_idx: int,
    h2_idx: int,
    soag_idx: int,
):
    key = ("sulfur_gas", n_tr, dms_idx, so2_idx, h2_idx, soag_idx)
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    src = f"""
        const int DMS_IDX = {dms_idx};
        const int SO2_IDX = {so2_idx};
        const int H2_IDX = {h2_idx};
        const int SOAG_IDX = {soag_idx};
        const float CONV_DMS_SO2 = {_f(_sg._CONV_DMS_SO2)};
        const float CONV_DMS_H2SO4 = {_f(_sg._CONV_DMS_H2SO4)};
        const float CONV_SO2_H2SO4 = {_f(_sg._CONV_SO2_H2SO4)};
        const float LN_ADD_A = {_f(_sg._LN_DMS_OH_ADD_A)};
        const float LN_ADD_DEN_A = {_f(_sg._LN_DMS_OH_ADD_DEN_A)};
        const float LOG10_E = 0.4342944819032518f;

        uint idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        if (idx >= ncell) return;

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float inv_kb_cm3 = params_f[1];
        float soag_prod = params_f[2];
        float so2_oh_scale = params_f[3];

        float dms = state_tr[uint(DMS_IDX) * ncell + idx] + dt * acc_in[uint(DMS_IDX) * ncell + idx];
        float so2 = state_tr[uint(SO2_IDX) * ncell + idx] + dt * acc_in[uint(SO2_IDX) * ncell + idx];
        float t = tp_in[0 * ncell + idx];
        float p = tp_in[1 * ncell + idx];
        float oh = ox_in[0 * ncell + idx];
        float no3 = ox_in[1 * ncell + idx];

        float n_air = (p * inv_kb_cm3) / t;
        float ln_o2 = log({_f(_sg._O2_FRAC)} * n_air);
        float k1 = {_f(_sg._DMS_OH_ABS_A)} * exp(-{_f(_sg._DMS_OH_ABS_C)} / t);
        float xd = LN_ADD_DEN_A + {_f(_sg._DMS_OH_ADD_DEN_C)} / t + ln_o2;
        float log_den = max(0.0f, xd) + log(1.0f + exp(-abs(xd)));
        float k2 = exp(LN_ADD_A + {_f(_sg._DMS_OH_ADD_C)} / t + ln_o2 - log_den);

        float k_oh = (k1 + k2) * oh;
        float k_no3 = {_f(_sg._DMS_NO3_A)} * exp({_f(_sg._DMS_NO3_C)} / t) * no3;
        float k_dms = k_oh + k_no3;
        float f_so2 = (k1 + 0.75f * k2) / max(k1 + k2, {_f(_sg._TINY)});

        float phi_dms = phi_decay_f32(k_dms * dt);
        float dms_lost_oh = dms * k_oh * dt * phi_dms;
        float dms_lost_no3 = dms * k_no3 * dt * phi_dms;
        float dms_lost = dms_lost_oh + dms_lost_no3;

        float so2_from_dms = (dms_lost_oh * f_so2 + dms_lost_no3) * CONV_DMS_SO2;
        float h2so4_from_dms = dms_lost_oh * (1.0f - f_so2) * CONV_DMS_H2SO4;

        float k0 = {_f(_sg._SO2_OH_K0_300)} * pow(t / 300.0f, -{_f(_sg._SO2_OH_K0_N)});
        float hil = max(k0 * n_air / {_f(_sg._SO2_OH_KINF)}, {_f(_sg._TINY)});
        float lg10 = log(hil) * LOG10_E;
        float expo = 1.0f / (1.0f + lg10 * lg10);
        float k_so2 = (k0 * n_air / (1.0f + hil)) * pow({_f(_sg._SO2_OH_FC)}, expo) * oh * so2_oh_scale;

        float so2_avail = so2 + so2_from_dms;
        float so2_lost = so2_avail * neg_expm1_neg_f32(k_so2 * dt);
        float h2so4_from_so2 = so2_lost * CONV_SO2_H2SO4;

        dq_out[0 * ncell + idx] = -dms_lost * inv_dt;
        dq_out[1 * ncell + idx] = (so2_from_dms - so2_lost) * inv_dt;
        dq_out[2 * ncell + idx] = (h2so4_from_dms + h2so4_from_so2) * inv_dt;
        if (SOAG_IDX >= 0) {{
            dq_out[3 * ncell + idx] = soag_prod * clamp(p / {_f(_sg._P_REF)}, 0.0f, 1.0f);
        }}
    """
    kern = metal_kernel(
        name=f"jam_sulfur_gas_n{n_tr}_s{1 if soag_idx >= 0 else 0}",
        input_names=["meta_i", "params_f", "state_tr", "acc_in", "tp_in", "ox_in"],
        output_names=["dq_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern




def _get_aqueous_kernel(
    *,
    is_simple: bool,
    has_aq_pair: bool,
    so2_idx: int,
    ph_so4_indices: tuple[int, ...],
    as_num_idx: int,
    cs_num_idx: int,
):
    key = (
        "aqueous",
        is_simple,
        has_aq_pair,
        so2_idx,
        ph_so4_indices,
        as_num_idx,
        cs_num_idx,
    )
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    ph_sum_terms = " + ".join(
        f"(state_tr[{idx}u * ncell + idx] + dt * acc_in[{idx}u * ncell + idx])"
        for idx in ph_so4_indices
    )
    if is_simple:
        chem_body = f"""
            float rho_s = max(rho, {_f(_aq._RHO_MIN)});
            float n_air = rho_s * {_f(_aq._AVO_XTOC)} / mw_air;
            float h2o2_mf = h2o2 / max(n_air, {_f(_aq._TINY)});
            float h2o2_as_so2 = h2o2_mf * ({_f(_aq._MW_SO2)} / mw_air);
            float so2_ox = min(so2_pos, h2o2_as_so2);
            dso4 = rate_scale * so2_ox * conv_so2_so4;
        """
    else:
        chem_body = f"""
            float so4_tot = max({ph_sum_terms}, 0.0f);
            float rho_s = max(rho, {_f(_aq._RHO_MIN)});
            float qtp1 = 1.0f / temp - {_f(_aq._ZQ298)};
            float lwcl = max(lwc_incloud * rho_s * 1.0e-6f, {_f(_aq._TINY)});
            float lwcv = lwc_incloud * rho_s * 1.0e-3f;
            float fac1 = 1.0f / (lwcl * {_f(_aq._AVO)});

            float hp0 = {_f(_aq._ZHPBASE)} + so4_tot * 1000.0f / (max(lwc_incloud, {_f(_aq._TINY)}) * mw_so4);
            float rk = 8.0e4f * exp(-3650.0f * qtp1) / (0.1f + hp0);
            float rke = rk * fac1;
            float h_so2 = {_f(_aq._H_SO2_0)} * exp({_f(_aq._H_SO2_ACT)} * qtp1);
            float pfac = {_f(_aq._ZRGAS)} * lwcv * temp;
            float p_so2 = h_so2 * pfac;
            float f_so2 = p_so2 / (1.0f + p_so2);
            float h_h2o2 = 9.7e4f * exp(6600.0f * qtp1);
            float p_h2o2 = h_h2o2 * pfac;
            float f_h2o2 = p_h2o2 / (1.0f + p_h2o2);
            float rkh2o2 = rke * f_so2 * f_h2o2;

            float e1 = {_f(_aq._ZE1K)} * exp({_f(_aq._ZE1H)} * qtp1);
            float e3 = {_f(_aq._ZE3K)} * exp({_f(_aq._ZE3H)} * qtp1);
            float za = p_so2;
            float inv_1pza = 1.0f / (1.0f + za);
            float a21 = 4.39e11f * exp(-4131.0f / temp);
            float a22 = 2.56e3f * exp(-926.0f / temp);
            float ph_o3 = e1 * pfac;
            float f_o3 = ph_o3 / (1.0f + ph_o3);

            float so2m = so2_pos * (rho_s * ({_f(_aq._AVO_XTOC)} / {_f(_aq._MW_SO2)}));
            float so4m = so4_tot * (rho_s * {_f(_aq._AVO_XTOC)} / mw_so4);
            float h2o2m = h2o2;
            float zdt = dt / {_f(_aq._NITER)};

            #pragma clang loop unroll(full)
            for (int it = 0; it < {_aq._NITER}; ++it) {{
                float q_h = rkh2o2 * h2o2m;
                float so2mh = so2m * exp(-q_h * zdt);
                float dso2h = so2m - so2mh;
                h2o2m = max(h2o2m - dso2h, 0.0f);
                so4m += dso2h;

                float so2l = so2mh * fac1;
                float so4l = so4m * fac1;
                float zb = {_f(_aq._ZHPBASE)} + so4l;
                float zp = 0.5f * ((za * e3 - zb - za * zb) * inv_1pza);
                float zq = -za * e3 * (zb + so2l) * inv_1pza;
                float hp = -zp + sqrt(max(zp * zp - zq, 0.0f));
                float qhp = 1.0f / max(hp, {_f(_aq._TINY)});

                float a2 = (a21 + a22 * qhp) * fac1;
                float p_so2b = za * (1.0f + e3 * qhp);
                float f_so2b = p_so2b / (1.0f + p_so2b);
                float q_o = o3 * a2 * f_o3 * f_so2b;
                float so2mo = so2mh * exp(-q_o * zdt);
                so4m += (so2mh - so2mo);
                so2m = so2mo;
            }}
            float so2_rem = so2m * ({_f(_aq._MW_SO2)} / ({_f(_aq._AVO_XTOC)} * rho_s));
            float dso2tot = clamp(so2_pos - so2_rem, 0.0f, so2_pos);
            dso4 = rate_scale * dso2tot * conv_so2_so4;
        """

    if has_aq_pair:
        split_body = f"""
            float n_as = max(state_tr[{as_num_idx}u * ncell + idx] + dt * acc_in[{as_num_idx}u * ncell + idx], 0.0f);
            float n_cs = max(state_tr[{cs_num_idx}u * ncell + idx] + dt * acc_in[{cs_num_idx}u * ncell + idx], 0.0f);
            bool has_as = (n_as >= {_f(_aq._ZEPS_NUMBER)});
            bool has_cs = (n_cs >= {_f(_aq._ZEPS_NUMBER)});
            bool both = has_as && has_cs;
            float frac_as = both ? (n_as / (n_as + n_cs)) : (has_as ? 1.0f : 0.0f);
            dq_out[0 * ncell + idx] = so2_rate;
            dq_out[1 * ncell + idx] = so4_rate * frac_as;
            dq_out[2 * ncell + idx] = so4_rate * (1.0f - frac_as);
            dq_out[3 * ncell + idx] = ((!has_as) && (!has_cs)) ? (so4_rate * inv_cs_mass) : 0.0f;
        """
    else:
        split_body = """
            dq_out[0 * ncell + idx] = so2_rate;
            dq_out[1 * ncell + idx] = so4_rate;
        """

    n_out = 4 if has_aq_pair else 2
    zero_inactive = "\n            ".join(
        f"dq_out[{k} * ncell + idx] = 0.0f;" for k in range(n_out)
    )

    src = f"""
        uint idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        int cf_stride_ch = meta_i[1];
        if (idx >= ncell) return;

        float cf = clamp(cf_src[uint(cf_stride_ch) * ncell + idx], 0.0f, 1.0f);
        float cf_safe = max(cf, 1.0e-3f);
        float lwc_incloud = max(qc_in[idx], 0.0f) / cf_safe;
        if (!(cf > 0.0f && lwc_incloud > {_f(_aq._ZLWCMIN)})) {{
            {zero_inactive}
            return;
        }}

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float rate_scale = params_f[1];
        float mw_so4 = params_f[2];
        float conv_so2_so4 = params_f[3];
        float conv_so4_so2 = params_f[4];
        float mw_air = params_f[5];
        float inv_cs_mass = params_f[6];

        float so2_pos = max(state_tr[{so2_idx}u * ncell + idx] + dt * acc_in[{so2_idx}u * ncell + idx], 0.0f);
        float temp = tp_in[0 * ncell + idx];
        float rho = rho_in[idx];
        float o3 = max(ox_in[2 * ncell + idx], 0.0f);
        float h2o2 = max(ox_in[3 * ncell + idx], 0.0f);

        float dso4 = 0.0f;
        {chem_body}

        float so4_rate = cf * dso4 * inv_dt;
        float so2_rate = -so4_rate * conv_so4_so2;
        {split_body}
    """
    kern = metal_kernel(
        name=f"jam_aqueous_s{int(is_simple)}_p{int(has_aq_pair)}",
        input_names=[
            "meta_i",
            "params_f",
            "state_tr",
            "acc_in",
            "tp_in",
            "rho_in",
            "ox_in",
            "cf_src",
            "qc_in",
        ],
        output_names=["dq_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


