"""Apple Silicon Metal column kernel for the Lohmann two-moment cloud microphysics.

One GPU thread per atmospheric column runs the whole ECHAM6-HAM process chain
of ``cloud_microphysics_2m`` (sections 1 to 8) on the native ``(nlev, ncols)``
layout. Per-level carries, column integrals and the cloud-base run state stay
in registers, and the tendency assembly runs inline at each level, so the
column costs one dispatch.

The kernel covers the configuration of the aerosol-coupled hosts: Karcher &
Lohmann cirrus nucleation (``nic_cirrus == 2``) and the freezing aerosol that
the ice-nucleation kernel publishes. The mirror that feeds it is in
:mod:`jcm_metal.kernels.lohmann_2m`.
"""


from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.clouds.lohmann_2m.precip import _KK2000_CDNC_EXPO
from jcm.physics.clouds.lohmann_2m_params import CloudParams2M

from jcm_metal.runtime import metal_kernel, mx

_KERNEL_CACHE: dict[tuple[int, int, int, int], Any] = {}

#: Scheme parameters in the order the kernel reads them: ``(kernel variable,
#: CloudParams2M field)``. Only parameters the kernel uses are packed.
_PARAMETERS = (
    ("p_tmelt", "tmelt"),
    ("p_grav", "grav"),
    ("p_cthomi", "cthomi"),
    ("p_cn0s", "cn0s"),
    ("p_crhoi", "crhoi"),
    ("p_crhosno", "crhosno"),
    ("p_ccsaut", "ccsaut"),
    ("p_ccraut", "ccraut"),
    ("p_ceffmax", "ceffmax"),
    ("p_ceffmin", "ceffmin"),
    ("p_ccwmin", "ccwmin"),
    ("p_cqtmin", "cqtmin"),
    ("p_cvtfall", "cvtfall"),
    ("p_epsec", "epsec"),
    ("p_xsec", "xsec"),
    ("p_eps", "eps"),
    ("p_deps", "d_epsilon"),
    ("p_mi", "mi"),
    ("p_rivm1", "ri_vol_mean_1"),
    ("p_rivm2", "ri_vol_mean_2"),
    ("p_alfa1", "alfased_1"),
    ("p_alfa2", "alfased_2"),
    ("p_alfa3", "alfased_3"),
    ("p_beta1", "betased_1"),
    ("p_beta2", "betased_2"),
    ("p_beta3", "betased_3"),
    ("p_cdnc_up", "cdnc_min_upper"),
    ("p_cdnc_lo", "cdnc_min_lower"),
    ("p_rcd_max", "rcd_vol_max"),
    ("p_cdnc_fix", "cdnc_min_fixed"),
    ("p_act_smooth", "activation_smoothing"),
    ("p_icemin", "icemin"),
    ("p_icemax", "icemax"),
    ("p_fall", "fall"),
    ("p_eff2mvr", "conv_effr2mvr"),
    ("p_clc_min", "clc_min"),
    ("p_exm1_1", "exm1_1"),
    ("p_exp_1", "exp_1"),
    ("p_cdnc_expo", "ccraut_cdnc_expo"),
    ("p_fcolleff", "fact_coll_eff"),
    ("p_ftke", "fact_tke"),
    ("p_cauloc", "cauloc"),
    ("p_clmin", "clmin"),
    ("p_clmax", "clmax"),
    ("p_fact_pk", "fact_PK"),
    ("p_pow_pk", "pow_PK"),
    ("p_pirho_rcp", "pirho_rcp"),
    ("p_cap", "cap"),
    ("p_cons4", "cons4"),
    ("p_imm_du", "immersion_coefficient_dust"),
    ("p_imm_bc", "immersion_coefficient_bc"),
)

#: ``jcm.constants`` fields, packed after the parameters.
_CONSTANTS = (
    ("c_alhc", "alhc"),
    ("c_alhs", "alhs"),
    ("c_cpd", "cpd"),
    ("c_cpv", "cpv"),
    ("c_rd", "rd"),
    ("c_rv", "rv"),
    ("c_vtmpc1", "vtmpc1"),
    ("c_tmelt", "tmelt"),
    ("c_grav", "grav"),
    ("c_rgrav", "rgrav"),
    ("c_rhow", "rhow"),
    ("c_ak", "ak"),
    ("c_p0s1", "p0s1_bg"),
)


_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

constant float FLT_MIN_NORM = 1.17549435e-38f;
constant float FLT_EPS_F32 = 1.19209290e-7f;
constant float PI_F64 = 3.14159265358979323846f;
constant float ECHAM_EPS_F32 = 2.22044605e-16f;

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

inline float cbrt_pos_f32(float x) {
    if (!(x > 0.0f)) return 0.0f;
    if (x < 1.0e-20f) {
        return 1.0e-10f * pow(x * 1.0e30f, 1.0f / 3.0f);
    }
    return pow(x, 1.0f / 3.0f);
}

inline float safe_cbrt_quotient_f32(float num, float den, bool valid) {
    if (!valid || !(num > 0.0f) || !(den > 0.0f)) return 0.0f;
    return cbrt_pos_f32(num) / cbrt_pos_f32(den);
}

inline float es_water_f32(float temperature) {
    float t = clamp(temperature, 50.0f, 400.0f);
    float ln_es = (-6096.9385f / t + 21.2409642f
                   - 2.711193f * 0.01f * t
                   + 1.673952f * 1.0e-5f * t * t
                   + 2.433502f * log(t));
    return max(exp(ln_es), FLT_MIN_NORM);
}

inline float dlnes_water_f32(float temperature) {
    if (temperature < 50.0f || temperature > 400.0f) return 0.0f;
    float t = temperature;
    return 6096.9385f / (t * t) - 2.711193f * 0.01f + 1.673952f * 2.0e-5f * t + 2.433502f / t;
}

inline float es_ice_f32(float temperature) {
    float t = clamp(temperature, 50.0f, 400.0f);
    float ln_es = (-6024.5282f / t + 29.32707f
                   + 1.0613868f * 0.01f * t
                   - 1.3198825f * 1.0e-5f * t * t
                   - 0.49382577f * log(t));
    return max(exp(ln_es), FLT_MIN_NORM);
}

inline float dlnes_ice_f32(float temperature) {
    if (temperature < 50.0f || temperature > 400.0f) return 0.0f;
    float t = temperature;
    return 6024.5282f / (t * t) + 1.0613868f * 0.01f - 1.3198825f * 2.0e-5f * t - 0.49382577f / t;
}

inline float es_ua_f32(float temperature, float c_tmelt) {
    return (temperature <= c_tmelt) ? es_ice_f32(temperature) : es_water_f32(temperature);
}

inline float dlnes_ua_f32(float temperature, float c_tmelt) {
    return (temperature <= c_tmelt) ? dlnes_ice_f32(temperature) : dlnes_water_f32(temperature);
}

inline float qsat_from_es_f32(float es, float pressure, float rd_over_rv, float c_vtmpc1) {
    float x = min(es * rd_over_rv / max(pressure, 1.0e-3f), 0.5f);
    x = max(x, FLT_MIN_NORM);
    return x / (1.0f - c_vtmpc1 * x);
}

inline float dqsat_dT_from_es_f32(
    float es, float dlnes, float pressure, float rd_over_rv, float c_vtmpc1
) {
    float k = rd_over_rv / max(pressure, 1.0e-3f);
    bool uncapped = (es * k) < 0.5f;
    float x = uncapped ? (es * k) : 0.5f;
    float zcor = 1.0f / (1.0f - c_vtmpc1 * x);
    float x_over_es = uncapped ? k : (0.5f / es);
    return zcor * zcor * (es * dlnes) * x_over_es;
}

inline float gridbox_frac_falling_f32(
    float flux_above, float frac_above, float flux_level, float frac_level
) {
    float upd_above = (flux_above > flux_level) ? frac_above : frac_level;
    float tot_flux = flux_above + flux_level;
    if (!(tot_flux > 1.0e-9f)) return 0.0f;
    float w = (frac_level * flux_level + upd_above * flux_above) / max(tot_flux, 1.0e-9f);
    return clamp(w, 0.0f, 1.0f);
}

inline float cirrus_scrhom_f32(float t) {
    float tc = clamp(t, 170.0f, 240.0f);
    return 2.418f - tc / 245.68f;
}

inline float cirrus_pisat_f32(float t) {
    return 0.01f * pow(10.0f, 12.537f - 2663.5f / t);
}

inline float cirrus_taug_f32(float b, float y, float x0) {
    if (!(y > x0)) return 0.0f;
    const float SIX1 = 0.166666666f;
    const float SQ31 = 0.577350269f;
    float xs = min(y, 0.999f);
    float omx = 1.0f - xs;
    float omx0 = 1.0f - x0;
    float f1 = SIX1 * log((1.0f + xs + xs * xs) / (omx * omx));
    float f10 = SIX1 * log((1.0f + x0 + x0 * x0) / (omx0 * omx0));
    float f2 = SQ31 * atan(SQ31 * (1.0f + 2.0f * xs));
    float f20 = SQ31 * atan(SQ31 * (1.0f + 2.0f * x0));
    return (b + 1.0f) * (f1 - f10) + (b - 1.0f) * (f2 - f20);
}

inline void xfrzmstr_f32(
    float sice, float verv_cms, float apn_cm3, float t, float press, float dt,
    float p_cthomi, float p_eps, thread float& ri_m, thread float& nicex_m3
) {
    if (!(sice > 0.0f && t < p_cthomi && verv_cms > p_eps && apn_cm3 > 0.0f && verv_cms > 0.0f)) {
        ri_m = 0.0f;
        nicex_m3 = 0.0f;
        return;
    }
    const float RHOICE = 0.925f;
    const float PI_C = 3.1415927f;
    const float ALPHA = 0.5f;
    const float THIRD = 0.3333333f;
    const float RGAS = 8.3145e7f;
    const float BK = 1.3807e-16f;
    const float CPAIR = 1.00467e7f;
    const float HEAT = 2830.3e7f;
    const float AVOG = 6.02213e23f;
    const float GRAV = 981.0f;
    const float SVOL = 3.23e-23f;
    const float XMW = 2.992e-23f;
    const float XWW = 18.016f;
    const float XWA = 28.966f;
    const float TWOPI = 6.2831853f;
    const float VOLF = PI_C * RHOICE / 0.75f;

    float si = sice + 1.0f;
    float p_hpa = press * 0.01f;
    float coolr = GRAV * verv_cms / CPAIR;
    float tmin = max(t - coolr * dt, 170.0f);
    float scr_tmin = cirrus_scrhom_f32(tmin);
    float pice_t = cirrus_pisat_f32(t);
    float pw0 = si * pice_t;
    float pwcr_tmin = pw0 * pow(tmin / t, 3.5f);
    float pisat_tmin = cirrus_pisat_f32(tmin);
    if (!((pwcr_tmin / pisat_tmin) >= scr_tmin)) {
        ri_m = 0.0f;
        nicex_m3 = 0.0f;
        return;
    }

    float scr_t = cirrus_scrhom_f32(t);
    float temp_f, scr_f, pice_f, pw_f, pwcr_f;
    if (si >= scr_t) {
        temp_f = t;
        scr_f = scr_t;
        pice_f = pice_t;
        pw_f = scr_t * pice_t;
        pwcr_f = pw_f;
    } else {
        float sl = (t - 170.0f) / 120.0f;
        bool hit = false;
        temp_f = t;
        scr_f = scr_t;
        pice_f = pice_t;
        pw_f = pw0;
        pwcr_f = pw0;
        for (int ki = 1; ki <= 121; ++ki) {
            float tk = t - sl * float(ki - 1);
            float sk = cirrus_scrhom_f32(tk);
            float pik = cirrus_pisat_f32(tk);
            float pwk = pw0 * pow(tk / t, 3.5f);
            if ((pwk / pik) >= sk) {
                hit = true;
                temp_f = tk;
                scr_f = sk;
                pice_f = pik;
                pw_f = pw0;
                pwcr_f = pwk;
                break;
            }
        }
        if (!hit) {
            ri_m = 0.0f;
            nicex_m3 = 0.0f;
            return;
        }
    }

    float pcr = p_hpa * pwcr_f / pw_f;
    float ccr = apn_cm3 * pwcr_f / pw_f;
    float ctau = max(2260.0f - 10.0f * temp_f, 100.0f);
    float dlnjdt = fabs(4.37f - 0.03f * temp_f);
    float tau = 1.0f / (ctau * dlnjdt * coolr);
    float diffc = 4.0122e-3f * pow(temp_f, 1.94f) / pcr;
    float bkt = BK * temp_f;
    float vth = sqrt(8.0f * bkt / (PI_C * XMW));
    float cisat = 1.0e3f * pice_f / bkt;
    float theta = HEAT * XWW / (RGAS * temp_f);
    float a1 = (theta / CPAIR - XWA / RGAS) * (GRAV / temp_f);
    float a2 = 1.0f / cisat;
    float a3 = 0.001f * (XWW * XWW) * (HEAT * HEAT) / (AVOG * XWA * pcr * temp_f * CPAIR);
    float b1 = SVOL * 0.25f * ALPHA * vth * cisat * (scr_f - 1.0f);
    float b2 = 0.25f * ALPHA * vth / diffc;
    float phi = verv_cms * a1 * scr_f / (a2 + a3 * scr_f);

    float ratio_b = b2 / (TWOPI * b1);
    float ci = min(SVOL * (ratio_b * sqrt(ratio_b)) * phi / sqrt(tau), ccr);
    float xmihat = XMW * PI_C * phi * tau / 6.0f;
    float rihat = pow(xmihat / (VOLF * ci), THIRD);

    float xmi0 = VOLF * ci * (rihat * rihat * rihat);
    float xmimax = xmi0 + XMW * cisat * (scr_f - 1.0f);
    float rimax = pow(xmimax / (VOLF * ci), THIRD);

    float tgrow = 0.75f / (PI_C * diffc * ci * rimax);
    float zf = tgrow / dt;
    float xmfp = 3.0f * diffc / vth;
    float beta = xmfp / (0.75f * ALPHA * rimax);
    float x0 = rihat / rimax;

    float x = x0;
    for (int ix = 0; ix <= 100; ++ix) {
        float xg = 1.0f - 0.01f * float(ix);
        if (xg < x0) break;
        if (zf * cirrus_taug_f32(beta, xg, x0) <= 1.0f) {
            x = xg;
            break;
        }
    }
    float ri = x * rimax;
    ri_m = ri * 1.0e-2f;
    nicex_m3 = ci * 1.0e6f;
}
"""



def _as_f32_mx(x: Any):
    if isinstance(x, mx.array):
        return x if x.dtype == mx.float32 else x.astype(mx.float32)
    arr = np.array(x, copy=False)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.flags.c_contiguous:
        return mx.from_dlpack(arr)
    return mx.array(arr)


def _get_2m_kernel(
    nlev: int,
    ldyn_cdnc_min: int,
    pub_wetdep: int,
    mlx_split: int,
):
    """Build the kernel for one level count and variant (cached).

    ``mlx_split`` 1 reads a packed ``in_3d`` stack made by a JAX prep function;
    2 reads the fields the other kernels left on the GPU directly.
    """
    key = (nlev, ldyn_cdnc_min, pub_wetdep, mlx_split)
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    if mlx_split == 2:
        header_in_src = """
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;
        uint qc_idx_m = uint(meta_i[1]);
        uint qi_idx_m = uint(meta_i[2]);
        uint qnc_idx_m = uint(meta_i[3]);
        uint qni_idx_m = uint(meta_i[4]);
        uint q_spos = uint(meta_i[5]);
        uint qc_spos = uint(meta_i[6]);
        uint qi_spos = uint(meta_i[7]);
        uint qnc_spos = uint(meta_i[8]);
        uint qni_spos = uint(meta_i[9]);
        int has_conv_flag = meta_i[10];
        int has_inv_flag = meta_i[11];
        int jbmin_i = meta_i[12];
        int jbmax_i = meta_i[13];
        int has_pend_flag = meta_i[14];
        """
        conv_base_src = """
        bool has_conv_base = (has_conv_flag != 0) && (conv_i32[0 * ncols + col] > 0);
        uint safe_base_u = (has_conv_flag != 0)
            ? uint(clamp(conv_i32[1 * ncols + col], 0, NLEV - 1))
            : 0u;
        float conv_base_act = cdncact_in[safe_base_u * ncols + col];
        int jb_col = (has_inv_flag != 0) ? inv_lvl_in[col] : -999;
        """
        read_tqp_src = """
            float t_n_k = tp_in[0 * plane + idx];
            float p_k = tp_in[1 * plane + idx];
            float q_n_k = q_in[idx];
            float t_m1_k = use_carry ? pps_t_in[idx] : t_n_k;
            float q_m1_k = use_carry ? max(pps_sync[q_spos * plane + idx], 0.0f) : q_n_k;
        """
        read_k_src = """
            float x_qc_k = state_tr[qc_idx_m * plane + idx];
            float x_qi_k = state_tr[qi_idx_m * plane + idx];
            float x_qnc_k = state_tr[qnc_idx_m * plane + idx];
            float x_qni_k = state_tr[qni_idx_m * plane + idx];
            float qc_m1_k = use_carry ? max(pps_sync[qc_spos * plane + idx], 0.0f) : x_qc_k;
            float qi_m1_k = use_carry ? max(pps_sync[qi_spos * plane + idx], 0.0f) : x_qi_k;
            float qnc_m1_k = use_carry ? max(pps_sync[qnc_spos * plane + idx], 0.0f) : x_qnc_k;
            float qni_m1_k = use_carry ? max(pps_sync[qni_spos * plane + idx], 0.0f) : x_qni_k;
            float cf_in_k = cf_in[idx];
            float tv_m1_k = t_m1_k * (1.0f + c_vtmpc1 * q_m1_k - (qc_m1_k + qi_m1_k));
            float rho_k = p_k / (c_rd * tv_m1_k);
            float dz_k = (diag_rho_in[idx] * dz_in[idx]) / rho_k;
            float tke_k = tke_in[idx];
            float act_pot_k = cdncact_in[idx];
            float dT_up_k = (t_n_k - t_m1_k) + dt * acc_t_in[idx];
            float dq_up_k = (q_n_k - q_m1_k) + dt * acc_q_in[idx];
            float det_qc_k = (has_conv_flag != 0) ? (dt * conv_out3d[4 * plane + idx]) : 0.0f;
            float det_qi_k = (has_conv_flag != 0) ? (dt * conv_out3d[5 * plane + idx]) : 0.0f;
            float acc_qc_k = acc_tr[qc_idx_m * plane + idx]
                + ((has_pend_flag != 0) ? pend_qci[0 * plane + idx] : 0.0f);
            float acc_qi_k = acc_tr[qi_idx_m * plane + idx]
                + ((has_pend_flag != 0) ? pend_qci[1 * plane + idx] : 0.0f);
            float dqc_up_k = (x_qc_k - qc_m1_k) + (dt * acc_qc_k - det_qc_k);
            float dqi_up_k = (x_qi_k - qi_m1_k) + (dt * acc_qi_k - det_qi_k);
            float dqnc_up_k = (x_qnc_k - qnc_m1_k) + dt * acc_tr[qnc_idx_m * plane + idx];
            float dqni_up_k = (x_qni_k - qni_m1_k) + dt * acc_tr[qni_idx_m * plane + idx];
            float papnx_or_inpdep_k = ice_nuc_in[8 * plane + idx];
            float vervel_k = omega_in[idx];
            bool zauloc_off_k = (has_inv_flag != 0)
                && (jb_col >= jbmin_i) && (jb_col <= jbmax_i)
                && (vervel_k > 0.0f) && (k == jb_col || k == (jb_col + 1));
            float cf_prev_k = cf_prev_in[idx];
        """
        scan_base_cond_src = "cf_in[uint(kb + 1) * ncols + col] >= p_epsec"
        read_base_head_src = """
                    float tm1_b = use_carry ? pps_t_in[b_idx] : tp_in[0 * plane + b_idx];
                    if (tm1_b > p_cthomi) {
                        float qm1_b = use_carry
                            ? max(pps_sync[q_spos * plane + b_idx], 0.0f)
                            : q_in[b_idx];
                        float p_b = tp_in[1 * plane + b_idx];
                        float cf_b = cf_in[b_idx];
        """
        read_base_src = """
                        float xqc_b = state_tr[qc_idx_m * plane + b_idx];
                        float xqi_b = state_tr[qi_idx_m * plane + b_idx];
                        float xqnc_b = state_tr[qnc_idx_m * plane + b_idx];
                        float qcm1_b = use_carry ? max(pps_sync[qc_spos * plane + b_idx], 0.0f) : xqc_b;
                        float qim1_b = use_carry ? max(pps_sync[qi_spos * plane + b_idx], 0.0f) : xqi_b;
                        float qncm1_b = use_carry ? max(pps_sync[qnc_spos * plane + b_idx], 0.0f) : xqnc_b;
                        float tv_b = tm1_b * (1.0f + c_vtmpc1 * qm1_b - (qcm1_b + qim1_b));
                        float rho_b = p_b / (c_rd * tv_b);
                        float apot_b = cdncact_in[b_idx];
                        float det_qcb = (has_conv_flag != 0) ? (dt * conv_out3d[4 * plane + b_idx]) : 0.0f;
                        float acc_qcb = acc_tr[qc_idx_m * plane + b_idx]
                            + ((has_pend_flag != 0) ? pend_qci[0 * plane + b_idx] : 0.0f);
                        float dqc_b = (xqc_b - qcm1_b) + (dt * acc_qcb - det_qcb);
                        float dqnc_b = (xqnc_b - qncm1_b) + dt * acc_tr[qnc_idx_m * plane + b_idx];
                        float cfprev_b = cf_prev_in[b_idx];
        """
        live_out_src = """
            float qnc_post_k = max(qnc_raw_k + dt * dqncdt_k, 0.0f);
            live_3d[0 * plane + idx] = dtedt_fin;
            live_3d[1 * plane + idx] = dqdt_k;
            live_3d[2 * plane + idx] = cf_out;
            live_3d[3 * plane + idx] = qnc_post_k * diag_rho_in[idx];
            if (PUB_WETDEP != 0) {
                out_3d[23 * plane + idx] = x_qnc_k;
                out_3d[24 * plane + idx] = x_qni_k;
            }
        """
    else:
        header_in_src = """
        uint ncols = uint(ncols_buf[0]);
        if (col >= ncols) return;
        """
        conv_base_src = """
        uint safe_base_u = uint(clamp(int(in_col[0 * ncols + col]), 0, NLEV - 1));
        float conv_base_act = cdncact_in[safe_base_u * ncols + col];
        bool has_conv_base = (in_col[1 * ncols + col] > 0.5f);
        """
        read_tqp_src = """
            float t_m1_k = in_3d[0 * plane + idx];
            float q_m1_k = in_3d[1 * plane + idx];
            float p_k = in_3d[2 * plane + idx];
        """
        read_k_src = """
            float x_qc_k = x_cld[0 * plane + idx];
            float x_qi_k = x_cld[1 * plane + idx];
            float x_qnc_k = x_cld[2 * plane + idx];
            float x_qni_k = x_cld[3 * plane + idx];
            float qc_m1_k = use_carry ? in_3d[3 * plane + idx] : x_qc_k;
            float qi_m1_k = use_carry ? in_3d[4 * plane + idx] : x_qi_k;
            float qnc_m1_k = use_carry ? in_3d[5 * plane + idx] : x_qnc_k;
            float qni_m1_k = use_carry ? in_3d[6 * plane + idx] : x_qni_k;
            float cf_in_k = in_3d[7 * plane + idx];
            float tv_m1_k = t_m1_k * (1.0f + c_vtmpc1 * q_m1_k - (qc_m1_k + qi_m1_k));
            float rho_k = p_k / (c_rd * tv_m1_k);
            float dz_k = in_3d[8 * plane + idx] / rho_k;
            float tke_k = in_3d[9 * plane + idx];
            float act_pot_k = cdncact_in[idx];
            float dT_up_k = in_3d[10 * plane + idx];
            float dq_up_k = in_3d[11 * plane + idx];
            float det_qc_k = in_3d[12 * plane + idx];
            float det_qi_k = in_3d[13 * plane + idx];
            float dqc_up_k = (x_qc_k - qc_m1_k) + (dt * p_cld[0 * plane + idx] - det_qc_k);
            float dqi_up_k = (x_qi_k - qi_m1_k) + (dt * p_cld[1 * plane + idx] - det_qi_k);
            float dqnc_up_k = (x_qnc_k - qnc_m1_k) + dt * p_cld[2 * plane + idx];
            float dqni_up_k = (x_qni_k - qni_m1_k) + dt * p_cld[3 * plane + idx];
            float papnx_or_inpdep_k = ice_nuc_in[8 * plane + idx];
            float vervel_k = in_3d[14 * plane + idx];
            bool zauloc_off_k = (in_3d[15 * plane + idx] > 0.5f);
            float cf_prev_k = in_3d[16 * plane + idx];
        """
        scan_base_cond_src = "in_3d[7 * plane + uint(kb + 1) * ncols + col] >= p_epsec"
        read_base_head_src = """
                    float tm1_b = in_3d[0 * plane + b_idx];
                    if (tm1_b > p_cthomi) {
                        float qm1_b = in_3d[1 * plane + b_idx];
                        float p_b = in_3d[2 * plane + b_idx];
                        float cf_b = in_3d[7 * plane + b_idx];
        """
        read_base_src = """
                        float xqc_b = x_cld[0 * plane + b_idx];
                        float xqi_b = x_cld[1 * plane + b_idx];
                        float xqnc_b = x_cld[2 * plane + b_idx];
                        float qcm1_b = use_carry ? in_3d[3 * plane + b_idx] : xqc_b;
                        float qim1_b = use_carry ? in_3d[4 * plane + b_idx] : xqi_b;
                        float qncm1_b = use_carry ? in_3d[5 * plane + b_idx] : xqnc_b;
                        float tv_b = tm1_b * (1.0f + c_vtmpc1 * qm1_b - (qcm1_b + qim1_b));
                        float rho_b = p_b / (c_rd * tv_b);
                        float apot_b = cdncact_in[b_idx];
                        float dqc_b = (xqc_b - qcm1_b) + (dt * p_cld[0 * plane + b_idx] - in_3d[12 * plane + b_idx]);
                        float dqnc_b = (xqnc_b - qncm1_b) + dt * p_cld[2 * plane + b_idx];
                        float cfprev_b = in_3d[16 * plane + b_idx];
        """
        live_out_src = """
            float qnc_post_k = max(qnc_raw_k + dt * dqncdt_k, 0.0f);
            live_3d[0 * plane + idx] = dtedt_fin;
            live_3d[1 * plane + idx] = dqdt_k;
            live_3d[2 * plane + idx] = cf_out;
            live_3d[3 * plane + idx] = qnc_post_k * diag_rho_in[idx];
            if (PUB_WETDEP != 0) {
                out_3d[23 * plane + idx] = x_qnc_k;
                out_3d[24 * plane + idx] = x_qni_k;
            }
        """

    # The eight freezing-aerosol fields the ice-nucleation kernel leaves in
    # ``ice_nuc_in`` (slots 0-7; slot 8 is the cirrus aerosol number).
    frz0_src = "\n".join(
        f"{name}_k = ice_nuc_in[{slot} * plane + idx];"
        for slot, name in enumerate(
            ("fdusol", "fduai", "fduci", "fbcsol", "fbcins",
             "rwki", "rwai", "rwci")))

    unpack = "\n".join(
        f"        float {name} = params_f[{i}];"
        for i, (name, _) in enumerate(_PARAMETERS + _CONSTANTS, start=1))
    carry = 1 + len(_PARAMETERS) + len(_CONSTANTS)

    src = f"""
        const int NLEV = {nlev};
        const int LDYN_CDNC = {ldyn_cdnc_min};
        const int PUB_WETDEP = {pub_wetdep};

        uint col = thread_position_in_grid.x;
        {header_in_src}
        uint plane = uint(NLEV) * ncols;

        // Packed scheme parameters and live jcm.constants (see pack_params_f).
        float dt = params_f[0];
{unpack}
        bool use_carry = (params_f[{carry}] > 0.5f);

        float rd_over_rv = c_rd / c_rv;
        float rv_over_rd = c_rv / c_rd;
        float ztmst = dt;
        float ztmst_rcp = 1.0f / max(ztmst, p_eps);
        float zcons2 = ztmst_rcp * c_rgrav;
        float zcons3 = 1.0f / pow(PI_F64 * p_crhosno * p_cn0s * pow(p_cvtfall, 1.0f / 1.16f), 0.25f);
        float inv_pow_pk = 1.0f / p_pow_pk;
        float detr_icnc_prefac = p_eff2mvr * pow(0.5e-2f, p_pow_pk) * 1000.0f / p_fact_pk;
        float dyn_cdnc_prefac = pow(p_rcd_max, -3.0f) * (3.0f / (4.0f * PI_F64 * c_rhow));

        auto eval_min_cdnc = [&](float pxwat) -> float {{
            if (LDYN_CDNC != 0) {{
                return clamp(dyn_cdnc_prefac * pxwat, p_cdnc_lo, p_cdnc_up);
            }}
            return p_cdnc_fix * 1.0e6f;
        }};

        auto eval_eff_ice_um = [&](float pxice_gm3, float picnc) -> float {{
            if (!(pxice_gm3 > 0.0f)) return 0.0f;
            float base = pxice_gm3 / max(p_fact_pk * max(picnc, p_eps), p_eps);
            return 0.5e4f * pow(max(base, p_deps), inv_pow_pk);
        }};

        auto eval_rvol_schumann = [&](float pxice_gm3, float picnc) -> float {{
            float reff = clamp(eval_eff_ice_um(pxice_gm3, picnc), p_ceffmin, p_ceffmax);
            return max(1.0e-6f, p_eff2mvr * 1.0e-6f * reff);
        }};

        auto eval_rvol_plate = [&](float pxice_gm3, float picnc) -> float {{
            float reff = clamp(eval_eff_ice_um(pxice_gm3, picnc), p_ceffmin, p_ceffmax);
            float zrih = -2261.0f + sqrt(5113188.0f + 2809.0f * (reff * reff * reff));
            return 1.0e-6f * pow(max(zrih, p_eps), 1.0f / 3.0f);
        }};

        {conv_base_src}

        // Carry state across levels 0 .. NLEV-1.
        float rain_flux = 0.0f;
        float snow_flux = 0.0f;
        float ice_flux = 0.0f;
        float ice_flux_n = 0.0f;
        float falling_ice_frac = 0.0f;
        float precip_cover = 0.0f;

        // Column-integrated rate accumulators.
        float acc_rain_warm = 0.0f;
        float acc_rain_melt = 0.0f;
        float acc_autoconv = 0.0f;
        float acc_accretn = 0.0f;
        float acc_wbf = 0.0f;
        float acc_neg_repair = 0.0f;

        // Cloud-base run state for Section-1 stratiform activation (0 arrays!).
        int cur_run_base = -1;
        float cur_run_cdnc = -1.0f;

        for (int k = 0; k < NLEV; ++k) {{
            uint idx = uint(k) * ncols + col;
            bool is_bottom_k = (k == (NLEV - 1));

            {read_tqp_src}
            {read_k_src}

            float cf_k = cf_in_k;
            float zxtec_k = det_qc_k + det_qi_k;
            float qc_prov_k = qc_m1_k + (dqc_up_k + det_qc_k);
            float qi_prov_k = qi_m1_k + (dqi_up_k + det_qi_k);
            float qnc_raw_k = qnc_m1_k + dqnc_up_k;
            float qni_raw_k = qni_m1_k + dqni_up_k;

            float inv_cp = 1.0f / (c_cpd + (c_cpv - c_cpd) * max(q_m1_k, 0.0f));
            float lvdcp_k = c_alhc * inv_cp;
            float lsdcp_k = c_alhs * inv_cp;
            float inv_rho_k = 1.0f / max(rho_k, FLT_EPS_F32);

            float cdnc0_raw_k = max(qnc_raw_k * rho_k, p_cqtmin);
            float icnc0_k = max(qni_raw_k * rho_k, p_cqtmin);

            float qc_ic_entry = (cf_k > p_epsec)
                ? ((qc_m1_k + dqc_up_k) / max(cf_k, p_epsec) * rho_k)
                : 0.0f;
            float cdnc_min_entry = eval_min_cdnc(qc_ic_entry);

            // Step-start saturation thermodynamics (Section 1).
            float es_cap = 0.5f * p_k * rv_over_rd;
            float esw_fit = es_water_f32(t_m1_k);
            float esi_fit = es_ua_f32(t_m1_k, c_tmelt);
            float esw_k = min(esw_fit, es_cap);
            float esi_k = min(esi_fit, es_cap);
            float dlnes_w = dlnes_water_f32(t_m1_k);
            float dlnes_i = dlnes_ua_f32(t_m1_k, c_tmelt);
            float qsw_k = qsat_from_es_f32(esw_fit, p_k, rd_over_rv, c_vtmpc1);
            float qsi_k = qsat_from_es_f32(esi_fit, p_k, rd_over_rv, c_vtmpc1);
            float dqsw_k = (esw_fit < es_cap)
                ? dqsat_dT_from_es_f32(esw_fit, dlnes_w, p_k, rd_over_rv, c_vtmpc1)
                : 0.0f;
            float dqsi_k = (esi_fit < es_cap)
                ? dqsat_dT_from_es_f32(esi_fit, dlnes_i, p_k, rd_over_rv, c_vtmpc1)
                : 0.0f;

            float subice_k = min(q_m1_k / max(qsi_k, p_epsec) - 1.0f, 0.0f);
            float subwat_k = min(q_m1_k / max(qsw_k, p_epsec) - 1.0f, 0.0f);

            float t_safe = max(t_m1_k, 1.0f);
            float zdv = 2.21f / max(p_k, p_epsec);
            float zast = c_alhc * (c_alhc / (c_rv * t_safe) - 1.0f) / (t_safe * 0.024f);
            float zbst = c_rv * t_m1_k / max(zdv * esw_k, p_epsec);
            float thermo_k = zast + zbst;

            float zkair = 4.1867e-3f * (5.69f + 0.017f * (t_m1_k - c_tmelt));
            float zeta_a = 1.0f / max(q_m1_k, p_eps) + lsdcp_k * c_alhc / (c_rv * t_safe * t_safe);
            float zeta_b = c_grav * (lvdcp_k * c_rd / c_rv / t_safe - 1.0f) / (c_rd * t_safe);
            float zeta_c = 1.0f / max(
                p_crhoi * (c_alhs * c_alhs) / (max(zkair, p_epsec) * c_rv * t_safe * t_safe)
                + p_crhoi * c_rv * t_safe / max(esi_k * zdv, p_epsec),
                p_epsec
            );
            float eta_k = (zeta_a / zeta_b * zeta_c) * 4.0f * PI_F64 * p_crhoi * p_cap * inv_rho_k;

            float turb_verv = (!is_bottom_k && tke_k > 0.0f)
                ? (100.0f * p_ftke * sqrt(tke_k))
                : 0.0f;
            float verv_k = turb_verv - 100.0f * vervel_k / (c_grav * rho_k);

            float dt_rid = min(t_m1_k - p_tmelt, 0.0f);
            float reff_rid = max(23.2f * exp(0.015f * dt_rid), 1.0f);
            float zrid_k = max(1.0e-6f, p_eff2mvr * 1.0e-6f * reff_rid);

            float zxip1_sec1 = max(qi_m1_k + dqi_up_k, 0.0f);
            float ice_gm3_sec1 = 1000.0f * zxip1_sec1 * rho_k / max(cf_k, p_clc_min);
            float zrice_sec1 = eval_rvol_schumann(ice_gm3_sec1, icnc0_k);
            float zvervmax_sec1 = ((esw_k - esi_k) / max(esi_k, p_eps)) * icnc0_k * zrice_sec1 * eta_k;
            bool lo2_2d = (0.01f * verv_k) < zvervmax_sec1;

            // Detrained crystal number znidetr.
            bool ll_cv = (zxtec_k > 0.0f) && (
                (t_m1_k < p_cthomi) || ((t_m1_k < p_tmelt) && lo2_2d)
            );
            float znidetr_k = p_cqtmin;
            if (ll_cv && (cf_k > p_clc_min)) {{
                float num_det = detr_icnc_prefac * rho_k * zxtec_k / (max(cf_k, p_clc_min) * pow(zrid_k, p_pow_pk));
                znidetr_k = max(max(num_det, 0.0f), p_cqtmin);
            }}

            // Section-1 stratiform activation at cloud base (scalar run tracker).
            float cdnc0_k = cdnc0_raw_k;
            if (cf_k < p_epsec) {{
                cur_run_base = -1;
                cur_run_cdnc = -1.0f;
            }} else {{
                if (cur_run_base < 0) {{
                    int kb = k;
                    while ((kb + 1) < NLEV && ({scan_base_cond_src})) {{
                        ++kb;
                    }}
                    cur_run_base = kb;
                    uint b_idx = uint(kb) * ncols + col;
                    {read_base_head_src}
                        {read_base_src}
                        float cdnc_raw_b = max((qncm1_b + dqnc_b) * rho_b, p_cqtmin);
                        float qcic_b = (cf_b > p_epsec)
                            ? ((qcm1_b + dqc_b) / max(cf_b, p_epsec) * rho_b)
                            : 0.0f;
                        float cmin_b = eval_min_cdnc(qcic_b);
                        float qsw_b = qsat_from_es_f32(es_water_f32(tm1_b), p_b, rd_over_rv, c_vtmpc1);
                        float wsus_b = qm1_b / max(qsw_b, p_epsec) - 1.0f;
                        bool trig_b = (cdnc_raw_b <= cmin_b)
                            || (dqc_b > 0.0f)
                            || (cf_b > cfprev_b)
                            || (wsus_b > p_eps);
                        float nact_b = trig_b ? max(apot_b - cdnc_raw_b, 0.0f) : 0.0f;
                        cur_run_cdnc = (nact_b > 0.0f) ? (cdnc_raw_b + nact_b) : -1.0f;
                    }} else {{
                        cur_run_cdnc = -1.0f;
                    }}
                }}
                if (cur_run_cdnc >= 0.0f) {{
                    cdnc0_k = cur_run_cdnc;
                }}
            }}

            // Section-1 convective detrainment droplet number + minimum_CDNC floor.
            bool ll3_cv = has_conv_base && (zxtec_k > 0.0f) && (
                (t_m1_k > p_tmelt) || ((t_m1_k > p_cthomi) && (t_m1_k < p_tmelt) && (!lo2_2d))
            );
            float det_dn = ll3_cv ? max(min(act_pot_k, conv_base_act), 0.0f) : 0.0f;
            float det_lwc = ll3_cv ? zxtec_k : 0.0f;
            float strat_liq = qc_m1_k + dqc_up_k;
            float strat_lwc = ((cf_k >= p_epsec) && (strat_liq >= p_epsec))
                ? (strat_liq / max(cf_k, p_epsec))
                : 0.0f;
            float blended_dn = (cdnc0_k * strat_lwc + det_dn * det_lwc) / max(strat_lwc + det_lwc, p_epsec);
            cdnc0_k = max(max(max(cdnc0_k, blended_dn), p_cqtmin), cdnc_min_entry);

            float visc_k = (1.512f + 0.0052f * (t_m1_k - 233.15f)) * 1.0e-5f;
            float dp_k = rho_k * p_grav * dz_k;
            float dpg_k = dp_k * c_rgrav;
            float zqrho_k = 1.3f * inv_rho_k;
            float adc_k = pow(p_k / 30000.0f, -0.178f) * pow(t_m1_k / 233.0f, -0.394f);
            bool melt_k = t_m1_k > p_tmelt;

            // Kaercher-Lohmann cirrus homogeneous nucleation.
            float cirrus_pnicex_k = 0.0f;
            float cirrus_avail_k = 0.0f;
            float zninucl_k = 0.0f;
            float zqinucl_k = 0.0f;
            float sice_k = max(q_m1_k / max(qsi_k, p_eps) - 1.0f, 0.0f);
            float zicncq_early = icnc0_k + znidetr_k;
            float apn_cm3 = max(1.0e-6f * (papnx_or_inpdep_k - zicncq_early), 1.0e-6f);
            float cir_ri_raw = 0.0f;
            xfrzmstr_f32(
                sice_k, verv_k, apn_cm3, t_m1_k, p_k, dt,
                p_cthomi, p_eps, cir_ri_raw, cirrus_pnicex_k
            );
            cirrus_avail_k = apn_cm3 * 1.0e6f;
            zninucl_k = min(cirrus_pnicex_k, cirrus_avail_k);

            // karcher_lohmann_deposition_rate
            float zri = max((cir_ri_raw >= p_epsec) ? cir_ri_raw : zrid_k, 1.0e-6f);
            bool ll_ice_kl = (qi_m1_k > 0.0f) && (cf_k > p_clc_min);
            float icnc_bef = zicncq_early + zninucl_k;
            float icnc_fl = ll_ice_kl ? max(icnc_bef, p_icemin) : icnc_bef;
            float zmmean_kl = ll_ice_kl
                ? max(rho_k * qi_m1_k / (max(icnc_fl, p_eps) * max(cf_k, p_clc_min)), p_mi)
                : p_mi;
            bool sm_kl = zmmean_kl < p_rivm1;
            bool md_kl = (!sm_kl) && (zmmean_kl < p_rivm2);
            float al_kl = md_kl ? p_alfa3 : (sm_kl ? p_alfa1 : p_alfa2);
            float be_kl = md_kl ? p_beta3 : (sm_kl ? p_beta1 : p_beta2);
            float xifall_kl = p_fall * al_kl * pow(zmmean_kl, be_kl) * adc_k;
            float zastbsti = (c_alhs * (c_alhs / (c_rv * t_m1_k) - 1.0f) / (zkair * t_m1_k)
                              + c_rv * t_m1_k / max(zdv * esi_k, p_epsec));
            float zgtp = 1.0f / (rho_k * zastbsti);
            float zvth = sqrt(8.0f * 1.38e-23f * t_m1_k / (PI_F64 * 2.992e-26f));
            float zb2 = 0.25f * 0.5f * zvth / zdv;
            float zfuchs = 1.0f / (1.0f + zb2 * zri);
            float zre = 2.0f * rho_k * zri * xifall_kl / visc_k;
            float zfre = ll_ice_kl ? (1.0f + 0.229f * sqrt(max(zre, 0.0f))) : 1.0f;
            zqinucl_k = 4.0f * PI_F64 * zri * sice_k * icnc_fl * zfre * zgtp * zfuchs * 0.5f * dt;
            zqinucl_k = max(min(zqinucl_k, q_m1_k - qsi_k), -qi_m1_k);

            // 3.1a Melt falling snow/ice flux entering the level.
            float ztdif_mlt = max(0.0f, t_m1_k - c_tmelt);
            float melt_cap_a = zcons2 * ztdif_mlt * dp_k / max(lsdcp_k - lvdcp_k, p_eps);
            float snow_mlt_flx = min(p_xsec * snow_flux, melt_cap_a);
            rain_flux += snow_mlt_flx;
            snow_flux -= snow_mlt_flx;
            float psmlt_a = ztmst * c_grav * snow_mlt_flx / max(dp_k, p_eps);
            float ice_mlt_flx = min(p_xsec * ice_flux, melt_cap_a);
            float ice_mlt_flx_n = (ice_flux > 1.0e-9f)
                ? (ice_flux_n * ice_mlt_flx / max(ice_flux, 1.0e-9f))
                : 0.0f;
            ice_flux -= ice_mlt_flx;
            ice_flux_n -= ice_mlt_flx_n;
            if (ice_flux < p_epsec) ice_flux_n = 0.0f;
            float pximlt_k = ztmst * c_grav * ice_mlt_flx / max(dp_k, p_eps);

            // 3.1b Melt in-cloud ice already present this level.
            float pre_sed_ice_tend = dqi_up_k / dt;
            float ice_cand_mlt = max(qi_m1_k + ztmst * pre_sed_ice_tend, 0.0f);
            float pimlt_k = melt_k ? ice_cand_mlt : 0.0f;
            float ice_tend_pre_sed = pre_sed_ice_tend - ztmst_rcp * pimlt_k;
            float icnc_premelt_k = melt_k ? p_icemin : icnc0_k;
            float cdnc_melt = cdnc0_k + (melt_k ? icnc0_k : 0.0f);
            float zxip1_pre_sed = max(qi_m1_k + dt * ice_tend_pre_sed, 0.0f);

            // 3.2/3.3 Sublimation of snow/falling ice + rain evaporation.
            bool precip_mask = precip_cover > 0.0f;
            bool fall_ice_mask = falling_ice_frac > 0.0f;
            float sub_den = ((1.0f / (2.43e-2f * c_rv)) * (lsdcp_k * lsdcp_k) / max(t_m1_k * t_m1_k, p_eps)
                             + (1.0f / 0.211e-4f) * inv_rho_k / max(qsi_k, p_eps));
            float zcoeff_sub = 3.0e6f * 2.0f * PI_F64 * subice_k * inv_rho_k / max(sub_den, p_eps);
            float zclcpre_s = precip_mask ? precip_cover : 1.0f;
            float zclcfi_s = fall_ice_mask ? falling_ice_frac : 1.0f;
            float zqrho_qtr = pow(zqrho_k, 0.25f);

            float sub_k = 0.0f;
            if ((snow_flux > p_cqtmin) && precip_mask) {{
                float bs = snow_flux / max(zclcpre_s, p_eps);
                float lam = zcons3 * pow(bs, 0.25f / 1.16f);
                float fac = 0.78f * lam * lam + 232.19f * zqrho_qtr * pow(lam, 2.625f);
                float t2 = fac * zcoeff_sub * dpg_k;
                float zeps = max(-p_xsec * bs, t2);
                float t3 = -ztmst * zeps / max(dpg_k, p_eps) * zclcpre_s;
                float t4 = max(p_xsec * (qsi_k - q_m1_k), 0.0f);
                sub_k = clamp(t3, 0.0f, t4);
            }}

            float xisub_k = 0.0f;
            if ((ice_flux > p_cqtmin) && fall_ice_mask) {{
                float bi = ice_flux / max(zclcfi_s, p_eps);
                float lam = zcons3 * pow(bi, 0.25f / 1.16f);
                float fac = 0.78f * lam * lam + 232.19f * zqrho_qtr * pow(lam, 2.625f);
                float t2 = fac * zcoeff_sub * dpg_k;
                float zeps = max(-p_xsec * bi, t2);
                float t3 = -ztmst * zeps / max(dpg_k, p_eps) * zclcfi_s;
                float t4 = max(p_xsec * (qsi_k - q_m1_k), 0.0f);
                xisub_k = clamp(t3, 0.0f, t4);
                float zsubin = zcons2 * (xisub_k * ice_flux_n / max(ice_flux, p_cqtmin)) * dp_k;
                ice_flux_n -= zsubin;
            }}
            ice_flux -= zcons2 * xisub_k * dp_k;
            if (ice_flux < p_epsec) ice_flux_n = 0.0f;

            float evp_k = 0.0f;
            if ((rain_flux > p_cqtmin) && precip_mask) {{
                float br = rain_flux / max(zclcpre_s, p_eps);
                float t2 = (870.0f * subwat_k * dpg_k * pow(br, 0.61f)
                            / (sqrt(max(rho_k, p_eps)) * max(thermo_k, p_eps)));
                float zeps = max(-p_xsec * br, t2);
                float t3 = -ztmst * zeps * zclcpre_s / max(dpg_k, p_eps);
                float t4 = max(p_xsec * (qsw_k - q_m1_k), 0.0f);
                evp_k = clamp(t3, 0.0f, t4);
            }}

            // 4. Sedimentation of cloud ice.
            float zxi_bf_sed = zxip1_pre_sed;
            float zicnc_gm_bf = max(icnc_premelt_k * cf_k, p_icemin);
            float zmmean_sed = max(rho_k * zxip1_pre_sed / max(zicnc_gm_bf, p_eps), p_mi);
            bool sm_sed = zmmean_sed < p_rivm1;
            bool md_sed = (!sm_sed) && (zmmean_sed < p_rivm2);
            float al_sed = md_sed ? p_alfa3 : (sm_sed ? p_alfa1 : p_alfa2);
            float be_sed = md_sed ? p_beta3 : (sm_sed ? p_beta1 : p_beta2);
            float xifall_sed = clamp(p_fall * al_sed * pow(zmmean_sed, be_sed) * adc_k, 0.001f, 2.0f);
            float zal1 = ztmst * c_grav * xifall_sed * rho_k / max(dp_k, p_eps);
            bool ll_fall = xifall_sed > p_eps;
            float zal2 = ll_fall ? (ice_flux * inv_rho_k / max(xifall_sed, p_eps)) : 0.0f;
            float zal4 = ll_fall ? (ice_flux_n / max(xifall_sed, p_eps)) : 0.0f;
            float exp1 = exp(-zal1);
            float zxip1 = zxi_bf_sed * exp1 + zal2 * (1.0f - exp1);
            float zicnc_gm = zicnc_gm_bf * exp1 + zal4 * (1.0f - exp1);
            bool has_cld_sed = cf_k > p_clc_min;
            float icnc_sedi = has_cld_sed ? (zicnc_gm / max(cf_k, p_clc_min)) : zicnc_gm;
            float zxi_delta = zxi_bf_sed - zxip1;
            float zxiflx_lvl = zcons2 * zxi_delta * dp_k;
            float mrateps_sedi_k = has_cld_sed ? (zxi_delta / max(cf_k, p_clc_min)) : zxi_delta;
            falling_ice_frac = gridbox_frac_falling_f32(ice_flux, falling_ice_frac, zxiflx_lvl, cf_k);
            ice_flux = max(ice_flux + zxiflx_lvl, 0.0f);
            float delta_n_sed = zcons2 * (zicnc_gm_bf - zicnc_gm) * dp_k * inv_rho_k;
            ice_flux_n = max(ice_flux_n + delta_n_sed, 0.0f);
            if (ice_flux < p_epsec) ice_flux_n = 0.0f;

            float ice_tend_k = (zxip1 - (qi_m1_k + dqi_up_k)) / dt;
            icnc_sedi = min(icnc_sedi + znidetr_k + zninucl_k, p_icemax);

            // Phase decision lo2 & detrainment re-split.
            bool ll_cc = cf_k > p_clc_min;
            float cf_safe = max(cf_k, p_clc_min);
            float zrice_s4 = eval_rvol_schumann(1000.0f * zxip1 * rho_k / cf_safe, icnc_sedi);
            float zvervmax_s4 = ((esw_k - esi_k) / max(esi_k, p_eps)) * icnc_sedi * zrice_s4 * eta_k;
            bool lo2 = (t_m1_k < p_cthomi) || ((t_m1_k < p_tmelt) && ((0.01f * verv_k) < zvervmax_s4));

            float ice_part = lo2 ? zxtec_k : 0.0f;
            float liq_part = lo2 ? 0.0f : zxtec_k;
            float move_k = liq_part - det_qc_k;
            float split_dT_k = -(lsdcp_k - lvdcp_k) * move_k;

            // In-cloud condensate prep + clear-sky evaporation.
            float zxidt = dqi_up_k + ice_part + dt * ice_tend_k;
            float zxldt = dqc_up_k + liq_part + pximlt_k + pimlt_k;
            bool ll_ipos = zxidt > 0.0f;
            bool ll_lpos = zxldt > 0.0f;
            float zxidtstar = max(zxidt, 0.0f);
            float zxldtstar = max(zxldt, 0.0f);

            float zxib = ll_cc ? (qi_m1_k / cf_safe) : 0.0f;
            float incr_i = ll_ipos ? zxidt : max(zxidt / cf_safe, -zxib);
            if (ll_cc) zxib += incr_i;
            float zxim1evp = (ll_cc ? 0.0f : qi_m1_k) + ((!ll_cc && !ll_ipos) ? zxidt : 0.0f);

            float zxlb = ll_cc ? (qc_m1_k / cf_safe) : 0.0f;
            float incr_l = ll_lpos ? zxldt : max(zxldt / cf_safe, -zxlb);
            if (ll_cc) zxlb += incr_l;
            float zxlm1evp = (ll_cc ? 0.0f : qc_m1_k) + ((!ll_cc && !ll_lpos) ? zxldt : 0.0f);

            float zxievap = (1.0f - cf_k) * zxidtstar + zxim1evp;
            float zxlevap = (1.0f - cf_k) * zxldtstar + zxlm1evp;
            zxib = max(zxib, 0.0f);
            zxlb = max(zxlb, 0.0f);

            // 5. Sundqvist condensation source.
            float zlc = lo2 ? lsdcp_k : lvdcp_k;
            float zqsm1 = lo2 ? qsi_k : qsw_k;
            float zdqsdt = lo2 ? dqsi_k : dqsw_k;
            float zdtdt = (dT_up_k + split_dT_k
                           - lvdcp_k * (evp_k + zxlevap)
                           - (lsdcp_k - lvdcp_k) * (psmlt_a + pximlt_k + pimlt_k)
                           - lsdcp_k * (sub_k + zxievap + xisub_k));
            float zqp1 = max(q_m1_k + dq_up_k, 0.0f);
            float ztp1 = t_m1_k + zdtdt;
            float zdqsat = (zdtdt + cf_k * (zlc * dq_up_k
                                            + lvdcp_k * (evp_k + zxlevap)
                                            + lsdcp_k * (sub_k + zxievap + xisub_k)));
            zdqsat = (zdqsat * zdqsdt) / (1.0f + cf_k * zlc * zdqsdt);

            float tot_ic = zxib + zxlb;
            float zqcdif = clamp((dq_up_k - zdqsat) * cf_k, -tot_ic * cf_k, p_xsec * zqp1);
            bool dissip = zqcdif < 0.0f;
            float zifrac = clamp(zxib / max(tot_ic, p_epsec), 0.0f, 1.0f);
            float ice_wt = lo2 ? 1.0f : 0.0f;
            float zcnd = dissip ? (zqcdif * (1.0f - zifrac)) : ((1.0f - ice_wt) * zqcdif);
            float zdep = dissip ? (zqinucl_k * zifrac) : (ice_wt * zqinucl_k);

            // 5.4 Supersaturation corrections.
            float t_tmp = ztp1 + lvdcp_k * zcnd + lsdcp_k * zdep;
            float q_tmp = zqp1 - zcnd - zdep;
            float zxip1_dc = max(zxip1 + ice_part - zxievap + zdep, 0.0f);
            float zrice_dc = eval_rvol_schumann(1000.0f * zxip1_dc * rho_k / max(cf_k, p_clc_min), icnc_sedi);
            float zvervmax_dc = ((esw_k - esi_k) / max(esi_k, p_eps)) * icnc_sedi * zrice_dc * eta_k;
            bool lo2_dc = (t_tmp < p_cthomi) || ((t_tmp < c_tmelt) && ((0.01f * verv_k) < zvervmax_dc));

            float es_i_tmp = es_ua_f32(t_tmp, c_tmelt);
            float es_w_tmp = es_water_f32(t_tmp);
            float dln_i_tmp = dlnes_ua_f32(t_tmp, c_tmelt);
            float dln_w_tmp = dlnes_water_f32(t_tmp);
            float qs_i_tmp = qsat_from_es_f32(es_i_tmp, p_k, rd_over_rv, c_vtmpc1);
            float qs_w_tmp = qsat_from_es_f32(es_w_tmp, p_k, rd_over_rv, c_vtmpc1);
            float dqs_i_dt = dqsat_dT_from_es_f32(es_i_tmp, dln_i_tmp, p_k, rd_over_rv, c_vtmpc1);
            float dqs_w_dt = dqsat_dT_from_es_f32(es_w_tmp, dln_w_tmp, p_k, rd_over_rv, c_vtmpc1);

            float qsat_tmp = lo2_dc ? qs_i_tmp : qs_w_tmp;
            float zdqsdt_dc = lo2_dc ? dqs_i_dt : dqs_w_dt;
            float es_sel = lo2_dc ? es_i_tmp : es_w_tmp;
            float zes_dc = min(es_sel * rd_over_rv / max(p_k, p_eps), 0.5f);
            float zcor_dc = 1.0f / (1.0f - c_vtmpc1 * zes_dc);
            float zlc_dc = lo2_dc ? lsdcp_k : lvdcp_k;
            float zlucub = (((t_tmp <= c_tmelt) ? c_alhs : c_alhc) / c_cpd) * dln_i_tmp;
            float zlcdqsdt = (zes_dc < 0.4f) ? (zlc_dc * zdqsdt_dc) : (qsat_tmp * zcor_dc * zlucub);
            float zqcon = 1.0f / (1.0f + zlcdqsdt);

            float zoversat = 0.01f * qsat_tmp;
            float zoversatw = 0.01f * qs_w_tmp;
            float zrhtest = min(q_m1_k / max(zqsm1, p_eps), 1.0f) * qsat_tmp;
            float ztmp1_dc = (q_tmp - qsat_tmp - zoversat) * zqcon;
            float ztmp2_dc = (q_tmp - qs_w_tmp - zoversatw) * zqcon;
            bool ll2_dc = q_tmp > (qsat_tmp + zoversat);
            bool ll3_dc = q_tmp > (qs_w_tmp + zoversatw);
            bool ll5_dc = t_tmp >= p_cthomi;

            float dep_inc = 0.0f;
            if (lo2_dc) {{
                if (ll5_dc && ll2_dc) dep_inc = ztmp1_dc;
                else if ((!ll5_dc) && ll3_dc) dep_inc = ztmp2_dc;
            }}
            zdep += dep_inc;
            if ((!lo2_dc) && ll2_dc) {{
                zcnd += ztmp1_dc;
            }}
            float ztmp5_dc = max(zqp1 - zrhtest, 0.0f);
            if ((q_tmp < zrhtest) && (qsat_tmp <= zqsm1)) {{
                if (lo2_dc && (zdep > 0.0f)) zdep = ztmp5_dc;
                if ((!lo2_dc) && (zcnd > 0.0f)) zcnd = ztmp5_dc;
            }}
            float ztp1tmp = ztp1 + lvdcp_k * zcnd + lsdcp_k * zdep;
            float zqp1tmp = zqp1 - zcnd - zdep;
            float zqsp1tmp = qsat_tmp;

            // 5.5 Update in-cloud water + activation / nucleation.
            float relhum = zqp1tmp / max(zqsp1tmp, p_eps);
            float src_dep = max(zdep, 0.0f);
            float src_cnd = max(zcnd, 0.0f);
            float paclc = cf_k;
            if (ll_cc) {{
                float inv_cf_u = 1.0f / max(paclc, p_clc_min);
                zxib = max(zxib + src_dep * inv_cf_u, 0.0f);
                zxlb = max(zxlb + src_cnd * inv_cf_u, 0.0f);
            }} else if ((src_dep > 0.0f) || (src_cnd > 0.0f)) {{
                paclc = clamp(relhum, 0.01f, 1.0f);
                float inv_cf_u = 1.0f / max(paclc, p_clc_min);
                zxib = max(src_dep * inv_cf_u, 0.0f);
                zxlb = max(src_cnd * inv_cf_u, 0.0f);
            }}
            float cdnc_min_k = eval_min_cdnc(zxlb * rho_k);
            bool cloud_flag = paclc > 0.0f;
            float cdnc_u = cdnc_melt;
            bool ll1_u = cloud_flag && (zxlb > p_cqtmin);
            if (ll1_u && (cdnc_u <= cdnc_min_k) && (t_m1_k > p_cthomi)) {{
                float gap = act_pot_k - cdnc_u;
                float d_cdnc = (p_act_smooth > 0.0f)
                    ? (0.5f * (gap + sqrt(gap * gap + p_act_smooth * p_act_smooth)))
                    : max(gap, 0.0f);
                cdnc_u += d_cdnc;
            }}
            cdnc_u = ll1_u ? max(cdnc_u, cdnc_min_k) : p_cqtmin;

            float icnc_u = icnc_sedi;
            bool ll1_ic = cloud_flag && (zxib > p_cqtmin);
            if (ll1_ic && (icnc_u <= p_icemin)) {{
                icnc_u = min(cirrus_pnicex_k, cirrus_avail_k);
            }}
            icnc_u = ll1_ic ? max(icnc_u, p_icemin) : p_cqtmin;

            // 6.1 Homogeneous freezing below cthomi.
            float zfrl = 0.0f;
            float icnc_f = icnc_u;
            float cdnc_f = cdnc_u;
            if (ztp1tmp <= p_cthomi) {{
                zfrl = zxlb * paclc;
                zxib += zxlb;
                zxlb = 0.0f;
                icnc_f += max(cdnc_f - cdnc_min_k, 0.0f);
                cdnc_f = p_cqtmin;
            }}

            // 6.2 Heterogeneous mixed-phase freezing + WBF.
            bool ll_mxfrz = (zxlb > p_cqtmin)
                && (ztp1tmp < p_tmelt)
                && (ztp1tmp > p_cthomi)
                && (cdnc_f >= cdnc_min_k)
                && cloud_flag;
            float icnc_het = icnc_f;
            float cdnc_h = cdnc_f;
            if (ll_mxfrz) {{
                float fdusol_k, fduai_k, fduci_k, fbcsol_k, fbcins_k, rwki_k, rwai_k, rwci_k;
                {frz0_src}
                float dt_het = ztp1tmp - p_tmelt;
                float zetaair = 1.0e-5f * (1.718f + 0.0049f * dt_het - 1.2e-5f * dt_het * dt_het);
                auto diff_fn = [&](float rw) -> float {{
                    if (!(rw >= ECHAM_EPS_F32)) return 0.0f;
                    float r = rw + ECHAM_EPS_F32;
                    float slip = 1.0f + (1.26f * 6.6e-8f / r) * (c_p0s1 / p_k) * (ztp1tmp / p_tmelt);
                    return c_ak * ztp1tmp * slip / (6.0f * PI_F64 * zetaair * r);
                }};
                float d_ai = diff_fn(rwai_k);
                float d_ci = diff_fn(rwci_k);
                bool liq_ok = (zxlb > 0.0f) && (cdnc_f > 0.0f);
                float raw_num = 0.75f * zxlb * rho_k;
                float den_rad = PI_F64 * c_rhow * max(cdnc_f, p_epsec);
                float zradl = safe_cbrt_quotient_f32(raw_num, den_rad, liq_ok && (raw_num != 0.0f));
                float zf1 = 4.0f * PI_F64 * zradl * cdnc_f * inv_rho_k;
                float zfrzcntdu = clamp(-(0.1014f * dt_het + 0.3277f), 0.0f, 1.0f);
                float kern = ((zxlb / cdnc_f) * rho_k * zf1
                              * (zfrzcntdu * (d_ai * fduai_k + d_ci * fduci_k))
                              * (cdnc_f + icnc_f));
                float zfrzcnt = zxlb * neg_expm1_neg_f32(kern / max(zxlb, p_cqtmin) * dt);

                float znaimm = p_imm_du * fdusol_k + p_imm_bc * fbcsol_k;
                float sq_tke = (tke_k > 0.0f) ? sqrt(tke_k) : 0.0f;
                float zomega = vervel_k - p_ftke * sq_tke * rho_k * p_grav;
                float ztte = (zomega / c_cpd) * inv_rho_k;
                float rate_imm = -znaimm * (rho_k / c_rhow) * exp(p_tmelt - ztp1tmp) * min(ztte, 0.0f);
                float zfrzimm = zxlb * neg_expm1_neg_f32(rate_imm * (zxlb / cdnc_f) * dt);

                float frl = max(0.0f, min(zfrzcnt + zfrzimm, zxlb));
                float frln_raw = max(cdnc_f * frl / (zxlb + ECHAM_EPS_F32), 0.0f);
                float frln = max(min(frln_raw, cdnc_f - cdnc_min_k), 0.0f);
                cdnc_h = max(cdnc_f - frln, p_cqtmin);
                icnc_het = max(icnc_f + frln, p_cqtmin);
                zxlb -= frl;
                zxib += frl;
                zfrl = frl * paclc;
            }}
            // WBF process.
            float zrice_wbf = eval_rvol_schumann(1000.0f * zxib * rho_k, icnc_het);
            float zvervmax_wbf = ((esw_k - esi_k) / max(esi_k, p_eps)) * icnc_het * zrice_wbf * eta_k;
            bool ll_wbf = ll_mxfrz && cloud_flag && (zdep > 0.0f) && (zxlb > 0.0f) && ((0.01f * verv_k) < zvervmax_wbf);
            float wbf_liq_tend = 0.0f;
            float wbf_ice_tend = 0.0f;
            float wbf_dtedt = 0.0f;
            float cdnc_w = cdnc_h;
            if (ll_wbf) {{
                float ztmp_wbf = ztmst_rcp * zxlb * paclc;
                wbf_liq_tend = -ztmp_wbf;
                wbf_ice_tend = ztmp_wbf;
                wbf_dtedt = (lsdcp_k - lvdcp_k) * ztmp_wbf;
                cdnc_w = p_cqtmin;
                zxib += zxlb;
                zxlb = 0.0f;
            }}
            float wbf_transfer_k = -dt * wbf_liq_tend;

            // 7. Precipitation geometry + Marshall-Palmer inversion.
            float zclcstar = min(paclc, precip_cover);
            float zauloc = zauloc_off_k ? 0.0f : clamp((p_cauloc / 5000.0f) * dz_k, p_clmin, p_clmax);
            zxlb = max(zxlb, 1.0e-20f);
            zxib = max(zxib, 1.0e-20f);
            float zmlwc_k = zxlb;
            float zmiwc_k = zxib;

            float zxrp1 = ((precip_cover > p_epsec) && (rain_flux > p_cqtmin))
                ? pow(max(rain_flux, p_cqtmin) / (12.45f * max(precip_cover, p_epsec) * sqrt(zqrho_k)), 8.0f / 9.0f)
                : 0.0f;
            float zxsp1 = ((precip_cover > p_epsec) && (snow_flux > p_cqtmin))
                ? pow(max(snow_flux, p_cqtmin) / (p_cvtfall * max(precip_cover, p_epsec)), 1.0f / 1.16f)
                : 0.0f;

            // 7.1 Warm-rain formation (KK2000).
            bool ll_warm = cloud_flag && (zxlb > p_cqtmin) && (cdnc_w >= cdnc_min_k);
            float cdnc_p = cdnc_w;
            float mratepr_k = 0.0f;
            float zrpr = 0.0f;
            float auto_only_k = 0.0f;
            float accr_only_k = 0.0f;
            if (ll_warm) {{
                float cw_before = zxlb;
                float nc_cm3 = max(1.0e-6f * cdnc_w, 1.0f);
                float rate_kk = p_ccraut * 1350.0f * pow(nc_cm3, p_cdnc_expo);
                float zraut = (zxlb > 0.0f)
                    ? min(zxlb, zxlb * (1.0f - pow(1.0f + dt * p_exm1_1 * rate_kk * pow(zxlb, p_exm1_1), p_exp_1)))
                    : 0.0f;
                zxlb -= zraut;
                float zrac1 = zxlb * (1.0f - exp(-3.7f * dt * zxrp1));
                zxlb -= zrac1;
                float zrac2 = zxlb * (1.0f - exp(-3.7f * dt * zauloc * rho_k * zraut));
                zxlb -= zrac2;
                zrpr = paclc * (zraut + zrac2) + zclcstar * zrac1;
                mratepr_k = zraut + zrac1 + zrac2;
                float dn_rem = mratepr_k / (cw_before + p_eps);
                float min_alw = (zxlb > p_cqtmin) ? cdnc_min_k : 0.0f;
                float dn_loss = min(cdnc_w - min_alw, cdnc_w * dn_rem);
                cdnc_p = max(cdnc_w - dn_loss, p_cqtmin);
                auto_only_k = paclc * zraut;
                accr_only_k = paclc * zrac2 + zclcstar * zrac1;
            }}

            // 7.2 Cold precipitation formation.
            float icnc_c = icnc_het;
            float cdnc_c = cdnc_p;
            float mrateps_k = mrateps_sedi_k;
            float zsacl = 0.0f;
            float msnowacl_k = 0.0f;
            float zspr = 0.0f;
            float zxibold = max(zxib, FLT_EPS_F32);
            bool ll1_cold = cloud_flag && (zxib > p_cqtmin);
            float zsaut = 0.0f;
            float zc1_cold = (17.5f / p_crhoi) * rho_k * pow(zqrho_k, 0.33f);
            float zcolleffi = 0.0f;
            float zxsp = zxsp1;
            if (ll1_cold) {{
                float zris = eval_rvol_plate(1000.0f * zxib * rho_k, icnc_c);
                zcolleffi = exp(p_fcolleff * (ztp1tmp - c_tmelt));
                float zdt2 = (-6.0f / max(zc1_cold, p_eps)) * log10(1.0e4f * max(zris, p_eps));
                float zt1_c = p_ccsaut / max(zdt2, p_eps);
                zsaut = zxib * (1.0f - 1.0f / (1.0f + zt1_c * dt * zxib));
                zxib -= zsaut;
                zxsp += zauloc * rho_k * zsaut;

                // Riming
                bool ll2_rim = (zxsp > p_cqtmin) && (zxlb > p_cqtmin) && (cdnc_c >= cdnc_min_k);
                float zsaclin = 0.0f;
                float psacln = 0.0f;
                if (ll2_rim) {{
                    float raw_n_rim = 6.0f * p_pirho_rcp * rho_k * zxlb;
                    float zdw = max(
                        safe_cbrt_quotient_f32(raw_n_rim, max(cdnc_c, p_eps), raw_n_rim != 0.0f),
                        1.0e-6f
                    );
                    float inv_rho_35 = pow(1.3f * inv_rho_k, 0.35f);
                    float zudrop = 1.19e4f * 2500.0f * (zdw * zdw) * inv_rho_35;
                    float zdplanar = 447.0e-6f;
                    float zusnow = 2.34f * pow(100.0f * zdplanar, 0.3f) * inv_rho_35;
                    float zstokes = max(2.0f * c_rgrav * (zusnow - zudrop) * zudrop / zdplanar, 1.0e-3f);
                    float zrey = max(rho_k * zdplanar * zusnow / max(visc_k, p_eps), 1.0e-2f);
                    float zstcrit = 1.0f;
                    if (zrey <= 5.0f) zstcrit = 5.52f * pow(zrey, -1.12f);
                    else if (zrey < 40.0f) zstcrit = 1.53f * pow(zrey, -0.325f);
                    float dlog = log10(zstokes) - log10(zstcrit) - 2.236f;
                    float zcsacl = sqrt(max(1.0f - clamp(0.2f * dlog * dlog, 0.0f, 1.0f - p_cqtmin), 1.0e-4f));
                    if (zrey >= 40.0f) {{
                        if (zstokes <= 0.06f) zcsacl = 1.034f * pow(zstokes, 1.085f);
                        else if (zstokes <= 0.25f) zcsacl = 0.787f * pow(zstokes, 0.988f);
                        else if (zstokes <= 1.00f) zcsacl = 0.7475f * log10(zstokes) + 0.65f;
                        else {{
                            float r_st = (zstokes + 1.1f) / (zstokes + 1.6f);
                            zcsacl = r_st * r_st;
                        }}
                    }}
                    zcsacl = clamp(zcsacl, 0.01f, 1.0f);
                    float zlamsm = p_cons4 * pow(zxsp, 0.8125f);
                    float zt2_rim = PI_F64 * p_cn0s * 3.078f * zlamsm * sqrt(zqrho_k);
                    zsaclin = zxlb * (1.0f - exp(-dt * zt2_rim * zcsacl));
                    float pxlb_bef = zxlb;
                    zxlb -= zsaclin;
                    zsacl = paclc * zsaclin;
                    if (zxlb > p_cqtmin) {{
                        psacln = clamp(cdnc_c * zsaclin / (pxlb_bef + FLT_EPS_F32), 0.0f, max(cdnc_c - cdnc_min_k, 0.0f));
                    }}
                }}
                cdnc_c -= psacln;
                msnowacl_k = zsaclin;
            }}

            bool ll1b_cold = cloud_flag && (zxib > p_cqtmin);
            float zsaci = 0.0f;
            if (ll1b_cold && (zxsp > p_cqtmin)) {{
                float zlamsm = p_cons4 * pow(zxsp, 0.8125f);
                float zt1_ac = PI_F64 * p_cn0s * 3.078f * zlamsm * sqrt(zqrho_k);
                zsaci = zxib * (1.0f - exp(-dt * zt1_ac * zcolleffi));
                zxib -= zsaci;
            }}
            if (ll1b_cold) {{
                zspr = paclc * (zsaut + zsaci);
                mrateps_k = zsaut + zsaci;
            }}
            if (cloud_flag && (zxib > p_epsec) && (icnc_c >= p_icemin)) {{
                float zsprn1 = icnc_c * (zsaci + zsaut) / (zxibold + FLT_EPS_F32);
                float zself = 0.5f * dt * zc1_cold * icnc_c * zxib;
                float psprn = min(zsprn1 + zself, icnc_c);
                icnc_c = max(icnc_c - psprn, p_cqtmin);
            }}

            // 7.3 Update precipitation fluxes.
            float zzdrr = zcons2 * dp_k * zrpr;
            float zzdrs = zcons2 * dp_k * (zspr + zsacl);
            float ice_flx_bot = is_bottom_k ? ice_flux : 0.0f;
            zzdrs += max(ice_flx_bot, 0.0f);
            float mcap_b = zcons2 * dp_k / max(lsdcp_k - lvdcp_k, p_eps) * max(0.0f, ztp1tmp - c_tmelt);
            float mapp_b = (ice_flx_bot > 0.0f) ? min(p_xsec * zzdrs, mcap_b) : 0.0f;
            zzdrr += mapp_b;
            zzdrs -= mapp_b;
            float snow_melt_b = mapp_b / max(zcons2 * dp_k, p_eps);

            precip_cover = gridbox_frac_falling_f32(
                rain_flux + snow_flux, precip_cover, zzdrr + zzdrs, paclc
            );
            bool has_pcov = precip_cover > 1.0e-4f;
            float inv_pcov = 1.0f / max(precip_cover, 1.0e-4f);
            float pfrain_k = has_pcov ? ((rain_flux + zzdrr) * inv_pcov) : 0.0f;
            float pfsnow_k = has_pcov ? ((snow_flux + zzdrs) * inv_pcov) : 0.0f;

            rain_flux = rain_flux + zzdrr - zcons2 * dp_k * evp_k;
            snow_flux = snow_flux + zzdrs - zcons2 * dp_k * sub_k;
            float psmlt_k = psmlt_a + snow_melt_b;

            bool ll_liqcl_k = (zxlb > p_epsec) && (cdnc_c >= cdnc_min_k);
            bool ll_icecl_k = (zxib > p_epsec) && (icnc_c >= p_icemin);
            float frozen_flux_k = snow_flux + (is_bottom_k ? 0.0f : ice_flux);

            // 8. Inline update_tendencies_and_important_vars + ledger outputs.
            float ice_mmr_prev = qi_prov_k - move_k;
            float liq_mmr_prev = qc_prov_k + move_k;

            float dqdt_k = ztmst_rcp * (
                -zcnd + evp_k + zxlevap - zdep + sub_k + zxievap + xisub_k
            );
            float dtedt_k = wbf_dtedt + ztmst_rcp * (
                lvdcp_k * (zcnd - evp_k - zxlevap)
                + lsdcp_k * (zdep - sub_k - zxievap - xisub_k)
                + (lsdcp_k - lvdcp_k) * (-psmlt_k - pimlt_k - pximlt_k + zfrl + zsacl)
            );

            float zt2_liq = pimlt_k + pximlt_k - zfrl - zrpr - zsacl + zcnd - zxlevap;
            float liq_mmr_next = liq_mmr_prev + ztmst * wbf_liq_tend + zt2_liq;
            float dqcdt_k = wbf_liq_tend + ztmst_rcp * zt2_liq;

            float zt1_ice = ice_tend_k + wbf_ice_tend;
            float zt2_ice = zfrl - zspr + zdep - zxievap;
            float ice_mmr_next = ice_mmr_prev + ztmst * zt1_ice + zt2_ice;
            float dqidt_k = zt1_ice + ztmst_rcp * zt2_ice;

            float dqncdt_k = ztmst_rcp * (cdnc_c * inv_rho_k - qnc_raw_k);
            float dqnidt_k = ztmst_rcp * (icnc_c * inv_rho_k - qni_raw_k);

            bool ll_liq_neg = liq_mmr_next < p_ccwmin;
            float zdxlcor = ll_liq_neg ? (-ztmst_rcp * liq_mmr_next) : 0.0f;
            dqcdt_k += zdxlcor;
            if (ll_liq_neg) {{
                dqncdt_k -= ztmst_rcp * cdnc_c * inv_rho_k;
            }}

            bool ll_ice_neg = ice_mmr_next < p_ccwmin;
            float zdxicor = ll_ice_neg ? (-ztmst_rcp * ice_mmr_next) : 0.0f;
            dqidt_k += zdxicor;
            if (ll_ice_neg) {{
                dqnidt_k -= ztmst_rcp * icnc_c * inv_rho_k;
            }}

            float cf_out = paclc;
            if (ll_liq_neg && ll_ice_neg) cf_out = 0.0f;
            bool ll_small_clc = cf_out < p_clc_min;
            if (ll_small_clc) cf_out = 0.0f;
            cf_out = min(cf_out, cf_in_k);

            float incloud_liq_scav = (ll_small_clc || (zmlwc_k < 1.0e-20f)) ? 0.0f : zmlwc_k;
            float incloud_ice_scav = (ll_small_clc || (zmiwc_k < 1.0e-20f)) ? 0.0f : zmiwc_k;

            dqdt_k = dqdt_k - zdxlcor - zdxicor;
            dtedt_k = dtedt_k + lvdcp_k * zdxlcor + lsdcp_k * zdxicor;

            // Effective radii [um].
            float num_reffl = (3.0f / (4.0f * PI_F64 * c_rhow)) * zxlb * rho_k;
            bool has_l_reff = ll_liqcl_k && (zxlb > 0.0f) && (num_reffl != 0.0f);
            float preffl_k = has_l_reff
                ? (1.0e6f * (4.5e-10f * cdnc_c + 1.18f)
                   * safe_cbrt_quotient_f32(num_reffl, max(cdnc_c, p_eps), true))
                : 0.0f;

            float preffi_k = 0.0f;
            if (ll_icecl_k) {{
                float ireff = eval_eff_ice_um(1000.0f * zxib * rho_k, icnc_c);
                preffi_k = clamp(ireff, p_ceffmin, p_ceffmax);
            }}

            // Final tendencies including detrainment re-split.
            float dtedt_fin = dtedt_k + split_dT_k / dt;
            float dqcdt_fin = dqcdt_k + move_k / dt;
            float dqidt_fin = dqidt_k - move_k / dt;

            // Column integrals.
            float air_mass_k = rho_k * dz_k;
            acc_rain_warm += zrpr * air_mass_k;
            acc_rain_melt += psmlt_k * air_mass_k;
            acc_autoconv += auto_only_k * air_mass_k;
            acc_accretn += accr_only_k * air_mass_k;
            acc_wbf += wbf_transfer_k * air_mass_k;
            acc_neg_repair += (c_alhc * zdxlcor + c_alhs * zdxicor) * air_mass_k;

            // Coalesced global stores (nlev, ncols).
            out_3d[0 * plane + idx] = dtedt_fin;
            out_3d[1 * plane + idx] = dqdt_k;
            out_3d[2 * plane + idx] = dqcdt_fin;
            out_3d[3 * plane + idx] = dqidt_fin;
            out_3d[4 * plane + idx] = dqncdt_k;
            out_3d[5 * plane + idx] = dqnidt_k;
            out_3d[6 * plane + idx] = cf_out;
            out_3d[7 * plane + idx] = rain_flux;
            out_3d[8 * plane + idx] = frozen_flux_k;
            out_3d[9 * plane + idx] = (zrpr + zsacl + zspr) / dt;
            out_3d[10 * plane + idx] = (evp_k + sub_k) / dt;
            out_3d[11 * plane + idx] = incloud_liq_scav;
            out_3d[12 * plane + idx] = incloud_ice_scav;
            out_3d[13 * plane + idx] = mratepr_k / dt;
            out_3d[14 * plane + idx] = mrateps_k / dt;
            out_3d[15 * plane + idx] = msnowacl_k / dt;
            out_3d[16 * plane + idx] = min(paclc, cf_in_k);
            out_3d[17 * plane + idx] = (zxlevap + zxievap) / dt;
            out_3d[18 * plane + idx] = preffl_k;
            out_3d[19 * plane + idx] = preffi_k;
            if (PUB_WETDEP != 0) {{
                out_3d[20 * plane + idx] = precip_cover;
                out_3d[21 * plane + idx] = pfrain_k;
                out_3d[22 * plane + idx] = pfsnow_k;
            }}
            {live_out_src}
        }}

        out_2d[0 * ncols + col] = rain_flux;
        out_2d[1 * ncols + col] = snow_flux;
        out_2d[2 * ncols + col] = acc_rain_warm / dt;
        out_2d[3 * ncols + col] = acc_rain_melt / dt;
        out_2d[4 * ncols + col] = acc_neg_repair;
        out_2d[5 * ncols + col] = acc_autoconv / dt;
        out_2d[6 * ncols + col] = acc_accretn / dt;
        out_2d[7 * ncols + col] = acc_wbf / dt;
    """
    if mlx_split == 2:
        in_names = [
            "tp_in",
            "q_in",
            "pps_t_in",
            "pps_sync",
            "cf_in",
            "cf_prev_in",
            "diag_rho_in",
            "dz_in",
            "tke_in",
            "acc_t_in",
            "acc_q_in",
            "conv_out3d",
            "conv_i32",
            "omega_in",
            "inv_lvl_in",
            "state_tr",
            "acc_tr",
            "pend_qci",
            "cdncact_in",
            "ice_nuc_in",
            "params_f",
            "meta_i",
        ]
        out_names = ["out_3d", "out_2d", "live_3d"]
    else:
        in_names = ["in_3d", "in_col", "params_f", "ncols_buf", "x_cld",
                    "p_cld", "cdncact_in", "ice_nuc_in", "diag_rho_in"]
        out_names = ["out_3d", "out_2d", "live_3d"]
    kern = metal_kernel(
        name=f"lohmann_2m_l{nlev}_d{ldyn_cdnc_min}_w{pub_wetdep}_m{mlx_split}",
        input_names=in_names,
        output_names=out_names,
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def _cdnc_expo_value(expo: Any) -> Any:
    """Return the droplet-number exponent as jcm's autoconversion forms it.

    jcm adds the parameter's departure from the literal ``-1.79`` (taken in
    the parameter's own dtype) to that literal, so the default is the literal
    exactly in every precision.
    """
    return _KK2000_CDNC_EXPO + (expo - jnp.asarray(_KK2000_CDNC_EXPO, expo.dtype))


def pack_params_f(
    dt: Any, params: CloudParams2M, use_carry_val: Any = 0.0
) -> jnp.ndarray:
    """Pack ``dt``, the scheme parameters, live ``jcm.constants`` and ``use_carry``.

    The result is a float32 vector in the order ``_PARAMETERS`` then
    ``_CONSTANTS`` follow ``dt``, with ``use_carry`` last. It can be built
    inside a jitted function.
    """
    values = [jnp.asarray(dt, jnp.float32)]
    for _, field in _PARAMETERS:
        value = getattr(params, field)
        if field == "ccraut_cdnc_expo":
            value = _cdnc_expo_value(value)
        values.append(jnp.asarray(value, jnp.float32))
    values.extend(jnp.float32(getattr(c, field)) for _, field in _CONSTANTS)
    values.append(jnp.asarray(use_carry_val, jnp.float32))
    return jnp.stack(values, axis=0)


def parameter_leaves(params: CloudParams2M) -> tuple[Any, ...]:
    """Return the objects :func:`pack_params_f_mlx` reads, to tell when they change."""
    return (*(getattr(params, field) for _, field in _PARAMETERS),
            c.physical_constants)


def pack_params_f_mlx(dt_f: float, params: CloudParams2M, use_carry: bool):
    """Return what :func:`pack_params_f` returns, as an evaluated GPU array."""
    values = [float(dt_f)]
    for _, field in _PARAMETERS:
        value = getattr(params, field)
        if field == "ccraut_cdnc_expo":
            value = _cdnc_expo_value(jnp.asarray(value))
        values.append(float(np.asarray(value)))
    values.extend(float(getattr(c, field)) for _, field in _CONSTANTS)
    values.append(1.0 if use_carry else 0.0)
    packed = mx.array(values, dtype=mx.float32)
    mx.eval(packed)
    return packed


def run_lohmann_2m_mlx(
    in_3d_jax: Any,
    in_col: Any,
    params_f: Any,
    *,
    x_cld_mx: Any,
    p_cld_mx: Any,
    cdncact_mx: Any,
    ice_nuc_mx: Any,
    diag_rho_mx: Any,
    ldyn_cdnc_min: bool,
    publish_wetdep_hydro: bool,
):
    """Launch the kernel on a packed ``in_3d`` stack plus GPU-resident fields."""
    _, nlev, ncols = in_3d_jax.shape
    n_out3d = 25 if publish_wetdep_hydro else 20
    kern = _get_2m_kernel(
        int(nlev),
        1 if ldyn_cdnc_min else 0,
        1 if publish_wetdep_hydro else 0,
        1,
    )
    in_3d_mx = _as_f32_mx(in_3d_jax)
    in_col_mx = _as_f32_mx(in_col)
    params_mx = _as_f32_mx(params_f)
    ncols_mx = mx.array([int(ncols)], dtype=mx.int32)

    tg = 64 if ncols >= 64 else 32
    grid_x = ((ncols + tg - 1) // tg) * tg
    out_3d_mx, out_2d_mx, live_3d_mx = kern(
        inputs=[
            in_3d_mx,
            in_col_mx,
            params_mx,
            ncols_mx,
            x_cld_mx,
            p_cld_mx,
            cdncact_mx,
            ice_nuc_mx,
            diag_rho_mx,
        ],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[
            (n_out3d, nlev, ncols),
            (8, ncols),
            (4, nlev, ncols),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return out_3d_mx, out_2d_mx, live_3d_mx


def run_lohmann_2m_direct_mlx(
    *,
    tp_mx: Any,
    q_mx: Any,
    pps_t_mx: Any,
    pps_sync_mx: Any,
    cf_mx: Any,
    cf_prev_mx: Any,
    diag_rho_mx: Any,
    dz_mx: Any,
    tke_mx: Any,
    acc_t_mx: Any,
    acc_q_mx: Any,
    conv_out3d_mx: Any,
    conv_i32_mx: Any,
    omega_mx: Any,
    inv_lvl_mx: Any,
    state_tr_mx: Any,
    acc_tr_mx: Any,
    cdncact_mx: Any,
    ice_nuc_mx: Any,
    params_mx: Any,
    cld_indices: tuple[int, int, int, int],
    sync_positions: tuple[int, int, int, int, int],
    has_conv: bool,
    has_inv: bool,
    inv_range: tuple[int, int] | None,
    ldyn_cdnc_min: bool,
    publish_wetdep_hydro: bool,
    pend_qci_mx: Any = None,
):
    """Launch the kernel directly on the fields the other kernels left on the GPU."""
    nlev, ncols = (int(d) for d in q_mx.shape)
    n_out3d = 25 if publish_wetdep_hydro else 20
    kern = _get_2m_kernel(
        nlev,
        1 if ldyn_cdnc_min else 0,
        1 if publish_wetdep_hydro else 0,
        2,
    )
    jbmin, jbmax = inv_range if inv_range is not None else (0, -1)
    has_inv_eff = 1 if (has_inv and inv_range is not None) else 0
    has_pend = 1 if pend_qci_mx is not None else 0
    meta_i = mx.array(
        [
            ncols,
            int(cld_indices[0]),
            int(cld_indices[1]),
            int(cld_indices[2]),
            int(cld_indices[3]),
            int(sync_positions[0]),
            int(sync_positions[1]),
            int(sync_positions[2]),
            int(sync_positions[3]),
            int(sync_positions[4]),
            1 if has_conv else 0,
            has_inv_eff,
            int(jbmin),
            int(jbmax),
            has_pend,
        ],
        dtype=mx.int32,
    )
    z1_f32 = mx.zeros((1,), dtype=mx.float32)
    z1_i32 = mx.zeros((1,), dtype=mx.int32)
    if pps_t_mx is None:
        pps_t_mx = z1_f32
    if pps_sync_mx is None:
        pps_sync_mx = z1_f32
    if conv_out3d_mx is None:
        conv_out3d_mx = z1_f32
    if conv_i32_mx is None:
        conv_i32_mx = z1_i32
    if inv_lvl_mx is None:
        inv_lvl_mx = z1_i32
    if pend_qci_mx is None:
        pend_qci_mx = z1_f32

    tg = 64 if ncols >= 64 else 32
    grid_x = ((ncols + tg - 1) // tg) * tg
    out_3d_mx, out_2d_mx, live_3d_mx = kern(
        inputs=[
            tp_mx,
            q_mx,
            pps_t_mx,
            pps_sync_mx,
            cf_mx,
            cf_prev_mx,
            diag_rho_mx,
            dz_mx,
            tke_mx,
            acc_t_mx,
            acc_q_mx,
            conv_out3d_mx,
            conv_i32_mx,
            omega_mx,
            inv_lvl_mx,
            state_tr_mx,
            acc_tr_mx,
            pend_qci_mx,
            cdncact_mx,
            ice_nuc_mx,
            params_mx,
            meta_i,
        ],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[
            (n_out3d, nlev, ncols),
            (8, ncols),
            (4, nlev, ncols),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return out_3d_mx, out_2d_mx, live_3d_mx
