"""Metal kernels and helpers of the JAM aerosol emission mirrors.

The dust saltation kernel (one thread per column, skipping inactive columns)
and the kernel that applies every queued emission tendency to ``acc_tr_mx`` in
one pass over the columns. The mirrors that use them are in
:mod:`jcm_metal.kernels.emissions`.
"""

from __future__ import annotations

import functools
import hashlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.aerosol.jam.emissions.dust import (
    CD,
    DUST_SALTATION_GATE_KEY,
    DUST_SUPERCOARSE_KEY,
    DUST_WETNESS_KEY,
    HIGH_WIND_MS,
    VK,
    ZZ,
)
from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
    BB_SPECIES,
    DEPOSITED_SPECIES,
    EMITTED_SPECIES,
    SPLIT_SPECIES,
)
from jcm.physics.aerosol.jam.emissions.surface_wind import MODEL_LEVEL_WIND_KEY

from jcm_metal.runtime import metal_kernel, mx

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_CMH_TO_MS = 0.01 / 3600.0

EMI_DEFER_KEYS: tuple[str, ...] = (
    *(f"emi_{s}" for s in EMITTED_SPECIES),
    *(f"emi_bb_{s}" for s in BB_SPECIES),
    MODEL_LEVEL_WIND_KEY,
    DUST_SUPERCOARSE_KEY,
    DUST_WETNESS_KEY,
    DUST_SALTATION_GATE_KEY,
)
DRY_DEFER_KEYS: tuple[str, ...] = (
    *(f"dry_{s}" for s in DEPOSITED_SPECIES),
    "sed_du",
    "turb_dry_du",
    *(f"sed_{s}" for s in SPLIT_SPECIES),
    *(f"turb_dry_{s}" for s in SPLIT_SPECIES),
)
WET_DEFER_KEYS: tuple[str, ...] = tuple(f"wet_{s}" for s in DEPOSITED_SPECIES)

_KERN_CACHE: dict[tuple, Any] = {}
_ZERO_1D_JAX_CACHE: dict[tuple[int, Any], jax.Array] = {}


def _get_zero_1d_jax(ncols: int, mps_dev: Any) -> jax.Array:
    key = (ncols, mps_dev)
    cached = _ZERO_1D_JAX_CACHE.get(key)
    if cached is None:
        cached = jax.device_put(np.zeros((ncols,), dtype=np.float32), mps_dev)
        _ZERO_1D_JAX_CACHE[key] = cached
    return cached


def _elem_size(x: Any) -> int:
    return int(x.size) if hasattr(x, "size") else int(np.size(x))


@functools.lru_cache(maxsize=32)
def _get_stack_1d_jit(k_len: int):
    @jax.jit
    def _stk(arrs: tuple[jax.Array, ...]):
        return jnp.stack([jnp.ravel(a).astype(jnp.float32) for a in arrs], axis=0)

    return _stk


@functools.lru_cache(maxsize=32)
def _get_unpack_1d_jit(k_len: int):
    @jax.jit
    def _unpk(stk: jax.Array):
        return tuple(stk[i] for i in range(k_len))

    return _unpk


def _col_1d_mx(
    cache: dict[str, tuple[Any, int, Any]] | None,
    slot_tag: str,
    arr_like: Any,
    ncols: int,
    default: float = 0.0,
) -> Any:
    """Return a per-column field as an MLX vector, ``default`` if it is missing.

    ``cache`` keeps the conversion of a field that stays the same array from
    step to step (boundary data); ``None`` converts every time.
    """
    if arr_like is None:
        return mx.full((ncols,), float(default), dtype=mx.float32)
    cached = None if cache is None else cache.get(slot_tag)
    if cached is not None and cached[0] is arr_like and cached[1] == ncols:
        return cached[2]
    if _elem_size(arr_like) != ncols:
        return mx.full((ncols,), float(default), dtype=mx.float32)
    np_a = np.array(arr_like, copy=False).reshape(ncols)
    if np_a.dtype != np.float32:
        np_a = np_a.astype(np.float32)
    mx_a = mx.array(np_a)
    if cache is not None:
        cache[slot_tag] = (arr_like, ncols, mx_a)
    return mx_a














def _scalar_f(x: Any) -> float:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return float(x)
    return float(np.asarray(x))














def _get_dust_saltation_kern(fecan: bool, fixed_num: bool, use_z0_map: bool):
    key = ("dust_salt_v1", fecan, fixed_num, use_z0_map)
    kern = _KERN_CACHE.get(key)
    if kern is not None:
        return kern

    z0_expr = "z0_arr[col]" if use_z0_map else "params_f[0]"
    if fecan:
        salt_loop = """
            float w_pct = wet_v * 100.0f;
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
            float inv_u_fac = (nduscale[col] * utsc[col]) / (safe_feff * u_star);
            float cd_u3 = CD_C * u_star * u_star * u_star;
            for (int r = 0; r < 12; ++r) {
                float wr = rw_r[r] * alpha[r];
                if (wr == 0.0f) continue;
                float exc = w_pct - wres[r];
                float wet_f = (exc > 0.0f) ? sqrt(1.0f + 1.21f * pow(exc, 0.68f)) : 1.0f;
                float r_fac = wet_f * inv_u_fac;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
                int base_wm = r * 5 * 191;
                for (int k = 0; k < 191; ++k) {
                    float rat = uth[k] * r_fac;
                    if (rat >= 1.0f) continue;
                    float op = 1.0f + rat;
                    float bk = op * op * (1.0f - rat) * cd_u3;
                    a0 += wm[base_wm + k] * bk;
                    a1 += wm[base_wm + 191 + k] * bk;
                    a2 += wm[base_wm + 382 + k] * bk;
                    a3 += wm[base_wm + 573 + k] * bk;
                    a4 += wm[base_wm + 764 + k] * bk;
                }
                m0 += a0 * wr;
                m1 += a1 * wr;
                m2 += a2 * wr;
                m3 += a3 * wr;
                m4 += a4 * wr;
            }
        """
    else:
        salt_loop = """
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
            float r_fac = (nduscale[col] * utsc[col]) / (safe_feff * u_star);
            float cd_u3 = CD_C * u_star * u_star * u_star;
            for (int r = 0; r < 12; ++r) {
                float wr = rw_r[r] * alpha[r];
                if (wr == 0.0f) continue;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
                int base_wm = r * 5 * 191;
                for (int k = 0; k < 191; ++k) {
                    float rat = uth[k] * r_fac;
                    if (rat >= 1.0f) continue;
                    float op = 1.0f + rat;
                    float bk = op * op * (1.0f - rat) * cd_u3;
                    a0 += wm[base_wm + k] * bk;
                    a1 += wm[base_wm + 191 + k] * bk;
                    a2 += wm[base_wm + 382 + k] * bk;
                    a3 += wm[base_wm + 573 + k] * bk;
                    a4 += wm[base_wm + 764 + k] * bk;
                }
                m0 += a0 * wr;
                m1 += a1 * wr;
                m2 += a2 * wr;
                m3 += a3 * wr;
                m4 += a4 * wr;
            }
        """

    if fixed_num:
        num_code = """
            float n_acc = mass_acc * params_f[8];
            float n_cor = mass_cor * params_f[9];
        """
    else:
        num_code = """
            float num_acc_i = m1 * scale_v;
            float num_cor_i = m3 * scale_v;
            float d_acc = (num_acc_i > 0.0f) ? (pow(mass_acc / num_acc_i, 1.0f / 3.0f) * 1.0e-2f) : params_f[8];
            float d_cor = (num_cor_i > 0.0f) ? (pow(mass_cor / num_cor_i, 1.0f / 3.0f) * 1.0e-2f) : params_f[9];
            float pi6_rho = params_f[10];
            float n_acc = mass_acc / (pi6_rho * d_acc * d_acc * d_acc);
            float n_cor = mass_cor / (pi6_rho * d_cor * d_cor * d_cor);
        """

    in_names = [
        "meta_i",
        "params_f",
        "u10",
        "pot",
        "snow",
        "wetness",
        "row10",
        "psrc",
        "nduscale",
        "utsc",
        "wm",
        "alpha",
        "uth",
    ]
    if fecan:
        in_names.append("wres")
    if use_z0_map:
        in_names.append("z0_arr")

    src = f"""
        const float VK_100 = {float(VK * 100.0):.8f}f;
        const float ZZ_C = {float(ZZ):.8f}f;
        const float CD_C = {float(CD):.10e}f;
        const float HIGH_W = {float(HIGH_WIND_MS):.6f}f;
        uint col = thread_position_in_grid.x;
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;

        float z0 = {z0_expr};
        float z0s = params_f[1];
        float inv_feff_den = params_f[2];
        float umin = params_f[3];
        float lai_gate = params_f[4];
        float w0 = params_f[5];
        float flux_scale = params_f[6];

        float u10_v = u10[col];
        float pot_v = pot[col];
        float snow_v = snow[col];
        float wet_v = wetness[col];

        float feff = clamp(1.0f - log(z0 / z0s) * inv_feff_den, 0.0f, 1.0f);
        float u_star = VK_100 * u10_v / log(ZZ_C / z0);
        float safe_feff = (feff > 0.0f) ? feff : 1.0f;

        bool active = (feff > 0.0f)
                   && (u_star > 0.0f)
                   && (u_star >= umin * nduscale[col] / safe_feff)
                   && (pot_v > lai_gate);

        if (!active) {{
            out_buf[0u * ncols + col] = 0.0f;
            out_buf[1u * ncols + col] = 0.0f;
            out_buf[2u * ncols + col] = 0.0f;
            out_buf[3u * ncols + col] = 0.0f;
            out_buf[4u * ncols + col] = 0.0f;
            out_buf[5u * ncols + col] = wet_v;
            out_buf[6u * ncols + col] = 0.0f;
            return;
        }}

        float rw_r[12];
        for (int r = 0; r < 10; ++r) {{
            rw_r[r] = row10[uint(r) * ncols + col];
        }}
        float psrc_v = psrc[col];
        bool is_high = u10_v > HIGH_W;
        rw_r[10] = is_high ? 0.0f : psrc_v;
        rw_r[11] = is_high ? psrc_v : 0.0f;

        {salt_loop}

        float dry_scale = 10.0f * (1.0f - snow_v) * pot_v;
        float scale_v = ((wet_v <= w0) ? dry_scale : 0.0f) * flux_scale;
        float mass_acc = m0 * scale_v;
        float mass_cor = m2 * scale_v;
        float mass_all = m4 * scale_v;
        float gate_v = (m4 * dry_scale > 0.0f) ? 1.0f : 0.0f;

        {num_code}

        out_buf[0u * ncols + col] = mass_acc;
        out_buf[1u * ncols + col] = mass_cor;
        out_buf[2u * ncols + col] = n_acc;
        out_buf[3u * ncols + col] = n_cor;
        out_buf[4u * ncols + col] = mass_all - mass_acc - mass_cor;
        out_buf[5u * ncols + col] = wet_v;
        out_buf[6u * ncols + col] = gate_v;
    """
    kern = metal_kernel(
        name=f"jam_dust_salt_f{int(fecan)}_n{int(fixed_num)}_z{int(use_z0_map)}",
        input_names=in_names,
        output_names=["out_buf"],
        header=_HEADER,
        source=src,
    )
    _KERN_CACHE[key] = kern
    return kern










def _get_flush_emissions_kern(
    n_tr: int,
    nlev: int,
    is_zero: bool,
    sfc_tr_indices: tuple[int, ...],
    n_prof: int,
    anthro_pairs: tuple[tuple[int, int], ...],
    has_volc: bool,
    has_erupt: bool,
    volc_specs: tuple[tuple[int, float, float], ...],
):
    key = (
        "flush_emi_v1",
        n_tr,
        nlev,
        is_zero,
        sfc_tr_indices,
        n_prof,
        anthro_pairs,
        has_volc,
        has_erupt,
        volc_specs,
    )
    kern = _KERN_CACHE.get(key)
    if kern is not None:
        return kern

    sfc_pos_of = {ti: pos for pos, ti in enumerate(sfc_tr_indices)}
    anthro_by_tr: dict[int, list[tuple[int, int]]] = {}
    for pair_pos, (s_idx, ti) in enumerate(anthro_pairs):
        anthro_by_tr.setdefault(ti, []).append((s_idx, pair_pos))
    volc_of = {ti: (df, ef) for ti, df, ef in volc_specs}

    in_names = ["meta_i", "rho", "dz"]
    if not is_zero:
        in_names.append("acc_in")
    if sfc_tr_indices:
        in_names.append("sfc_flux")
    if n_prof > 0:
        in_names.extend(["height_full", "prof_hs", "anthro_flux"])
    if has_volc:
        in_names.extend(["volc_slot", "volc_degas"])
        if has_erupt:
            in_names.append("volc_erupt")

    lines = [
        f"const int NLEV = {nlev};",
        "uint col = thread_position_in_grid.x;",
        "uint ncols = uint(meta_i[0]);",
        "if (col >= ncols) return;",
        "uint ncell = uint(NLEV) * ncols;",
    ]

    if n_prof > 0:
        # Weights are normalised in the log domain, as the jcm term does: the
        # column maximum of the exponent is subtracted, so the normaliser is at
        # least the thickness of the level nearest the injection height even
        # where the plain Gaussian underflows towards zero (high terrain). The
        # nearest level takes all the mass only when the plain sum is exactly
        # zero.
        for s in range(n_prof):
            lines.append(
                f"float h_{s} = prof_hs[{2 * s}]; "
                f"float inv_sig_{s} = prof_hs[{2 * s + 1}]; "
                f"float plain_{s} = 0.0f; float emax_{s} = -1.0e38f; "
                f"float bdiff_{s} = 1.0e38f; int blev_{s} = 0;"
            )
        lines.append("for (int lev = 0; lev < NLEV; ++lev) {")
        lines.append("    uint cell = uint(lev) * ncols + col;")
        lines.append("    float hf = height_full[cell];")
        lines.append("    float dzk = dz[cell];")
        for s in range(n_prof):
            lines.append(f"    float df_{s} = fabs(hf - h_{s});")
            lines.append(
                f"    if (df_{s} < bdiff_{s}) {{ bdiff_{s} = df_{s}; blev_{s} = lev; }}"
            )
            lines.append(f"    float zs_{s} = (hf - h_{s}) * inv_sig_{s};")
            lines.append(f"    float ex_{s} = -0.5f * zs_{s} * zs_{s};")
            lines.append(f"    emax_{s} = fmax(emax_{s}, ex_{s});")
            lines.append(f"    plain_{s} += exp(ex_{s}) * dzk;")
        lines.append("}")
        for s in range(n_prof):
            lines.append(f"float tot_{s} = 0.0f;")
        lines.append("for (int lev = 0; lev < NLEV; ++lev) {")
        lines.append("    uint cell = uint(lev) * ncols + col;")
        lines.append("    float hf = height_full[cell];")
        lines.append("    float dzk = dz[cell];")
        for s in range(n_prof):
            lines.append(f"    float zs_{s} = (hf - h_{s}) * inv_sig_{s};")
            lines.append(
                f"    tot_{s} += exp(-0.5f * zs_{s} * zs_{s} - emax_{s}) * dzk;"
            )
        lines.append("}")
        for s in range(n_prof):
            lines.append(f"float inv_tot_{s} = 1.0f / tot_{s};")

    if has_volc:
        lines.append("int vslot = volc_slot[col];")
        lines.append("uint n_u_volc = uint(meta_i[1]);")

    lines.append("for (int lev = 0; lev < NLEV; ++lev) {")
    lines.append("    uint cell = uint(lev) * ncols + col;")
    lines.append("    float dzk = dz[cell];")
    lines.append("    float inv_dm = 1.0f / (rho[cell] * dzk);")
    if n_prof > 0:
        lines.append("    float hf = height_full[cell];")
        for s in range(n_prof):
            lines.append(f"    float zs_{s} = (hf - h_{s}) * inv_sig_{s};")
            lines.append(
                f"    float w_{s} = (plain_{s} > 0.0f) "
                f"? (exp(-0.5f * zs_{s} * zs_{s} - emax_{s}) * dzk * inv_tot_{s}) "
                f": ((lev == blev_{s}) ? 1.0f : 0.0f);"
            )
    if has_volc:
        lines.append(
            "    float v_deg = (vslot >= 0) ? volc_degas[uint(lev) * n_u_volc + uint(vslot)] : 0.0f;"
        )
        if has_erupt:
            lines.append(
                "    float v_erp = (vslot >= 0) ? volc_erupt[uint(lev) * n_u_volc + uint(vslot)] : 0.0f;"
            )

    for ti in range(n_tr):
        terms: list[str] = []
        for s_idx, p_pos in anthro_by_tr.get(ti, ()):
            terms.append(f"w_{s_idx} * anthro_flux[{p_pos}u * ncols + col]")
        if ti in volc_of:
            df, ef = volc_of[ti]
            if df != 0.0:
                terms.append(f"{df:.9e}f * v_deg")
            if has_erupt and ef != 0.0:
                terms.append(f"{ef:.9e}f * v_erp")

        has_sfc_t = ti in sfc_pos_of
        s_pos = sfc_pos_of.get(ti, 0)
        idx_expr = f"{ti}u * ncell + cell"

        if not terms and not has_sfc_t:
            if is_zero:
                lines.append(f"    acc_out[{idx_expr}] = 0.0f;")
            else:
                lines.append(f"    acc_out[{idx_expr}] = acc_in[{idx_expr}];")
            continue

        flx_expr = " + ".join(terms) if terms else "0.0f"
        if has_sfc_t:
            if terms:
                flx_expr = (
                    f"(({flx_expr}) + ((lev == (NLEV - 1)) ? sfc_flux[{s_pos}u * ncols + col] : 0.0f))"
                )
            else:
                flx_expr = (
                    f"((lev == (NLEV - 1)) ? sfc_flux[{s_pos}u * ncols + col] : 0.0f)"
                )
        dq_expr = f"({flx_expr}) * inv_dm"
        if is_zero:
            lines.append(f"    acc_out[{idx_expr}] = {dq_expr};")
        else:
            lines.append(f"    acc_out[{idx_expr}] = acc_in[{idx_expr}] + {dq_expr};")

    lines.append("}")
    src = "\n".join(lines)
    digest = hashlib.md5(repr(key).encode()).hexdigest()[:12]
    kern = metal_kernel(
        name=f"jam_flush_emi_{digest}",
        input_names=in_names,
        output_names=["acc_out"],
        header=_HEADER,
        source=src,
    )
    _KERN_CACHE[key] = kern
    return kern


