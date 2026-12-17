"""Metal mirror of ``StokesSedimentation``.

Gravitational settling of the interstitial aerosol is a donor-cell column
sweep, one thread per column, over the wet radius and wet density of the M7
kernel's ``jam_mx``. The surface flux joins the AeroCom ``dry_*`` / ``sed_*``
ledger either on the GPU (when the loop defers it) or through JAX.

The key table is in :mod:`jcm_metal.kernels.m7`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm_metal.kernels.emissions_metal import DRY_DEFER_KEYS, _get_unpack_1d_jit
from jcm_metal.kernels.m7 import unsupported_population
from jcm_metal.loop.staged import get_col_diag_mlx, jax_to_mx
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import metal_kernel, mx

@register
class StokesSedimentationMirror(TermMirror):
    """Donor-cell settling of every sedimenting mode's number and mass tracers."""

    reference = ("jcm.physics.aerosol.jam.sedimentation.sedi_term:"
                 "StokesSedimentation")
    needs = ("M7JaxMicrophysics",)

    @classmethod
    def unsupported(cls, term):
        reason = unsupported_population(term._spec)
        if reason is None and not any(m.sediments for m in term._spec.modes):
            return "no mode of its population sediments"
        return reason

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES,
            SPLIT_SPECIES,
            _species_of,
        )

        term = self.term
        if vec_state.temperature.shape[0] > 128:
            raise ValueError(
                "the sedimentation kernel is written for at most 128 levels, "
                f"not {vec_state.temperature.shape[0]}.")
        jam_mx = mlx_ctx["jam_mx"]

        sed_modes = []
        sed_names: list[str] = []
        for idx_m, mode in enumerate(term._spec.modes):
            if not mode.sediments:
                continue
            entries = [(0, number_name(mode.short))] + [
                (3, mass_name(sp, mode.short)) for sp in mode.species]
            for _, nm in entries:
                if nm not in tr_idx_map:
                    raise RuntimeError(
                        f"StokesSedimentation needs the tracer {nm}, which the "
                        "model does not carry.")
                sed_names.append(nm)
            sed_modes.append((
                idx_m,
                float(mode.geom_std_dev),
                mode.short == "cor",
                tuple((mom, tr_idx_map[nm]) for mom, nm in entries),
            ))

        params = term.params.get_value()
        dt_f = float(dt_seconds)
        vel_scale_f = float(np.asarray(params.velocity_scale))
        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is None:
            t_mx = jax_to_mx(vec_state.temperature)
            p_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")
            tp_mx = mx.stack([t_mx, p_mx], axis=0)
            mlx_ctx["tp_mx"] = tp_mx
        rho_a_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
        dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")
        acc_tr_mx, surf_flux_mx = run_stokes_sedi_mlx(
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            r_wet_mx=jam_mx[1],
            rho_p_mx=jam_mx[2],
            tp_mx=tp_mx,
            rho_a_mx=rho_a_mx,
            dz_mx=dz_mx,
            dt_f=dt_f,
            vel_scale_f=vel_scale_f,
            sed_modes=tuple(sed_modes),
            k_sed=len(sed_names),
        )
        stale_in_jax.update(tr_idx_map[nm] for nm in sed_names)

        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        if bool(mlx_ctx.get("flux_reset_done", False)) and mlx_out3d_accum is not None:
            ncols = int(state_tr_mx.shape[2])
            z_1d_mx = mx.zeros((ncols,), dtype=mx.float32)
            sp_tot_mx: dict[str, object] = {}
            sed_du_mx = z_1d_mx
            for k_i, nm in enumerate(sed_names):
                sf_k = surf_flux_mx[k_i]
                sp = _species_of(nm)
                if sp is not None and sp in DEPOSITED_SPECIES:
                    prev_s = sp_tot_mx.get(sp)
                    sp_tot_mx[sp] = sf_k if prev_s is None else (prev_s + sf_k)
                if nm.startswith(("m_du_", "mc_du_")):
                    sed_du_mx = sed_du_mx + sf_k

            row_map = {f"dry_{sp}": sp_tot_mx.get(sp, z_1d_mx)
                       for sp in DEPOSITED_SPECIES}
            row_map["sed_du"] = sed_du_mx
            if term._split_fluxes:
                for sp in SPLIT_SPECIES:
                    row_map[f"sed_{sp}"] = sp_tot_mx.get(sp, z_1d_mx)
            dry_24_mx = mx.stack(
                [row_map.get(k, z_1d_mx) for k in DRY_DEFER_KEYS], axis=0)
            prev_dry = mlx_out3d_accum.get("dry_1d")
            mlx_out3d_accum["dry_1d"] = (
                dry_24_mx if prev_dry is None else (prev_dry + dry_24_mx))
            if not mlx_ctx.get("materialize_final_carry", False):
                return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
            mlx_ctx["_sedi_final_map_mx"] = row_map
            mx.eval(acc_tr_mx, dry_24_mx)
            dry_j = jax.device_put(np.array(dry_24_mx, copy=False), mps_dev)
            dry_tup = _get_unpack_1d_jit(len(DRY_DEFER_KEYS))(dry_j)
            flux_updates = {k: dry_tup[pos]
                            for pos, k in enumerate(DRY_DEFER_KEYS)
                            if k in row_map}
            return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                    {**dyn_diag, **flux_updates})

        mx.eval(acc_tr_mx, surf_flux_mx)
        surf_flux_j = jax.device_put(np.array(surf_flux_mx, copy=False), mps_dev)
        flux_updates = _flux_post(tuple(sed_names), term._split_fluxes)(
            surf_flux_j,
            {k: dyn_diag[k] for k in dyn_diag if k.startswith(("dry_", "sed_"))})
        return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                {**dyn_diag, **flux_updates})




_KERNEL_CACHE: dict[tuple, object] = {}
_POST_CACHE: dict[tuple, object] = {}


def run_stokes_sedi_mlx(
    *,
    state_tr_mx,
    acc_tr_mx,
    r_wet_mx,
    rho_p_mx,
    tp_mx,
    rho_a_mx,
    dz_mx,
    dt_f: float,
    vel_scale_f: float,
    sed_modes: tuple,
    k_sed: int,
):
    n_tr_all, nlev, ncols = (int(d) for d in state_tr_mx.shape)
    mfp_const = math.sqrt(math.pi * float(c.r_universal) / (2.0 * float(c.m_air)))
    grav_f = float(c.grav)
    key = ("sedi_v2", n_tr_all, nlev, k_sed, sed_modes, mfp_const, grav_f)
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        fp_decls = [f"float fp_{p} = 0.0f;" for p in range(k_sed)]
        sed_tr_set: set[int] = set()
        mode_blocks = []
        pos = 0
        for idx_m, gsd, is_cor, entries in sed_modes:
            ln_s = math.log(gsd)
            rf3 = math.exp(3.0 * ln_s * ln_s)
            sdrag = 0.8 if is_cor else 1.0
            v_fac = (2.0 * grav_f / 9.0) * math.exp(2.0 * ln_s * ln_s) * sdrag
            lines = [
                f"float rw = min(r_wet[uint({idx_m} * NLEV + k) * ncols + col], 25.0e-6f);",
                f"float rhop = rho_p[uint({idx_m} * NLEV + k) * ncols + col];",
                "float r0 = rw;",
                "float kn0 = mfp / max(r0, 1.0e-10f);",
                "float cunn0 = 1.0f + kn0 * (1.257f + 0.4f * exp(-1.1f / max(kn0, 1.0e-12f)));",
                f"float v0 = min(vel_scale * {v_fac:.9e}f * rhop * r0 * r0 * cunn0 * inv_mu, v_cap);",
                f"float r3 = rw * {rf3:.9e}f;",
                "float kn3 = mfp / max(r3, 1.0e-10f);",
                "float cunn3 = 1.0f + kn3 * (1.257f + 0.4f * exp(-1.1f / max(kn3, 1.0e-12f)));",
                f"float v3 = min(vel_scale * {v_fac:.9e}f * rhop * r3 * r3 * cunn3 * inv_mu, v_cap);",
            ]
            for mom, tr_idx in entries:
                sed_tr_set.add(int(tr_idx))
                v_var = "v0" if mom == 0 else "v3"
                lines.append(f"float a_old_{pos} = acc_tr[{tr_idx}u * ncell + ck];")
                lines.append(
                    f"float q_{pos} = max(state_tr[{tr_idx}u * ncell + ck] + dt * a_old_{pos}, 0.0f);"
                )
                lines.append(f"float flx_{pos} = rho_a * {v_var} * q_{pos};")
                lines.append(
                    f"acc_out[{tr_idx}u * ncell + ck] = a_old_{pos} + (fp_{pos} - flx_{pos}) * inv_dm;"
                )
                lines.append(f"fp_{pos} = flx_{pos};")
                pos += 1
            mode_blocks.append("{\n                " + "\n                ".join(lines) + "\n            }")

        other_lines = [
            f"acc_out[{ti}u * ncell + ck] = acc_tr[{ti}u * ncell + ck];"
            for ti in range(n_tr_all)
            if ti not in sed_tr_set
        ]
        surf_writes = [
            f"surf_out[{p}u * ncols + col] = fp_{p};" for p in range(k_sed)
        ]
        decls_s = "\n        ".join(fp_decls)
        modes_s = "\n            ".join(mode_blocks + other_lines)
        surf_s = "\n        ".join(surf_writes)
        src = f"""
            const int NLEV = {nlev};
            uint col = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            if (col >= ncols) return;

            uint ncell = uint(NLEV) * ncols;
            float dt = params_f[0];
            float inv_dt = 1.0f / dt;
            float vel_scale = params_f[1];
            {decls_s}

            for (int k = 0; k < NLEV; ++k) {{
                uint ck = uint(k) * ncols + col;
                float temp = tp_in[ck];
                float pres = tp_in[ncell + ck];
                float rho_a = rho_in[ck];
                float dz = dz_in[ck];

                float sq_t = sqrt(temp);
                float mu = 1.458e-6f * (temp * sq_t) / (temp + 110.4f);
                float inv_mu = 1.0f / mu;
                float mfp = (mu / pres) * ({mfp_const:.9e}f * sq_t);
                float v_cap = dz * inv_dt;
                float inv_dm = 1.0f / (rho_a * dz);

                {modes_s}
            }}
            {surf_s}
        """
        kern = metal_kernel(
            name=f"stokes_sedi_col_v2_n{n_tr_all}_l{nlev}_k{k_sed}",
            input_names=[
                "meta_i",
                "params_f",
                "state_tr",
                "acc_tr",
                "r_wet",
                "rho_p",
                "tp_in",
                "rho_in",
                "dz_in",
            ],
            output_names=["acc_out", "surf_out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=src,
        )
        _KERNEL_CACHE[key] = kern

    gx = ((ncols + 255) // 256) * 256
    meta_i = mx.array([ncols], dtype=mx.int32)
    params_f = mx.array([dt_f, vel_scale_f], dtype=mx.float32)
    return kern(
        inputs=[
            meta_i,
            params_f,
            state_tr_mx,
            acc_tr_mx,
            r_wet_mx,
            rho_p_mx,
            tp_mx,
            rho_a_mx,
            dz_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tr_all, nlev, ncols), (k_sed, ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )


def _flux_post(names: tuple[str, ...], split_fluxes: bool):
    key = (names, split_fluxes)
    fn = _POST_CACHE.get(key)
    if fn is not None:
        return fn

    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        SPLIT_SPECIES,
        _species_of,
    )

    sp_idx = {
        sp: tuple(k for k, nm in enumerate(names) if _species_of(nm) == sp)
        for sp in DEPOSITED_SPECIES
    }
    du_idx = tuple(
        k for k, nm in enumerate(names) if nm.startswith(("m_du_", "mc_du_"))
    )

    @jax.jit
    def _post(surf_flux, prev_fluxes):
        zero_2d = jnp.zeros(surf_flux.shape[1:], dtype=surf_flux.dtype)
        sp_totals = {}
        for sp, idxs in sp_idx.items():
            if idxs:
                acc = surf_flux[idxs[0]]
                for i in idxs[1:]:
                    acc = acc + surf_flux[i]
                sp_totals[sp] = acc
        sed_du = zero_2d
        for i in du_idx:
            sed_du = sed_du + surf_flux[i]
        out = dict(prev_fluxes)
        for sp in DEPOSITED_SPECIES:
            dkey = f"dry_{sp}"
            out[dkey] = out.get(dkey, zero_2d) + sp_totals.get(sp, zero_2d)
        if split_fluxes:
            for sp in SPLIT_SPECIES:
                skey = f"sed_{sp}"
                out[skey] = out.get(skey, zero_2d) + sp_totals.get(sp, zero_2d)
        out["sed_du"] = sed_du
        return out

    _POST_CACHE[key] = _post
    return _post
