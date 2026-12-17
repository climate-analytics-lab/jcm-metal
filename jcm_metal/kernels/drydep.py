"""Metal mirrors of ``SlinnDryDeposition`` and ``CAMDryDeposition``.

Surface dry deposition of the interstitial aerosol is one thread per column
over the lowest layer: the non-gravitational deposition velocity of each mode
and moment (Slinn's resistance in series, or CAM's land-cover collection) and
the resulting loss. The wet radius and density come from the M7 kernel's
``jam_mx``. The surface flux joins the AeroCom ``dry_*`` ledger either on the
GPU (when the loop defers it, together with sedimentation's) or through JAX.

The key table is in :mod:`jcm_metal.kernels.m7`.
"""

from __future__ import annotations

import hashlib
import math

import jax
import numpy as np

import jcm.constants as c
from jcm.physics.aerosol.jam.cloud_borne_store import carry_mode
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm_metal.kernels.emissions_metal import DRY_DEFER_KEYS, _get_unpack_1d_jit
from jcm_metal.kernels.m7 import unsupported_population
from jcm_metal.loop.staged import (
    accum_surface_dq_mlx,
    get_col_diag_mlx,
    jax_to_mx,
)
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import metal_kernel, mx

class _DryDepositionMirror(TermMirror):
    """The surface deposition kernel, shared by the two velocity schemes."""

    needs = ("M7JaxMicrophysics",)
    #: Whether the velocity is CAM's land-cover collection (else Slinn's).
    is_cam = False

    def __init__(self, term):
        super().__init__(term)
        self._kernel_cache: dict = {}
        self._fraction_cache: tuple | None = None

    @classmethod
    def unsupported(cls, term):
        if carry_mode(term._spec):
            return "its population carries a cloud-borne phase"
        return unsupported_population(term._spec)

    def reads_in_jax(self):
        """Return the previous step's friction velocity it reads as a JAX array."""
        return frozenset({"vertical_diffusion"})

    def _fractions(self, terrain, ncols):
        """Return CAM's land-cover fractions per column, as MLX."""
        frac_raw = self.term._fractions.get_value()
        fmask_in = getattr(terrain, "fmask", None)
        cache = self._fraction_cache
        if (cache is not None and cache[0] is frac_raw
                and cache[1] is fmask_in and cache[2] == ncols):
            return cache[3]
        frac_np = np.asarray(frac_raw, dtype=np.float32)
        if fmask_in is not None and bool(np.all(np.array(fmask_in, copy=False) == 0)):
            frac_np = np.broadcast_to(
                np.eye(11, dtype=np.float32)[6, :, None], (11, ncols)).copy()
        elif frac_np.shape[1] == 1 and ncols > 1:
            frac_np = np.broadcast_to(frac_np, (11, ncols)).copy()
        frac_mx = mx.array(frac_np)
        mx.eval(frac_mx)
        self._fraction_cache = (frac_raw, fmask_in, ncols, frac_mx)
        return frac_mx

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES,
            SPLIT_SPECIES,
        )

        term = self.term
        jam_mx = mlx_ctx["jam_mx"]
        dry_names: list[str] = []
        for mode in term._spec.modes:
            dry_names.append(number_name(mode.short))
            for sp in mode.species:
                dry_names.append(mass_name(sp, mode.short))
        missing = [nm for nm in dry_names if nm not in tr_idx_map]
        if missing:
            raise RuntimeError(
                f"Dry deposition needs the tracers {missing}, which the model "
                "does not carry.")

        dt_f = float(dt_seconds)
        ncols = int(state_tr_mx.shape[2])
        dry_idx = tuple(tr_idx_map[nm] for nm in dry_names)
        params = term.params.get_value()

        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is not None:
            t_sfc = tp_mx[0, -1, :]
            p_sfc = tp_mx[1, -1, :]
        else:
            t_sfc = jax_to_mx(vec_state.temperature)[-1, :]
            p_sfc = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")[-1, :]
        rho_sfc = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")[-1, :]
        dz_sfc = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")[-1, :]

        u_star_def_f, z_ref_f, z0_f, acc_scale_f = (
            float(np.asarray(v)) for v in (
                params.u_star_default, params.z_ref, params.z0, params.acc_scale))
        vdiff = dyn_diag.get("vertical_diffusion")
        if vdiff is not None:
            u_star = jax_to_mx(vdiff.surface_friction_velocity).reshape(ncols)
            if u_star.dtype != mx.float32:
                u_star = u_star.astype(mx.float32)
        else:
            u_star = mx.full((ncols,), u_star_def_f, dtype=mx.float32)

        tend_sfc_mx, dry_24_mx = run_drydep_sfc_kern_mlx(
            spec=term._spec,
            kernel_cache=self._kernel_cache,
            is_cam=self.is_cam,
            split_fluxes=bool(term._split_fluxes),
            dry_idx=dry_idx,
            dry_names=tuple(dry_names),
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            jam_mx=jam_mx,
            t_sfc=t_sfc,
            p_sfc=p_sfc,
            rho_sfc=rho_sfc,
            dz_sfc=dz_sfc,
            u_star=u_star,
            frac_mx=self._fractions(terrain, ncols) if self.is_cam else None,
            dt_f=dt_f,
            z_ref_f=z_ref_f,
            z0_f=z0_f,
            acc_scale_f=acc_scale_f,
        )
        acc_tr_mx = accum_surface_dq_mlx(acc_tr_mx, tend_sfc_mx, dry_idx)
        stale_in_jax.update(dry_idx)

        z_1d_mx = mx.zeros((ncols,), dtype=mx.float32)
        present_dry_keys: set[str] = {f"dry_{sp}" for sp in DEPOSITED_SPECIES} | {
            "turb_dry_du"}
        if term._split_fluxes:
            present_dry_keys.update(f"turb_dry_{sp}" for sp in SPLIT_SPECIES)

        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        if bool(mlx_ctx.get("flux_reset_done", False)) and mlx_out3d_accum is not None:
            prev_dry = mlx_out3d_accum.get("dry_1d")
            mlx_out3d_accum["dry_1d"] = (
                dry_24_mx if prev_dry is None else (prev_dry + dry_24_mx))
            if not mlx_ctx.get("materialize_final_carry", False):
                return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
            sedi_map = mlx_ctx.pop("_sedi_final_map_mx", {})
            sedi_24_mx = (
                mx.stack([sedi_map.get(k, z_1d_mx) for k in DRY_DEFER_KEYS], axis=0)
                if sedi_map else mx.zeros_like(dry_24_mx))
            comb_mx = sedi_24_mx + dry_24_mx
            mx.eval(acc_tr_mx, comb_mx)
            comb_j = jax.device_put(np.array(comb_mx, copy=False), mps_dev)
            comb_tup = _get_unpack_1d_jit(len(DRY_DEFER_KEYS))(comb_j)
            present_keys = set(sedi_map.keys()) | present_dry_keys
            flux_updates = {k: comb_tup[idx_k]
                            for idx_k, k in enumerate(DRY_DEFER_KEYS)
                            if k in present_keys}
            return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                    {**dyn_diag, **flux_updates})

        mx.eval(acc_tr_mx, dry_24_mx)
        upd_j = jax.device_put(np.array(dry_24_mx, copy=False), mps_dev)
        upd_tup = _get_unpack_1d_jit(len(DRY_DEFER_KEYS))(upd_j)
        flux_updates = {}
        for idx_k, k in enumerate(DRY_DEFER_KEYS):
            if k not in present_dry_keys:
                continue
            if k == "turb_dry_du":
                flux_updates[k] = upd_tup[idx_k]
            else:
                prev_j = dyn_diag.get(k)
                flux_updates[k] = (upd_tup[idx_k] if prev_j is None
                                   else (prev_j + upd_tup[idx_k]))
        return (acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                {**dyn_diag, **flux_updates})


@register
class SlinnDryDepositionMirror(_DryDepositionMirror):
    """Slinn's resistance-in-series deposition velocity."""

    reference = ("jcm.physics.aerosol.jam.drydep.drydep_term:"
                 "SlinnDryDeposition")


@register
class CAMDryDepositionMirror(_DryDepositionMirror):
    """CAM's land-cover collection with the host's neutral surface resistance."""

    reference = ("jcm.physics.aerosol.jam.drydep.drydep_term:"
                 "CAMDryDeposition")
    is_cam = True





def run_drydep_sfc_kern_mlx(
    *,
    spec: ModalAerosolSpec,
    kernel_cache: dict,
    is_cam: bool,
    split_fluxes: bool,
    dry_idx: tuple[int, ...],
    dry_names: tuple[str, ...],
    state_tr_mx,
    acc_tr_mx,
    jam_mx,
    t_sfc,
    p_sfc,
    rho_sfc,
    dz_sfc,
    u_star,
    frac_mx,
    dt_f: float,
    z_ref_f: float,
    z0_f: float,
    acc_scale_f: float,
):
    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        SPLIT_SPECIES,
        _species_of,
    )

    _, nlev, ncols = (int(d) for d in state_tr_mx.shape)
    n_modes = len(spec.modes)
    k_dry = len(dry_idx)
    mfp_c = math.sqrt(math.pi * float(c.r_universal) / (2.0 * float(c.m_air)))
    grav_f = float(c.grav)
    ak_6pi = float(c.ak / (6.0 * math.pi))

    key = (
        nlev,
        n_modes,
        is_cam,
        split_fluxes,
        dry_idx,
        dry_names,
        mfp_c,
        grav_f,
        ak_6pi,
    )
    kern = kernel_cache.get(key)
    if kern is None:
        key_pos = {k: idx for idx, k in enumerate(DRY_DEFER_KEYS)}
        acc_exprs: dict[int, list[str]] = {}
        mode_lines: list[str] = []
        pos = 0
        for i_m, mode in enumerate(spec.modes):
            ln_s = math.log(float(mode.geom_std_dev))
            rf3 = math.exp(3.0 * ln_s * ln_s)
            sdrag = 0.8 if mode.short == "cor" else 1.0
            v_fac = (2.0 * grav_f / 9.0) * math.exp(2.0 * ln_s * ln_s) * sdrag
            is_acc_m = mode.name.startswith("accum")
            m_lines = [
                f"float r_b_{i_m} = min(jam_in[uint((1 * {n_modes} + {i_m}) * NLEV + (NLEV - 1)) * ncols + col], 25.0e-6f);",
                f"float rhop_{i_m} = jam_in[uint((2 * {n_modes} + {i_m}) * NLEV + (NLEV - 1)) * ncols + col];",
            ]
            for mom, r_fac in ((0, 1.0), (3, rf3)):
                tag = f"{i_m}_{mom}"
                m_lines.append(f"float r_{tag} = r_b_{i_m} * {r_fac:.9e}f;")
                m_lines.append(f"float rs_{tag} = max(r_{tag}, 1.0e-10f);")
                m_lines.append(f"float kn_{tag} = mfp / rs_{tag};")
                m_lines.append(
                    f"float cc_{tag} = 1.0f + kn_{tag} * (1.257f + 0.4f * exp(-1.1f / max(kn_{tag}, 1.0e-12f)));"
                )
                m_lines.append(
                    f"float vg_{tag} = {v_fac:.9e}f * rhop_{i_m} * (r_{tag} * r_{tag}) * cc_{tag} * inv_mu;"
                )
                m_lines.append(
                    f"float diff_{tag} = ({ak_6pi:.9e}f * t_s * cc_{tag}) / (mu * rs_{tag});"
                )
                m_lines.append(f"float sc_{tag} = nu / diff_{tag};")
                if is_cam:
                    m_lines.append(
                        f"float vdep_{tag} = cam_vdep(rs_{tag}, r_{tag}, vg_{tag}, sc_{tag}, u_c, nu, ra, frac_in, col, ncols, {grav_f:.9e}f);"
                    )
                else:
                    m_lines.append(
                        f"float st_{tag} = vg_{tag} * (u_c * u_c) / ({grav_f:.9e}f * nu);"
                    )
                    m_lines.append(
                        f"float cond_{tag} = u_c * (rsqrt(sc_{tag}) + pow(10.0f, -3.0f / max(st_{tag}, 1.0e-6f)));"
                    )
                    m_lines.append(f"float rb_{tag} = 1.0f / max(cond_{tag}, 1.0e-12f);")
                    m_lines.append(f"float vdep_{tag} = 1.0f / (ra + rb_{tag});")
                if is_acc_m:
                    m_lines.append(f"vdep_{tag} *= acc_scale;")
                m_lines.append(f"float ldt_{tag} = max((vdep_{tag} / dz_s) * dt, 0.0f);")
                m_lines.append(
                    f"float rem_{tag} = (ldt_{tag} < 0.01f) ? (ldt_{tag} * (1.0f - ldt_{tag} * (0.5f - ldt_{tag} * (1.0f / 6.0f)))) : (1.0f - exp(-ldt_{tag}));"
                )

            entries = [(0, number_name(mode.short))] + [
                (3, mass_name(sp, mode.short)) for sp in mode.species
            ]
            for mom, nm in entries:
                tag = f"{i_m}_{mom}"
                tr_i = dry_idx[pos]
                m_lines.append(
                    f"float q_{pos} = max(state_tr[{tr_i}u * ncell + bot_c] + dt * acc_tr[{tr_i}u * ncell + bot_c], 0.0f);"
                )
                m_lines.append(f"float tnd_{pos} = -(rem_{tag} * q_{pos}) * inv_dt;")
                m_lines.append(f"tend_out[{pos}u * ncols + col] = tnd_{pos};")
                sp = _species_of(nm)
                is_du = nm.startswith(("m_du_", "mc_du_"))
                if (sp is not None and sp in DEPOSITED_SPECIES) or is_du:
                    m_lines.append(f"float flx_{pos} = -(tnd_{pos} * dm_s);")
                    if sp is not None and sp in DEPOSITED_SPECIES:
                        acc_exprs.setdefault(key_pos[f"dry_{sp}"], []).append(
                            f"flx_{pos}"
                        )
                        if split_fluxes and sp in SPLIT_SPECIES:
                            acc_exprs.setdefault(
                                key_pos[f"turb_dry_{sp}"], []
                            ).append(f"flx_{pos}")
                    if is_du:
                        acc_exprs.setdefault(key_pos["turb_dry_du"], []).append(
                            f"flx_{pos}"
                        )
                pos += 1
            mode_lines.extend(m_lines)

        dry_writes = []
        for row_i in range(len(DRY_DEFER_KEYS)):
            terms = acc_exprs.get(row_i)
            expr = (" + ".join(terms)) if terms else "0.0f"
            dry_writes.append(f"dry_out[{row_i}u * ncols + col] = {expr};")

        cam_helper = """
        inline float cam_vdep(
            float r_safe, float r_m, float vg, float sc, float u_c, float nu, float ra,
            const device float* frac_in, uint col, uint ncols, float grav
        ) {
            const float GAMMA[11] = {0.56f, 0.54f, 0.54f, 0.56f, 0.56f, 0.56f, 0.50f, 0.54f, 0.54f, 0.54f, 0.54f};
            const float ALPHA[11] = {1.5f, 1.2f, 1.2f, 0.8f, 1.0f, 0.8f, 100.0f, 50.0f, 2.0f, 1.2f, 50.0f};
            const float COLL[11] = {0.01f, 0.0035f, 0.0035f, 0.0051f, 0.002f, 0.005f, -1.0f, -1.0f, 0.01f, 0.0035f, -1.0f};
            const int WET[11] = {0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0};
            float sum_v = 0.0f;
            float st_wat = vg * (u_c * u_c) / (grav * nu);
            for (int c_i = 0; c_i < 11; ++c_i) {
                float fr = frac_in[uint(c_i) * ncols + col];
                if (fr == 0.0f) continue;
                bool hc = COLL[c_i] > 0.0f;
                float pc = max(COLL[c_i], 1.0e-12f);
                float st = hc ? ((vg * u_c) / (grav * pc)) : st_wat;
                float interc = hc ? (2.0f * (r_m / pc) * (r_m / pc)) : 0.0f;
                float imp_r = st / (ALPHA[c_i] + st);
                float imp = imp_r * imp_r;
                float stick = (WET[c_i] != 0) ? 1.0f : max(exp(-sqrt(max(st, 1.0e-30f))), 1.0e-10f);
                float rb = 1.0f / max(3.0f * u_c * stick * (pow(sc, -GAMMA[c_i]) + interc + imp), 1.0e-12f);
                sum_v += fr / (ra + rb + ra * rb * vg);
            }
            return sum_v;
        }
        """ if is_cam else ""

        in_names = [
            "meta_i",
            "params_f",
            "state_tr",
            "acc_tr",
            "jam_in",
            "t_in",
            "p_in",
            "rho_in",
            "dz_in",
            "ustar_in",
        ] + (["frac_in"] if is_cam else [])

        body_s = "\n        ".join(mode_lines + dry_writes)
        src = f"""
            const int NLEV = {nlev};
            uint col = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            if (col >= ncols) return;

            uint ncell = uint(NLEV) * ncols;
            uint bot_c = uint(NLEV - 1) * ncols + col;

            float dt = params_f[0];
            float inv_dt = 1.0f / dt;
            float log_zr_k = params_f[1];
            float acc_scale = params_f[2];

            float t_s = t_in[col];
            float p_s = p_in[col];
            float rho_s = rho_in[col];
            float dz_s = dz_in[col];
            float dm_s = rho_s * dz_s;
            float u_c = max(ustar_in[col], 1.0e-3f);
            float ra = log_zr_k / u_c;

            float sq_t = sqrt(t_s);
            float mu = 1.458e-6f * (t_s * sq_t) / (t_s + 110.4f);
            float inv_mu = 1.0f / mu;
            float nu = mu / rho_s;
            float mfp = (mu / p_s) * ({mfp_c:.9e}f * sq_t);

            {body_s}
        """
        digest = hashlib.md5(repr(key).encode()).hexdigest()[:10]
        kern = metal_kernel(
            name=f"jam_drydep_sfc_{digest}",
            input_names=in_names,
            output_names=["tend_out", "dry_out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n" + cam_helper,
            source=src,
        )
        kernel_cache[key] = kern

    inputs = [
        mx.array([ncols], dtype=mx.int32),
        mx.array(
            [dt_f, float(math.log(z_ref_f / z0_f) / 0.4), acc_scale_f],
            dtype=mx.float32,
        ),
        state_tr_mx,
        acc_tr_mx,
        jam_mx,
        t_sfc,
        p_sfc,
        rho_sfc,
        dz_sfc,
        u_star,
    ] + ([frac_mx] if is_cam else [])
    gx = ((ncols + 255) // 256) * 256
    return kern(
        inputs=inputs,
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_dry, ncols), (len(DRY_DEFER_KEYS), ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )
