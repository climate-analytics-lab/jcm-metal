"""Metal mirror of ``TracerVerticalDiffusion``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.vertical_diffusion.tracer_diffusion import _DM_FLOOR
from jcm_metal.kernels import tracer_vdiff_metal
from jcm_metal.loop.staged import (
    accum_tracer_dq_mlx,
    gather_working_tracers_mlx,
    get_col_diag_mlx,
    jax_to_mx,
)
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx


@jax.jit
def _env(kh, rho, dz):
    """Stack the exchange coefficient, air density and layer thickness."""
    return jnp.stack([kh, rho, dz], axis=0)


@register
class TracerVerticalDiffusionMirror(TermMirror):
    """Implicit tracer mixing on the GPU, one Thomas solve per tracer and column.

    The tracer stack and the accumulated tendencies stay in MLX. The exchange
    coefficient is the previous step's, from the GPU when the vertical
    diffusion kernel left it there and from the JAX diagnostics otherwise.
    """

    reference = ("jcm.physics.vertical_diffusion.tracer_diffusion:"
                 "TracerVerticalDiffusion")

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        vd = dyn_diag.get("vertical_diffusion")
        # Without a published exchange coefficient (the first step) jcm's term
        # mixes nothing. A tracer the model does not carry has no tendency.
        idx_tuple = tuple(tr_idx_map[nm] for nm in self.term._tracer_names
                          if nm in tr_idx_map)
        if vd is None or not idx_tuple:
            return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag

        dt_f = float(dt_seconds)
        diff_scale = float(np.asarray(
            self.term.params.get_value().diffusion_scale))
        prev_kh_mx = mlx_ctx.get("prev_kh_mx")
        if prev_kh_mx is not None:
            # The previous step's exchange coefficient, which a vertical
            # diffusion kernel keeps on the GPU instead of publishing it.
            env_mx = mx.stack([
                prev_kh_mx,
                get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density"),
                get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")])
        else:
            env_mx = jax_to_mx(_env(vd.kh, dyn_diag["air_density"],
                                    dyn_diag["layer_thickness"]))
        q_mx = gather_working_tracers_mlx(
            state_tr_mx, acc_tr_mx, idx_tuple, dt_f, floor_zero=False)
        params_mx = mx.array(np.array([dt_f, diff_scale], dtype=np.float32))
        dq_mx = tracer_vdiff_metal.run_tracer_vdiff_mlx(
            q_mx, env_mx, params_mx, float(_DM_FLOOR))
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, idx_tuple)
        stale_in_jax.update(idx_tuple)
        mx.eval(acc_tr_mx)
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
