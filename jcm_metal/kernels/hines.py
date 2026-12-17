"""Mirror of :class:`jcm.physics.gravity_waves.hines.hines.HinesGwd`."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

import jcm.constants as c

from jcm_metal.kernels import hines_metal
from jcm_metal.loop.staged import get_col_diag_mlx, jax_to_mx
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx

#: The kernel's launch-level and column-count limits (its workspace is sized
#: from ``nlev``).
_MAX_LEVELS = 128


@jax.jit
def add_stacked(acc_u, acc_v, acc_t, d3):
    """Add a ``(3, nlev, ncols)`` stack of u, v and T tendencies to the totals."""
    return acc_u + d3[0], acc_v + d3[1], acc_t + d3[2]


def flush_pending(acc_u, acc_v, acc_t, mlx_ctx: dict, device: Any):
    """Add a pending Hines tendency, if one is left in ``mlx_ctx``, to the totals.

    Hines leaves its tendency pending when the SSO kernel follows it, so that
    one dispatch can add it; any other stage that comes first calls this.
    """
    pending = mlx_ctx.pop("pending_gwd_d3_mx", None)
    if pending is None:
        return acc_u, acc_v, acc_t
    d3_mx = mx.stack(list(pending), axis=0)
    mx.eval(d3_mx)
    d3_j = jax.device_put(np.array(d3_mx, copy=False), device)
    return add_stacked(acc_u, acc_v, acc_t, d3_j)


@register
class HinesGwdMirror(TermMirror):
    """Hines gravity-wave drag as one kernel launch per step.

    The kernel computes the tendencies on the GPU. When the SSO kernel follows,
    they stay on the GPU for it to add; otherwise they are added to the running
    totals here.
    """

    reference = "jcm.physics.gravity_waves.hines.hines:HinesGwd"
    follows = {"launch_level": "level of the grid, handed to the kernel"}

    def __init__(self, term):
        super().__init__(term)
        self._params_cache: tuple[tuple[Any, ...], Any] | None = None

    @classmethod
    def unsupported(cls, term) -> str | None:
        if term.launch_level is None:
            return "its launch level is not resolved (cache_coords has not run)"
        return None

    def _params_mx(self, params):
        refs = (
            params.rms_launch_wind, params.typical_horizontal_wavenumber,
            params.min_vertical_wavenumber, params.compute_heating,
            params.wave_amplitude_factor, params.spectrum_width_factor,
            params.mol_diffusion_factor, params.heating_efficiency,
            params.smoothing_coeff, c.physical_constants,
        )
        cached = self._params_cache
        if cached is None or not all(a is b for a, b in zip(cached[0], refs)):
            cached = (refs, hines_metal.pack_params(params, c))
            self._params_cache = cached
        return cached[1]

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        launch_level = int(self.term.launch_level)
        nlev = int(vec_state.temperature.shape[0])
        launch_idx = nlev - launch_level - 1
        if launch_idx < 0:
            # The launch level is not on this grid; jcm applies no drag then.
            return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
        if launch_idx == 0 or nlev > _MAX_LEVELS:
            raise NotImplementedError(
                f"the Hines kernel needs a launch level that leaves at least "
                f"one level above it and at most {_MAX_LEVELS} levels (got "
                f"launch_level={launch_level} on {nlev} levels)")
        params = self.term.params.get_value()

        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is not None:
            temp_mx, p_full_mx = tp_mx[0], tp_mx[1]
        else:
            temp_mx = jax_to_mx(vec_state.temperature)
            p_full_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")
        p_half_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_half")
        rho_mx = mlx_ctx.get("air_density_mx")
        if rho_mx is None:
            rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
            mlx_ctx["air_density_mx"] = rho_mx
        uv_mx = mlx_ctx.get("uv_wind_mx")
        if uv_mx is None:
            uv_mx = (jax_to_mx(vec_state.u_wind), jax_to_mx(vec_state.v_wind))
            mlx_ctx["uv_wind_mx"] = uv_mx
        du_mx, dv_mx, dt_mx = hines_metal.run_hines_mlx(
            p_full_mx=p_full_mx, p_half_mx=p_half_mx, rho_mx=rho_mx,
            temp_mx=temp_mx, u_mx=uv_mx[0], v_mx=uv_mx[1],
            params_mx=self._params_mx(params), launch_level=launch_level)
        if mlx_ctx.get("fuse_hines_into_sso", False):
            mlx_ctx["pending_gwd_d3_mx"] = (du_mx, dv_mx, dt_mx)
            return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
        d3_mx = mx.stack([du_mx, dv_mx, dt_mx], axis=0)
        mx.eval(d3_mx)
        d3_j = jax.device_put(np.array(d3_mx, copy=False), mps_dev)
        new_u, new_v, new_t = add_stacked(acc_u, acc_v, acc_t, d3_j)
        return new_u, new_v, new_t, acc_q, acc_tr_mx, dyn_diag
