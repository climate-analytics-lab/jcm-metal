"""Mirror of :class:`jcm.physics.gravity_waves.sso.lott_miller.LottMillerSso`."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

import jcm.constants as c

from jcm_metal.kernels import sso_metal
from jcm_metal.kernels.hines import add_stacked
from jcm_metal.loop.staged import get_col_diag_mlx, jax_to_mx
from jcm_metal.mirrors import TermMirror, register
from jcm_metal.runtime import mx

#: The kernel's range of level counts.
_MIN_LEVELS, _MAX_LEVELS = 4, 128


@register
class LottMillerSsoMirror(TermMirror):
    """Lott-Miller sub-grid orographic drag as one kernel launch per step.

    The kernel computes the tendencies on the GPU, adds a pending Hines
    tendency to them when one is left in ``mlx_ctx``, and the sum is added to
    the running totals here.
    """

    reference = "jcm.physics.gravity_waves.sso.lott_miller:LottMillerSso"
    takes_pending_gravity_waves = True
    follows = {"_nktopg": "level of the grid, handed to the kernel"}

    def __init__(self, term):
        super().__init__(term)
        self._orography: tuple[tuple[Any, ...], Any] | None = None
        self._params: tuple[float, tuple[Any, ...], Any] | None = None

    @classmethod
    def unsupported(cls, term) -> str | None:
        if term._nktopg is None:
            return "its level index nktopg is not derived (cache_coords has not run)"
        return None

    def _orography_mx(self, terrain, ncols: int):
        leaves = (terrain.orog, terrain.orostd, terrain.orosig, terrain.orogam,
                  terrain.orothe, terrain.oropic, terrain.oroval)
        cached = self._orography
        if cached is None or not all(a is b for a, b in zip(cached[0], leaves)):
            cached = (leaves, sso_metal.pack_orography(terrain, ncols))
            self._orography = cached
        return cached[1]

    def _params_mx(self, dt: float, params):
        refs = (params.min_peak_minus_mean_elevation, params.min_orog_std,
                params.wave_drag_coeff, params.blocked_flow_drag_coeff,
                c.physical_constants)
        cached = self._params
        if (cached is None or cached[0] != dt
                or not all(a is b for a, b in zip(cached[1], refs))):
            cached = (dt, refs, sso_metal.pack_params(dt, params, c))
            self._params = cached
        return cached[2]

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev):
        nlev, ncols = (int(d) for d in vec_state.temperature.shape)
        if not _MIN_LEVELS <= nlev <= _MAX_LEVELS:
            raise NotImplementedError(
                f"the SSO kernel needs between {_MIN_LEVELS} and {_MAX_LEVELS} "
                f"levels (got {nlev})")
        params = self.term.params.get_value()

        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is not None:
            temp_mx, p_full_mx = tp_mx[0], tp_mx[1]
        else:
            temp_mx = jax_to_mx(vec_state.temperature)
            p_full_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")
        p_half_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_half")
        h_full_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "height_full")
        uv_mx = mlx_ctx.get("uv_wind_mx")
        if uv_mx is None:
            uv_mx = (jax_to_mx(vec_state.u_wind), jax_to_mx(vec_state.v_wind))
            mlx_ctx["uv_wind_mx"] = uv_mx
        pending = mlx_ctx.pop("pending_gwd_d3_mx", None)
        d3_mx = sso_metal.run_sso_mlx(
            params_mx=self._params_mx(float(dt_seconds), params),
            orog_mx=self._orography_mx(terrain, ncols),
            p_full_mx=p_full_mx, p_half_mx=p_half_mx, h_full_mx=h_full_mx,
            temp_mx=temp_mx, u_mx=uv_mx[0], v_mx=uv_mx[1],
            nktopg=self.term._nktopg, ntop=1, prev_d3_mx=pending)
        mx.eval(d3_mx)
        d3_j = jax.device_put(np.array(d3_mx, copy=False), mps_dev)
        new_u, new_v, new_t = add_stacked(acc_u, acc_v, acc_t, d3_j)
        return new_u, new_v, new_t, acc_q, acc_tr_mx, dyn_diag
