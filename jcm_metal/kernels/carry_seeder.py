"""Metal mirror of ``AerosolCarrySeeder``."""

from __future__ import annotations

from typing import Any

import jax

from jcm.physics.aerosol.aerosol_types import AerosolData
from jcm.physics.radiation.band_config import RadiationBandConfig

from jcm_metal.mirrors import TermMirror, register


@register
class AerosolCarrySeederMirror(TermMirror):
    """Resets the shared ``aerosol`` slot to its all-zero base, on the JAX device.

    The base is built once per shape and device and handed out every step, as
    the arrays are never modified. Nothing runs on the GPU.
    """

    reference = "jcm.physics.aerosol.carry_seeder:AerosolCarrySeeder"

    def __init__(self, term: Any) -> None:
        super().__init__(term)
        self._bases: dict[tuple, AerosolData] = {}

    def __call__(self, *, vec_state, acc_u, acc_v, acc_t, acc_q, acc_tr_mx,
                 mlx_ctx, dyn_diag, mps_dev, **_):
        nlev, ncols = vec_state.temperature.shape
        # The band shape of the radiation backend, which the optics terms that
        # fill the slot afterwards rely on; broadband without a backend.
        band_config = mlx_ctx.get("band_config")
        if band_config is None:
            band_config = RadiationBandConfig.broadband()
        n_bnd_sw = len(band_config.sw_band_centers_nm)
        n_bnd_lw = len(band_config.lw_band_centers_nm)
        key = (ncols, nlev, n_bnd_sw, n_bnd_lw, mps_dev)
        base = self._bases.get(key)
        if base is None:
            with jax.default_device(mps_dev):
                base = AerosolData.zeros(
                    (ncols,), nlev, n_bnd_sw=n_bnd_sw, n_bnd_lw=n_bnd_lw)
            self._bases[key] = base
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, {**dyn_diag, "aerosol": base}
