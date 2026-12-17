"""The registry of Metal mirrors, and what the run loop asks of one."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from jcm_metal.mirror import registry as _registry
from jcm_metal.mirror.lock import Lock
from jcm_metal.mirror.registry import Accepted, Registry, Selection, class_path

#: Environment variable holding the stale-mirror policy (``fallback``/``warn``).
STALE_VARIABLE = "JCM_METAL_STALE"

REGISTRY = Registry(Lock(Path(__file__).with_name("reference.lock.json")),
                    STALE_VARIABLE)
register = REGISTRY.register

#: Lock names of the jcm code copied outside any term: the time loop, and the
#: semi-Lagrangian step of the dynamics.
RUN_LOOP = REGISTRY.rely_on("RunLoop")
DYNAMICS = REGISTRY.rely_on("SemiLagrangianStep")


class TermMirror(_registry.TermMirror):
    """A jcm term's Metal kernel, as :mod:`jcm_metal.loop.staged` runs it.

    Kernels pass fields to each other on the GPU through the step's
    ``mlx_ctx``, and some leave a result pending there for the next kernel to
    fold in. The attributes below say which pending results a mirror takes;
    the loop applies any other before it goes on.
    """

    #: Adds to the pending emission tendencies (and so lets them stay pending).
    defers_emissions: ClassVar[bool] = False
    #: Takes the pending cloud liquid and ice tendency of vertical diffusion.
    takes_pending_cloud_water: ClassVar[bool] = False
    #: Takes the pending non-orographic gravity-wave tendency.
    takes_pending_gravity_waves: ClassVar[bool] = False

    def reads_in_jax(self) -> frozenset[str]:
        """Return diagnostics whose column fields this mirror reads as JAX arrays.

        A kernel that computes a diagnostic keeps its column fields on the GPU
        unless something reads the JAX arrays. Terms that run as jcm's own code
        count by what they declare in ``requires``; a mirror counts by this.
        Surface fields (friction velocity, 10 m wind) are always handed back,
        so a mirror that reads only those leaves the diagnostic out: naming it
        here costs a transfer of every column field on every step.
        """
        return frozenset()

    def __call__(self, *, vec_state, state_tr_mx, acc_u, acc_v, acc_t, acc_q,
                 acc_tr_mx, stale_in_jax, mlx_ctx, tr_idx_map, dyn_diag,
                 dt_seconds, forcing, terrain, mps_dev) -> tuple[Any, ...]:
        """Run the term and add its tendencies to the running totals.

        Args:
            vec_state: Step-start state, ``(nlev, ncols)``. Its tracers are only
                filled in where some JAX code reads them.
            state_tr_mx: Step-start tracers on the GPU, ``(ntracer, nlev, ncols)``.
            acc_u: Running u-wind tendency (likewise ``acc_v``, ``acc_t``, ``acc_q``).
            acc_v: Running v-wind tendency.
            acc_t: Running temperature tendency.
            acc_q: Running specific-humidity tendency.
            acc_tr_mx: Running tracer tendencies on the GPU.
            stale_in_jax: Tracer indices whose ``acc_tr_mx`` is newer than the
                JAX copy; add those this kernel changes.
            mlx_ctx: This step's shared GPU-side fields and the loop's settings.
            tr_idx_map: Tracer name to index.
            dyn_diag: The diagnostics dict, without the loop's own entries.
            dt_seconds: Time step.
            forcing: Forcing of this step.
            terrain: Terrain.
            mps_dev: The JAX device results go to.

        Returns:
            ``(acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag)``.

        """
        raise NotImplementedError


def load_all() -> Registry:
    """Import every kernel module, which registers its mirrors."""
    import importlib
    import pkgutil

    from jcm_metal import kernels, radiation

    for package in (kernels, radiation):
        for module in pkgutil.iter_modules(package.__path__):
            importlib.import_module(f"{package.__name__}.{module.name}")
    return REGISTRY


__all__ = ["REGISTRY", "Accepted", "Selection", "TermMirror", "class_path",
           "load_all", "register"]
