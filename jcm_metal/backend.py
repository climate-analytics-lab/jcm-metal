"""The run backend jcm finds through its ``jcm.run_backends`` entry point."""

from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any

import jax

from jcm_metal import __version__, runtime


class MetalBackend:
    """Integrate on Apple Metal; see :class:`jcm.run_backends.RunBackend`.

    Importing this module must stay cheap and must succeed anywhere, because
    jcm loads every installed backend before it knows which one fits.
    """

    name = "metal"

    def unsupported_reason(self, model: Any, request: Any) -> str | None:
        """Return why this run cannot use the Metal loop, or ``None``."""
        reason = runtime.unavailable_reason()
        if reason is not None:
            return reason
        from jcm_metal.loop import run
        from jcm_metal.mirrors import DYNAMICS, REGISTRY, RUN_LOOP, load_all

        load_all()
        for name in (RUN_LOOP, DYNAMICS):
            usable, stale = REGISTRY.usable(name)
            if not usable:
                return f"{name}: {stale}"
        return run.unsupported_reason(model, request)

    def run(self, model: Any, request: Any) -> tuple:
        """Integrate one window, returning what jcm's own loop returns."""
        from jcm_metal.loop import run
        from jcm_metal.mirrors import load_all

        load_all()
        return run.run(model, request)

    def run_facts(self, model: Any) -> dict[str, Any]:
        """Say in the output file which of its terms came from a kernel."""
        from jcm_metal.mirrors import REGISTRY

        selection = REGISTRY.select(model.physics)
        facts = {
            "version": __version__,
            "emulated": runtime.emulating(),
            "kernels": sorted(m.name for m in selection.mirrors.values()),
            "run_as_jax": dict(sorted(selection.skipped.items())),
        }
        if selection.unfamiliar:
            facts["not_seen_in_parity_check"] = dict(selection.unfamiliar)
        return {"jcm_metal": facts}

    def prepare_chunk_io(self, model: Any, predictions: Any, run_state: Any,
                         *, checkpoint: bool) -> tuple:
        """Copy a finished chunk to the host on the integrating thread.

        JAX and MLX share one Metal device, which must not be driven from the
        I/O thread while the next chunk integrates, so nothing that goes there
        may still be on it.
        """
        boundary = SimpleNamespace(**jax.device_get(
            _boundary_projection(model.dycore)(run_state.dynamics)))
        if checkpoint:
            run_state = jax.device_get(run_state)
        return predictions.on_host(), run_state, boundary


@functools.lru_cache(maxsize=1)  # holds its dycore, so keep only the latest
def _boundary_projection(dycore: Any) -> Any:
    @jax.jit
    def project(dynamics):
        # Converting every tracer to grid space is most of the work of a full
        # ``to_physics_state``, and the health check reads only humidity.
        kept = {name: value for name, value in dynamics.tracers.items()
                if name == "specific_humidity"}
        state = dycore.to_physics_state(dynamics.replace(tracers=kept))
        return {name: getattr(state, name) for name in
                ("u_wind", "v_wind", "temperature", "specific_humidity")}

    return project


BACKEND = MetalBackend()
