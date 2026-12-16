"""Where arrays live and how a kernel is launched.

Every other module goes through here for the device, for moving arrays between
JAX and MLX, and for building a Metal kernel. That keeps one switch between the
two places the package runs:

- on a Mac, JAX runs on the ``mps`` backend and MLX launches the kernels on the
  same GPU;
- anywhere else, with ``JCM_METAL_EMULATE=1``, JAX and MLX run on the CPU and
  :mod:`jcm_metal.emulator` compiles each kernel's Metal source as C++. Only
  speed differs: the same kernels, run loop and hand-offs are exercised.
"""

from __future__ import annotations

import os
from typing import Any

import jax
import numpy as np

try:
    import mlx.core as mx
except ImportError:  # MLX is optional so that the package imports anywhere
    mx = None

PLATFORM = "mps"


def emulating() -> bool:
    """Whether kernels run in the CPU emulator instead of on a GPU."""
    return os.environ.get("JCM_METAL_EMULATE", "0") not in ("", "0")


def unavailable_reason() -> str | None:
    """Return why kernels cannot run in this process, or ``None`` if they can."""
    if mx is None:
        return "mlx is not installed"
    if emulating():
        if jax.default_backend() != "cpu":
            return "the emulator needs JAX on the CPU (JAX_PLATFORMS=cpu)"
        return None
    if jax.default_backend() != PLATFORM:
        return f"JAX runs on {jax.default_backend()!r}, not {PLATFORM!r}"
    if not mx.metal.is_available():
        return "mlx has no Metal device"
    return None


def device() -> Any:
    """Return the JAX device the run loop keeps its arrays on."""
    return jax.devices("cpu" if emulating() else PLATFORM)[0]


def to_mlx(array: jax.Array) -> Any:
    """Return an MLX copy of a JAX array.

    Waits for ``array``: JAX and MLX share the GPU but not their queues.
    """
    return mx.array(np.array(array, copy=False))


def to_jax(array: Any) -> jax.Array:
    """Return an evaluated MLX array as a JAX array on :func:`device`.

    The NumPy view shares MLX's buffer and keeps it alive, so this does not
    copy where JAX can adopt the buffer.
    """
    mx.eval(array)
    return jax.device_put(np.array(array, copy=False), device())


def metal_kernel(*, name: str, input_names: list[str], output_names: list[str],
                 source: str, header: str = "", **options) -> Any:
    """Build a Metal kernel; the arguments are ``mx.fast.metal_kernel``'s."""
    if emulating():
        from jcm_metal import emulator

        return emulator.Kernel(name=name, input_names=input_names,
                               output_names=output_names, source=source,
                               header=header, **options)
    return mx.fast.metal_kernel(name=name, input_names=input_names,
                                output_names=output_names, source=source,
                                header=header, **options)
