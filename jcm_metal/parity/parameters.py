"""Find the parameters a kernel does not follow.

A kernel that has a coefficient typed into its source agrees with jcm until
somebody changes that coefficient in their configuration. So each numeric
parameter of each mirrored term is nudged in turn, in jcm and in the mirror, and
the two responses compared.
"""

from __future__ import annotations

from typing import Any, Iterator

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from jcm_metal.loop import staged
from jcm_metal.mirror.registry import parameter_name
from jcm_metal.mirrors import REGISTRY
from jcm_metal.parity.check import Reference

#: Relative size of a nudge. Large against round-off, small enough to stay in
#: the range the schemes accept.
NUDGE = 0.05

#: Largest accepted difference between the two responses, relative to jcm's.
TOLERANCE = 0.05

FOLLOWS, IGNORES, NO_EFFECT = "follows", "ignores it", "has no effect here"


def _responses(base: Any, nudged: Any) -> list[np.ndarray]:
    return [np.asarray(b, np.float64) - np.asarray(a, np.float64)
            for a, b in zip(jax.tree.leaves(base), jax.tree.leaves(nudged))]


def _verdict(base: Any, jcm: Any, mirror_base: Any, mirror: Any) -> str:
    """Compare how every output field moved."""
    moved = False
    for field, want, got in zip(jax.tree.leaves(base), _responses(base, jcm),
                                _responses(mirror_base, mirror)):
        size = np.sqrt(np.mean(want**2))
        # Round-off of the field itself is not a response.
        floor = 1e-6 * np.sqrt(np.mean(np.asarray(field, np.float64)**2))
        if not size > 20 * floor:
            continue
        moved = True
        if np.sqrt(np.mean((got - want)**2)) > TOLERANCE * size + 5 * floor:
            return IGNORES
    return FOLLOWS if moved else NO_EFFECT


def audit(reference: Reference, name: str) -> Iterator[tuple[str, Any, str]]:
    """Yield ``(parameter, value, verdict)`` for each parameter of a mirror."""
    physics, inputs = reference.physics, reference.inputs
    term = next(t for t in physics.terms
                if getattr(REGISTRY.for_term(t), "name", None) == name)
    position = physics.terms.index(term)
    selection = REGISTRY.select(
        physics, disabled=set(reference.present) - reference.with_needs([name]),
        verified=False)

    def run_mirror():
        # A mirror reads its term's parameters when it is made. The JAX blocks
        # around it hold only the other terms, so they stay compiled.
        selection.mirrors[id(term)] = type(selection.get(term))(term)
        return jax.device_get(staged.compute_tendencies(
            physics, inputs["state"], inputs["forcing"], inputs["terrain"],
            inputs["prev_physics_data"], selection=selection))

    if not hasattr(reference, "with_parameters"):
        graph, parameters, rest = nnx.split(physics, nnx.Param, ...)
        reference.parameters = parameters
        reference.with_parameters = jax.jit(
            lambda p, kw: nnx.merge(graph, p, rest).compute_tendencies(**kw))

    def run_jcm(term_parameters):
        everything = nnx.to_pure_dict(reference.parameters)
        everything["terms"] = {**everything["terms"],
                               position: nnx.to_pure_dict(term_parameters)}
        replaced = jax.tree.unflatten(jax.tree.structure(reference.parameters),
                                      jax.tree.leaves(everything))
        return jax.device_get(reference.with_parameters(replaced, inputs))

    original = nnx.state(term, nnx.Param)
    leaves, structure = jax.tree_util.tree_flatten_with_path(original)
    jcm_base, mirror_base = run_jcm(original), run_mirror()
    try:
        for index, (path, leaf) in enumerate(leaves):
            if not jnp.issubdtype(jnp.result_type(leaf), jnp.floating):
                continue
            nudge = jnp.where(jnp.asarray(leaf) == 0, NUDGE,
                              jnp.asarray(leaf) * (1 + NUDGE))
            values = [value for _, value in leaves]
            values[index] = nudge.astype(jnp.result_type(leaf))
            changed = jax.tree.unflatten(structure, values)
            nnx.update(term, changed)
            yield (parameter_name(path), np.asarray(leaf).tolist(),
                   _verdict(jcm_base, run_jcm(changed), mirror_base, run_mirror()))
    finally:
        nnx.update(term, original)
        selection.mirrors[id(term)] = type(selection.get(term))(term)
