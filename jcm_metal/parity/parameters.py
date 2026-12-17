"""Find the parameters a kernel does not follow.

A kernel that has a coefficient typed into its source agrees with jcm until
somebody changes that coefficient in their configuration. So each parameter of each
mirrored term that is a real number is nudged in turn, in jcm and in the mirror, and
the two responses compared. Options and whole numbers have no small change to try, so a
mirror counts as right only for their values in the test world, unless it
declares otherwise (``follows``).
"""

from __future__ import annotations

from typing import Any, Iterator

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from jcm_metal.mirror import settings
from jcm_metal.mirrors import REGISTRY
from jcm_metal.parity.check import Reference
from jcm_metal.parity.compare import named

#: Relative size of a nudge. Large against round-off, small enough to stay in
#: the range the schemes accept.
NUDGE = 0.05

#: Largest accepted difference between the two responses, relative to jcm's.
TOLERANCE = 0.05

FOLLOWS, IGNORES, NO_EFFECT = "follows", "ignores it", "has no effect here"


def _verdict(base: Any, jcm: Any, mirror_base: Any, mirror: Any) -> str:
    """Compare how every output field moved."""
    moved = False
    for name, field in base.items():
        if field.dtype.kind != "f":
            continue
        want = jcm[name].astype(np.float64) - field
        got = mirror[name].astype(np.float64) - mirror_base[name]
        size = np.sqrt(np.mean(want**2))
        # Round-off of the field itself is not a response.
        floor = 1e-6 * np.sqrt(np.mean(field.astype(np.float64)**2))
        if not size > 20 * floor:
            continue
        moved = True
        if np.sqrt(np.mean((got - want)**2)) > TOLERANCE * size + 5 * floor:
            return IGNORES
    return FOLLOWS if moved else NO_EFFECT


def audit(reference: Reference, name: str) -> Iterator[tuple[str, str]]:
    """Yield ``(parameter, verdict)`` for each real parameter of a mirror."""
    physics, inputs = reference.physics, reference.inputs
    term = next(t for t in physics.terms
                if getattr(REGISTRY.for_term(t), "name", None) == name)
    position = physics.terms.index(term)
    selection = reference.selection([name])

    def run_mirror():
        # A mirror reads its term's parameters when it is made. The compiled
        # code around it holds only the other terms.
        selection.mirrors[id(term)] = type(selection.get(term))(term)
        return named(reference.run(selection))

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
        tendencies, diagnostics = jax.device_get(
            reference.with_parameters(replaced, inputs))
        return named({"tendency": tendencies, **diagnostics})

    original = nnx.state(term, nnx.Param)
    leaves, structure = jax.tree_util.tree_flatten_with_path(original)
    jcm_base, mirror_base = run_jcm(original), run_mirror()
    try:
        for index, (parameter, leaf) in enumerate(settings.parameters(term)):
            if not jnp.issubdtype(jnp.result_type(leaf), jnp.floating):
                continue
            nudge = jnp.where(jnp.asarray(leaf) == 0, NUDGE,
                              jnp.asarray(leaf) * (1 + NUDGE))
            values = [value for _, value in leaves]
            values[index] = nudge.astype(jnp.result_type(leaf))
            changed = jax.tree.unflatten(structure, values)
            nnx.update(term, changed)
            yield parameter, _verdict(
                jcm_base, run_jcm(changed), mirror_base, run_mirror())
    finally:
        nnx.update(term, original)
        selection.mirrors[id(term)] = type(selection.get(term))(term)
