"""Find the parameters a kernel does not follow.

A kernel that has a coefficient typed into its source agrees with jcm until
somebody changes that coefficient in their configuration. So each parameter of each
mirrored term that is a real number is nudged in turn, in jcm and in the mirror, and
the two responses compared. Options and whole numbers have no small change to try, so a
mirror counts as right only for their values in the test world, unless it
declares otherwise (``follows``).

A nudge also tips thresholds, and rounding decides which. So the responses are held
to the limits of the parity check (:class:`jcm_metal.parity.compare.Noise`), and a
parameter counts as followed only if a kernel that did not respond would fail them.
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

#: Relative sizes of a nudge. The first is small enough to stay in the range the
#: schemes accept; the second is for a parameter whose response does not show.
NUDGES = (0.05, 0.3)

FOLLOWS, NO_EFFECT = "follows", "has no visible effect here"


def _is_real(value: Any) -> bool:
    return jnp.issubdtype(jnp.result_type(value), jnp.floating)


def _verdict(noise: Any, declared: dict[str, Any], jcm: dict[str, np.ndarray],
             mirror_base: dict[str, np.ndarray],
             mirror: dict[str, np.ndarray]) -> str:
    """Compare how every output field moved.

    The mirror's response is added to jcm's unchanged result, so that what the two
    differ by to begin with does not count.
    """
    base = noise.reference

    def responded(name):
        if name not in mirror or base[name].dtype.kind not in "iuf":
            return mirror.get(name, base[name])
        return (base[name].astype(np.float64) + mirror[name] - mirror_base[name]
                ).astype(base[name].dtype)

    if noise.compare(base, reference=jcm, **declared)[0].severity <= 1:
        return NO_EFFECT
    worst = noise.compare({name: responded(name) for name in base},
                          reference=jcm, **declared)[0]
    return FOLLOWS if worst.severity <= 1 else f"differs in {worst}"


def audit(reference: Reference, name: str) -> Iterator[tuple[str, str]]:
    """Yield ``(parameter, verdict)`` for each real parameter of a mirror."""
    physics, inputs = reference.physics, reference.inputs
    term = next(t for t in physics.terms
                if getattr(REGISTRY.for_term(t), "name", None) == name)
    position = physics.terms.index(term)
    selection = reference.selection([name])
    declared = reference.declared(reference.with_needs([name]))

    def run_mirror():
        # A mirror reads its term's parameters when it is made. The compiled
        # code around it holds only the other terms.
        selection.mirrors[id(term)] = type(selection.get(term))(term)
        return named(reference.run(selection))

    if not hasattr(reference, "with_parameters"):
        _compile_with_parameters(reference)

    def run_jcm(term_parameters):
        everything = nnx.to_pure_dict(reference.parameters)
        everything["terms"] = {**everything["terms"],
                               position: nnx.to_pure_dict(term_parameters)}
        # As NumPy arrays, because a weakly typed one would be compiled for again.
        tendencies, diagnostics = jax.device_get(reference.with_parameters(
            [np.asarray(v) for v in jax.tree.leaves(everything) if _is_real(v)],
            inputs))
        return named({"tendency": tendencies, **diagnostics})

    # The state shares its variables with the term, so it changes with the term; the
    # leaves are the values themselves.
    leaves, structure = jax.tree.flatten(nnx.state(term, nnx.Param))
    mirror_base = None
    try:
        for index, (parameter, leaf) in enumerate(settings.parameters(term)):
            if not _is_real(leaf):
                continue
            if mirror_base is None:
                mirror_base = run_mirror()
            for size in NUDGES:
                nudged = np.where(np.asarray(leaf) == 0, size,
                                  np.asarray(leaf) * (1 + size))
                changed = list(leaves)
                changed[index] = jnp.asarray(nudged, jnp.result_type(leaf))
                changed = jax.tree.unflatten(structure, changed)
                nnx.update(term, changed)
                verdict = _verdict(reference.noise, declared, run_jcm(changed),
                                   mirror_base, run_mirror())
                if verdict != NO_EFFECT:
                    break
            yield parameter, verdict
    finally:
        nnx.update(term, jax.tree.unflatten(structure, leaves))
        selection.mirrors[id(term)] = type(selection.get(term))(term)


def _compile_with_parameters(reference: Reference) -> None:
    """Give ``reference`` jcm's step as a function of its real parameters.

    jcm reads whole numbers among the parameters as Python numbers, so only the
    real ones can be arguments of the compiled step.
    """
    graph, reference.parameters, rest = nnx.split(
        reference.physics, nnx.Param, ...)
    present, tree = jax.tree.flatten(reference.parameters)

    def with_parameters(real, inputs):
        real = iter(real)
        merged = [next(real) if _is_real(value) else value for value in present]
        return nnx.merge(graph, jax.tree.unflatten(tree, merged),
                         rest).compute_tendencies(**inputs)

    reference.with_parameters = jax.jit(with_parameters)
