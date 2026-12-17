"""The parameter audit, on a small made-up term and a kernel of it."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jcm_metal.mirror import settings
from jcm_metal.parity import parameters
from jcm_metal.parity.compare import Noise

GRID = (32, 16)


class Term(nnx.Module):
    """A term with a parameter of each kind."""

    def __init__(self):
        self.gain = nnx.Param(jnp.asarray(2.0))
        self.offset = nnx.Param(jnp.asarray(3.0))
        self.order = nnx.Param(jnp.asarray(2))
        self.unread = nnx.Param(jnp.asarray(1.0))

    def __call__(self, x):
        return (self.gain.get_value() * x ** int(self.order.get_value())
                + self.offset.get_value())


class Physics(nnx.Module):
    def __init__(self):
        self.terms = nnx.List([Term(), Term()])

    def compute_tendencies(self, x):
        return {}, _with_level({str(i): term(x) for i, term in enumerate(self.terms)})


def _with_level(fields):
    """Add a whole-number field, like the level of a cloud top."""
    return {**fields, "level": (2 * fields["0"]).astype(int)}


class Mirror:
    """Reads the gain when it is made and has the offset typed in."""

    def __init__(self, term):
        self.gain = float(term.gain.get_value())

    def __call__(self, x):
        return self.gain * x**2 + 3.0


@pytest.fixture
def reference(monkeypatch):
    """Both terms have a kernel; the one audited runs, the other is jcm's."""
    physics = Physics()
    names = {id(term): f"Term{i}" for i, term in enumerate(physics.terms)}
    monkeypatch.setattr(parameters, "REGISTRY", SimpleNamespace(
        for_term=lambda term: SimpleNamespace(name=names[id(term)])))
    x = jnp.asarray(np.random.default_rng(0).uniform(1, 2, GRID), jnp.float32)

    def select(wanted):
        mirrors = {id(term): Mirror(term) for term in physics.terms
                   if names[id(term)] in wanted}
        return SimpleNamespace(mirrors=mirrors,
                               get=lambda term: mirrors.get(id(term)))

    def run(selection):
        return _with_level({str(i): np.asarray((selection.get(term) or term)(x))
                            for i, term in enumerate(physics.terms)})

    base = jax.device_get(physics.compute_tendencies(x)[1])
    nudged = [{k: np.nextafter(v, np.float32(sign)) for k, v in base.items()}
              for sign in (-1e9, 1e9)]
    return SimpleNamespace(
        physics=physics, inputs={"x": x}, run=run, selection=select,
        noise=Noise(base, nudged, GRID), with_needs=set,
        declared=lambda names: {})


def test_the_verdict_on_each_kind_of_parameter(reference):
    verdicts = dict(parameters.audit(reference, "Term0"))
    assert verdicts.pop("offset").startswith("differs in ")
    assert verdicts == {"gain": parameters.FOLLOWS,
                        "unread": parameters.NO_EFFECT}


def test_an_audit_leaves_the_terms_as_they_were(reference):
    """One that did not would judge the next term against a changed model."""
    def values():
        return [np.array(value) for term in reference.physics.terms
                for _, value in settings.parameters(term)]

    before = values()
    first = dict(parameters.audit(reference, "Term0"))
    np.testing.assert_array_equal(values(), before)
    assert dict(parameters.audit(reference, "Term1")).keys() == first.keys()
    assert dict(parameters.audit(reference, "Term0")) == first
