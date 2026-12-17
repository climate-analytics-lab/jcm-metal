"""The drift rules, on a small made-up reference package."""

import importlib
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import pytest
from flax import nnx

from jcm_metal.mirror import fingerprint
from jcm_metal.mirror.lock import Lock
from jcm_metal.mirror.registry import Registry, TermMirror

SOURCE = '''
"""A reference package."""
import jax
import jax.numpy as jnp
from flax import nnx

from functools import lru_cache
import reference_package.constants as constants

COEFFICIENT = 2.0
TABLE = (1.0, 2.0)
UNUSED = 3.0
square = lambda x: x * x

@lru_cache
def cached(n):
    return n + 1

def helper(x):
    """Scale."""
    # a comment
    return COEFFICIENT * x

def not_called(x):
    return x - 1

class Base(nnx.Module):
    LIMIT = 4.0

class Term(Base):
    name = "term"

    def __init__(self, rate=0.5):
        self.rate = nnx.Param(jnp.asarray(rate))

    def __call__(self, x):
        from reference_package.constants import LOCAL
        def inner(y):
            return helper(y) + TABLE[0]
        x = square(x) + constants.OFFSET + LOCAL + self.LIMIT + cached(1)
        return jax.lax.cond(True, inner, inner, x) * self.rate.get_value()

class Other(nnx.Module):
    name = "other"

    def __call__(self, x):
        return not_called(x)
'''

CONSTANTS = """
OFFSET = 1.0
LOCAL = 2.0
NOT_READ = 3.0
"""


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Return a function that (re)writes the package and imports it afresh."""
    monkeypatch.syspath_prepend(str(tmp_path))
    directory = tmp_path / "reference_package"
    directory.mkdir()

    def forget():
        for name in [n for n in sys.modules if n.startswith("reference_package")]:
            del sys.modules[name]

    def write(*replacements):
        sources = {"__init__.py": SOURCE, "constants.py": CONSTANTS}
        for old, new in replacements:
            assert any(old in text for text in sources.values())
            sources = {name: text.replace(old, new)
                       for name, text in sources.items()}
        for name, text in sources.items():
            (directory / name).write_text(text)
        forget()
        importlib.invalidate_caches()
        fingerprint._definitions.cache_clear()
        sys.dont_write_bytecode = True
        return importlib.import_module("reference_package")

    yield write
    forget()
    fingerprint._definitions.cache_clear()


def _record(module):
    module.cached(1)
    fingerprint.clear_caches(["reference_package"])
    with fingerprint.watch(["reference_package"]) as names:
        module.Term()(jnp.ones(2))
    return fingerprint.record(names)


def test_watch_finds_what_runs_and_the_data_it_names(package):
    assert set(_record(package())) == {
        "reference_package:Term.__init__", "reference_package:Term.__call__",
        "reference_package:helper", "reference_package:COEFFICIENT",
        "reference_package:TABLE", "reference_package:square",
        "reference_package:cached", "reference_package:Term.LIMIT",
        "reference_package.constants:OFFSET", "reference_package.constants:LOCAL"}


@pytest.mark.parametrize("edit", [
    ('"""Scale."""', '"""Say something else."""'),
    ("# a comment", "# another comment\n\n"),
    ("def helper(x):", "def helper(x: float) -> float:"),
    ("return x - 1", "return x - 2"),
    ("UNUSED = 3.0", "UNUSED = 4.0"),
    ("NOT_READ = 3.0", "NOT_READ = 4.0"),
    ("COEFFICIENT * x", "(COEFFICIENT\n            * x)"),
])
def test_edits_that_do_not_change_the_reference(package, edit):
    before = _record(package())
    package(edit)
    assert fingerprint.current(before) == before


@pytest.mark.parametrize("edit, name", [
    (("COEFFICIENT * x", "COEFFICIENT + x"), "helper"),
    (("COEFFICIENT = 2.0", "COEFFICIENT = 2.5"), "COEFFICIENT"),
    (("TABLE = (1.0,", "TABLE = (1.5,"), "TABLE"),
    (("helper(y) + TABLE[0]", "helper(y) - TABLE[0]"), "Term.__call__"),
    (("def helper(x)", "def renamed(x)"), "helper"),
    (("LIMIT = 4.0", "LIMIT = 5.0"), "Term.LIMIT"),
    (('name = "term"', 'name = "term"; LIMIT = 5.0'), "Term.LIMIT"),
    (("x * x", "x * x * x"), "square"),
    (("return n + 1", "return n + 2"), "cached"),
    (("OFFSET = 1.0", "OFFSET = 1.5"), "constants.OFFSET"),
    (("LOCAL = 2.0", "LOCAL = 2.5"), "constants.LOCAL"),
])
def test_edits_that_change_the_reference(package, edit, name):
    before = _record(package())
    package(edit)
    now = fingerprint.current(before)
    if name.startswith("constants."):
        name = name.replace("constants.", "reference_package.constants:")
    else:
        name = f"reference_package:{name}"
    assert {k for k in before if now[k] != before[k]} == {name}


class _Setup:
    """A registry with mirrors of both terms, and a physics holding them."""

    def __init__(self, module, path, needs=(), unsupported=None):
        self.registry = registry = Registry(Lock(path), "TEST_STALE")

        @registry.register
        class OfTerm(TermMirror):
            reference = "reference_package:Term"

            @classmethod
            def unsupported(cls, term):
                return unsupported

        @registry.register
        class OfOther(TermMirror):
            reference = "reference_package:Other"

        OfOther.needs = needs
        self.term, self.other = module.Term(), module.Other()
        self.physics = self.make(self.term, self.other)

    @staticmethod
    def make(*terms):
        class Physics(SimpleNamespace):
            __hash__ = object.__hash__
        return Physics(terms=terms)

    def lock(self, module, **extra):
        self.registry.lock.write({
            "Term": {"reference": _record(module), **extra},
            "Other": {"reference": fingerprint.record(
                ["reference_package:Other.__call__"])}}, compared_with={})

    def names(self, *terms):
        physics = self.make(*terms) if terms else self.physics
        selection = self.registry.select(physics)
        return {m.name for m in selection.mirrors.values()}, selection.skipped


def test_a_mirror_never_compared_is_not_used(package, tmp_path):
    used, skipped = _Setup(package(), tmp_path / "lock.json").names()
    assert not used and "never been compared" in skipped["Term"]


def test_changed_reference_falls_back_and_says_what_changed(
        package, tmp_path, monkeypatch, caplog):
    module = package()
    _Setup(module, tmp_path / "lock.json").lock(module)
    module = package(("COEFFICIENT * x", "COEFFICIENT + x"))
    setup = _Setup(module, tmp_path / "lock.json")
    used, skipped = setup.names()
    assert used == {"Other"}
    assert "reference_package:helper" in skipped["Term"]
    assert "Term runs as jcm's own code" in caplog.text

    caplog.clear()
    monkeypatch.setenv("TEST_STALE", "warn")
    assert _Setup(module, tmp_path / "lock.json").names()[0] == {"Term", "Other"}
    assert "Term is used although" in caplog.text
    monkeypatch.setenv("TEST_STALE", "ignore")
    with pytest.raises(ValueError, match="TEST_STALE"):
        _Setup(module, tmp_path / "lock.json").names()


def test_a_mirror_goes_with_the_one_it_needs(package, tmp_path):
    module = package()
    setup = _Setup(module, tmp_path / "lock.json", needs=("Term",),
                   unsupported="wrong scheme")
    setup.lock(module)
    used, skipped = setup.names()
    assert not used
    assert skipped == {"Term": "wrong scheme",
                       "Other": "it needs Term, which is not in use"}


def test_a_pinned_parameter_must_keep_its_value(package, tmp_path):
    module = package()
    setup = _Setup(module, tmp_path / "lock.json")
    setup.lock(module, pinned={"rate": 0.5})
    assert setup.names(module.Term(0.5))[0] == {"Term"}
    used, skipped = setup.names(module.Term(0.6))
    assert not used and "not seen to follow" in skipped["Term"]

    setup = _Setup(module, tmp_path / "lock.json")
    setup.lock(module, pinned={"renamed": 0.5})
    used, skipped = setup.names(module.Term(0.5))
    assert not used and "no longer exists" in skipped["Term"]


def test_a_subclass_is_not_the_class(package, tmp_path):
    module = package()
    setup = _Setup(module, tmp_path / "lock.json")
    setup.lock(module)

    class Sub(module.Term):
        pass

    assert setup.names(Sub()) == (set(), {})


def test_the_framework_does_not_depend_on_metal():
    """``mirror`` is meant to be reusable by a package for another machine."""
    import ast
    from pathlib import Path

    for path in Path(fingerprint.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                assert not name.startswith("mlx"), path
                assert (not name.startswith("jcm_metal")
                        or name.startswith("jcm_metal.mirror")), path
    assert nnx  # the reference package needs it
