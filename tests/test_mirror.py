"""The drift rules, on a small made-up reference package."""

import importlib
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import tree_math
from flax import nnx, struct

from jcm_metal.mirror import fingerprint
from jcm_metal.mirror.lock import Lock
from jcm_metal.mirror.registry import Registry, TermMirror
from jcm_metal.mirror.settings import settings
from jcm_metal.mirror.trace import functions_by_term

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
        _forget_files()
        sys.dont_write_bytecode = True
        return importlib.import_module("reference_package")

    yield write
    forget()
    _forget_files()


def _forget_files():
    fingerprint._definitions.cache_clear()
    fingerprint._bindings.cache_clear()


def _record(module):
    module.cached(1)
    fingerprint.clear_caches(["reference_package"])
    with fingerprint.watch(["reference_package"]) as names:
        module.Term()(jnp.ones(2))
    return fingerprint.record(names, ["reference_package"])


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
    changed = {k for k in before if now[k] != before[k]}
    # A caller loses a name when the function that had it is gone.
    assert name in changed and changed <= {name, "reference_package:Term.__call__"}


#: More ways for a function to depend on the module around it.
INDIRECT = '''
import functools
import reference_package.constants
def _scale(x, k):
    return k * x
scaled = functools.partial(_scale, k=2.0)
HANDLERS = {"k": 1.0, "f": not_called}
def indirect(x):
    return x + reference_package.constants.NOT_READ + HANDLERS["k"] + scaled(x)

class Other('''


@pytest.mark.parametrize("edit", [
    ("NOT_READ = 3.0", "NOT_READ = 4.0"),
    ('"k": 1.0', '"k": 9.0'),
    ("k=2.0)", "k=5.0)"),
    ("def indirect", "helper = not_called\ndef indirect"),
    ("import reference_package.constants as constants",
     "import reference_package as constants\nconstants.OFFSET = 1.0"),
], ids=["constant by its full path", "table with a function in it", "partial",
        "called name bound again", "other import"])
def test_edits_around_the_reference(package, edit):
    base = (("\nclass Other(", INDIRECT),
            ("return helper(y) + TABLE[0]", "return indirect(helper(y)) + TABLE[0]"))
    before = _record(package(*base))
    assert fingerprint.current(before) == before
    package(*base, edit)
    now = fingerprint.current(before)
    assert {k for k in before if now[k] != before[k]}


def test_what_a_run_puts_in_a_cache_is_no_part_of_the_reference(package):
    module = package(
        ("UNUSED = 3.0", "UNUSED = 3.0\nMASK = None\nSEEN = {}"),
        ("    return COEFFICIENT * x", "    global MASK\n"
         "    MASK = (1.0, 2.0) if MASK is None else MASK\n"
         "    SEEN.setdefault('k', 1.0)\n"
         "    return COEFFICIENT * MASK[0] * x"))
    before = _record(module)
    assert module.MASK and module.SEEN
    assert not {"reference_package:MASK", "reference_package:SEEN"} & set(before)
    module.MASK, module.SEEN = None, {}
    assert fingerprint.current(before) == before


def test_a_setting_that_functions_can_rebind_is_watched(package):
    module = package(("def not_called(x):\n", "def set_coefficient(value):\n"
                      "    global COEFFICIENT\n    COEFFICIENT = value\n\n"
                      "def not_called(x):\n"))
    before = _record(module)
    module.set_coefficient(3.0)
    now = fingerprint.current(before)
    assert {k for k in before if now[k] != before[k]} == {
        "reference_package:COEFFICIENT"}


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
            "Term": {"reference": _record(module),
                     "settings": settings(module.Term()), **extra},
            "Other": {"reference": _other(module)}}, compared_with={})

    def select(self, *terms):
        return self.registry.select(self.make(*terms) if terms else self.physics)

    def names(self, *terms):
        selection = self.select(*terms)
        return {m.name for m in selection.mirrors.values()}, selection.skipped


def _other(module):
    return fingerprint.record([f"{module.__name__}:Other.__call__"])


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


def test_a_setting_must_be_as_it_was_compared_or_one_that_is_followed(
        package, tmp_path):
    module = package()
    setup = _Setup(module, tmp_path / "lock.json")
    setup.lock(module)
    assert setup.names(module.Term(0.5))[0] == {"Term"}
    used, skipped = setup.names(module.Term(0.6))
    assert not used and "rate is 0.6" in skipped["Term"]

    setup.lock(module, settings={}, follows=["rate"])
    assert setup.names(module.Term(0.6))[0] == {"Term"}

    setup.lock(module)
    setup.registry.mirrors["reference_package:Term"].follows = {"ra*": "read"}
    assert setup.names(module.Term(0.6))[0] == {"Term"}


def test_a_setting_the_lock_does_not_know_counts(package, tmp_path):
    module = package()
    setup = _Setup(module, tmp_path / "lock.json")
    setup.lock(module)
    term = module.Term()
    term.scheme = "new"
    assert "never compared with scheme" in setup.names(term)[1]["Term"]

    setup.lock(module, settings={"rate": 0.5, "old": True})
    assert "no longer has old" in setup.names(module.Term())[1]["Term"]


def test_settings_have_names_and_ignore_precision_and_arrays():
    @tree_math.struct
    class Coefficients:
        width: jnp.ndarray
        count: jnp.ndarray

    @struct.dataclass
    class Options:
        rate: jnp.ndarray
        scheme: str = struct.field(pytree_node=False, default="a")

    class Term(nnx.Module):
        def __init__(self, kind):
            self.coefficients = nnx.Param(Coefficients(kind(0.1), jnp.asarray(3)))
            self.options = nnx.Param(Options(kind(0.2)))
            self.sizes = (kind(0.3), "x")
            self.table = np.zeros(4)
            self.lookup = nnx.data({"t": jnp.zeros(4), "n": 2})
            self.long = tuple(range(99))

    found = settings(Term(np.float32))
    assert found == settings(Term(float))
    assert set(found) == {"coefficients.width", "coefficients.count",
                          "options.rate", "options.scheme", "sizes", "lookup",
                          "long"}
    assert found["coefficients.width"] == pytest.approx(0.1)
    assert found["long"].startswith("sha256:")


def test_a_term_without_a_mirror_must_be_the_one_seen_in_the_check(
        package, tmp_path, caplog):
    module = package()
    setup = _Setup(module, tmp_path / "lock.json")
    del setup.registry.mirrors["reference_package:Other"]
    setup.lock(module)
    selection = setup.select()
    assert not selection.skipped and not selection.complete
    assert "never been compared" in selection.unfamiliar["reference_package:Other"]

    setup.registry.lock.write(
        {"reference_package:Other": {"reference": _other(module)}}, compared_with={})
    assert setup.select(setup.term, setup.other).complete

    changed = package(("return x - 1", "return x - 2"),
                      ("return not_called(x)", "return 2 * not_called(x)"))
    setup = _Setup(changed, tmp_path / "lock.json")
    del setup.registry.mirrors["reference_package:Other"]
    assert "reference_package:Other" in setup.select().unfamiliar


def test_functions_are_sorted_by_the_term_that_runs_them(package):
    module = package()
    term, other = module.Term(), module.Other()

    def run():
        module.square(1.0)
        term(jnp.ones(2))
        other(jnp.ones(2))

    by_term, outside = functions_by_term(
        [term, other], [run], lambda t: type(t).__name__, ["reference_package"])
    assert outside == {"reference_package:square"}
    assert by_term["Other"] == {"reference_package:Other.__call__",
                                "reference_package:not_called"}
    assert "reference_package:helper" in by_term["Term"]
    assert type(term).__call__.__name__ == "__call__"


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
