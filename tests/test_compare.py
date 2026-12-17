"""The parity criterion: it must pass rounding and catch small real errors."""

import numpy as np
import pytest

from jcm_metal.mirror.registry import Accepted
from jcm_metal.parity.compare import Limits, Noise

GRID = (64, 32)


def _plume(x):
    """A scheme with a threshold and a smooth part, in float32."""
    x = np.asarray(x, np.float32)
    top = np.where(x > 0.5, np.float32(1.0), np.float32(0.0))
    return {"smooth": np.exp(x) * np.float32(1e-3), "switched": top * x,
            "label": np.array("surface"), "count": np.arange(4)}


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(1)
    x = rng.random((47, *GRID)).astype(np.float32)
    # Some cells sit on the threshold, so that rounding decides them.
    x[10, :3, :2] = 0.5

    def disturbed():
        return np.nextafter(x, np.where(rng.random(x.shape) < 0.5, 1, -1)
                            .astype(np.float32) * np.inf, dtype=np.float32)

    return x, Noise(_plume(x), [_plume(disturbed()) for _ in range(4)], GRID), disturbed


def _worst(noise, result):
    return noise.compare(result)[0]


def test_rounding_passes(world):
    _, noise, disturbed = world
    for _ in range(5):
        assert _worst(noise, _plume(disturbed())).severity <= 1


def test_layout_does_not_matter(world):
    """Fields with one horizontal axis are judged by column too."""
    x, _, disturbed = world
    flat = [{"f": disturbed().reshape(47, -1)} for _ in range(4)]
    noise = Noise({"f": x.reshape(47, -1)}, flat, GRID)
    wrong = x.reshape(47, -1).copy()
    wrong[3, :40] *= 1.01
    assert _worst(noise, {"f": wrong}).stray == 40
    assert _worst(noise, {"f": wrong}).severity > 1


def test_a_small_wrong_coefficient_is_caught(world):
    """One part in ten thousand moves no column far, but all the same way."""
    x, noise, _ = world
    result = _plume(x)
    result["smooth"] = result["smooth"] * np.float32(1.00005)
    worst = _worst(noise, result)
    assert worst.name == "smooth" and worst.stray == 0 and worst.severity > 1


def test_a_column_that_rounding_tips_is_no_bias():
    """One column in jcm's own runs switches now and then, by a lot."""
    x = np.random.default_rng(2).random((47, *GRID)).astype(np.float32)
    tipped = x.copy()
    tipped[:, 5, 5] += 3.0
    noise = Noise({"f": x}, [{"f": x}, {"f": tipped}, {"f": x}, {"f": x}], GRID)
    assert _worst(noise, {"f": tipped}).severity <= 1
    also = tipped * np.float32(1.00005)
    assert _worst(noise, {"f": also}).bias == pytest.approx(5e-5, rel=0.1)


def test_the_limit_on_bias_is_not_left_to_luck():
    """In a residual, where all else cancels, only rounding is left to sum."""
    rng = np.random.default_rng(3)
    limits, spread = [], 0.002
    for _ in range(50):
        rounding = rng.normal(0, spread, (5, *GRID)).astype(np.float32)
        noise = Noise({"f": np.ones(GRID, np.float32)},
                      [{"f": 1 + r} for r in rounding[:4]], GRID)
        limits.append(_worst(noise, {"f": 1 + rounding[4]}).bias_allowed)
    assert min(limits) > 2.5 * spread / np.sqrt(np.prod(GRID))


def test_a_shift_between_levels_is_a_bias(world):
    """Nothing is lost from the column, but it is in the wrong place."""
    x, noise, _ = world
    result = _plume(x)
    result["smooth"][8:20] *= np.float32(1 + 3 * Limits.bias)
    result["smooth"][20:32] *= np.float32(1 - 3 * Limits.bias)
    worst = _worst(noise, result)
    assert worst.name == "smooth" and worst.stray == 0 and worst.severity > 1


def test_an_error_in_a_few_columns_is_caught(world):
    x, noise, _ = world
    result = _plume(x)
    result["switched"][0, :3, :16] *= 1.1
    assert _worst(noise, result).name == "switched"
    assert _worst(noise, result).severity > 1


@pytest.mark.parametrize("change, said", [
    (lambda r: r.pop("smooth"), "missing"),
    (lambda r: r.update(smooth=r["smooth"][:-1]), "shape"),
    (lambda r: r.update(label=np.array("top")), "not surface"),
    (lambda r: r["smooth"].__setitem__((0, 0, 0), np.nan), "NaN"),
])
def test_other_differences_are_named(world, change, said):
    x, noise, _ = world
    result = _plume(x)
    change(result)
    assert said in _worst(noise, result).problem


def test_a_field_that_cannot_be_judged_is_reported():
    field = np.ones((4, *GRID), np.float32)
    moved = field.copy()
    moved[0, 0, 0] = np.nan
    noise = Noise({"f": field}, [{"f": moved}, {"f": field}], GRID)
    assert "no reference" in _worst(noise, {"f": field}).problem


def test_wider_limits_accept_more(world):
    x, _, disturbed = world
    runs = [_plume(disturbed()) for _ in range(4)]
    wrong = _plume(x)
    wrong["smooth"] = wrong["smooth"] * np.float32(1 + 5e-5)
    assert _worst(Noise(_plume(x), runs, GRID), wrong).severity > 1
    wide = Noise(_plume(x), runs, GRID, Limits(margin=10.0, bias_margin=10.0, bias=1e-4))
    assert _worst(wide, wrong).severity <= 1


def test_a_declared_difference_is_accepted_for_its_field_only(world):
    x, noise, _ = world
    wrong = _plume(x)
    wrong["smooth"] = wrong["smooth"] * np.float32(1 + 5e-5)
    enough, too_little = (Accepted(bias=bias, why="a test") for bias in (1e-4, 1e-6))

    def worst(*accepted):
        return noise.compare(wrong, accepted=accepted)[0].severity

    assert worst(("smo*", enough)) <= 1
    assert worst(("switched", enough)) > 1
    assert worst(("smo*", enough), ("smooth", too_little)) <= 1
