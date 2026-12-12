"""MIGRAD called again on the same problem goes on from the state it left.

``Minuit2Minimizer::Minimize`` keeps its ``MnUserParameterState`` from one call to the next: a
valid covariance seeds the second descent, and the zero errors an invalid minimum leaves make
it step by the machine's precision. The numbers are ROOT 6.40.04's, of the same two functions.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pyminuit import Minuit, core


class Recorded:
    """A function of two parameters that keeps the points it is asked for."""

    def __init__(self, function: Any) -> None:
        self.function = function
        self.points: list[tuple[float, float]] = []

    def __call__(self, at: Any) -> float:
        self.points.append((at[0], at[1]))
        return float(self.function(*at))

    def fitted(self) -> Minuit:
        made = Minuit(self, (-0.5, 0.7), ("a", "b"))
        made.limits = ((-math.inf, math.inf), (-3, 3))
        return made

    def again(self, minuit: Minuit, resume: bool = True) -> tuple[bool, int, float]:
        self.points.clear()
        minuit.migrad(resume=resume)
        return minuit.valid, len(self.points), minuit.fval


def _valley(a: float, b: float) -> float:
    return 10 * pow(b - a * a, 2) + pow(1 - a, 2) + math.exp(0.3 * a * b)


def test_a_valid_minimums_covariance_seeds_the_next_descent() -> None:
    valley = Recorded(_valley)
    minuit = valley.fitted()
    assert valley.again(minuit) == (True, 109, pytest.approx(1.19517215105843, rel=1e-13))
    assert valley.again(minuit) == (True, 16, pytest.approx(1.19517194946129, rel=1e-13))
    assert minuit.errors == pytest.approx([0.7330128541, 1.076677473], rel=1e-7)
    assert valley.again(minuit) == (True, 23, pytest.approx(1.19517194946119, rel=1e-13))


def test_a_descent_that_is_not_resumed_starts_without_a_metric() -> None:
    valley = Recorded(_valley)
    minuit = valley.fitted()
    valley.again(minuit)
    assert valley.again(minuit, resume=False)[1] > 16


def test_a_parameter_left_without_an_error_is_stepped_by_the_precision() -> None:
    """The function is flat in ``b``: the first minimum is invalid, and its errors nothing."""
    flat = Recorded(lambda a, b: a * a + math.exp(-a))
    minuit = flat.fitted()
    assert flat.again(minuit) == (False, 25, pytest.approx(0.82727074869584, rel=1e-13))
    assert min(b for _, b in flat.points) == pytest.approx(-0.8131848369899175, rel=1e-12)
    assert minuit.errors == [0, 0]
    assert flat.again(minuit) == (False, 29, pytest.approx(0.827184026222494, rel=1e-13))
    assert min(b for _, b in flat.points) == pytest.approx(0.36868676626699193, rel=1e-12)
    assert flat.again(minuit) == (False, 27, pytest.approx(0.827184026127524, rel=1e-13))


def test_a_copied_parameter_keeps_an_error_of_nothing_and_a_constant_gets_a_guess() -> None:
    given = core.MnUserParameters()
    given.Add("free", 1.0, 0.1).error = 0.0
    given.Add("held", 2.0)
    free, held = core._copied(given).Params()
    assert (free.error, free.const) == (0.0, False)
    assert held.error == 0.1
