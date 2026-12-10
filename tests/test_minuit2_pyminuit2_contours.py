"""``pyminuit.minuit2.MnContours`` over a ``FunctionMinimum``: Minuit2's own walk, not an ellipse.

Every point ``MnContours::Contour`` answers is on the function's own contour - where it
has risen by ``up`` above the minimum, with the other parameters minimised - so the
checks here are that rise, at the error definition the function answers now; the order
Minuit2 puts the first four points in; what it does where a MINOS end sits on a limit;
and the contours it gives up on.
"""

from __future__ import annotations

from typing import Any

import pytest

import pyminuit.minuit2


class _Bowl(pyminuit.minuit2.FCNBase):
    """A correlated quadratic bowl in ``a`` and ``b``, and a third parameter ``c`` to profile."""

    def __init__(self, up: float = 1.0) -> None:
        self.up = up

    def __call__(self, values: Any) -> float:
        a, b, c = float(values[0]) - 1.0, float(values[1]) + 0.5, float(values[2]) - 2.0
        return a * a + b * b + 0.6 * a * b + (c - 0.3 * a) ** 2

    def Up(self) -> float:
        return self.up


def _minimum(fcn: Any, limits: dict[str, tuple[float, float]] | None = None) -> Any:
    parameters = pyminuit.minuit2.MnUserParameters()
    for name, value in (("a", 1.2), ("b", -0.2), ("c", 0.0)):
        parameters.Add(name, value, 0.1)
    for name, (low, high) in (limits or {}).items():
        parameters.SetLimits(name, low, high)
    return pyminuit.minuit2.MnMigrad(fcn, parameters, pyminuit.minuit2.MnStrategy(1), 0.01)()


def _profiled(fcn: Any, a: float, b: float) -> float:
    """The bowl at ``(a, b)`` with ``c`` at its own minimum there."""
    return float(fcn([a, b, 2.0 + 0.3 * (a - 1.0)]))


@pytest.mark.parametrize("up", [1.0, 4.0])
def test_every_point_of_the_contour_is_where_the_profile_has_risen_by_up(up: float) -> None:
    fcn = _Bowl(up)
    minimum = _minimum(fcn)
    points = pyminuit.minuit2.MnContours(fcn, minimum)("a", "b", 9)
    assert len(points) == 9
    for a, b in points:
        assert _profiled(fcn, a, b) - minimum.FVal() == pytest.approx(up, rel=1e-2)
    # Minuit2's first point is the lower MINOS end of the first parameter.
    assert points[0][0] == pytest.approx(min(a for a, _ in points), rel=1e-9)
    assert (
        len(pyminuit.minuit2.MnContours(fcn, minimum)("a", "b"))
        == pyminuit.minuit2.MnContours.POINTS
    )


def test_a_minimum_kept_inside_a_found_record_is_walked_from_too() -> None:
    """``pyminuit.core`` hands over its record of the minimum, whose ``_src`` is the minimum."""
    fcn = _Bowl()
    minimum = _minimum(fcn)

    class Found:
        _src = minimum

    assert len(pyminuit.minuit2.MnContours(fcn, Found())("a", "b", 5)) == 5


def test_an_end_on_a_limit_gives_the_contour_two_points_along_the_limit() -> None:
    """``a``'s MINOS end is the limit at 0.5, so the contour meets it at two values of ``b``,
    in decreasing order, and the gap between those two runs along the limit, not across it."""
    fcn = _Bowl()
    minimum = _minimum(fcn, {"a": (0.5, 3.0)})
    points = pyminuit.minuit2.MnContours(fcn, minimum)("a", "b", 8)
    on_limit = [point for point in points if point[0] == 0.5]
    assert len(on_limit) == 2 and on_limit[0][1] > on_limit[1][1]
    assert points[:2] == on_limit
    for a, b in points:
        assert _profiled(fcn, a, b) - minimum.FVal() == pytest.approx(1.0, rel=1e-2)


def test_a_contour_whose_gaps_cannot_be_closed_inside_the_limits_comes_back_short() -> None:
    """The contour leaves the box through two limits that meet: a crossing in the corner
    walks onto a limit, which is not on the contour, so Minuit2 tries three weights in
    that gap and then answers the points it has.

    A border crossing that walks onto the *other* limit is a valid ``MnCross`` whose value
    is zero (``MnCross(state, nfcn, CrossParLimit())``), so ``findCrossValue`` answers its
    starting point - a corner point inside the contour, as Minuit2's own is. Every point
    off both limits is on the contour.
    """
    fcn = _Bowl()
    minimum = _minimum(fcn, {"a": (0.5, 3.0), "b": (-3.0, 0.0)})
    points = pyminuit.minuit2.MnContours(fcn, minimum)("a", "b", 30)
    assert 6 <= len(points) < 30
    corners = [(a, b) for a, b in points if a == 0.5 or b == 0.0]
    assert _profiled(fcn, *corners[0]) - minimum.FVal() < 1.0
    for a, b in points:
        if (a, b) not in corners:
            assert _profiled(fcn, a, b) - minimum.FVal() == pytest.approx(1.0, rel=1e-2)


def test_a_minos_that_finds_a_new_minimum_gives_no_contour() -> None:
    """A second, deeper well past the first: MINOS walks into it, and MnContours stops."""

    def wells(values: Any) -> float:
        a, b = float(values[0]), float(values[1])
        return (a * a - 1.0) ** 2 + 0.3 * a + b * b

    parameters = pyminuit.minuit2.MnUserParameters()
    parameters.Add("a", 1.0, 0.1)
    parameters.Add("b", 0.0, 0.1)

    class Wide(pyminuit.minuit2.FCNBase):
        def __call__(self, values: Any) -> float:
            return wells(values)

        def Up(self) -> float:
            return 4.0

    minimum = pyminuit.minuit2.MnMigrad(Wide(), parameters, pyminuit.minuit2.MnStrategy(1), 0.01)()
    assert pyminuit.minuit2.MnContours(Wide(), minimum)("a", "b", 6) == []


def test_a_minimisation_at_an_end_that_fails_gives_no_contour(monkeypatch: Any) -> None:
    """``exy_lo`` invalid: Minuit2 cannot say where ``b`` sits at ``a``'s end, and stops."""
    fcn = _Bowl()
    minimum = _minimum(fcn)
    minos = pyminuit.minuit2._Contour._minos
    carried = pyminuit.minuit2._carried_migrad
    armed: list[bool] = []

    def after_minos(self: Any, name: str) -> Any:
        found = minos(self, name)
        armed.append(True)
        return found

    def failing(*given: Any) -> Any:
        found, kept = carried(*given)
        if len(armed) == 2:
            found.valid = False
        return found, kept

    monkeypatch.setattr(pyminuit.minuit2._Contour, "_minos", after_minos)
    monkeypatch.setattr(pyminuit.minuit2, "_carried_migrad", failing)
    assert pyminuit.minuit2.MnContours(fcn, minimum)("a", "b", 6) == []


def test_a_limit_with_no_crossing_either_way_gives_no_contour(monkeypatch: Any) -> None:
    fcn = _Bowl()
    minimum = _minimum(fcn, {"a": (0.5, 3.0)})
    monkeypatch.setattr(pyminuit.minuit2._Contour, "_crossed", lambda *given: None)
    assert pyminuit.minuit2.MnContours(fcn, minimum)("a", "b", 6) == []


def test_two_crossings_at_a_limit_that_agree_are_one_point(monkeypatch: Any) -> None:
    """Where the contour only touches the limit both crossings land together, and Minuit2
    keeps the one point."""
    fcn = _Bowl()
    minimum = _minimum(fcn, {"a": (0.5, 3.0)})
    monkeypatch.setattr(pyminuit.minuit2._Contour, "_crossed", lambda *given: -0.5)
    points = pyminuit.minuit2.MnContours(fcn, minimum)("a", "b", 4)
    assert points[0] == (0.5, -0.5) and points[1][0] != 0.5


def test_a_bare_state_has_the_covariance_ellipse() -> None:
    """``TMinuit``'s ``mncont`` hands over a state with no minimum behind it."""
    parameters = pyminuit.minuit2.MnUserParameters()
    parameters.Add("a", 1.0, 0.1)
    parameters.Add("b", 2.0, 0.1)
    cov = pyminuit.minuit2.MnUserCovariance([[1.0, 0.0], [0.0, 0.0]])
    flat = pyminuit.minuit2.MnUserParameterState(parameters, cov)
    points = pyminuit.minuit2.MnContours(lambda values: 0.0, flat)("a", "b", 4)
    assert [round(b, 12) for _, b in points] == [2.0] * 4


def test_a_value_set_past_a_limit_is_set_on_the_limit() -> None:
    """``MinuitParameter::SetValue`` puts a value beyond either limit on that limit."""
    parameters = pyminuit.minuit2.MnUserParameters()
    parameters.Add("f", 0.5, 0.1)
    parameters.SetLimits("f", 0.0, 1.0)
    parameters.SetValue("f", 1.2207)
    assert parameters.Value("f") == 1.0
    parameters.SetValue("f", -0.3)
    assert parameters.Value("f") == 0.0
    parameters.SetValue("f", 0.25)
    assert parameters.Value("f") == 0.25


def test_a_contour_walk_stepping_back_past_a_limit_is_evaluated_on_the_limit() -> None:
    """rf601's contour of ``frac``: a probe whose middle is far outside the contour steps
    back half a unit along a direction that leaves ``a``'s range at its top. Minuit2 holds
    the value on the limit, so the function - RooFit's, which refuses ``frac = 1.22`` - is
    never asked about a point outside the range."""
    seen: list[float] = []

    class Strict(_Bowl):
        def __call__(self, values: Any) -> float:
            seen.append(float(values[0]))
            return super().__call__(values)

    fcn = Strict()
    minimum = _minimum(fcn, {"a": (0.0, 1.3)})
    start = pyminuit.minuit2._walked_copy(minimum.UserParameters())
    start.Fix("a")
    start.Fix("b")
    cross = pyminuit.minuit2._Cross(fcn, ["a", "b"], 1, minimum.FVal())
    seen.clear()
    cross.run(start, None, [1.25, 3.0], [-1.0, -1.0])
    assert seen and max(seen) == 1.3
