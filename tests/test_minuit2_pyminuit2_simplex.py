"""``pyminuit.minuit2.simplex``: Minuit2's ``SimplexBuilder``, branch by branch.

ROOT's own SIMPLEX numbers - a RooFit likelihood's values, errors, 15 calls and status 5 -
are pinned in ``tests/test_roofit_fit_minimizer.py``. Here each branch of the builder is
driven on purpose: by functions whose minimum is known, and where a branch needs function
values no smooth function gives in that order, by a script of the values themselves.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import pytest

import pyminuit.minuit2
from pyminuit.minuit2 import simplex as module
from pyminuit.minuit2.migrad import EPS2
from pyminuit.minuit2.printing import MnPrint


def _one(value: float = 0.0, error: float = 1.0) -> pyminuit.minuit2.MnUserParameters:
    parameters = pyminuit.minuit2.MnUserParameters()
    parameters.Add("x", value, error)
    return parameters


class _Script:
    """A function that answers the given values in turn, whatever it is asked at."""

    def __init__(self, values: list[float]) -> None:
        self._values: Iterator[float] = iter(values)
        self.asked: list[list[float]] = []

    def __call__(self, point: list[float]) -> float:
        self.asked.append(list(point))
        return next(self._values)


def _corners(*values: float) -> module._Simplex:
    """A one-dimensional simplex at 0 and 1 with these values, its ends picked out."""
    corners = [(value, [float(at)]) for at, value in enumerate(values)]
    jh = max(range(len(values)), key=lambda at: values[at])
    jl = min(range(len(values)), key=lambda at: values[at])
    return module._Simplex(corners, jh, jl)


def test_a_parabola_s_simplex_minimum_is_its_centre_and_its_errors_are_finite() -> None:
    parameters = _one(0.0, 0.5)
    found = pyminuit.minuit2.MnSimplex(lambda v: (v[0] - 3.0) ** 2, parameters, 1, 0.01)()
    assert found.IsValid() and not found.IsAboveMaxEdm() and not found.HasReachedCallLimit()
    assert found.UserState().Par("x") == pytest.approx(3.0, abs=0.05)
    assert 0.0 < found.UserState().Error("x") < math.inf
    assert found.NIterations() > 0


def test_a_limited_parameter_s_error_is_measured_on_the_external_scale() -> None:
    parameters = _one(0.5, 0.1)
    parameters.SetLimits("x", 0.0, 1.0)
    found = pyminuit.minuit2.MnSimplex(lambda v: (v[0] - 0.25) ** 2, parameters, 1, 1e-6)()
    assert found.UserState().Par("x") == pytest.approx(0.25, abs=1e-3)


def test_a_step_that_would_vanish_against_a_huge_parameter_is_floored() -> None:
    """The initial gradient caps a limited parameter's step at 0.5; ten of them are less
    than the floor ``8 Eps2 (|x| + Eps2)`` once the internal value is near 1e9."""
    parameters = _one(1e9, 1.0)
    parameters.SetLimits("x", 0.0, None)
    script = _Script([1.0, 0.5] + [2.0] * 10)
    module.simplex(script, parameters, 0.1, 20)
    step = script.asked[1][0] - script.asked[0][0]
    assert step == pytest.approx(8.0 * EPS2 * (1e9 + EPS2), rel=1e-6)


def test_everything_fixed_is_one_call_and_a_minimum_where_it_stands() -> None:
    parameters = _one(2.0)
    parameters.Fix("x")
    found = module.simplex(lambda v: v[0] * 10.0, parameters, 0.1)
    assert (found.x, found.fval, found.calls, found.valid) == ([], 20.0, 1, True)


def test_a_limit_of_one_call_stops_at_the_seed(capsys: pytest.CaptureFixture[str]) -> None:
    MnPrint.global_level = 1
    try:
        found = module.simplex(lambda v: v[0] ** 2, _one(1.0), 0.1, 1)
    finally:
        MnPrint.global_level = 0
    assert found.reached_limit and not found.valid and found.calls == 1
    assert capsys.readouterr().out == (
        "W ModularFunctionMinimizer Stop before iterating - call limit already exceeded\n")


def test_a_search_that_runs_out_of_calls_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    MnPrint.global_level = 1
    try:
        found = module.simplex(lambda v: (v[0] - 50.0) ** 2, _one(0.0, 0.1), 0.1, 4)
    finally:
        MnPrint.global_level = 0
    assert found.reached_limit and not found.above_max_edm and found.calls > 4
    said = capsys.readouterr().out
    assert "W SimplexBuilder Simplex did not converge, #fcn calls exhausted" in said


def test_a_contraction_that_rises_ends_the_search_above_the_edm(
        capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    """Seed 0, corner 1; the reflection (2) beats neither end and its contraction (3) rises
    above the highest corner, so the builder breaks out with the corners a unit apart."""
    MnPrint.global_level = 1
    try:
        found = module.simplex(_Script([0.0, 1.0, 2.0, 3.0, 0.5]), _one(), 0.1)
    finally:
        MnPrint.global_level = 0
    assert found.above_max_edm and not found.reached_limit and not found.valid
    assert (found.fval, found.edm, found.calls, found.iterations) == (0.0, 1.0, 5, 1)
    assert "W SimplexBuilder Simplex did not converge, edm > minedm" in capsys.readouterr().out


def test_a_flat_function_has_no_edm_to_scale_its_errors_by() -> None:
    """``Edm()`` is zero, so the parabola's ratio is a NaN and the errors are infinite -
    the IEEE answers the C++ carries on with, where Python would raise."""
    found = module.simplex(lambda v: 7.0, _one(), 0.1)
    assert found.valid and found.edm == 0.0 and found.dirin == [math.inf]


def test_a_reflection_below_the_highest_corner_replaces_it_and_moves_on() -> None:
    """When the replaced corner is no longer the highest, no contraction is tried."""
    simplex = _corners(0.0, 1.0, 0.5)
    assert module._contracted(_Script([]), simplex, [0.0], 1, (0.2, [2.0]))
    assert (simplex.jh, simplex.jl, simplex.value(1)) == (2, 0, 0.2)


def test_a_reflection_below_the_highest_corner_that_stays_highest_is_contracted() -> None:
    simplex = _corners(0.0, 1.0)
    assert module._contracted(_Script([0.6]), simplex, [0.0], 1, (0.8, [2.0]))
    assert simplex.value(1) == 0.6


@pytest.mark.parametrize(("ystst", "yrho", "kept"), [
    (-1.75, -3.0, -3.0),  # the parabola's point is lowest of all
    (-1.75, -1.0, -1.75),  # the stretched point beats the lowest corner
])
def test_an_expansion_keeps_the_best_of_its_points(ystst: float, yrho: float,
                                                    kept: float) -> None:  # fmt: skip
    """Reflected to -1 from corners 0 and 1, stretched to -1.75: the parabola's foot is at
    ``rho = 7``, so its point is tried too."""
    simplex = _corners(0.0, 1.0)
    script = _Script([ystst, yrho])
    module._expanded(script, simplex, [0.0], (1, 0), (-1.0, [-1.0]))
    assert len(script.asked) == 2 and simplex.value(1) == kept


@pytest.mark.parametrize(("ystst", "kept"), [(-2.5, -2.5), (0.5, -1.0)])
def test_a_shallow_expansion_takes_the_lower_of_its_two_points(ystst: float, kept: float) -> None:
    """A parabola whose foot is short of ``rho = 4`` tries no third point."""
    simplex = _corners(0.0, 1.0)
    script = _Script([ystst])
    module._expanded(script, simplex, [0.0], (1, 0), (-1.0, [-1.0]))
    assert len(script.asked) == 1 and simplex.value(1) == kept


def test_an_expansion_whose_stretched_point_is_not_a_number_keeps_the_reflection() -> None:
    """A NaN at the stretched point makes ``rho`` a NaN, which passes neither bound: the
    parabola's point is tried, and above the lowest corner the reflection is kept."""
    simplex = _corners(0.0, 1.0)
    module._expanded(_Script([math.nan, 0.5]), simplex, [0.0], (1, 0), (-1.0, [-1.0]))
    assert simplex.value(1) == -1.0


def test_an_expansion_with_nothing_lower_changes_nothing() -> None:
    simplex = _corners(0.0, 1.0)
    module._expanded(_Script([math.nan, 0.0]), simplex, [0.0], (1, 0), (-1.0, [-1.0]))
    assert (simplex.value(0), simplex.value(1)) == (0.0, 1.0)


def test_the_facade_s_simplex_has_no_covariance_and_reports_its_verdicts() -> None:
    pyminuit = pytest.importorskip("pyminuit")
    made = pyminuit.Minuit(lambda v: (v[0] - 1.0) ** 2 + (v[1] + 2.0) ** 2, [0.0, 0.0],
                           name=("a", "b"))  # fmt: skip
    made.errors = [0.1, 0.1]
    made.tol = 1e-4
    found = made.simplex()
    assert found.is_valid and not found.has_covariance and not found.has_posdef_covar
    assert not found.is_above_max_edm and not found.has_reached_call_limit
    assert made.values == pytest.approx([1.0, -2.0], abs=0.05)
