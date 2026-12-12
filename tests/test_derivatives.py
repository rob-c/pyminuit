"""What a caller says of its function's derivatives, and what Minuit2 makes of it."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pyminuit
from pyminuit.minuit2.cost import (
    VALUE_ERROR,
    DataOptions,
    FitData,
    Predictor,
    chi2,
    chi2_gradient,
    chi2_hessian,
    poisson,
    poisson_gradient,
    poisson_hessian,
)

INF = math.inf


def valley(at):
    return 100 * (at[1] - at[0] ** 2) ** 2 + (1 - at[0]) ** 2


def slope(at):
    x, y = at
    return [2 * (200 * x**3 - 200 * x * y + x - 1), 200 * (y - x**2)]


def bend(at):
    x, y = at
    return [[1200 * x**2 - 400 * y + 2, -400 * x], [-400 * x, 200]]


def descended(limits, strategy, y):
    made = pyminuit.Minuit(valley, [0.0, y], grad=slope, hessian=bend, tol=0.01)
    made.errors, made.strategy, made.limits = [0.3, 0.3], strategy, limits
    made.migrad()
    return made


FREE, BOTH, ABOVE = (-INF, INF), (-5, 5), (-1, INF)


@pytest.mark.parametrize(
    ("limits", "strategy", "y", "calls", "least", "values", "errors"),
    [
        ((FREE, FREE), 0, 0, 48, 3.825795e-08, (0.99995512, 0.9998912), (0.99633946, 1.9887281)),
        ((FREE, FREE), 1, 2, 44, 6.9164059e-06, (1.002418, 1.0049453), (1.0105061, 2.0283655)),
        ((FREE, FREE), 2, 2, 35, 2.115653e-06, (1.001437, 1.0028985), (1.002261, 2.0098917)),
        ((BOTH, FREE), 1, 2, 41, 4.3465699e-06, (1.0001109, 1.0000136), (0.97409322, 1.9640226)),
        ((FREE, ABOVE), 1, 2, 42, 2.737839e-06, (1.0016259, 1.0032852), (1.0028243, 1.9223817)),
        ((BOTH, ABOVE), 2, 2, 24, 9.1168693e-07, (1.0002949, 1.000499), (0.9853849, 1.9021566)),
    ],
)
def test_a_descent_by_the_callers_gradient_and_hessian_is_root_s(
    limits, strategy, y, calls, least, values, errors
):
    """``Minuit2Minimizer`` with ``SetHessianFunction``, as ROOT 6.40.04 prints it: a start on
    a negative curvature is walked off first, and a bound bends the Hessian it is given."""
    made = descended(limits, strategy, y)
    assert made.valid
    assert made.nfcn == calls
    # the least is the square of what is left of the parameters' own last digits
    assert made.fval == pytest.approx(least, rel=1e-5)
    assert made.values == pytest.approx(values, rel=1e-7)
    assert made.errors == pytest.approx(errors, rel=1e-6)


def test_a_descent_that_cannot_take_a_second_step_does_not_count_it():
    """ROOT reports the calls of the last state it kept, which the failed step never was."""
    made = descended((FREE, ABOVE), 1, 0)
    assert not made.valid
    assert made.nfcn == 2
    assert made.errors == pytest.approx([1.0, 0.099958255], rel=1e-7)


def test_an_upper_bound_bends_the_other_way():
    made = descended((FREE, (-INF, 6)), 1, 2)
    assert made.valid
    assert made.values == pytest.approx([1, 1], abs=1e-2)
    bowl = pyminuit.Minuit(lambda p: (p[0] - 2) ** 2, [0.5], grad=lambda p: [2 * (p[0] - 2)],
                           hessian=lambda p: [[2.0]])  # fmt: skip
    for limits in ((-INF, 3), (1, INF)):
        bowl.values, bowl.limits = [1.5], [limits]
        bowl.migrad()
        bowl.hesse()
        assert bowl.values == pytest.approx([2], abs=1e-3)
        assert bowl.covariance[0][0] == pytest.approx(1, rel=1e-2)


# -- what a fit minimises ----------------------------------------------------------------------


class Bell:
    """A model that can say its second derivatives, with a parameter it can hold."""

    fixed, parameter_errors = (False,) * 3, (0.0, 0.2, 0.0)

    def evaluate(self, x, p):
        return p[0] * np.exp(-0.5 * ((x - p[1]) / p[2]) ** 2)

    def curvature(self, x, p):
        u, g = (x - p[1]) / p[2], self.evaluate(x, [1.0, p[1], p[2]])
        mixed = [g * u / p[2], g * u * u / p[2]]
        mean, width, both = u * u - 1, u**4 - 3 * u * u, u**3 - 2 * u
        scale = p[0] * g / p[2] ** 2
        return np.array([[0 * g, *mixed], [mixed[0], scale * mean, scale * both],
                         [mixed[1], scale * both, scale * width]])  # fmt: skip


AT = np.array([8.0, 0.2, 1.1])


def points(**told):
    edges = np.linspace(-2.0, 2.0, 9)
    y = np.array([2.0, 3.0, 6.0, 9.0, 8.0, 5.0, 3.0, 0.0])
    return FitData(x=edges[:-1, None], y=y, error=np.sqrt(np.maximum(y, 1.0)), kind=VALUE_ERROR,
                   options=DataOptions(**told), upper=edges[1:, None], ref_volume=0.25)  # fmt: skip


def differenced(function, at, k, step=1e-4):
    ahead, behind = at.copy(), at.copy()
    ahead[k] += step
    behind[k] -= step
    return (np.asarray(function(ahead)) - np.asarray(function(behind))) / (2 * step)


@pytest.mark.parametrize(
    ("cost", "gradient", "hessian"),
    [(chi2, chi2_gradient, chi2_hessian), (poisson, poisson_gradient, poisson_hessian)],
)
@pytest.mark.parametrize("told", [{}, {"bin_volume": True}, {"integral": True}])
def test_the_derivatives_of_a_cost_are_those_its_differences_have(cost, gradient, hessian, told):
    data = points(**told)
    predict = Predictor(Bell(), data)
    value, slopes = cost(data, predict), gradient(data, predict)
    expected = [differenced(value, AT, k) for k in range(3)]
    assert slopes(AT) == pytest.approx(expected, rel=1e-6)
    second = np.array(hessian(data, predict)(AT))
    if told.get("integral"):
        assert not second.any()  # ROOT has none of a bin's integral, and takes it for zero
    else:
        assert second == pytest.approx(
            np.array([differenced(slopes, AT, k) for k in range(3)]), rel=1e-5, abs=1e-6)


def test_a_pearson_chi_square_is_given_neymans_gradient_and_its_own_hessian():
    """As ``EvaluateChi2Gradient`` has it, which leaves the expected errors out."""
    data, plain = points(exp_errors=True, errors1=True), points()
    pearson, neyman = Predictor(Bell(), data), Predictor(Bell(), plain)
    assert chi2_gradient(data, pearson)(AT) == pytest.approx(chi2_gradient(plain, neyman)(AT))
    f = neyman(AT)
    second = chi2_hessian(data, pearson)(AT)
    assert second[0][0] == pytest.approx(np.sum(2 / f * (f / AT[0]) ** 2), rel=1e-9)


def test_a_point_without_an_error_weighs_one_and_one_that_is_no_number_nothing():
    class Broken(Bell):
        def evaluate(self, x, p):
            found = super().evaluate(x, p)
            found[3] = np.nan
            return found

    data = points()
    data.error = np.zeros(data.size)
    whole = chi2_gradient(data, Predictor(Bell(), data))(AT)
    data.error = None
    assert chi2_gradient(data, Predictor(Bell(), data))(AT) == pytest.approx(whole)
    assert chi2_hessian(data, Predictor(Bell(), data))(AT)[0][0] > 0
    assert np.isfinite(chi2_gradient(data, Predictor(Broken(), data))(AT)).all()


def test_a_parameter_held_has_no_slope_and_a_bare_function_no_curvature():
    class Held(Bell):
        fixed = (False, True, False)

    data = points()
    assert chi2_gradient(data, Predictor(Held(), data))(AT)[1] == 0
    bare = Predictor(Bell().evaluate, data)
    assert bare.curvature(AT) is None
    assert bare.gradient(AT)[0] == pytest.approx(Bell().evaluate(data.x[:, 0], [1, 0.2, 1.1]))
    unsure = Bell()
    unsure.curvature = lambda x, p: None
    assert Predictor(unsure, data).curvature(AT) is None


def test_a_likelihood_is_pushed_back_hard_from_where_the_model_is_not_positive():
    data = points()
    below = np.array([-8.0, 0.2, 1.1])
    predict = Predictor(Bell(), data)
    assert poisson_gradient(data, predict)(below)[0] < -1e150
    assert poisson_hessian(data, predict)(below)[0][0] > 1e150


def test_a_parameter_both_ends_of_which_minos_cannot_find_has_no_minos_error() -> None:
    """A minimum whose errors mean nothing: the walk starts far too far out to come back."""
    x, y = np.arange(-2.75, 3.0, 0.5), np.array([3.0, 9, 22, 48, 81, 97, 104, 78, 45, 27, 8, 2])

    def cost(p):
        return float(np.sum((y - Bell().evaluate(x, p)) ** 2 / y))

    def slopes(p):
        return [differenced(cost, np.array(p), k, 1e-5) for k in range(3)]

    made = pyminuit.Minuit(cost, [103.65, -0.0037, 1.00835], name=("a", "b", "c"), tol=0.01,
                           grad=slopes, hessian=lambda p: [[0.0] * 3] * 3)  # fmt: skip
    made.migrad()
    assert made.errors == pytest.approx([2.0, 2.0, 2.0], rel=1e-4)
    made.minos()
    assert made.merrors["a"].is_valid
    assert not made.merrors["b"].is_valid

