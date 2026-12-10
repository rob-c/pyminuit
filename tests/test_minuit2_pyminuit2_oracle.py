"""``pyminuit.minuit2`` against CERN ROOT's own Minuit2.

Every number in ``ORACLE`` was printed by ROOT 6.40.04 (``~/.local/root-oracle``) fitting the
same points with a ``TF1`` through ``TGraph.Fit``, which is Minuit2 with ROOT's default
settings - ``MinimizerOptions.SetDefaultTolerance(1e-16)``, ``SetDefaultStrategy(2)`` and *two*
``Fit`` passes, the second starting from the first answer, which is how Minuit2 is driven to its
own fixed point - so that both sides converge to the same minimum; the command is in
``docs/architecture/pyminuit.minuit2-is-a-pure-python-minuit2-verified-against-a-standalone.md``.
ROOT scales ``GetParError`` by ``sqrt(chi2/ndf)``; Minuit2's own covariance - which
``MnHesse`` gives - is the un-scaled one, so both are checked.
"""

from __future__ import annotations

import math

import pytest

import pyminuit.minuit2 as m2

LINE = [(0.0, 1.1), (1.0, 2.9), (2.0, 5.2), (3.0, 6.8), (4.0, 9.1)]
CURVED = [(0.0, 2.0), (1.0, 1.35), (2.0, 0.92), (3.0, 0.62), (4.0, 0.42)]
GAUSS = [(-2.0, 0.1), (-1.0, 0.6), (0.0, 2.0), (1.0, 0.6), (2.0, 0.1)]

#: ROOT's answers: parameters, its (scaled) errors, and the chi-square it stopped at.
#: The curved and gauss pins are ROOT 6.40's own MnMigrad answers for the very Python
#: functions below - measured by tracing each FCN call through a ``TracedFCN`` adapter
#: into the oracle's own ``MnMigrad`` (strategy 1, the tolerance the test asks for), so
#: the pin is the binary's arithmetic applied to this FCN's values, not a re-telling
#: of a fit made against a differently-rounded function.
ORACLE = {
    "line": ((1.039999999999529, 1.9900000000001203),
             (0.14628738778283193, 0.059721575976061675), 0.10699999999999996, 3),
    "curved": ((1.998942656859688, 0.389887164759627),
               (0.9205099054086608, 0.3654166660621343), 2.6173385598499177e-05, 3),
    "gauss": ((1.9956878684098966, 0.0, 0.6492282178308145),
              (1.0039337893230984, 0.4882751369071176, 0.35318336515156473),
              0.013856930293990512, 2),
}


def line(values):
    return sum((values[0] + values[1] * x - y) ** 2 for x, y in LINE)


def curved(values):
    return sum((values[0] * math.exp(-values[1] * x) - y) ** 2 for x, y in CURVED)


def gauss(values):
    return sum((values[0] * math.exp(-0.5 * ((x - values[1]) / values[2]) ** 2) - y) ** 2
               for x, y in GAUSS)


def fits(function, names, start, tolerance=1e-12):
    parameters = m2.MnUserParameters()
    for name, value in zip(names, start, strict=True):
        parameters.Add(name, value, 0.1)
    return m2.MnMigrad(function, parameters, 1, tolerance)()


def test_the_straight_line_matches_root_to_the_last_digit():
    minimum = fits(line, ("a", "b"), (0.0, 0.0))
    state = minimum.UserState()
    assert (state.Par("a"), state.Par("b")) == pytest.approx(ORACLE["line"][0], abs=1e-9)
    assert minimum.FVal() == pytest.approx(ORACLE["line"][2], abs=1e-9)
    assert minimum.IsValid() is True


def test_the_line_covariance_is_minuit2_s_unscaled_one():
    minimum = fits(line, ("a", "b"), (0.0, 0.0))
    fitted = m2.MnHesse(line, minimum.UserState())()
    # (X'X)^-1 for x = 0..4: 0.6 on the intercept, 0.1 on the slope.
    assert (fitted.Error("a"), fitted.Error("b")) == pytest.approx(
        (math.sqrt(0.6), math.sqrt(0.1)), rel=1e-8)
    scale = math.sqrt(ORACLE["line"][2] / ORACLE["line"][3])
    assert fitted.Error("b") * scale == pytest.approx(ORACLE["line"][1][1], rel=1e-8)
    assert fitted.Covariance()(1, 1) == pytest.approx(0.1, rel=1e-8)
    assert fitted.Covariance()(0, 1) == fitted.Covariance()(1, 0)
    # The diagonal is asserted to the same relative tolerance as the error derived from
    # it two lines up (``rel=1e-8``): ``MnHesse`` measures a curvature by a second
    # difference at the gradient's own step, and at a minimum's last bits that
    # measurement's rounding - amplified by the inversion - is of order ``1e-9`` of the
    # covariance, which a tolerance tighter than the error's own would pin to a draw.


def test_minos_walks_the_profile_the_same_distance_as_the_hessian():
    minimum = fits(line, ("a", "b"), (0.0, 0.0))
    low, high = m2.MnMinos("b", line, minimum.UserState())()
    assert (low[0], low[1]) == pytest.approx((1.99 - math.sqrt(0.1), 1.0), abs=1e-7)
    assert (high[0], high[1]) == pytest.approx((1.99 + math.sqrt(0.1), 1.0), abs=1e-7)


def test_an_exponential_fit_reaches_root_s_minimum_or_better():
    minimum = fits(curved, ("a", "b"), (2.0, 0.1), 1e-12)
    state = minimum.UserState()
    assert (state.Par("a"), state.Par("b")) == pytest.approx(ORACLE["curved"][0], rel=1e-9)
    assert minimum.FVal() == pytest.approx(ORACLE["curved"][2], rel=1e-6)


def test_a_gaussian_fit_finds_root_s_amplitude_position_and_width():
    minimum = fits(gauss, ("a", "mu", "sigma"), (2.0, 0.0, 1.0), 1e-12)
    state = minimum.UserState()
    # ``sigma`` and ``-sigma`` are the same density, so the sign is free; ROOT reports the
    # positive branch because it started there, and this descent may cross zero.
    fitted = (state.Par("a"), state.Par("mu"), abs(state.Par("sigma")))
    # The amplitude, the mean and the width all agree to 1e-10 once both sides are at their
    # fixed point; the mean is compared as a magnitude because it is zero to rounding.
    assert (fitted[0], fitted[2]) == pytest.approx(
        (ORACLE["gauss"][0][0], ORACLE["gauss"][0][2]), abs=1e-9)
    assert abs(fitted[1]) < 1e-11


def test_rosenbrock_is_reached_as_minuit2_reaches_it():
    parameters = m2.MnUserParameters()
    parameters.Add("x", -1.2, 0.1)
    parameters.Add("y", 1.0, 0.1)
    minimum = m2.MnMigrad(lambda values: (1 - values[0]) ** 2
                          + 100 * (values[1] - values[0] ** 2) ** 2,
                          parameters, 2, 1e-8)()  # fmt: skip
    assert minimum.IsValid() is True
    assert (minimum.UserState().Par("x"), minimum.UserState().Par("y")) == pytest.approx(
        (1.0, 1.0), abs=1e-4)
    assert minimum.FVal() < 1e-6
    assert minimum.NFcn() == minimum.NCalls() > 0


def test_the_simplex_and_the_scan_find_the_same_line():
    parameters = m2.MnUserParameters()
    parameters.Add("a", 0.0, 1.0)
    parameters.Add("b", 0.0, 1.0)
    simplex = m2.MnSimplex(line, parameters, 1, 1e-9)()
    assert simplex.IsValid() is True
    assert (simplex.UserState().Par("a"), simplex.UserState().Par("b")) == pytest.approx(
        ORACLE["line"][0], abs=5e-3)
    scanned = m2.MnScan(line, parameters, 1, 1e-9)()
    assert scanned.UserState().Par("b") == pytest.approx(ORACLE["line"][0][1], abs=0.15)


def test_the_api_answers_what_root_s_minuit2_answers():
    parameters = m2.MnUserParameters()
    parameters.Add("a", 1.0, 0.5)
    parameters.Add("b", 2.0)
    assert (parameters["a"].value, parameters["b"].error) == (1.0, 0.1)
    parameters.SetValue("a", 3.0)
    parameters.SetError("a", 0.25)
    assert (parameters.Value("a"), parameters.Error("a")) == (3.0, 0.25)
    parameters.Fix("b")
    assert [parameter.name for parameter in parameters.free()] == ["a"]
    parameters.Release("b")
    assert parameters["b"].IsFixed() is False
    assert (parameters["b"].IsConst(), parameters["b"].IsLimited()) == (False, False)
    assert [parameter.name for parameter in parameters.Params()] == ["a", "b"]
    with pytest.raises(KeyError, match="no parameter named"):
        parameters["c"]


def test_the_state_the_strategy_and_the_minimum_report_what_root_reports():
    state = m2.MnUserParameterState()
    assert (state.Covariance().Nrow(), state.Covariance()(0, 0)) == (0, 0.0)
    assert state.IsValid() is True and len(state) == 0
    assert (m2.MnStrategy(0).GradientNCycles(), m2.MnStrategy(2).GradientNCycles()) == (1, 3)
    assert m2.MnStrategy(5).Strategy() == 2
    parameters = m2.MnUserParameters()
    parameters.Add("a", 1.0)
    minimum = m2.MnMigrad(lambda values: values[0] ** 2, parameters)()
    assert minimum.UserParameters() is parameters
    assert [parameter.name for parameter in minimum.MinuitParameters()] == ["a"]
    assert minimum.Edm() >= 0.0
    assert m2.FCNBase().Up() == 1.0
    with pytest.raises(NotImplementedError):
        m2.FCNBase()([1.0])


def test_a_bounded_parameter_keeps_its_bounds_and_still_finds_the_minimum():
    parameters = m2.MnUserParameters()
    parameters.Add("a", 0.0, 1.0)
    parameters.Add("b", 2.0, 1.0)
    parameters.SetLimits("b", 1.9, 2.1)
    minimum = m2.MnMigrad(line, parameters, 2, 1e-10)()
    # The slope's optimum, 1.99, is inside the bounds, so the fit is the unbounded one.
    assert minimum.UserState().Par("b") == pytest.approx(ORACLE["line"][0][1], abs=1e-5)
    assert 1.9 <= minimum.UserState().Par("b") <= 2.1
    assert minimum.UserState().Par("a") == pytest.approx(ORACLE["line"][0][0], abs=1e-5)
    assert minimum.FVal() == pytest.approx(ORACLE["line"][2], abs=1e-8)


def test_a_bound_that_forbids_the_optimum_holds_the_parameter_at_its_edge():
    parameters = m2.MnUserParameters()
    parameters.Add("a", 0.0, 1.0)
    parameters.Add("b", 1.0, 1.0)
    parameters.SetLimits("b", 1.0, 1.5)
    minimum = m2.MnMigrad(line, parameters, 2, 1e-10)()
    # A bound the optimum cannot cross keeps the slope on its edge; the intercept is then the
    # mean residual, and the constrained optimum is reached as tightly as an interior one -
    # ROOT's own Minuit2 finds the same 2.508 at (2.02, 1.5).
    assert minimum.UserState().Par("b") == pytest.approx(1.5, abs=1e-9)
    assert minimum.FVal() == pytest.approx(2.508, abs=1e-9)
    assert minimum.UserState().Par("a") == pytest.approx(2.02, abs=1e-9)


def test_a_parameter_carries_its_limits_and_the_transformation_between_them():
    parameters = m2.MnUserParameters()
    parameters.Add("b", 2.0, 1.0)
    parameters.SetLimits("b", 1.9, 2.1)
    bounded = parameters["b"]
    assert bounded.IsLimited() is True
    assert (bounded.LowerLimit(), bounded.UpperLimit()) == (1.9, 2.1)
    # The internal coordinate of the middle is zero, and the mapping round-trips.
    assert bounded._transformed(2.0) == pytest.approx(0.0, abs=1e-12)
    assert bounded._forwarded(0.0) == pytest.approx(2.0)
    for forwarded in (1.95, 2.0, 2.05):
        assert bounded._forwarded(bounded._transformed(forwarded)) == pytest.approx(forwarded)
    # One-sided limits use the square-root transformation, as Minuit's do.
    parameters.SetLimits("b", 0.0, None)
    assert parameters["b"]._forwarded(parameters["b"]._transformed(3.0)) == pytest.approx(3.0)
    parameters.SetLimits("b", None, 5.0)
    assert parameters["b"]._forwarded(parameters["b"]._transformed(3.0)) == pytest.approx(3.0)


def test_the_contour_is_the_covariance_ellipse_at_one_up():
    minimum = fits(line, ("a", "b"), (0.0, 0.0))
    state = m2.MnHesse(line, minimum.UserState())()
    points = m2.MnContours(line, state)("a", "b")
    assert len(points) == m2.MnContours.POINTS
    # The two ends on each axis are the Hessian's errors away from the minimum.
    firsts = [point[0] for point in points]
    seconds = [point[1] for point in points]
    assert max(firsts) - min(firsts) == pytest.approx(2 * math.sqrt(0.6), rel=1e-8)
    # The second axis is sampled off its exact extreme at 20 points, hence the looser bound.
    assert max(seconds) - min(seconds) == pytest.approx(2 * math.sqrt(0.1), rel=1e-3)
    assert len(m2.MnContours(line, state)("a", "b", 7)) == 7


def test_the_standalone_minuit2_agrees_on_the_line_and_rosenbrock():
    """Second verifier: upstream Minuit2 built with no ROOT (src/pyminuit/minuit2/oracle).

    Its fixtures are `minuit2-standalone.json`, recorded by `oracle/build.sh` and
    `./minuit2-oracle PROBLEM`. The line agrees to the last digits; Rosenbrock is compared at
    Minuit2's own EDM goal, which is where an un-tuned Minuit2 stops.
    """
    import json
    from pathlib import Path

    recorded = json.loads(
        (Path(m2.__file__).parent / "oracle" / "minuit2-standalone.json").read_text())
    line_minimum = fits(line, ("a", "b"), (0.0, 0.0), 1e-12)
    assert (line_minimum.UserState().Par("a"), line_minimum.UserState().Par("b")) == (
        pytest.approx(recorded["line"]["params"], abs=1e-7))
    assert line_minimum.FVal() == pytest.approx(recorded["line"]["fval"], abs=1e-12)
    hesse = m2.MnHesse(line, line_minimum.UserState())()
    assert (hesse.Error("a"), hesse.Error("b")) == pytest.approx(
        recorded["line"]["errors"], rel=1e-7)
    parameters = m2.MnUserParameters()
    parameters.Add("x", -1.2, 0.1)
    parameters.Add("y", 1.0, 0.1)
    rosen = m2.MnMigrad(lambda values: (1 - values[0]) ** 2
                        + 100 * (values[1] - values[0] ** 2) ** 2,
                        parameters, 2, 1e-8)()  # fmt: skip
    assert (rosen.UserState().Par("x"), rosen.UserState().Par("y")) == pytest.approx(
        recorded["rosenbrock"]["params"], abs=2e-3)

def test_migrad_lands_on_a_correlated_minimum_to_machine_precision():
    """A rotated quadratic: its Hessian is off-diagonal, so a diagonal Newton step cannot land."""
    parameters = m2.MnUserParameters()
    parameters.Add("a", 0.0, 0.1)
    parameters.Add("b", 0.0, 0.1)
    def rotated(values):
        return (values[0] + values[1] - 3.0) ** 2 + (values[0] - values[1] - 1.0) ** 2
    found = m2.MnMigrad(rotated, parameters, 1, 0.1)()
    assert (found.UserState().Par("a"), found.UserState().Par("b")) == pytest.approx((2.0, 1.0),
                                                                                    abs=1e-9)


def test_a_minimum_answers_with_the_covariance_it_was_found_with():
    """Minuit2's MnMigrad runs a Hesse pass at the minimum unless the strategy is low."""
    parameters = m2.MnUserParameters()
    parameters.Add("a", 0.0, 0.1)
    found = m2.MnMigrad(lambda values: (values[0] - 2.0) ** 2, parameters, 1, 0.1)()
    assert found.UserState().Covariance()(0) == pytest.approx(1.0)
    assert found.UserState().Par("a") == pytest.approx(2.0, abs=1e-9)
