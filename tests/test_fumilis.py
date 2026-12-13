"""ROOT's two Fumilis: the program and Minuit2's, with the numbers ROOT 6.40.04 fits."""

from __future__ import annotations

import math
import platform
import sys
from dataclasses import replace

import numpy as np
import pytest

import pyminuit
from pyminuit import fumili_program
from pyminuit.minuit2 import fumili as engine
from pyminuit.minuit2.cost import (
    VALUE_ERROR,
    DataOptions,
    FitData,
    Predictor,
    chi2,
    chi2_products,
    forward,
    poisson,
    poisson_products,
)
from pyminuit.minuit2.migrad import _State
from pyminuit.minuit2.printing import MnPrint

INF = math.inf
#: Where ROOT 6.40.04's numbers were printed. Fumili stops on the size of its step, short of
#: the minimum, and its steps follow the last digits of the derivatives: with ``exp`` a unit in
#: the last place out, as another C library or an ``exp`` without fused arithmetic has it, 80
#: fits on ROOT's own machine ended as far apart as :data:`APART` says, and
#: one held at a limit, which never converges, with a distance to the minimum of any size.
ROOTS_MACHINE = sys.platform == "darwin" and platform.machine() == "arm64"
#: How far apart those fits were: least value, slope, values and errors.
APART = {"least": 1e-3, "slope": 2e-4, "values": 3e-3, "errors": 5e-4}
COUNTS = np.array([3.0, 9, 22, 48, 81, 97, 104, 78, 45, 27, 8, 2])
START = [90.0, 0.2, 1.1]
NONE = (-INF, INF)


def bell(x, p):
    return p[0] * np.exp(-0.5 * ((x - p[1]) * (x - p[1])) / (p[2] * p[2]))


def problem(like=False, **told):
    """The fit's function, and what Fumili asks of it."""
    edges = np.linspace(-3.0, 3.0, 13)
    data = FitData(x=0.5 * (edges[:-1] + edges[1:])[:, None], y=COUNTS, error=np.sqrt(COUNTS),
                   kind=VALUE_ERROR, options=DataOptions(**told))  # fmt: skip
    predict = Predictor(bell, data)
    cost, products = (poisson, poisson_products) if like else (chi2, chi2_products)
    return cost(data, predict), products(data, predict, forward(predict))


def scaled(errors, least, told):
    """The errors as the minimiser has them: a fit of Pearson's chi-square prints them by
    the root of it over the degrees of freedom."""
    free = len(COUNTS) - sum(error > 0 for error in errors)
    by = math.sqrt(least / free) if told.get("exp_errors") else 1.0
    return [error / by for error in errors]


# -- the program -------------------------------------------------------------------------------


def by_the_program(like=False, start=START, limits=None, fixed=None, **told):
    cost, products = problem(like, **told)
    share = 1.0 if like else 0.5

    def halved(at):
        gradient, hessian = products(np.array(at))
        return 0.5 * cost(at), share * np.array(gradient), share * np.array(hessian)

    return fumili_program.minimise(halved, start, limits=limits, fixed=fixed)


@pytest.mark.parametrize(
    ("like", "told", "limits", "fixed", "status", "least", "slope", "values", "errors"),
    [
        (False, {}, None, None, 0, 1.43629176, -4.63528e-07,
         (103.6461989, -0.003698685867, 1.008366487), (5.6371582, 0.044720216, 0.033484275)),
        (True, {}, None, None, 0, 0.73852824, -1.16715e-07,
         (103.6332219, -0.0009688369939, 1.011338537), (5.6386829, 0.044804642, 0.03372822)),
        (False, {"exp_errors": True}, None, None, 0, 1.49589255, -2.3572e-09,
         (103.6333209, -0.0009791538607, 1.011343568), (2.2973501, 0.018264309, 0.013725877)),
        (False, {}, (None, (0.1, 1.0), None), None, 0, 6.759698365, -6.7789e-07,
         (103.2602396, 0.1, 1.001785965), (5.6360618, 0.047743028, 0.03326554)),
        (False, {}, None, (True, False, False), 0, 1.86000683, -2.6341e-06,
         (100, -0.004399185282, 1.021291029), (0, 0.045896812, 0.027490538)),
        (True, {}, None, (True, False, False), 0, 0.9521072131, -2.8162e-07,
         (100, -0.0009627681522, 1.024646443), (0, 0.045989563, 0.028163172)),
        # Pearson's chi-square and its gradient do not agree, and the steps come to nothing
        (False, {"exp_errors": True}, None, (True, False, False), -2, 1.921632544, None,
         (100, -0.000872289963, 1.02623348), (0, 0.020178369, 0.012237176)),
        (True, {}, (None, (0.1, 1.0), (0.5, 1.001)), None, 0, 3.38534327, -1.21723e-05,
         (104.6732324, 0.1, 1.001), (4.5726714, 0.039392298, 0.032073575)),
    ],
)  # fmt: skip
def test_the_program_fits_what_tfumili_does(
    like, told, limits, fixed, status, least, slope, values, errors
):
    start = [100.0 if fixed else 90.0, 0.2, 0.9 if limits and limits[2] else 1.1]
    found = by_the_program(like, start, limits, fixed, **told)
    assert found.status == status
    if not ROOTS_MACHINE:
        assert 2 * found.fcn == pytest.approx(least, rel=APART["least"])
        assert found.values == pytest.approx(values, rel=APART["values"], abs=APART["values"])
        assert found.errors == pytest.approx(scaled(errors, least, told), rel=APART["errors"])
        assert slope is None or abs(found.slope) < APART["slope"]
        return
    assert 2 * found.fcn == pytest.approx(least, rel=1e-7)
    if slope is not None:
        assert found.slope == pytest.approx(slope, rel=1e-4)
    assert found.values == pytest.approx(values, rel=1e-6, abs=2e-8)
    assert found.errors == pytest.approx(scaled(errors, least, told), rel=1e-5)


def bowl(*at, heights=None):
    """Half a chi-square that is a quadratic, so that Fumili's Hessian is the whole of it."""
    place = np.array(at, dtype=float)
    matrix = np.diag(np.ones(len(at))) if heights is None else np.array(heights, dtype=float)

    def asked(values):
        away = np.array(values) - place
        return 0.5 * away @ matrix @ away, matrix @ away, matrix

    return asked


def test_a_start_outside_the_limits_is_brought_within_them() -> None:
    found = fumili_program.minimise(bowl(1.0, -2.0), [9.0, -9.0], limits=[(0, 5), (None, -1)])
    assert found.status == 0
    assert found.values == pytest.approx([1.0, -2.0])
    assert np.allclose(found.covariance, np.eye(2))


def test_a_minimum_past_a_limit_is_the_limit() -> None:
    for limit, end in (((0.0, 5.0), 5.0), ((7.0, 9.0), 7.0)):
        place = 8.0 if end == 5.0 else 6.0
        found = fumili_program.minimise(bowl(place, 1.0), [end, 0.0], limits=[limit, None])
        assert found.status == 0
        assert found.values == pytest.approx([end, 1.0])
        # it takes no part at its limit: no error and no covariance of its own
        assert found.covariance[0] == [0.0, 0.0]


def test_a_parameter_the_function_does_not_know_has_an_infinite_error() -> None:
    """Held, and the rest fitted; when it is let go it still cannot be told from them."""
    found = fumili_program.minimise(
        bowl(1.0, 1.0, heights=[[1.0, 1.0], [1.0, 1.0]]), [0.0, 0.0]
    )
    assert found.status == fumili_program.INFINITE_ERRORS
    assert sum(found.values) == pytest.approx(2.0)


def test_a_fit_that_goes_nowhere_fast_runs_out_of_iterations() -> None:
    def slide(values):
        return -values[0], [-1.0], [[1.0e-12]]

    found = fumili_program.minimise(slide, [0.0])
    assert found.status == fumili_program.TOO_MANY


def test_a_parameter_its_neighbour_drags_out_of_its_limits_is_held_there() -> None:
    """The slope alone would let it go inside; the step, with the other's, takes it out."""
    heights = [[1.0, 0.9], [0.9, 1.0]]
    found = fumili_program.minimise(
        bowl(-1.0, 3.0, heights=heights), [0.0, 0.0], limits=[(0.0, 5.0), (-5.0, 2.0)]
    )
    assert found.values[0] >= 0.0
    assert found.values[1] <= 2.0


# -- Minuit2's ---------------------------------------------------------------------------------


def by_minuit2(like=False, limits=(NONE,) * 3, fixed=(False,) * 3, start=START, **told):
    cost, products = problem(like, **told)
    made = pyminuit.Minuit(cost, start, fumili=products, tol=0.01, errordef=0.5 if like else 1.0)
    made.errors = [0.3 * abs(each) for each in start]
    made.limits, made.fixed = limits, fixed
    made.fumili(1345)
    return made


@pytest.mark.parametrize(
    ("like", "told", "limits", "calls", "least", "edm", "values", "errors"),
    [
        (False, {}, NONE, 4, 1.436291308, 7.47313e-09,
         (103.6481692, -0.003700961764, 1.008346795), (5.6372453, 0.044720041, 0.033484309)),
        (True, {}, NONE, 5, 0.7385281986, 1.77693e-08,
         (103.6328532, -0.0009765855516, 1.011348657), (5.6386631, 0.044805549, 0.033729232)),
        (False, {"exp_errors": True}, NONE, 14, 1.495878692, 8.62353e-08,
         (103.6319408, -0.0009765266462, 1.01135072), (2.2973179, 0.018264446, 0.013726004)),
        (False, {}, (-1.0, 1.0), 4, 1.436291306, 5.90929e-09,
         (103.6482637, -0.00370295341, 1.008345791), (5.6372499, 0.044705137, 0.033484318)),
        (True, {}, (-1.0, 1.0), 5, 0.7385282018, 2.13632e-08,
         (103.632792, -0.0009763146218, 1.011349192), (5.6386597, 0.04479049, 0.033729285)),
    ],
)  # fmt: skip
def test_minuit2s_fumili_takes_roots_steps(
    like, told, limits, calls, least, edm, values, errors
):
    made = by_minuit2(like, (NONE, limits, NONE), **told)
    assert made.valid
    assert made.nfcn == calls
    assert made.fval == pytest.approx(least, rel=1e-6)
    assert made.fmin.edm == pytest.approx(edm, rel=3e-2 if ROOTS_MACHINE else 6e-2)
    assert made.values == pytest.approx(values, rel=1e-6, abs=1e-6)
    near = 1e-6 if ROOTS_MACHINE else 5e-6  # what those fits' errors moved by
    assert made.errors == pytest.approx(scaled(errors, least, told), rel=near)


def test_a_minimum_at_a_limit_takes_every_call_and_is_not_valid_as_in_root() -> None:
    made = by_minuit2(True, (NONE, (0.1, 1.0), NONE))
    assert not made.valid
    assert made.nfcn == 1345
    assert made.fval == pytest.approx(3.261849955, rel=1e-7 if ROOTS_MACHINE else APART["least"])
    assert made.fmin.edm == pytest.approx(0.180838, rel=1e-4) or not ROOTS_MACHINE


def test_a_parameter_held_fixed_is_no_part_of_it() -> None:
    made = by_minuit2(fixed=(True, False, False), start=[100.0, 0.2, 1.1])
    assert made.nfcn == 4
    assert made.values == pytest.approx([100, -0.004319067904, 1.021319203], rel=1e-5)


def test_with_every_parameter_fixed_there_is_only_the_value() -> None:
    made = by_minuit2(fixed=(True,) * 3)
    assert made.valid
    assert made.fval == pytest.approx(problem()[0](START))


def test_fumili_needs_to_be_told_the_derivatives() -> None:
    with pytest.raises(TypeError, match="make the FCN with fumili="):
        pyminuit.Minuit(lambda p: p[0] ** 2, [1.0]).fumili()


def said(capsys, value, derivatives, start, tol=0.1, ncall=None, strategy=1):
    """One fit at Minuit2's warning level, and the lines it said."""
    made = pyminuit.Minuit(value, start, fumili=derivatives, tol=tol)
    made.strategy = strategy
    MnPrint.global_level = 1
    try:
        made.fumili(ncall)
    finally:
        MnPrint.global_level = 0
    return made, capsys.readouterr().out


def double_well(p):
    return (p[0] ** 2 - 1) ** 2 + p[1] ** 2


def wells_derivatives(p):
    return [4 * p[0] * (p[0] ** 2 - 1), 2 * p[1]], [[12 * p[0] ** 2 - 4, 0.0], [0.0, 2.0]]


def test_where_the_hessian_is_a_saddles_the_fit_cannot_begin(capsys) -> None:
    made, _ = said(capsys, double_well, wells_derivatives, [0.3, 0.0])
    assert not made.valid


def test_a_hessian_that_will_not_invert_gives_no_valid_minimum(capsys) -> None:
    made, lines = said(
        capsys, lambda p: p[0] ** 2 + p[1], lambda p: ([2 * p[0], 1], [[2, 0], [0, -1]]), [1.0, 1.0]
    )
    assert "inversion fails; return diagonal matrix" in lines
    assert not made.valid


@pytest.mark.parametrize("start", [[0.3, 2.0], [0.59, 3.0], [-0.7, 0.1], [3.0, 3.0]])
def test_a_function_with_two_wells_is_followed_down_into_one(capsys, start) -> None:
    """Between them the Hessian has no inverse, or a negative one that is made positive."""
    made, lines = said(capsys, double_well, wells_derivatives, start)
    assert made.valid
    assert [abs(made.values[0]), made.values[1]] == pytest.approx([1.0, 0.0], abs=2e-3)
    if start[0] == 0.3:
        assert "Matrix not pos.def, gdel = 3.80962  > 0" in lines
        assert "Matrix not pos.def., Edm < 0" in lines


def test_a_fit_out_of_calls_says_so_and_is_not_believed(capsys) -> None:
    made, lines = said(
        capsys, lambda p: abs(p[0]), lambda p: ([math.copysign(1.0, p[0])], [[1.0]]), [3.0]
    )
    assert "W FumiliBuilder Call limit exceeded 305 305" in lines
    assert "W FumiliBuilder FunctionMinimum is invalid" in lines
    assert not made.valid


def stood(**told) -> _State:
    given = {"x": [1.0, 1.0], "fval": 1.0, "grad": [1.0, 1.0], "g2": [1.0, 1.0],
             "gstep": [], "metric": [[-1.0, 0.0], [0.0, -1.0]], "dcovar": 0.0, "edm": 1.0,
             "nfcn": 1}  # fmt: skip
    return _State(**{**given, **told})


def test_an_edm_not_yet_small_enough_is_forgiven_where_the_machine_can_do_no_better() -> None:
    descent = engine._Descent(None, None, stood(fval=1.0e9), [])
    assert not descent._unfinished(1.0e-6, 1.0e-6)
    assert not descent._unfinished(1.0, 1.0e-6)  # a billion's last digits are worth more
    assert not descent._unfinished(5.0e3, 1.0e3)
    assert descent._unfinished(5.0e3, 1.0e2)


def test_a_matrix_nothing_makes_positive_ends_the_descent(monkeypatch) -> None:
    """``MnPosDef`` always does; were it not to, the state as it stands is what there is."""
    monkeypatch.setattr(engine, "_straightened", lambda state: state)
    uphill = engine._Descent(None, None, stood(), [])
    assert uphill.run(100, 1.0e-6) == (False, False)
    assert len(uphill.states) == 2

    class Level:
        """A function whose steps are all refused, so that the gradient stays."""

        calls = 1

        def __call__(self, x):
            return 0.0

    flat = engine._Descent(Level(), None, stood(grad=[0.0, 0.0]), [[1.0, 0.0], [0.0, 1.0]])
    flat.states.append(flat.states[0])
    monkeypatch.setattr(engine, "_edm", lambda gradient, metric: -1.0)
    assert flat.step() == (-1.0, True)


def test_a_hessian_that_only_makes_the_edm_worse_is_the_last(monkeypatch, capsys) -> None:
    edms = iter([1.0, 2.0])

    def worse(fcn, state, trafo, table, maxfcn):
        return replace(state, edm=next(edms), dcovar=0.0)

    monkeypatch.setattr(engine, "_hesse", worse)
    monkeypatch.setattr(engine, "_strategy", lambda level: {"recompute": -10.0})
    made, lines = said(capsys, double_well, wells_derivatives, [1.2, 1.0])
    assert "Stop iterations, no improvements after Hesse; current Edm 2 previous value 1" in lines
    assert made.fmin.edm == 2.0


def test_a_curvature_of_nothing_is_let_be_the_least_there_is() -> None:
    """A parameter the function does not depend on has no curvature, and no inverse of it."""
    found = engine._updated(None, [[0.0, 0.0], [0.0, 2.0]])
    assert found["hessian"][0][0] == engine.LEAST
    assert found["metric"][1][1] == pytest.approx(0.5)


def test_a_step_out_of_the_region_goes_straight_down_where_nothing_bends_up() -> None:
    state = stood(grad=[3.0, 4.0], hessian=[[-1.0, 0.0], [0.0, -1.0]])
    assert engine._dogleg(state, [30.0, 40.0], 5.0) == pytest.approx([-3.0, -4.0])
