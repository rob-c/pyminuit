"""Minuit2's own diagnostics: what the engine prints, and only at which level.

Every message here is one of ROOT 6.40's own - transcribed from the `.cxx` that
`DavidonErrorUpdator`, `MnPosDef` and `VariableMetricBuilder` print through
``MnPrint::Warn`` - because ROOT's own tests read them: ``CheckDiagsRAII`` expects
the seven a stalled fraction fit produces, and the relay in
:mod:`xrdroot.fit.minuit` turns each ``W`` line into the ``Warning in <Minuit2>:``
line those tests match on. The fits below are not the fraction fit; they are the
smallest functions that walk into the same states of a minimisation - a linear
function whose Hessian is zero everywhere, a saddle whose curvature is negative
along one axis - so a message can be asserted without a ROOT file in reach.
"""

from __future__ import annotations

import io
import math
from contextlib import redirect_stdout

import pytest

import pyminuit.minuit2 as m2
from pyminuit.minuit2 import migrad
from pyminuit.minuit2.migrad import (
    EPS2,
    _Counted,
    _davidon,
    _descend,
    _State,
    _stepped,
    _strategy,
    _Trafo,
)
from pyminuit.minuit2.printing import MnPrint


def run(function, start, werr=0.1, tolerance=0.1) -> list[str]:
    """One MIGRAD at the warning level, answering the ``W`` lines it printed."""
    parameters = m2.MnUserParameters()
    for index, value in enumerate(start):
        parameters.Add(f"p{index}", value, werr)
    MnPrint.global_level = 1
    held = io.StringIO()
    try:
        with redirect_stdout(held):
            m2.MnMigrad(function, parameters, 1, tolerance)()
    finally:
        MnPrint.global_level = 0
    return held.getvalue().splitlines()


def a_state(metric, edm=0.5, fval=1.0, grad=None, x=(0.0,)):
    """A ``MinimumState`` as the descent hands one around, for a kernel test."""
    grad = [1.0] * len(metric) if grad is None else grad
    return _State(list(x), fval, grad, [1.0] * len(metric), [0.1] * len(metric),
                  metric, 1.0, edm, 0)  # fmt: skip


def a_toolbox(start=0.0, werr=0.1):
    """A counted function over one parameter, with the tables a kernel call needs."""
    parameters = m2.MnUserParameters()
    parameters.Add("x", start, werr)
    return parameters


def test_nothing_is_printed_below_the_warning_level():
    """``MnPrint::GlobalLevel`` starts at zero, and a fit there says nothing at all."""
    lines = []
    parameters = m2.MnUserParameters()
    parameters.Add("x", 2.0, 0.1)
    held = io.StringIO()
    with redirect_stdout(held):
        m2.MnMigrad(lambda values: values[0] + 1.0, parameters, 1, 0.1)()
    assert held.getvalue() == ""
    assert MnPrint.global_level == 0
    assert lines == []


def test_a_descent_that_finds_no_valley_says_what_minuit2_says():
    """A linear function's Hessian is zero everywhere, so every update is a warning.

    The messages are ROOT 6.40's own words for these states of a minimisation -
    transcribed from ``DavidonErrorUpdator.cxx`` and ``VariableMetricBuilder.cxx`` -
    and the numbers are this fit's, deterministic from the start it is given.
    """
    lines = run(lambda values: values[0] + 1.0, [2.0])
    assert lines == [
        "W DavidonErrorUpdator delgam < 0 : first derivatives increasing along search line"
        " (details in info log)",
        "W VariableMetricBuilder Matrix not pos.def, gdel = 2.2518e+18 > 0",
        "W VariableMetricBuilder gdel = -1",
        "W DavidonErrorUpdator delgam < 0 : first derivatives increasing along search line"
        " (details in info log)",
        "W VariableMetricBuilder Matrix not pos.def, gdel = 3.51366e+30 > 0",
        "W VariableMetricBuilder gdel = -1",
        "W VariableMetricBuilder No improvement in line search",
        "W VariableMetricBuilder Iterations finish without convergence; Edm 1.28674e+18"
        " Requested 0.0002",
    ]


def test_a_saddle_reports_its_diagonals_and_runs_out_of_calls():
    """``f = x*y`` has no minimum, and Minuit2 says so until its calls run out.

    The whole of the covariance goes non-positive on the way, which is the state
    the fraction fit's ``CheckDiagsRAII`` expects two messages about: each diagonal
    element below zero is named, and the lift that mends them is reported.
    """
    lines = run(lambda values: values[0] * values[1], [2.0, 2.0])
    diagonals = [each for each in lines if "non-positive diagonal" in each]
    assert len(diagonals) >= 2
    assert any("[ 0 ]" in each for each in diagonals)
    assert any("[ 1 ]" in each for each in diagonals)
    assert any(each.startswith("W MnPosDef Added to diagonal of Error matrix a value")
               for each in lines)
    assert "W VariableMetricBuilder Call limit exceeded" in lines


def test_an_edm_that_is_not_a_number_stops_the_iterations():
    """A function that is undefined where the search lands stops with its warning.

    The gradient of an undefined region is not a number, and the EDM built from it
    is neither small nor large - so Minuit2 stops rather than rank it, keeping the
    state it had. This is the kernel call the descent makes for one accepted step.
    """
    parameters = a_toolbox()
    trafo = _Trafo(parameters)
    counted = _Counted(lambda values: float("nan"), trafo)
    state = a_state([[2.0]])
    MnPrint.global_level = 1
    held = io.StringIO()
    with redirect_stdout(held):
        made, edm, immediate = _stepped(counted, trafo, _strategy(1), False, state,
                                        (0.5, 1.5), [-1.0])  # fmt: skip
    MnPrint.global_level = 0
    assert held.getvalue().splitlines() == ["W VariableMetricBuilder Edm is NaN; stop iterations"]
    assert made is None and immediate and math.isnan(edm)


def test_a_not_positive_definite_metric_is_mended_before_the_update():
    """A negative metric is mended before the descent's next step is taken.

    One kernel step of a descent whose metric has slipped negative - the state the
    fraction fit's own sequence reaches, and the two messages its ``CheckDiagsRAII``
    expects of ``MnPosDef``. The mend answers a matrix whose diagonal is one, and
    the step proceeds from it.
    """
    parameters = a_toolbox()
    trafo = _Trafo(parameters)
    counted = _Counted(lambda values: values[0] ** 2, trafo)
    state = a_state([[-1.0]], fval=0.0)
    MnPrint.global_level = 1
    held = io.StringIO()
    with redirect_stdout(held):
        made, _edm, immediate = _stepped(counted, trafo, _strategy(1), False, state,
                                        (0.5, 0.25), [-1.0])  # fmt: skip
    MnPrint.global_level = 0
    assert held.getvalue().splitlines() == [
        "W VariableMetricBuilder Matrix not pos.def., try to make pos.def.",
    ]
    assert made is not None and not immediate
    assert made.metric[0][0] == pytest.approx(0.25)


def test_a_matrix_the_fix_cannot_mend_stops_the_iterations(monkeypatch):
    """The library's own last resort: a metric that stays negative after the mend.

    ``MnPosDef``'s lift mends every matrix the descent has been seen to build, so
    the state this branch answers is reached by handing it one directly - the C++
    keeps the branch for exactly this shape, and its comment says the same.
    """
    monkeypatch.setattr(migrad, "_pos_def", lambda metric, dcovar: (metric, dcovar, False))
    parameters = a_toolbox()
    trafo = _Trafo(parameters)
    counted = _Counted(lambda values: values[0] ** 2, trafo)
    state = a_state([[-1.0]], fval=0.0)
    MnPrint.global_level = 1
    held = io.StringIO()
    with redirect_stdout(held):
        made, edm, immediate = _stepped(counted, trafo, _strategy(1), False, state,
                                        (0.5, 0.25), [-1.0])  # fmt: skip
    MnPrint.global_level = 0
    assert held.getvalue().splitlines() == [
        "W VariableMetricBuilder Matrix not pos.def., try to make pos.def.",
        "W VariableMetricBuilder Matrix still not pos.def.; stop iterations",
    ]
    assert made is not None and made.metric == [[-1.0]] and immediate
    assert edm == pytest.approx(-0.5)


def test_a_zero_delgam_and_a_negative_gvg_return_the_metric_unchanged():
    """The two states in which the Davidon update answers the matrix it was given.

    A step that changed no gradient says the distance to the minimum cannot be
    estimated, and a gradient whose projection onto the metric is negative - only
    possible once the metric itself has slipped - says the same. Both are the
    library's own words, and neither changes the covariance.
    """
    MnPrint.global_level = 1
    held = io.StringIO()
    with redirect_stdout(held):
        unchanged = _davidon([[2.0]], 1.0, [0.0], [0.0])
        negative = _davidon([[1.0, 2.0], [2.0, 1.0]], 1.0, [1.0, 0.0], [1.0, -1.0])
    MnPrint.global_level = 0
    assert held.getvalue().splitlines() == [
        "W DavidonErrorUpdator delgam = 0 : cannot update - return same matrix"
        " (details in info log)",
        "W DavidonErrorUpdator gvg <= 0 : cannot update - return same matrix",
    ]
    assert unchanged == ([[2.0]], 1.0)
    assert negative == ([[1.0, 2.0], [2.0, 1.0]], 1.0)


def test_machine_accuracy_is_its_own_verdict():
    """An EDM a stalled fit cannot shrink reads as machine accuracy, not failure.

    The library stops a descent whose steps move the function less than the last
    bit of its own value, and says so differently from the verdict that failed:
    a stalled EDM below that floor is reported as limited by the machine, and the
    minimum it answers is a valid one. This is the kernel call the outer loop makes,
    with a seed whose gradient is zero so the descent stops where it stood.
    """
    parameters = a_toolbox(start=0.5)
    trafo = _Trafo(parameters)
    counted = _Counted(lambda values: 1.0 / 0.0, trafo)  # never called: it stops first
    seed = a_state([[1.0]], edm=2.56, fval=1e12, grad=[0.0], x=(0.5,))
    MnPrint.global_level = 1
    held = io.StringIO()
    with redirect_stdout(held):
        _states, limited, above, stalled = _descend(counted, trafo, _strategy(1), False,
                                                    seed, 500, 2e-4)  # fmt: skip
    MnPrint.global_level = 0
    assert held.getvalue().splitlines() == [
        "W VariableMetricBuilder Edm is limited by Machine accuracy - return current minimum",
    ]
    assert not limited and not above and stalled
    assert abs(EPS2 * 1e12) > 2.56  # the verdict this branch turns on


def test_a_negative_seed_edm_is_an_error_at_every_print_level():
    """An EDM below zero makes Minuit2 refuse the seed matrix, and it says so as an error.

    ROOT prints this one even at print level -1, so unlike the warnings it must not
    wait for ``MnPrint.global_level`` to be raised.
    """
    parameters = a_toolbox()
    trafo = _Trafo(parameters)
    counted = _Counted(lambda values: values[0] ** 2, trafo)
    seed = a_state([[1.0]], edm=-1.0, fval=0.0)
    assert MnPrint.global_level == 0
    held = io.StringIO()
    with redirect_stdout(held):
        made = migrad._minimum(counted, trafo, _strategy(1), False, seed, 500, 0.1)
    assert held.getvalue().splitlines() == [
        "E VariableMetricBuilder Initial matrix not pos.def.",
    ]
    assert not made.valid and made.edm == -1.0
