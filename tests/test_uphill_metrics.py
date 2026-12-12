"""Descents whose metric turned uphill or whose derivative jumped, against ROOT 6.40.04."""

from __future__ import annotations

import math

import pytest

import pyminuit.minuit2 as m2
from pyminuit import Minuit
from pyminuit.minuit2 import migrad
from pyminuit.minuit2.migrad import _Counted, _refined_cycle, _State, _strategy, _Trafo

#: Four bins of an efficiency, a histogram of ROOT's ``TestBinomial.C``: where each lies, its
#: content and its error.
PLACES = (13.0, 23.0, 35.0, 37.0)
CONTENTS = tuple(map(float.fromhex, (
    "0x1.0p-4", "0x1.5555555555555p-2", "0x1.5555555555555p-2", "0x1.5555555555555p-1",
)))  # fmt: skip
ERRORS = tuple(map(float.fromhex, (
    "0x1.efbdeb14f4edap-5", "0x1.8a2345cc04426p-3", "0x1.16b28f55d72d4p-2",
    "0x1.16b28f55d72d5p-2",
)))  # fmt: skip


def turn_on(x: float, height: float, middle: float, width: float) -> float:
    power = (middle - x) / width
    return height / (1.0 + math.exp(power)) if power < 700 else 0.0


def chi2(p) -> float:
    total = 0.0
    for x, y, e in zip(PLACES, CONTENTS, ERRORS, strict=True):
        total += ((y - turn_on(x, *p)) / e) ** 2
    return total


def test_a_descent_stopped_uphill_has_the_errors_of_the_metric_that_was_mended() -> None:
    whole = (-math.inf, math.inf)
    minuit = Minuit(chi2, [0.5, 15.0, 2.0], name=("height", "middle", "width"))
    minuit.errors, minuit.limits = [0.1, 1.0, 0.2], [(0.0, 1.0), whole, whole]
    minuit.tol, minuit.strategy = 0.01, 1
    minuit.migrad()
    assert not minuit.valid
    assert minuit.fmin.nfcn == 83
    assert minuit.values == pytest.approx([0.41816, 18.3049, 3.06774], rel=1e-4)
    assert minuit.errors == pytest.approx([0.669497, 3.25491, 40.715], rel=1e-3)
    assert minuit.fmin.edm == pytest.approx(0.106873, rel=1e-3)


@pytest.mark.parametrize(("cycles", "calls"), [(1, 2), (2, 4), (3, 6)])
def test_a_derivative_that_was_far_off_is_measured_in_every_cycle(cycles, calls) -> None:
    parameters = m2.MnUserParameters()
    parameters.Add("x", 0.05, 0.01)
    counted = _Counted(lambda p: math.sin(40.0 * p[0]), _Trafo(parameters))
    grd, g2, gst = [-8.7e32], [1.9e34], [0.5]
    _refined_cycle(counted, [0.05], 0, 1e6 * g2[0], grd, g2, gst, cycles)
    assert counted.calls == calls
    assert abs(grd[0]) < 41.0


def test_a_step_no_mending_turns_downhill_ends_the_descent_where_it_is(monkeypatch) -> None:
    monkeypatch.setattr(migrad, "_pos_def", lambda metric, dcovar: (metric, dcovar, False))
    parameters = m2.MnUserParameters()
    parameters.Add("x", 1.0, 0.1)
    trafo = _Trafo(parameters)
    counted = _Counted(lambda p: p[0] ** 2, trafo)
    state = _State([1.0], 1.0, [2.0], [2.0], [0.1], [[-0.5]], 0.0, 0.25, 7)
    states = [state]
    outcome, kept, edm = migrad._advanced(counted, trafo, _strategy(1), False, states, state)
    assert (outcome, edm, counted.calls) == ("valid", None, 0)
    assert states == [state, kept]
    assert kept.edm == 0.25


def test_a_derivative_that_gets_worse_is_given_up_on_from_the_third_cycle() -> None:
    parameters = m2.MnUserParameters()
    parameters.Add("x", 0.0, 0.01)
    slopes = iter([1.0, 1.0, 1.1, 1.1, 9.0, 9.0])
    counted = _Counted(lambda p: p[0] * next(slopes), _Trafo(parameters))
    grd, g2, gst = [2.0], [1.0], [0.5]
    _refined_cycle(counted, [0.0], 0, 1e6, grd, g2, gst, 4)
    assert counted.calls == 6
    assert grd[0] == pytest.approx(1.1)
    assert gst[0] == pytest.approx(0.02)
