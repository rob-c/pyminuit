"""Minuit2's Fumili, ported source for source from ROOT 6.40.

A chi-square or a likelihood is a sum over points, and its second derivatives are all but
products of the first derivatives of what is summed. Fumili takes them so: no metric is
built up step by step as MIGRAD builds one, the whole Hessian is known at every point, and
the step to the minimum is Newton's. What may be wrong is how far to believe it, which a
trust region says - ``FumiliBuilder``'s default method, with ``FumiliMinimizer``'s seed,
``FumiliGradientCalculator`` and ``FumiliErrorUpdator``.

The function minimised has to say its gradient and that Hessian itself: an FCN made with
``fumili=`` a callable of the parameters that answers with both.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .migrad import (
    EPS2,
    _abs_triangle,
    _Counted,
    _diagonal_of,
    _dot,
    _dspmv,
    _edm,
    _hesse,
    _inverse,
    _Result,
    _State,
    _straightened,
    _strategy,
    _symmetrised,
    _Trafo,
)
from .printing import warn

__all__ = ["fumili"]

#: ``FumiliMinimizer``'s "arbitrary large initial edm".
FAR = 1.0e10
#: What ``FumiliBuilder`` makes of the EDM it is asked for.
GOAL = 0.0001
#: The smallest a Hessian's diagonal is let be: eight times the least normal number.
LEAST = 8 * 2.2250738585072014e-308
#: The trust region: how much wider and narrower it gets, the least ratio of the real gain
#: to the expected one that a step is accepted for, and the ratios that widen and narrow it.
WIDER, NARROWER, ACCEPTED = 3.0, 0.5, 0.1
GOOD, POOR = 0.75, 0.25

_Matrix = list[list[float]]


def _measured(fcn: _Counted, trafo: _Trafo, x: list[float]) -> tuple[list[float], _Matrix]:
    """``FumiliGradientCalculator``: the FCN's gradient and Hessian, in internal coordinates."""
    slopes, curves = fcn._fcn.Fumili(trafo.external(x))
    at = [trafo.ext_of_int(i) for i in range(len(x))]
    scale = [trafo.dint2ext(i, each) for i, each in enumerate(x)]
    gradient = [float(slopes[each]) * by for each, by in zip(at, scale, strict=True)]
    return gradient, [[scale[i] * scale[j] * float(curves[at[i]][at[j]])
                       for j in range(len(x))] for i in range(len(x))]  # fmt: skip


def _updated(previous: _State | None, hessian: _Matrix) -> dict[str, Any]:
    """``FumiliErrorUpdator::Update``: the Hessian inverted, and how far that moved the error.

    A matrix that cannot be turned is ``MnInvertFailed``: its diagonal's inverses are kept in
    place, beside whatever the rest of it was.
    """
    made = [list(row) for row in hessian]
    for j in range(len(made)):
        if abs(made[j][j]) < LEAST:
            made[j][j] = LEAST
    inverse = _inverse(made)
    if inverse is None:
        warn("FumiliErrorUpdator", "inversion fails; return diagonal matrix")
        for j in range(len(made)):
            made[j][j] = 1.0 / made[j][j]
        return {"metric": made, "dcovar": 1.0, "hessian": None, "pos_def": False,
                "invert_failed": True}  # fmt: skip
    metric = _symmetrised(inverse)
    return {"metric": metric, "dcovar": _moved(previous, metric), "hessian": made,
            "pos_def": True, "invert_failed": False}  # fmt: skip


def _moved(previous: _State | None, metric: _Matrix) -> float:
    """``Dcovar``: the share of the error that is new, halved with the last; less than nothing
    where there is no last one to say."""
    if previous is None or not previous.valid:
        return -1.0
    change = [[one - other for one, other in zip(row, was, strict=True)]
              for row, was in zip(metric, previous.metric, strict=True)]  # fmt: skip
    return 0.5 * (previous.dcovar + _abs_triangle(change) / _abs_triangle(metric))


def _curved(state: _State) -> _Matrix:
    """``MinimumError::Hessian``: the one stored, or the error's inverse once and for all."""
    if state.hessian is None:
        inverse = _inverse(state.metric)
        if inverse is None:
            warn("MinimumError::Invert", "Inversion fails; return diagonal matrix")
            inverse = _diagonal_of([1.0 / row[i] for i, row in enumerate(state.metric)])
        state.hessian = inverse
    return state.hessian


def _similarity(vec: list[float], matrix: _Matrix) -> float:
    """``similarity``: ``v' M v``."""
    return _dot(vec, _dspmv(matrix, 1.0, vec))


def _crossing(a: float, b: float, c: float) -> float:
    """How far along the second leg of the dogleg the region's edge is crossed."""
    root = math.sqrt(b * b - 4.0 * a * c)
    ahead = (-b + root) / (2.0 * a)
    return ahead if 0.0 <= ahead <= 1.0 else (-b - root) / (2.0 * a)


def _dogleg(state: _State, newton: list[float], delta: float) -> list[float]:
    """The step of length ``delta`` in place of Newton's longer one: down the gradient to the
    Cauchy point, and from there towards Newton's as far as the region reaches."""
    squared = _dot(state.grad, state.grad)
    length = math.sqrt(squared)
    bend = _similarity(state.grad, _curved(state))
    if bend <= 0.0:
        return [-(delta / length) * each for each in state.grad]
    tau = min((squared * length) / (bend * delta), 1.0)
    cauchy = [-tau * (delta / length) * each for each in state.grad]
    leg = [one - other for one, other in zip(newton, cauchy, strict=True)]
    t = _crossing(_dot(leg, leg), 2.0 * _dot(cauchy, leg), delta * delta * (tau * tau - 1.0))
    return [at + t * each for at, each in zip(cauchy, leg, strict=True)]


def _resized(delta: float, ratio: float, length: float) -> float:
    """The region after a step: narrower when it promised too much, wider when a step that
    reached its edge kept its promise."""
    if ratio < POOR:
        return NARROWER * delta
    if ratio > GOOD and length == delta:
        return min(WIDER * delta, 100.0 * length)
    return delta


def _tried(fcn: _Counted, state: _State, newton: list[float], gdel: float, delta: float
           ) -> tuple[list[float], float, float, bool]:  # fmt: skip
    """One step inside the region: where it lands, the value there, the region after it and
    whether the gain is enough of what was expected to keep the point."""
    length = math.sqrt(_dot(newton, newton))
    step = newton
    if length > delta:
        step, length = _dogleg(state, newton, delta), delta
        gdel = _dot(step, state.grad)
    x = [at + move for at, move in zip(state.x, step, strict=True)]
    fval = fcn(x)
    expected = gdel + 0.5 * _similarity(step, _curved(state))
    ratio = (fval - state.fval) / expected if expected else math.nan
    return x, fval, _resized(delta, ratio, length), ratio > ACCEPTED


def _aimed(state: _State) -> tuple[_State, list[float], float]:
    """Newton's step and its slope, the error made positive definite where it points uphill."""
    step = _dspmv(state.metric, -1.0, state.grad)
    gdel = _dot(step, state.grad)
    if gdel > 0.0:
        warn("FumiliBuilder", "Matrix not pos.def, gdel =", gdel, " > 0")
        state = _straightened(state)
        step = _dspmv(state.metric, -1.0, state.grad)
        gdel = _dot(step, state.grad)
        warn("FumiliBuilder", "After correction, gdel =", gdel)
    return state, step, gdel


class _Descent:
    """``FumiliBuilder::Minimum``, the inner loop: steps until the EDM is what was asked."""

    def __init__(self, fcn: _Counted, trafo: _Trafo, seed: _State, hessian: _Matrix) -> None:
        self._fcn, self._trafo, self.states = fcn, trafo, [seed]
        #: The Hessian last measured, which a point that was refused goes on with.
        self._hessian = hessian
        self._delta = 0.0

    def step(self) -> tuple[float, bool]:
        """One step taken or refused; the EDM scaled by how unsure the error is, and whether
        nothing can be made of the point any more."""
        state, newton, gdel = _aimed(self.states[-1])
        if gdel > 0.0:
            self.states.append(state)
            return state.edm, True
        x, fval, self._delta, kept = _tried(self._fcn, state, newton, gdel, self._delta)
        if not kept:
            x, fval = list(state.x), state.fval
        gradient, g2 = state.grad, state.g2
        if kept or len(self.states) == 1:
            gradient, self._hessian = _measured(self._fcn, self._trafo, x)
            g2 = [self._hessian[i][i] for i in range(len(x))]
        error = _updated(state, self._hessian)
        edm = _edm(gradient, state.metric)
        if edm < 0.0:
            warn("FumiliBuilder", "Matrix not pos.def., Edm < 0")
            state = _straightened(state)
            edm = _edm(gradient, state.metric)
            if edm < 0.0:
                self.states.append(state)
                return edm, True
        self.states.append(_State(x, fval, gradient, g2, [], edm=edm, nfcn=self._fcn.calls,
                                  analytical=True, **error))  # fmt: skip
        return edm * (1.0 + 3.0 * error["dcovar"]), False

    def run(self, maxfcn: int, edmval: float) -> tuple[bool, bool]:
        """The loop, and the two ways it can have failed: out of calls, or still too far."""
        start = self.states[-1].x
        self._delta = 0.3 * max(1.0, math.sqrt(_dot(start, start)))
        edm, stopped = self.step()
        while not stopped and edm > edmval and self._fcn.calls < maxfcn:
            edm, stopped = self.step()
        if stopped:
            return False, False
        if self._fcn.calls >= maxfcn:
            warn("FumiliBuilder", "Call limit exceeded", self._fcn.calls, maxfcn)
            return True, False
        return False, self._unfinished(edm, edmval)

    def _unfinished(self, edm: float, edmval: float) -> bool:
        """Whether the EDM is above all that is forgiven: the machine's accuracy, or ten times
        what was asked."""
        if not edm > edmval:
            return False
        if edm < abs(EPS2 * self.states[-1].fval):
            warn("FumiliBuilder", "Machine accuracy limits further improvement")
            return False
        if edm < 10.0 * edmval:
            return False
        warn("FumiliBuilder", "No convergence; Edm", edm, "is above tolerance", 10.0 * edmval)
        return True


def _concluded(states: list[_State], limited: bool = False, above: bool = False) -> _Result:
    """``FunctionMinimum`` of the states kept, and of the verdict on the last."""
    last = states[-1]
    above = above or math.isnan(last.edm)
    limited = limited or last.reached_limit
    return _Result(last, last.valid and not above and not limited, above, limited, last.nfcn,
                   last.fval, last.edm, max(0, len(states) - 1))  # fmt: skip


def _minimum(fcn: _Counted, trafo: _Trafo, descent: _Descent, strategy: int, maxfcn: int,
             edmval: float) -> _Result:  # fmt: skip
    """``FumiliBuilder::Minimum``, the outer loop: descend, verify the error with a Hessian
    that is measured where it is still moving, and once more while that says it is needed."""
    table = _strategy(strategy)
    states, limit = descent.states, int(0.5 * maxfcn)
    before, passes = 1.0, 0
    while True:
        limited, above = descent.run(limit, edmval)
        if passes > 0 and not _concluded(states, limited, above).valid:
            warn("FumiliBuilder", "FunctionMinimum is invalid")
            return _concluded(states, limited, above)
        if states[-1].dcovar > table["recompute"]:
            states.append(_hesse(fcn, states[-1], trafo, table, maxfcn))
        edm = states[-1].edm
        if passes > 0 and edm >= before:
            warn("FumiliBuilder", "Stop iterations, no improvements after Hesse; current Edm",
                 edm, "previous value", before)  # fmt: skip
            break
        if not edm > edmval:
            break
        before, limit, passes = edm, maxfcn, passes + 1
    return _concluded(states)


def _seed(fcn: _Counted, trafo: _Trafo) -> tuple[_State, _Matrix]:
    """``FumiliMinimizer``'s seed: the function, its gradient and its Hessian at the start."""
    x = trafo.initial()
    fval = fcn(x)
    gradient, hessian = _measured(fcn, trafo, x)
    curvature = [hessian[i][i] for i in range(len(x))]
    return _State(x, fval, gradient, curvature, [], edm=FAR, nfcn=1, analytical=True,
                  **_updated(None, hessian)), hessian  # fmt: skip


def fumili(fcn: Callable[..., Any], parameters: Any, strategy: int, tolerance: float,
           maxfcn: int = 0) -> _Result:  # fmt: skip
    """``FumiliMinimizer::Minimize``: the whole chain, from the parameters as given.

    ``tolerance``, ``strategy`` and ``maxfcn`` are :func:`.migrad.migrad`'s; the EDM aimed
    for is twenty times as small as MIGRAD's, and half the calls are its first pass's.
    """
    trafo = _Trafo(parameters)
    counted = _Counted(fcn, trafo)
    n = len(trafo)
    if n == 0:
        warn("FumiliBuilder", "No variable parameters are defined! - Return current function "
             "value ")  # fmt: skip
        stood = _State([], counted([]), [], [], [], [], 1.0, 0.0, counted.calls)
        return replace(_concluded([stood]), valid=True)
    seed, hessian = _seed(counted, trafo)
    if _edm(seed.grad, seed.metric) < 0.0:
        return _concluded([replace(seed, edm=seed.fval)])  # so FunctionMinimum has it
    limit = int(maxfcn) or 200 + 100 * n + 5 * n * n
    goal = max(float(tolerance) * counted.up(), EPS2) * GOAL
    descent = _Descent(counted, trafo, seed, hessian)
    return _minimum(counted, trafo, descent, int(strategy), limit, goal)
