"""Minuit2's SIMPLEX, ported source for source from ROOT 6.40.

``SimplexSeedGenerator``, ``SimplexParameters`` and ``SimplexBuilder`` together: Nelder and
Mead's method as Minuit2 runs it, in the internal coordinates of
``MnUserTransformation`` and with every function call counted as ``MnFcn`` counts them.
A generic Nelder-Mead reaches a minimum too, but not ROOT's: the first simplex here is
ten initial-gradient steps wide, the expansion is the parabola through the reflected and
the stretched points (``rho``, clamped to ``[4, 8]``), the stop is the spread of the
corners' *function values* against ``tolerance * up``, and the errors a caller reads are
the corners' spread scaled by ``sqrt(up / edm)``. A fit that pins ROOT's SIMPLEX - its
values to eight digits, its call count, its status 5 for a minimum with no covariance -
measures every one of those choices.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fma import fmuladd
from .migrad import EPS2, _Counted, _initial_gradient, _Trafo
from .printing import warn

__all__ = ["SimplexResult", "simplex"]

#: ``SimplexBuilder``'s reflection, contraction and expansion coefficients.
ALPHA, BETA, GAMMA = 1.0, 0.5, 2.0
#: The bounds the expansion's parabola may put its point between.
RHOMIN, RHOMAX = 4.0, 8.0
#: ``rho1`` and ``rho2`` - the latter as David Sachs (FNAL) corrected it.
RHO1, RHO2 = 1.0 + ALPHA, 1.0 + ALPHA * GAMMA

#: The function in internal coordinates, as the builder's steps call it.
_Function = Callable[[list[float]], float]
#: A corner of the simplex: the function there, and the internal point.
_Corner = tuple[float, list[float]]


@dataclass
class SimplexResult:
    """What ``SimplexBuilder::Minimum`` answers, in internal coordinates.

    ``dirin`` is the corners' spread already scaled to one standard deviation, which is
    what ``MnUserParameterState`` reads as each parameter's error when the state carries
    no covariance - and a simplex state never carries one.
    """

    x: list[float]
    fval: float
    dirin: list[float]
    edm: float
    calls: int
    iterations: int
    above_max_edm: bool = False
    reached_limit: bool = False

    @property
    def valid(self) -> bool:
        """``FunctionMinimum::IsValid()``: a state with parameters and no covariance is
        valid unless the builder stopped above its EDM or past its calls."""
        return not (self.above_max_edm or self.reached_limit)


class _Simplex:
    """``SimplexParameters``: the corners, with the highest and the lowest picked out."""

    def __init__(self, corners: list[_Corner], jh: int, jl: int) -> None:
        self.corners, self.jh, self.jl = corners, jh, jl

    def value(self, at: int) -> float:
        return self.corners[at][0]

    def point(self, at: int) -> list[float]:
        return self.corners[at][1]

    def update(self, y: float, p: list[float]) -> None:
        """``Update``: the highest corner replaced, and the two ends found again.

        The lowest is only ever the new point or the old lowest, so it is compared once;
        the highest is searched for afresh, the first of equals winning, as the loop in
        the C++ finds it.
        """
        self.corners[self.jh] = (y, p)
        if y < self.corners[self.jl][0]:
            self.jl = self.jh
        jh = 0
        for i in range(1, len(self.corners)):
            if self.corners[i][0] > self.corners[jh][0]:
                jh = i
        self.jh = jh

    def edm(self) -> float:
        """``Edm()``: the spread of the function between the highest and lowest corners."""
        return self.corners[self.jh][0] - self.corners[self.jl][0]

    def dirin(self) -> list[float]:
        """``Dirin()``: each coordinate's spread over the corners."""
        made = []
        for i in range(len(self.corners) - 1):
            coordinate = [point[i] for _, point in self.corners]
            made.append(max(coordinate) - min(coordinate))
        return made


def _combination(a: float, u: list[float], b: float, v: list[float]) -> list[float]:
    """``a * u + b * v`` as Minuit2's expression templates evaluate it.

    The ``LAVector`` built from such a sum copies the second term and scales it, then adds
    the first with ``Mndaxpy`` - ``y += a * x``, which the compiled library fuses into one
    rounding. ``Mndaxpy`` returns at once for a zero ``a``, but no ``a`` here is zero: the
    coefficients are SIMPLEX's constants, and ``rho`` is at least four where it is one.
    """
    return [fmuladd(a, x, b * y) for x, y in zip(u, v, strict=True)]


def _centroid(simplex: _Simplex, n: int) -> list[float]:
    """``pbar``: the mean of every corner but the highest, accumulated by ``Mndaxpy``."""
    wg = 1.0 / float(n)
    pbar = [0.0] * n
    for i, (_, point) in enumerate(simplex.corners):
        if i != simplex.jh:
            pbar = [fmuladd(wg, x, y) for x, y in zip(point, pbar, strict=True)]
    return pbar


def _first(fcn: _Function, x: list[float], fval: float, step: list[float]) -> _Simplex:
    """The first simplex: the seed, and one corner a step along each axis.

    The step is ten initial-gradient steps, floored where it would vanish against the
    parameter; ``x`` is stepped out and back *in place*, so a step that does not come
    back exactly moves the point the next corner is built from, as it does in the C++.
    """
    corners: list[_Corner] = [(fval, list(x))]
    jl = jh = 0
    amin = aming = fval
    for i in range(len(x)):
        dmin = 8.0 * EPS2 * (abs(x[i]) + EPS2)
        if step[i] < dmin:
            step[i] = dmin
        x[i] += step[i]
        tmp = fcn(x)
        if tmp < amin:
            amin, jl = tmp, i + 1
        if tmp > aming:
            aming, jh = tmp, i + 1
        corners.append((tmp, list(x)))
        x[i] -= step[i]
    return _Simplex(corners, jh, jl)


def _contracted(fcn: _Function, simplex: _Simplex, pbar: list[float], jh: int,
                star: _Corner) -> bool:  # fmt: skip
    """The reflection did not beat the lowest corner: keep it if it beat the highest, and
    contract towards the centroid - ``False`` where even that rises, which ends the search."""
    ystar, pstar = star
    if ystar < simplex.value(jh):
        simplex.update(ystar, pstar)
        if jh != simplex.jh:
            return True
    pstst = _combination(BETA, simplex.point(jh), 1.0 - BETA, pbar)
    ystst = fcn(pstst)
    if ystst > simplex.value(jh):
        return False
    simplex.update(ystst, pstst)
    return True


def _divided(numerator: float, denominator: float) -> float:
    """``numerator / denominator`` as IEEE arithmetic gives it, which the C++ relies on.

    A flat stretch of the function makes the parabola's two heights equal, and the ratio
    is then a NaN or an infinity, which every comparison after it handles; Python raises
    on a division by zero instead, so the quotient is taken as a C ``double``'s would be.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.divide(np.float64(numerator), np.float64(denominator)))


def _rho(ystar: float, ystst: float, fh: float) -> float:
    """Where the parabola through the reflected and stretched points has its foot.

    ``rho2 * y1 - rho1 * y2`` is one fused multiply-subtract in the compiled library,
    the first product the one fused, as the code generator contracts that shape.
    """
    y1 = (ystar - fh) * RHO2
    y2 = (ystst - fh) * RHO1
    return _divided(0.5 * fmuladd(RHO2, y1, -(RHO1 * y2)), y1 - y2)


def _expanded(fcn: _Function, simplex: _Simplex, pbar: list[float], ends: tuple[int, int],
              star: _Corner) -> None:  # fmt: skip
    """The reflection beat the lowest corner: stretch it, and take the best of the
    reflected, the stretched and the parabola's points.

    The C++ ends with a contraction for a reflection above the highest corner, but that
    branch is only reached with a reflection at or below the lowest, so it never runs.
    """
    jh, jl = ends
    ystar, pstar = star
    pstst = _combination(GAMMA, pstar, 1.0 - GAMMA, pbar)
    ystst = fcn(pstst)
    rho = _rho(ystar, ystst, simplex.value(jh))
    fl = simplex.value(jl)
    if rho < RHOMIN:
        simplex.update(*((ystst, pstst) if ystst < fl else star))
        return
    rho = min(rho, RHOMAX)
    prho = _combination(rho, pbar, 1.0 - rho, simplex.point(jh))
    yrho = fcn(prho)
    if yrho < fl and yrho < ystst:
        simplex.update(yrho, prho)
    elif ystst < fl:
        simplex.update(ystst, pstst)
    elif yrho > fl:
        simplex.update(ystar, pstar)


def _iterated(fcn: _Function, simplex: _Simplex, n: int) -> bool:
    """One pass of ``SimplexBuilder``'s loop; ``False`` where it breaks out."""
    jh, jl = simplex.jh, simplex.jl
    pbar = _centroid(simplex, n)
    pstar = _combination(1.0 + ALPHA, pbar, -ALPHA, simplex.point(jh))
    ystar = fcn(pstar)
    if ystar > simplex.value(jl):
        return _contracted(fcn, simplex, pbar, jh, (ystar, pstar))
    _expanded(fcn, simplex, pbar, (jh, jl), (ystar, pstar))
    return True


def _searched(fcn: _Counted, simplex: _Simplex, n: int, minedm: float, maxfcn: int) -> int:
    """The do-while loop: on while either this pass's or the last one's EDM is above the
    goal and the calls last; the number of passes made."""
    iterations = 0
    while True:
        edm_prev = simplex.edm()
        iterations += 1
        if not _iterated(fcn, simplex, n):
            break
        if not ((simplex.edm() > minedm or edm_prev > minedm) and fcn.calls < maxfcn):
            break
    return iterations


def _finished(fcn: _Function, simplex: _Simplex, n: int) -> tuple[list[float], float]:
    """The centroid of all but the highest corner is tried last, kept if it is lowest."""
    amin = simplex.value(simplex.jl)
    pbar = _centroid(simplex, n)
    ybar = fcn(pbar)
    if ybar < amin:
        simplex.update(ybar, pbar)
        return pbar, ybar
    return simplex.point(simplex.jl), simplex.value(simplex.jl)


def _sigmas(simplex: _Simplex, up: float) -> list[float]:
    """``dirin * sqrt(up / edm)``: the spread scaled to one standard deviation.

    A flat simplex has no EDM to scale by, which in the C++ is an infinite scale.
    """
    scale = math.sqrt(_divided(up, simplex.edm()))
    return [each * scale for each in simplex.dirin()]


def simplex(fcn: Any, parameters: Any, tolerance: float, maxfcn: int = 0) -> SimplexResult:
    """``MnSimplex``: the seed, the builder and the final state, as Minuit2 runs them.

    The tolerance is scaled by ``up`` and floored at the machine's ``Eps2``, as
    ``ModularFunctionMinimizer`` does - SIMPLEX takes no further ``0.002`` as MIGRAD
    does - and the call limit is Minuit's ``200 + 100n + 5n²`` unless one is given.
    """
    trafo = _Trafo(parameters)
    counted = _Counted(fcn, trafo)
    n = len(trafo)
    x = trafo.initial()
    fval = counted(x)
    if n == 0:
        return SimplexResult([], fval, [], 0.0, counted.calls, 0)
    maxfcn = int(maxfcn) or 200 + 100 * n + 5 * n * n
    minedm = max(float(tolerance) * counted.up(), EPS2)
    _grad, _g2, gstep = _initial_gradient(x, trafo, counted.up())
    if counted.calls >= maxfcn:
        warn("ModularFunctionMinimizer", "Stop before iterating - call limit already exceeded")
        return SimplexResult(x, fval, [0.0] * n, 0.0, counted.calls, 0, reached_limit=True)
    made = _first(counted, x, fval, [10.0 * each for each in gstep])
    iterations = _searched(counted, made, n, minedm, maxfcn)
    point, value = _finished(counted, made, n)
    found = SimplexResult(point, value, _sigmas(made, counted.up()), made.edm(), counted.calls,
                          iterations)  # fmt: skip
    if counted.calls > maxfcn:
        warn("SimplexBuilder", "Simplex did not converge, #fcn calls exhausted")
        found.reached_limit = True
    elif found.edm > minedm:
        warn("SimplexBuilder", "Simplex did not converge, edm > minedm")
        found.above_max_edm = True
    return found
