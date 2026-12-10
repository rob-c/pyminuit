"""Minuit2's variable-metric builder, as pure functions.

``MnMigrad`` in :mod:`pyminuit.minuit2` is a descent of its own: it seeds its metric from a
finite-difference Hessian, searches along a parabolic line, and updates with BFGS. That gets the
right answer, but not *Minuit2's* answer, and the tests that pin a ROOT fit to ``rtol=1e-9`` or a
call count to 74 measure the difference. This module is where the pieces of Minuit2's own builder
live - the seed metric, the line search's parabola, the Davidon update - so that ``MnMigrad`` can
be driven by them instead, one named piece at a time, each checked on its own.

Nothing here touches a parameter object: every function takes numbers and answers numbers, which
is what makes them checkable against Minuit2's formulae without a fit in the way.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .fma import fmuladd

#: ``std::numeric_limits<double>::epsilon()``: the double's own last place at one.
#: The truncated literal ``2.22e-16`` is two parts in 1e5 away from it, and every
#: threshold Minuit2 compares against - ``Eps``, ``Eps2``, the step floor - moves
#: by that much with it.
_DBL_EPS = 2.220446049250313e-16


def seed_metric(errors: list[float], up: float = 1.0) -> list[list[float]]:
    """``MnSeedGenerator``'s starting metric: ``2 * up * step**2`` on the diagonal, nothing off it.

    Minuit2 starts in the coordinates the caller gave steps in, so the first direction is
    ``-G g`` with ``G`` that diagonal. A step of zero cannot scale anything, so it falls back to
    one - Minuit refuses such a parameter outright, and this is the arithmetic half of that.
    """
    size = len(errors)
    made = [[0.0] * size for _ in range(size)]
    for index, error in enumerate(errors):
        step = abs(float(error)) or 1.0
        made[index][index] = 2.0 * float(up) * step * step
    return made


def parabola(value: float, slope: float, step: float, ahead: float) -> float | None:
    """The step to the foot of the parabola through ``(0, value)`` and ``(step, ahead)``.

    Minuit's ``MnLineSearch::Parabola``: with the slope at the start known and one point ahead,
    the quadratic's foot is ``-slope * step**2 / (2 * (ahead - value - slope * step))``. It
    returns ``None`` where the curvature is not positive - a line that does not turn upward has
    no foot, and Minuit then keeps the point it already has.
    """
    curvature = 2.0 * (ahead - value - slope * step)
    if curvature <= 0.0:
        return None
    return -slope * step * step / curvature


def _as_lists(corrected: Any) -> list[list[float]]:
    """A metric as plain lists, nested comprehension out of the correction itself."""
    return [[float(each) for each in row] for row in corrected]


def davidon(metric: list[list[float]], moved: list[float],
            change: list[float]) -> list[list[float]]:  # fmt: skip
    """``DavidonErrorUpdater``'s correction: ``G + s s'/(s y) - (G y)(G y)'/(y G y)``.

    ``moved`` is the step taken and ``change`` the gradient's change over it, so ``s y`` is the
    surface's curvature along that step. A pair that is not positively curved teaches nothing
    (Minuit reports ``delgam < 0`` and skips the update), and neither does a degenerate one, so
    the metric comes back unchanged rather than with a division by zero in it.
    """
    matrix = np.asarray(metric, dtype=float)
    s, y = np.asarray(moved, dtype=float), np.asarray(change, dtype=float)
    curvature = float(s @ y)
    if curvature <= 0.0:
        return metric
    scaled = matrix @ y
    spread = float(y @ scaled)
    if spread <= 0.0:
        return metric
    corrected = matrix + np.outer(s, s) / curvature - np.outer(scaled, scaled) / spread
    return _as_lists(corrected)


def _shifted_fit(x1: float, y1: float, x2: float, y2: float, x3: float, y3: float,
                 d12x13: float, d12x23: float, d13x23: float
                 ) -> tuple[float, float, float]:  # fmt: skip
    """The parabola's three coefficients in the frame the centroid shifted to.

    Only the fused sites are here - ``c``'s quadratic and linear terms; the ``a`` and
    ``b`` lines are plain divisions and products in the order the factory writes them.
    """
    a = y1 / d12x13 - y2 / d12x23 + y3 / d13x23
    b = -y1 * (x2 + x3) / d12x13 + y2 * (x1 + x3) / d12x23 - y3 * (x1 + x2) / d13x23
    c = fmuladd(-(x1 * a), x1, y1)
    return a, b, fmuladd(-b, x1, c)


def three_point_parabola(first: tuple[float, float], second: tuple[float, float],
                        third: tuple[float, float]) -> tuple[float, float, float]:  # fmt: skip
    """The parabola through three points, as ``(a, b, c)`` of ``a x**2 + b x + c``.

    ``MnParabolaFactory`` builds this from the line search's three tried points, and its
    minimum ``-b/(2a)`` is the next step the search takes.  The factory does not fit in
    the coordinates it is handed: it shifts them by their centroid first, fits there, and
    folds the shift back into ``b`` and ``c`` afterwards - algebraically the same parabola,
    but not the same roundings, and on a kinked likelihood the vertex moves by a part in
    ``1e13`` between the two.  The five fused multiply-adds are the compiled library's
    own (``c``'s quadratic and linear terms, the ``xm*a - b`` the shift adds to ``c``,
    the ``xm *`` that carries it in, and ``b``'s ``-2*xm*a``), so this is the parabola
    the oracle's own binary builds, bit for bit.
    """
    (x1, y1), (x2, y2), (x3, y3) = first, second, third
    dx12, dx13, dx23 = x1 - x2, x1 - x3, x2 - x3
    xm = (x1 + x2 + x3) / 3.0
    a, b, c = _shifted_fit(x1 - xm, y1, x2 - xm, y2, x3 - xm, y3,
                           dx12 * dx13, dx12 * dx23, dx13 * dx23)
    c = fmuladd(xm, fmuladd(xm, a, -b), c)
    return a, fmuladd(-2.0 * xm, a, b), c


def line_search(value_at: Any, start: list[float], step: list[float], gdel: float,
                eps: float = _DBL_EPS, f0: float | None = None) -> tuple[float, float]:  # fmt: skip
    """``MnLineSearch::operator()``: the step multiplier along ``step`` and the function there.

    Ported line for line from ROOT 6.40's ``MnLineSearch.cxx``, constants and all: the first
    trial is one whole step, a two-point parabola with the slope at the start proposes the next,
    and once three points exist a three-point parabola refines within brackets that every worse
    point tightens. ``gdel`` is ``step . gradient`` at the start, negative when it descends.

    ``f0`` is the function at ``start`` when the caller already knows it - Minuit2 always does,
    from the state it searches from, and counts no call for it. Without it the search measures
    the start itself, which is what a caller that only has the function does.
    """
    at_start = value_at(start) if f0 is None else float(f0)
    f1 = value_at(_along(start, step, 1.0))
    fvmin, xvmin = (f1, 1.0) if f1 < at_start else (at_start, 0.0)
    two = _TwoPoint(value_at, start, step, at_start, f1, gdel, _floor_of(start, step, eps),
                    fvmin, xvmin, eps)  # fmt: skip
    two.run()
    if two.exhausted() or two.settled:
        return two.where()
    return _ThreePoint(value_at, start, step, two).run()


def _along(start: list[float], step: list[float], slam: float) -> list[float]:
    """The point ``slam`` step-lengths along the direction from ``start``.

    The expression ``st.Vec() + slam * step`` evaluates as an arm-by-arm sum: the step
    vector is scaled first - one plain product per coordinate - and the state vector is
    then added with a unit coefficient, an exact add.  A fused multiply-add would round
    once where this rounds twice, and the two differ at the last place often enough for
    a kinked likelihood to notice.
    """
    return [at + slam * move for at, move in zip(start, step, strict=True)]


def _floor_of(start: list[float], step: list[float], eps: float) -> float:
    """``slamin``: the smallest step that still moves some parameter, in Minuit's own units."""
    floor = 0.0
    for at, move in zip(start, step, strict=True):
        if move == 0.0:
            continue
        ratio = abs(at / move)
        floor = ratio if floor == 0.0 else min(floor, ratio)
    if abs(floor) < _PRECISION * eps:
        floor = _PRECISION * eps
    return floor * _EPS2(eps)


#: ``MnMachinePrecision``: ``Eps = 4 * DBL_EPSILON``, ``Eps2 = 2 * sqrt(Eps)``.
_PRECISION = 4.0


def _EPS2(eps: float) -> float:
    """``Eps2``, from the machine epsilon the caller named."""
    return 2.0 * math.sqrt(_PRECISION * eps)


class _TwoPoint:
    """The line search's first phase: a parabola through the start and the last point tried.

    The start enters with its slope ``gdel``, so two points are enough to propose a third; when
    a proposal is indistinguishable from the best the phase narrows the bracket and tries once
    more, and otherwise it hands three points to the second phase.
    """

    #: Minuit's own constants: the tolerance on a step and the first bracket.
    TOLER, SLAMBG, MAXITER = 0.05, 5.0, 12
    OVERALL = 1000.0

    def __init__(self, value_at: Any, start: list[float], step: list[float], f0: float,
                 f1: float, gdel: float, floor: float, fvmin: float, xvmin: float,
                 eps: float) -> None:  # fmt: skip
        self._value_at, self._start, self._step = value_at, start, step
        self._f0, self._gdel, self._floor = f0, gdel, floor
        self._eps = eps
        self._fvmin, self._xvmin = fvmin, xvmin
        self._toler8 = self.TOLER
        self._slamax = self.SLAMBG
        self._flast, self._slam = f1, 1.0
        self._p0, self._p1 = (0.0, f0), (1.0, f1)
        self._f2 = 0.0
        self._niter = 2
        self._overall = self.OVERALL
        #: Whether the phase stopped at a proposal Minuit returns on - the ``return {xvmin,
        #: fvmin}`` of a step too small, or of one already at a whole step that improved.
        #: Nothing further is tried when it is set.
        self.settled = False

    def where(self) -> tuple[float, float]:
        """The best the phase has seen, and the multiplier that reaches it."""
        return self._xvmin, self._fvmin

    def exhausted(self) -> bool:
        return self._niter >= self.MAXITER

    def run(self) -> None:
        while self._niter < self.MAXITER:
            self._slam = self._proposal()
            if self._settled():
                self.settled = True
                return
            self._f2 = self._value_at(_along(self._start, self._step, self._slam))
            self._niter += 1
            if self._f2 < self._fvmin:
                self._fvmin, self._xvmin = self._f2, self._slam
            if not self._narrowed():
                return

    def _proposal(self) -> float:
        """The next multiplier: the parabola through the start, its slope and the last point.

        The subtraction of the slope's share is one fused multiply-add, as the compiled
        ``MnLineSearch`` contracts it, and a proposal that points uphill becomes the
        bracket's own ceiling - the narrowed ``slamax``, not the constant it started
        as.
        """
        slam = self._slam
        denom = 2.0 * fmuladd(-self._gdel, slam, self._flast - self._f0) / (slam * slam)
        slam = -self._gdel / denom if denom != 0.0 else 1.0
        slam = self._slamax if slam < 0.0 else slam
        slam = min(slam, self._slamax)
        return max(slam, self._toler8)

    def _settled(self) -> bool:
        """Whether the phase stops at this proposal: too small to try, or already at one step."""
        if self._slam < self._floor:
            return True
        at_one = abs(self._slam - 1.0) < self._toler8
        if at_one and self._p1[1] < self._p0[1]:
            return True
        if at_one:
            self._slam = 1.0 + self._toler8
        return False

    def _narrowed(self) -> bool:
        """Whether the last proposal was indistinguishable from the best, which continues the
        phase with a tighter bracket - and, as Minuit does, a tighter ``overall`` too."""
        if abs(self._p0[1] - self._fvmin) >= abs(self._fvmin) * _PRECISION * self._eps:
            return False
        self._flast = self._f2
        self._toler8 = self.TOLER * self._slam
        self._slamax = self._slam - self._toler8
        self._overall = self._slam - self._toler8
        self._p1 = (self._slam, self._flast)
        return True


class _ThreePoint:
    """The second phase: a parabola through three tried points, the worst replaced each time."""

    ALPHA, MAXITER = 2.0, 12

    def __init__(self, value_at: Any, start: list[float], step: list[float],
                 two: _TwoPoint) -> None:  # fmt: skip
        self._value_at, self._start, self._step = value_at, start, step
        self._p0, self._p1 = two._p0, two._p1
        self._p2 = (two._slam, two._f2)
        self._xvmin, self._fvmin = two._xvmin, two._fvmin
        self._toler8, self._slamax = two._toler8, two._slamax
        self._overall, self._undral = two._overall, -100.0
        self._eps, self._niter = two._eps, two._niter

    def run(self) -> tuple[float, float]:
        while self._niter < self.MAXITER:
            self._slamax = max(self._slamax, self.ALPHA * abs(self._xvmin))
            self._slam = self._clamped(self._parabola_step())
            if not self._trial():
                return self._xvmin, self._fvmin
            self._niter += 1
        return self._xvmin, self._fvmin

    def _parabola_step(self) -> float:
        """The three-point parabola's foot, or a bracket-length step when it is too flat."""
        a, b, _ = three_point_parabola(self._p0, self._p1, self._p2)
        if a < _EPS2(self._eps):
            slope = fmuladd(2.0 * a, self._xvmin, b)
            return self._xvmin + self._slamax if slope < 0.0 else self._xvmin - self._slamax
        return -b / (2.0 * a)

    def _clamped(self, slam: float) -> float:
        """The proposal kept inside the brackets the trials have established."""
        slam = min(slam, self._xvmin + self._slamax)
        slam = max(slam, self._xvmin - self._slamax)
        return min(slam, self._overall) if slam > 0.0 else max(slam, self._undral)

    def _trial(self) -> bool:
        """Evaluate the proposal, cutting it towards the best while it is worse than all three."""
        while True:
            toler9 = max(self._toler8, abs(self._toler8 * self._slam))
            if (abs(self._p0[0] - self._slam) < toler9 or abs(self._p1[0] - self._slam) < toler9
                    or abs(self._p2[0] - self._slam) < toler9):  # fmt: skip
                return False
            f3 = self._value_at(_along(self._start, self._step, self._slam))
            if not self._worse_than_all(f3):
                return self._replace(f3)
            # A point worse than all three closes the bracket on its side of the best
            # before the step is halved towards it, as ``MnLineSearch`` does: a parabola
            # that later proposes a step past it is held back inside.
            self._tightened(self._slam)
            self._slam = 0.5 * (self._slam + self._xvmin)
            self._niter += 1
            if self._niter >= self.MAXITER:
                return False

    def _worse_than_all(self, f3: float) -> bool:
        return f3 > self._p0[1] and f3 > self._p1[1] and f3 > self._p2[1]

    def _replace(self, f3: float) -> bool:
        """Swap the worst of the three for the new point and keep the best the search has seen.

        The worst is the point that is strictly greater than both the others - on a tie
        the factory replaces the third, as the C++ chain of comparisons does, not the
        first a ``max`` would pick.  The bracket the rejected point earns narrows only
        the side of the best it fell on, and not at all where it landed exactly on it.
        """
        p3 = (self._slam, f3)
        if self._p0[1] > self._p1[1] and self._p0[1] > self._p2[1]:
            self._p0 = p3
        elif self._p1[1] > self._p0[1] and self._p1[1] > self._p2[1]:
            self._p1 = p3
        else:
            self._p2 = p3
        if f3 < self._fvmin:
            self._fvmin, self._xvmin = f3, self._slam
        else:
            self._tightened(self._slam)
        return True

    def _tightened(self, slam: float) -> None:
        """The bracket narrowed to just short of a point no better than the best, on its side."""
        if slam > self._xvmin:
            self._overall = min(self._overall, slam - self._toler8)
        if slam < self._xvmin:
            self._undral = max(self._undral, slam + self._toler8)


def nearest_positive_definite(metric: list[list[float]], floor: float = 1e-12) -> Any:
    """The metric made positive definite, which Minuit2's ``MnPosDef`` also does after an update.

    A Davidon update on a nearly flat surface can leave a direction with negative curvature, and
    the builder then refuses to step uphill along it. A symmetric matrix whose every diagonal
    entry exceeds its row's off-diagonal weight is positive definite, so that is the repair: it
    leaves a healthy metric alone and lifts only what the surface has taken below zero.
    """
    size = len(metric)
    work = [[0.5 * (metric[row][column] + metric[column][row]) for column in range(size)]
            for row in range(size)]
    for row in range(size):
        weight = sum(abs(work[row][column]) for column in range(size) if column != row)
        work[row][row] = max(work[row][row], weight + floor)
    return work
