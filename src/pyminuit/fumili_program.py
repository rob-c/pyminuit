"""Fumili, the program D510, as ``TFumili::Minimize`` runs it.

A chi-square's second derivatives are all but products of the first derivatives of its
residuals, so the function asked for here answers with its value, its gradient and that
Hessian at once. Each step is Newton's, cut to a parallelepiped about the parameters that
widens while the steps go well; a parameter that would leave its limits is held at them and
let go again at the end; and the fit has converged when no step is more than ``tolerance``
of its parameter's error. Minuit2's Fumili, :mod:`pyminuit.minuit2.fumili`, shares the
Hessian and nothing else.

The function is half the chi-square, or the negative log-likelihood: there is no error
definition, and the errors are the square roots of the inverse Hessian's diagonal.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .minuit2.fma import fmuladd

__all__ = ["Found", "minimise"]

#: ``gMAXDOUBLE``: a parameter with no limit at one end has this one.
UNLIMITED = 1.0e300
#: ``fPL0``'s start, the parallelepiped's half width; ``fRP``, the function's precision;
#: ``fNlimMul`` and ``fNstepDec``, how many whole steps before it widens and how many cuts
#: of one step; ``fNmaxIter``.
WIDTH, PRECISION, STEADY, CUTS, ITERATIONS = 0.1, 1.0e-15, 2, 3, 150
#: ``InvertZ``'s ``am`` and ``rp``: what an element may not reach, and how much of a diagonal
#: element has to be left when those before it are taken out.
LARGEST, LEFT = 3.4e138, 5.0e-14
#: ``FumiliExitFlag`` less one, as ``Minimize`` answers with it.
CONVERGED, NOT_DECREASING, INFINITE_ERRORS, TOO_MANY = 0, -2, -3, -4

_Matrix = list[list[float]]


@dataclass
class Found:
    """What a fit came to. ``fcn`` is the function's value, ``slope`` the change of it the
    last step promised - never positive, and what ROOT gives for the EDM - and ``status``
    nothing for a fit that converged."""

    values: list[float]
    errors: list[float]
    covariance: _Matrix
    fcn: float
    slope: float
    status: int


class _Singular(Exception):
    """A Hessian that would not turn over; the number is the parameter's it failed at."""


def _turned(matrix: _Matrix, whole: list[float]) -> _Matrix:
    """``InvertZ``: the inverse by Cholesky's square roots, or :class:`_Singular`.

    ``whole`` are the diagonal elements as they were, against which what is left of each is
    measured: too little, and the parameter cannot be told from those before it.
    """
    size = len(matrix)
    ceiling = math.sqrt(LARGEST / max(size, 1))
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        rest = matrix[i][i]
        for k in range(i):
            rest = fmuladd(-lower[i][k], lower[i][k], rest)
        if rest <= LEFT * abs(whole[i]) or rest <= 1.0 / (ceiling * ceiling):
            raise _Singular(i)
        lower[i][i] = math.sqrt(rest)
        for j in range(i + 1, size):
            rest = matrix[j][i]
            for k in range(i):
                rest = fmuladd(-lower[j][k], lower[i][k], rest)
            lower[j][i] = rest / lower[i][i]
    return _squared(_lower_inverse(lower))


def _lower_inverse(lower: _Matrix) -> _Matrix:
    """A lower triangle's inverse, a lower triangle too."""
    size = len(lower)
    made = [[0.0] * size for _ in range(size)]
    for j in range(size):
        made[j][j] = 1.0 / lower[j][j]
        for i in range(j + 1, size):
            total = 0.0
            for k in range(j, i):
                total = fmuladd(lower[i][k], made[k][j], total)
            made[i][j] = -total / lower[i][i]
    return made


def _squared(lower: _Matrix) -> _Matrix:
    """``L' L``: the inverse of a matrix from that of its square root."""
    size = len(lower)
    made = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i, size):
            total = 0.0
            for k in range(j, size):
                total = fmuladd(lower[k][i], lower[k][j], total)
            made[i][j] = made[j][i] = total
    return made


class _Fit:
    """One fit: the arrays ``TFumili`` keeps, by parameter, and the loop over them."""

    def __init__(self, fcn: Callable[[list[float]], Any], values: list[float],
                 limits: list[tuple[float, float]], fixed: Sequence[bool],
                 tolerance: float) -> None:  # fmt: skip
        self._fcn, self.values, self._limits = fcn, values, limits
        self._tolerance = tolerance
        size = len(values)
        #: ``fPL0`` and ``fPL``: the half widths a fixed parameter has none of, and those in
        #: use, where nothing is a parameter at its limit and below it one that is held.
        self._widths = [0.0 if held else WIDTH for held in fixed]
        self._using = list(self._widths)
        self._steps, self.errors = [0.0] * size, [0.0] * size
        self._gradient: list[float] = [0.0] * size
        self._hessian: _Matrix = []
        self.covariance: _Matrix = []
        self.value, self.slope = 0.0, 0.0
        #: How many parameters have been held, how many steps since, and whether one could
        #: not be told from the rest, so that its error is infinite.
        self._held, self._since, self._infinite = 0, 0, False
        #: Whether one was held for being sent out of its limits.
        self._outside = False
        #: What cuts and widenings the step under way has had, and the whole steps since one.
        self._shrunk, self._steady = 1.0, 0
        #: The parameter that cut the step short, with where it ends.
        self._end: dict[int, float] = {}

    def inside(self) -> None:
        """Every parameter brought within its limits before anything is asked there."""
        self.values = [max(min(at, high), low)
                       for at, (low, high) in zip(self.values, self._limits, strict=True)]

    def measure(self) -> None:
        """The function, its gradient and its Hessian where the parameters are; the widths
        in use are now the ones a released parameter gets back."""
        for at, width in enumerate(self._using):
            if self._widths[at] > 0.0 and width > 0.0:
                self._widths[at] = width
        value, gradient, hessian = self._fcn(list(self.values))
        self.value = float(value)
        self._gradient = [float(each) for each in gradient]
        self._hessian = [[float(each) for each in row] for row in hessian]

    def settle(self, before: float) -> None:
        """The function where the step went, and where it goes when it is cut, three times at
        the most."""
        self.measure()
        for _ in range(CUTS):
            if not self.shortened(before):
                return
            self.measure()

    def shortened(self, before: float) -> bool:
        """Whether the step just taken has to be cut: the function did not come down as it
        promised, and a parabola through what it did says how much of it to keep."""
        sp = PRECISION * abs(self.value)
        if abs(self.value - before) <= sp and -self.slope <= sp:
            return False
        bend = 2.0 * (self.value - before - self.slope)
        if 0.59 * bend < -self.slope:
            return False
        part = max(-self.slope / bend, 0.25)
        self.slope *= part
        self._shrunk *= part
        self._steady = 0
        for at, width in enumerate(self._using):
            if width > 0.0:
                self.values[at] -= self._steps[at]
                self._using[at] = width * part
                self._steps[at] *= part
                self.values[at] += self._steps[at]
        return True

    # -- which parameters take part -------------------------------------------------------

    def _pushed_out(self, at: int) -> bool:
        """Whether a parameter stands at a limit and the function falls beyond it."""
        low, high = self._limits[at]
        slope = self._gradient[at]
        return ((self.values[at] >= high and slope < 0.0)
                or (self.values[at] <= low and slope > 0.0))  # fmt: skip

    def _released(self) -> list[int]:
        """The parameters that take part: any not held, and not pushed out of its limits."""
        for at, width in enumerate(self._widths):
            if width > 0.0:
                if self._using[at] == 0.0:
                    self._using[at] = width
                if self._using[at] > 0.0 and self._pushed_out(at):
                    self._using[at] = 0.0
        return [at for at, width in enumerate(self._using) if width > 0.0]

    def _hold(self, at: int) -> None:
        self._using[at] = -1.0
        self._held, self._since = self._held + 1, 0

    def _inverted(self) -> list[int]:
        """The Hessian of those that take part inverted; one that cannot be told from those
        before it is held, its error infinite, and the rest tried again."""
        while True:
            taking = self._released()
            matrix = [[self._hessian[i][j] for j in taking] for i in taking]
            try:
                self.covariance = _turned(matrix, [matrix[i][i] for i in range(len(taking))])
                return taking
            except _Singular as failed:
                self._infinite = True
                self._hold(taking[failed.args[0]])

    def _newton(self) -> list[int]:
        """The whole step to the minimum; a parameter it would take out of its limits is held
        there, the one that goes furthest first, and the step made again without it."""
        while True:
            taking = self._inverted()
            self._steps = [0.0] * len(self.values)
            for row, at in enumerate(taking):
                for column, other in enumerate(taking):
                    self._steps[at] = fmuladd(-self._gradient[other],
                                              self.covariance[row][column],
                                              self._steps[at])  # fmt: skip
                self.errors[at] = math.sqrt(abs(self.covariance[row][row]))
            worst = max((self._beyond(at), -at) for at in taking) if taking else (0.0, 0)
            if not worst[0] > 0.0:
                return taking
            self._outside = True
            self._hold(-worst[1])

    def _beyond(self, at: int) -> float:
        """By how many of its errors a parameter already at a limit is sent past it."""
        low, high = self._limits[at]
        step = self._steps[at]
        out = ((self.values[at] >= high and step > 0.0)
               or (self.values[at] <= low and step < 0.0))  # fmt: skip
        return abs(step / self.errors[at]) if out else 0.0

    # -- the step -------------------------------------------------------------------------

    def _room(self, at: int) -> tuple[float, float]:
        """How far a parameter may go, and where that ends: at its limit or at the side of the
        parallelepiped, whichever is nearer."""
        low, high = self._limits[at]
        width, value = self._using[at], self.values[at]
        down = self._steps[at] <= 0.0
        room, end = (value - low, low) if down else (high - value, high)
        if width > room:
            return room, end
        return width, value - width if down else value + width

    def _cut(self, taking: list[int]) -> float:
        """What part of the step fits; the parameter that says so is kept, with its end."""
        part, self._end = 1.0, {}
        for at in taking:
            room, end = self._room(at)
            if abs(self._steps[at]) > room:
                fits = abs(room / self._steps[at])
                if part > fits:
                    part, self._end = fits, {at: end}
        return part

    def step(self) -> int | None:
        """The next step made ready and nothing returned, or the status the fit ends with."""
        checked = False
        while True:
            close, stuck = self._ready()
            if stuck:
                return NOT_DECREASING
            if not self._doubted(close, checked):
                return self._verdict(close)
            self._let_go()
            checked = True

    def _ready(self) -> tuple[bool, bool]:
        """The step worked out and cut: whether it is as short as a converged fit's, and
        whether the function will not come down however it is cut."""
        taking = self._newton()
        part = self._cut(taking)
        close = all(abs(self._steps[at] / self.errors[at]) < self._tolerance for at in taking)
        self._scale(taking, part)
        still = -self.slope <= PRECISION * abs(self.value)
        return close, still and self._shrunk < 1.0 and part < 1.0

    def _doubted(self, close: bool, checked: bool) -> bool:
        """Whether the parameters held have to be let go to see if holding them was right:
        once at the end of a fit, or after more steps than there are of them."""
        if not self._held:
            return False
        return not checked if close else self._since > self._held

    def _verdict(self, close: bool) -> int | None:
        """The status of a fit that is over, or nothing while it goes on."""
        if close and not (self._held and self._outside):
            return INFINITE_ERRORS if self._infinite else CONVERGED
        self._since += 1
        return None

    def take(self) -> None:
        """The step, the parameter that cut it short put exactly where it ends."""
        self.values = [at + by for at, by in zip(self.values, self._steps, strict=True)]
        for at, end in self._end.items():
            self.values[at] = end
        self._steady += 1
        self._shrunk = 1.0

    def _scale(self, taking: list[int], part: float) -> None:
        """The step cut to ``part`` of itself, the parallelepiped widened fourfold where the
        steps have been steady and still press on it, and the fall in the function that the
        step promises."""
        pressing = 0.25 / part if part > 0.0 else 1.0e18
        self.slope = 0.0
        for at in taking:
            if self._steady > STEADY and abs(self._steps[at] / self._using[at]) > pressing:
                self._using[at] *= 4.0
                self._shrunk = 4.0
            self._steps[at] *= part
            self.slope = fmuladd(self._steps[at], self._gradient[at], self.slope)

    def _let_go(self) -> None:
        """Every parameter held let go, to see whether holding it was right."""
        self._held, self._infinite, self._outside = 0, False, False
        self._using = list(self._widths)

    def spread(self) -> _Matrix:
        """The covariance over every parameter, nothing for one that took no part."""
        taking = [at for at, width in enumerate(self._using) if width > 0.0]
        size = len(self.values)
        whole = [[0.0] * size for _ in range(size)]
        for row, at in enumerate(taking):
            for column, other in enumerate(taking):
                whole[at][other] = self.covariance[row][column]
        return whole


def minimise(fcn: Callable[[list[float]], Any], start: Sequence[float], *,
             limits: Sequence[Any] | None = None, fixed: Sequence[bool] | None = None,
             tolerance: float = 0.01, iterations: int = ITERATIONS) -> Found:  # fmt: skip
    """``fcn(values)``, which answers with its value, gradient and Hessian, made the least.

    ``limits`` are a ``(low, high)`` or ``None`` for each parameter, an end that is ``None``
    or infinite being no limit; ``fixed`` a flag for each. ``iterations`` are counted from
    the first step, and never fewer than the program's own 150.
    """
    size = len(start)
    bounds = [_bounds(pair) for pair in (limits or [None] * size)]
    fit = _Fit(fcn, [float(each) for each in start], bounds, list(fixed or [False] * size),
               abs(tolerance))  # fmt: skip
    fcn(list(fit.values))  # the program asks once before it looks at the limits
    fit.inside()
    fit.measure()
    status, steps = fit.step(), 0
    while status is None and steps < max(iterations, ITERATIONS):
        before = fit.value
        fit.take()
        fit.settle(before)
        status, steps = fit.step(), steps + 1
    return Found(fit.values, fit.errors, fit.spread(), fit.value, fit.slope,
                 TOO_MANY if status is None else status)  # fmt: skip


def _bounds(pair: Any) -> tuple[float, float]:
    """A parameter's limits, an end without one as far off as ``TFumili`` puts it."""
    low, high = pair if pair is not None else (None, None)
    return (-UNLIMITED if low is None else max(float(low), -UNLIMITED),
            UNLIMITED if high is None else min(float(high), UNLIMITED))  # fmt: skip
