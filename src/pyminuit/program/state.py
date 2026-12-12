"""What Minuit remembers between commands: the parameters, the minimum and the settings.

Parameters have two numberings. Outside, they are numbered as they were defined; inside, only
those free to move are, and the values a minimiser steps through are those internal ones - a
parameter with limits is an angle there, whose sine runs between them.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from ..minuit2.fma import fmuladd

__all__ = ["BIG_EDM", "COLUMNS", "COVARIANCE", "UNDEFINED", "Fcn", "State", "divided"]

#: ``FCN(npar, gradient, values, flag)``: the function, and where its gradient goes for a
#: ``flag`` of 2. ``npar`` is how many parameters are free.
Fcn = Callable[[int, list[float], list[float], int], float]

#: What stands for a function value there has been none of.
UNDEFINED = -54321.0
#: The distance to the minimum before any has been estimated.
BIG_EDM = 123456.0

#: The state of the error matrix, by its status.
COVARIANCE = (
    "NO ERROR MATRIX       ",
    "ERR MATRIX APPROXIMATE",
    "ERR MATRIX NOT POS-DEF",
    "ERROR MATRIX ACCURATE ",
)

#: How many of the warnings kept back are ever shown.
RECENT = 10

#: What is kept of each free parameter, and set aside while it is fixed.
COLUMNS = ("x", "xt", "dirin", "werr", "grd", "g2", "gstep")


def _precision() -> tuple[float, float]:
    """Minuit's accuracy of arithmetic - eight times what it finds - and twice its root."""
    trial = 0.5
    while True:
        trial *= 0.5
        if (trial + 1.0) - 1.0 < trial:
            return trial * 8, math.sqrt(trial * 8) * 2


def divided(a: float, b: float) -> float:
    """``a / b`` as arithmetic has it: infinite, or not a number, where there is nothing below."""
    if b:
        return a / b
    return math.copysign(math.inf, a) * math.copysign(1.0, b) if a else math.nan


class State:
    """Minuit's common blocks, with room for ``room`` free parameters.

    A printed line goes to ``say``.
    """

    def __init__(self, room: int = 25, say: Callable[[str], None] = print) -> None:
        self.say = say
        self.room = room + 1 if room >= 25 else 25
        #: The function to minimise.
        self.fcn: Fcn | None = None
        #: The print level, -1 to 3.
        self.level = 1
        self.warnings = True
        #: The warnings not printed because they were turned off.
        self.suppressed: list[tuple[int, str, str]] = []
        self.strategy = 1
        self.up = self.default_up = 1.0
        self.epsmac, self.epsma2 = _precision()
        edge = math.sqrt(self.epsma2) * 8
        self.high_angle, self.low_angle = math.pi / 2 - edge, edge - math.pi / 2
        #: Whether the function gives its gradient.
        self.gradient = False
        #: Whether a minimisation is a step of another algorithm, and prints less.
        self.inner = 0
        self.epsi = self.apsi = 0.0
        self.max_calls = 0
        #: The numbers of the command being run.
        self.words: list[float] = []
        self.where, self.status = "INPUT   ", "INITIALIZE"
        #: Whether the last values set were brought back inside a limit.
        self.at_limit = False
        #: Whether an error calculation came upon a lower minimum.
        self.lower_found = False
        #: Whether the parameters' heading is still to be printed.
        self.heading = True
        #: What the last curve - a scan, a contour - looked like: its xs and its ys.
        self.curve: tuple[list[float], list[float]] | None = None
        self.amin, self.edm = UNDEFINED, BIG_EDM
        self.clear()

    def clear(self) -> None:
        """Forget every parameter, and whatever was found with them."""
        self.names: list[str] = []
        self.u: list[float] = []
        self.low: list[float] = []
        self.high: list[float] = []
        #: -1 undefined, 0 constant, 1 variable, 4 variable between limits.
        self.kind: list[int] = []
        self.gin: list[float] = []
        self.free: list[int] = []
        self.fixed: list[tuple[int, dict[str, float]]] = []
        self.x: list[float] = []
        self.xt: list[float] = []
        self.dirin: list[float] = []
        self.werr: list[float] = []
        self.grd: list[float] = []
        self.g2: list[float] = []
        self.gstep: list[float] = []
        #: By place among the free parameters, and not set aside with them: how far off each
        #: derivative is, the MINOS errors and the global correlations.
        self.dgrd, self.erp, self.ern, self.globcc = ([0.0] * self.room for _ in range(4))
        #: The error matrix of the internal values, over ``up``.
        self.v: list[list[float]] = []
        self.calls = 0
        self.suppressed = []
        self.reset(1)
        self.begin("CLEAR   ", "UNDEFINED ")
        self.heading = True

    # -- the two numberings ------------------------------------------------------------

    @property
    def npar(self) -> int:
        """How many parameters are free."""
        return len(self.free)

    def inside(self, outer: int) -> int:
        """A parameter's number among the free ones, or -1."""
        return self.free.index(outer) if outer in self.free else -1

    def known(self, outer: int) -> bool:
        """Whether a parameter of this number has been defined."""
        return 0 <= outer < len(self.u) and self.kind[outer] >= 0

    def to_inner(self, value: float, outer: int) -> tuple[float, float]:
        """The internal value of an external one, which may be moved inside its limits."""
        if self.kind[outer] != 4:
            return value, value
        low, high = self.low[outer], self.high[outer]
        sine = (value - low) * 2 / (high - low) - 1
        if sine * sine < 1 - self.epsma2:
            return math.asin(sine), value
        angle, what = (
            (self.low_angle, " IS AT ITS LOWER ALLOWED LIMIT.")
            if sine < 0
            else (self.high_angle, " IS AT ITS UPPER ALLOWED LIMIT.")
        )
        self.at_limit = True
        if sine * sine > 1:
            what = " BROUGHT BACK INSIDE LIMITS."
        self.warn(self.where, f"VARIABLE{outer + 1}{what}")
        return angle, fmuladd((high - low) * 0.5, math.sin(angle) + 1, low)

    def enter(self) -> None:
        """The free parameters' internal values, from the external ones."""
        self.at_limit = False
        for at, outer in enumerate(self.free):
            self.x[at], self.u[outer] = self.to_inner(self.u[outer], outer)

    def leave(self, point: list[float]) -> None:
        """The free parameters' external values, from internal ones."""
        for at, outer in enumerate(self.free):
            if self.kind[outer] == 1:
                self.u[outer] = point[at]
            else:
                low = self.low[outer]
                turned = (math.sin(point[at]) + 1) * 0.5
                self.u[outer] = fmuladd(turned, self.high[outer] - low, low)

    def slope(self, at: int, value: float | None = None) -> float:
        """How fast an external value moves with the internal one."""
        outer = self.free[at]
        if self.kind[outer] <= 1:
            return 1.0
        angle = self.x[at] if value is None else value
        return abs((self.high[outer] - self.low[outer]) * math.cos(angle)) * 0.5

    def inner_error(self, at: int) -> float:
        """A parameter's error, as a step of its internal value."""
        error = self.werr[at]
        if self.kind[self.free[at]] > 1:
            slope = self.slope(at)
            return 0.01 if slope < 0.001 else error / slope
        return error

    # -- the function --------------------------------------------------------------------

    def evaluate(self, flag: int = 4) -> float:
        """The function at the external values, counted."""
        self.calls += 1
        return float(self.fcn(self.npar, self.gin, self.u, flag)) if self.fcn else 0.0

    def at(self, point: list[float]) -> float:
        """The function at internal values, which become the external ones."""
        self.leave(point)
        return self.evaluate()

    def first_call(self) -> None:
        """The function where the parameters now start, if it is not known there."""
        if self.amin != UNDEFINED:
            return
        if self.level >= 1:
            self.say(" FIRST CALL TO USER FUNCTION AT NEW START POINT, WITH IFLAG=4.")
        self.enter()
        self.amin = self.evaluate()
        self.edm = BIG_EDM

    # -- what is known of the minimum -----------------------------------------------------

    def begin(self, where: str, status: str) -> None:
        """An algorithm starts: its calls are counted from here."""
        self.where, self.status, self.calls_before = where, status, self.calls

    def reset(self, everything: int) -> None:
        """Forget the errors found - or all that was found of the minimum too."""
        self.status = "RESET     "
        if everything:
            #: The function where it was last called to be told that the work is done.
            self.concluded = abs(self.amin) * 2 + 1
            self.amin, self.edm = UNDEFINED, BIG_EDM
            #: -1 failed, 0 not tried, 1 converged.
            self.converged = 0
            #: How good the error matrix is: an index of :data:`COVARIANCE`.
            self.covariance = 0
            #: How much the error matrix changed last, 0 to 1.
            self.change = 1.0
            #: Whether the last minimisation ran out of calls.
            self.exhausted = False
        for at in range(self.npar):
            self.erp[at] = self.ern[at] = self.globcc[at] = 0.0
        if self.covariance >= 1:
            self.covariance = 1
            self.change = max(self.change, 0.5)

    def doubt(self) -> None:
        """The error matrix is no longer of anything."""
        self.covariance, self.change = 0, 1.0

    def warn(self, where: str, what: str) -> None:
        """A warning: printed, or kept where warnings are turned off."""
        if self.warnings:
            self.say(f" MINUIT WARNING IN {where}")
            self.say(f" ============== {what}")
        else:
            self.suppressed.append((self.calls, where, what))

    def confess(self) -> None:
        """The warnings that were kept, the last ten of them, which are then forgotten."""
        count = len(self.suppressed)
        if not count:
            return
        were = "S WERE SUPPRESSED." if count > 1 else " WAS SUPPRESSED.  "
        self.say(f" {count:5d} MINUIT WARNING MESSAGE{were}")
        if count > RECENT:
            self.say(f" ONLY THE MOST RECENT {RECENT} WILL BE LISTED BELOW.")
        self.say("  CALLS  ORIGIN         MESSAGE")
        for calls, where, what in self.suppressed[-RECENT:]:
            self.say(f" {calls:6d}  {where}  {what}")
        self.say(" ")
        self.suppressed = []
