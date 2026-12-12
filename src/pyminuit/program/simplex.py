"""Two ways to a minimum that need no derivatives: SIMPLEX, Nelder and Mead's, and SEEK.

``MNSIMP`` walks a simplex of one point more than there are parameters downhill; ``MNSEEK``
throws points about at random, going to a worse one now and then as Metropolis does.
"""

from __future__ import annotations

import math

from ..minuit2.fma import fmuladd
from .printing import results
from .random import Draws
from .state import BIG_EDM, State

__all__ = ["seek", "simplex"]

#: How far a reflected corner may be stretched, as the parabola through three points asks.
NEAREST, FURTHEST = 4.0, 8.0
#: How many times the search along a parameter lengthens its step.
LONGER = 6
#: The longest step of an angle.
TURN = 6.2831859999999997


class _Simplex:
    """The corners, one after each parameter and the point begun from last, and their values."""

    def __init__(self, m: State) -> None:
        self.m, self.n = m, m.npar
        self.corners: list[list[float]] = []
        self.values: list[float] = []
        self.low = self.high = self.n
        self.improved = 0

    def begin(self) -> None:
        """A simplex about the point the parameters are at, from a search along each."""
        m, n = self.m, self.n
        begun, start = m.amin, list(m.x)
        self.corners, self.values = [], []
        self.low, best = n, m.amin
        for at in range(n):
            value = self._searched(at)
            self.values.append(value)
            self.corners.append(list(m.x))
            if value < best:
                self.low, best = at, value
        self.corners.append(start)
        self.values.append(begun)
        m.amin = best
        self.high = n
        self.replace(begun, start)
        m.x = list(self.corners[self.low])
        m.leave(m.x)
        m.status = "PROGRESS  "

    def _searched(self, at: int) -> float:
        """The best value along one parameter, left there: three times as far while it falls,
        and back and shorter where the first step does not."""
        m = self.m
        best, value = m.x[at], m.amin
        falls = fails = 0
        while falls < LONGER:
            m.x[at] = best + m.dirin[at]
            found = m.at(m.x)
            if found > value:
                if falls:
                    break
                fails += 1
                m.dirin[at] *= -0.4
                if fails < 3:
                    continue
                falls = LONGER  # the third is taken for what it is
            best, value = m.x[at], found
            m.dirin[at] *= 3
            m.status = "PROGRESS  "
            falls += 1
        m.x[at] = best
        return value

    def replace(self, value: float, point: list[float]) -> None:
        """``MNRAZZ``: a point in place of the highest corner, and which is highest now."""
        m = self.m
        self.corners[self.high], self.values[self.high] = list(point), value
        if value < m.amin:
            m.x, m.amin, m.status = list(point), value, "PROGRESS  "
            m.leave(m.x)
            self.low = self.high
        self.high = max(range(self.n + 1), key=lambda i: self.values[i])
        m.edm = self.values[self.high] - self.values[self.low]
        if m.edm <= 0:
            if m.level >= 0:
                m.say("  FUNCTION VALUE DOES NOT SEEM TO DEPEND ON ANY OF THE "
                      f"{self.n} VARIABLE PARAMETERS.")  # fmt: skip
                m.say("          VERIFY THAT STEP SIZES ARE BIG ENOUGH AND CHECK FCN LOGIC.")
                m.say(" " + "*" * 79)
                m.say(" " + "*" * 79)
            return
        for at in range(self.n):
            along = [corner[at] for corner in self.corners]
            m.dirin[at] = max(along) - min(along)

    def better(self, value: float, point: list[float]) -> None:
        """A new lowest corner, shown every so often."""
        self.replace(value, point)
        self.improved += 1
        if self.m.level >= 3 or (self.m.level == 2 and self.improved % 10 == 0):
            results(self.m, 5)

    def centre(self) -> list[float]:
        """The middle of every corner but the highest."""
        share = 1 / self.n
        middle = []
        for at in range(self.n):
            total = 0.0
            for corner in self.corners:
                total = fmuladd(share, corner[at], total)
            middle.append(fmuladd(-share, self.corners[self.high][at], total))
        return middle

    def mixed(self, weight: float, a: list[float], b: list[float]) -> list[float]:
        """So much of one point and the rest of another."""
        return [fmuladd(weight, x, (1 - weight) * y) for x, y in zip(a, b, strict=True)]

    def stretch(self, middle: list[float], star: list[float], value: float) -> None:
        """A reflection that was the best yet, taken as far as it goes on being better."""
        m = self.m
        worst, best = self.values[self.high], self.values[self.low]
        further = self.mixed(2.0, star, middle)
        beyond = m.at(further)
        y1, y2 = (value - worst) * 4.0, (beyond - worst) * 2.0
        far = (4.0 * y1 - 2.0 * y2) * 0.5 / (y1 - y2) if y1 != y2 else 0.0
        if far >= NEAREST:
            furthest = self.mixed(min(far, FURTHEST), middle, self.corners[self.high])
            found = m.at(furthest)
            if found < best and found < beyond:
                self.better(found, furthest)
                return
        if beyond < best:
            self.better(beyond, further)
        else:
            self.better(value, star)

    def advance(self) -> bool:
        """One cycle; false where the simplex has to be begun again."""
        m = self.m
        middle = self.centre()
        star = [2.0 * c - 1.0 * h for c, h in zip(middle, self.corners[self.high], strict=True)]
        value = m.at(star)
        if value < m.amin:
            self.stretch(middle, star, value)
            return True
        if value < self.values[self.high]:
            held = self.high
            self.replace(value, star)
            if self.high != held:
                return True
        nearer = self.mixed(0.5, self.corners[self.high], middle)
        found = m.at(nearer)
        if found > self.values[self.high]:
            return False
        (self.better if found < m.amin else self.replace)(found, nearer)
        return True


def _walk(m: State, corners: _Simplex, began: int) -> bool | None:
    """Cycles until the corners agree; ``None`` to begin again, false out of calls."""
    m.edm = spread = BIG_EDM
    while not (spread < m.epsi and m.edm < m.epsi):
        spread = m.edm
        if m.calls - began > m.max_calls:
            return False
        if not corners.advance():
            return None
    return True


def simplex(m: State) -> None:
    """``MNSIMP``: minimise by a simplex, begun again while it ends well short of the goal."""
    if m.npar <= 0:
        return
    m.first_call()
    m.begin("SIMPLEX ", "UNCHANGED ")
    began = m.calls
    if m.level >= 0:
        m.say(f" START SIMPLEX MINIMIZATION.    CONVERGENCE WHEN EDM .LT. {m.epsi:g}")
    for at in range(m.npar):
        step = m.werr[at] / (m.slope(at) or 1.0)
        m.dirin[at] = max(step, m.epsma2 * abs(m.x[at]))
    corners = _Simplex(m)
    while not _walked(m, corners, began):
        pass
    if m.level >= 0:
        results(m, 5)


def _walked(m: State, corners: _Simplex, began: int) -> bool:
    """One walk of a new simplex; whether that will do."""
    corners.begin()
    if m.level >= 1:
        results(m, 5)
    ended = _walk(m, corners, began)
    if ended is None:
        return False
    _ended(m, corners, ended)
    return m.max_calls + began - m.calls < m.npar * 3 or m.edm <= m.epsi * 2


def _ended(m: State, corners: _Simplex, converged: bool) -> None:
    """What the walk came to, with a last look at the middle of the simplex."""
    if m.level >= 0:
        m.say(" SIMPLEX MINIMIZATION HAS CONVERGED." if converged
              else " SIMPLEX TERMINATES WITHOUT CONVERGENCE.")  # fmt: skip
    m.converged = 1 if converged else -1
    if not converged:
        m.status, m.exhausted = "CALL LIMIT", True
    middle = corners.centre()
    value = m.at(middle)
    if value < m.amin:
        corners.replace(value, middle)
    m.leave(m.x)


def _turns(m: State, at: int, alpha: float) -> float:
    """How far SEEK may move a parameter, in its internal value."""
    step = alpha * 2 * m.werr[at]
    if m.kind[m.free[at]] <= 1:
        return step
    step /= m.slope(at) or 1.0
    return TURN if abs(step) > TURN else step


def seek(m: State, failures: int, alpha: float, draws: Draws) -> None:
    """``MNSEEK``: points at random about the last one kept, until so many fail in a row."""
    failures = failures if failures > 0 else m.npar * 20 + 100
    alpha = alpha if alpha > 0 else 3.0
    m.first_call()
    if m.level >= 1:
        m.say(" MNSEEK: MONTE CARLO MINIMIZATION USING METROPOLIS ALGORITHM")
        m.say(f" TO STOP AFTER {failures:6d} SUCCESSIVE FAILURES, OR {failures * 10:7d} STEPS")
        m.say(f" MAXIMUM STEP SIZE IS {alpha:9.3f} ERROR BARS.")
    if m.level >= 2:
        m.status = "INITIAL  "
        results(m, 2)
    m.status = "UNCHANGED "
    m.dirin = [_turns(m, at, alpha) for at in range(m.npar)]
    failed = _wander(m, failures, draws)
    if m.level > 1:
        m.say(f" MNSEEK: {failed:5d} SUCCESSIVE UNSUCCESSFUL TRIALS.")
    m.leave(m.x)
    if m.level >= 0:
        results(m, 2 if m.level else 0)


def _improved(m: State, value: float, point: list[float]) -> None:
    m.status, m.amin, m.x = "IMPROVEMENT", value, list(point)
    if m.level >= 2:
        results(m, 2)


def _wander(m: State, failures: int, draws: Draws) -> int:
    """Metropolis's walk, which leaves the best point it came to; how many failed at its end."""
    middle, best, last, failed = list(m.x), list(m.x), m.amin, 0
    for _ in range(failures * 10):
        if failed >= failures:
            break
        steps = [(draws() + draws() - 1) * 0.5 for _ in m.dirin]
        point = [fmuladd(step, d, x) for x, step, d in zip(middle, steps, m.dirin, strict=True)]
        value = m.at(point)
        if value < m.amin:
            best, failed = point, 0
            _improved(m, value, point)
        elif value >= last:
            failed += 1
            if (m.amin - value) / m.up < math.log(draws()):
                continue
        middle, last = point, value
    m.x = best
    return failed
