"""MINOS errors and contours: where the function, minimised again, has risen by ``up``.

``MNMNOT`` fixes a parameter further and further from the minimum, minimising over the others
each time, and ``MNCROS`` finds where that minimum crosses the level; ``MNCONT`` does the same
along lines across the plane of two parameters.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

from ..minuit2.fma import fmuladd
from .derivatives import errors, second
from .line import parabola
from .migrad import migrad
from .parameters import fix, release
from .printing import correlations, results
from .state import BIG_EDM, UNDEFINED, State, divided

__all__ = ["contour", "ensure_matrix", "minos"]

#: How a crossing ends: found, beyond a limit, or not to be found.
FOUND, LIMIT, LOST = range(3)
#: The most points one crossing takes.
POINTS = 15

#: How far along a line, and the function there.
Point = tuple[float, float]


class _Ended(Exception):
    """A crossing is over, and how."""

    def __init__(self, how: int) -> None:
        super().__init__(how)
        self.how = how


class _Crossing:
    """``MNCROS``: the search, along a line, for where the minimum is a given height."""

    def __init__(self, m: State, line: list[tuple[int, float, float]]) -> None:
        self.m, self.line = m, line
        self.lowest, self.aim = m.amin, m.amin + m.up
        self.close, self.near = m.up * 0.01, 0.01
        #: The first two points of a MINOS error are not of the search: the minimum is one.
        self.taken = 2 if len(line) == 1 else 1
        self.furthest = 100.0
        for outer, middle, way in line:
            if m.kind[outer] > 1 and way != 0:
                edge = m.high[outer] if way > 0 else m.low[outer]
                self.furthest = min(self.furthest, (edge - middle) / way)

    def minimum(self, along: float) -> float:
        """``MNEVAL``: the function so far along, minimised over the free parameters."""
        m = self.m
        for outer, middle, way in self.line:
            m.u[outer] = fmuladd(along, way, middle)
        value = m.at(m.x)
        if not m.npar:
            return value
        m.inner, m.amin, m.exhausted = 1, value, False
        migrad(m)
        m.inner = 0
        if m.converged < 1:
            raise _Ended(LOST)
        return m.amin

    def point(self, along: float, limited: bool | None = None) -> Point:
        """The minimum there, no further than a limit; the end, where it is low even there."""
        if limited is None:
            limited = along > self.furthest
            along = min(along, self.furthest)
        value = self.minimum(along)
        if limited and value <= self.aim:
            raise _Ended(LIMIT)
        self.taken += 1
        return along, value

    def tolerance(self, along: float) -> None:
        self.near = abs(along) * 0.01 if abs(along) > 1 else 0.01

    def search(self) -> tuple[float, int]:
        """How far along the crossing is, and how the search ended."""
        self.along = 0.0
        try:
            self._search()
        except _Ended as end:
            return self.along, end.how
        return self.along, FOUND

    def _search(self) -> None:
        """Two points, as many as it takes for a line to rise, then parabolas."""
        first = self.point(0.0, self.furthest < self.near)
        height = max(first[1], fmuladd(self.m.up, 0.1, self.lowest))
        self.along = math.sqrt(self.m.up / (height - self.lowest)) - 1
        if abs(height - self.aim) < self.close:
            return
        self.along = min(max(self.along, -0.5), 1.0)
        self.along = min(self.along, self.furthest) if self.along > self.furthest else self.along
        # a limit reached by the second point is a limit all the same
        second_point = self._at(self.along)
        points = self._rising([first, second_point])
        found = self._straight(points)
        if found is not None:
            self._bent(*found)

    def _at(self, along: float) -> Point:
        """The point at ``along``, or at the furthest there may be."""
        found = self.point(along, along >= self.furthest)
        self.along = found[0]
        return found

    def _rising(self, points: list[Point]) -> list[Point]:
        """Two points the line through which goes up: further along until it does."""
        (x0, y0), (x1, y1) = points
        tries = iter(range(1, POINTS - self.taken + 1))
        while not divided(y1 - y0, x1 - x0) > 0:
            number = next(tries, None)
            if number is None:
                self.m.warn("MNCROS    ", "Cannot find slope of the right sign")
                raise _Ended(LOST)
            x0, y0 = x1, y1
            x1, y1 = self._next(fmuladd(number, 0.2, x0))
        return [(x0, y0), (x1, y1)]

    def _next(self, along: float) -> Point:
        """The next point of a search, the limit standing for anything beyond it."""
        self.along = min(along, self.furthest)
        return self.point(along)

    def _crossed_by_a_line(self, points: list[Point]) -> bool:
        """Where the line through two points crosses the level; whether that is near enough."""
        (x0, y0), (x1, y1) = points
        self.along = x1 + divided(self.aim - y1, divided(y1 - y0, x1 - x0))
        height = min(abs(self.aim - y0), abs(self.aim - y1))
        width = min(abs(self.along - x0), abs(self.along - x1))
        self.tolerance(self.along)
        return width < self.near and height < self.close

    def _straight(self, points: list[Point]) -> tuple[list[Point], int] | None:
        """Straight lines, until three points lie on both sides of the level."""
        while not self._crossed_by_a_line(points):
            if self.taken >= POINTS:
                raise _Ended(LOST)
            (x0, _), (x1, _) = points
            self.along = min(max(self.along, min(x0, x1) - 1), max(x0, x1) + 1)
            three = [*points, self._next(self.along)]
            best = self._nearest(three)
            below = sum(1 for _, value in three if value < self.aim)
            if below in (1, 2):
                return three, best
            points = self._again(three, best, below)
        return None

    def _nearest(self, points: list[Point]) -> int:
        """Which of three points is nearest the level, the last where there is a tie."""
        off = [abs(value - self.aim) for _, value in points]
        return min((2, 0, 1), key=lambda at: off[at])

    def _again(self, three: list[Point], best: int, below: int) -> list[Point]:
        """Two points to go on from, of three on one side of the level."""
        if best == 2:
            off = [abs(value - self.aim) for _, value in three]
            three[off.index(max(off))] = three[2]
            return three[:2]
        if below == 0:
            raise _Ended(LOST)
        return self._rising_after(three)

    def _rising_after(self, three: list[Point]) -> list[Point]:
        """On from the last two of three points that are all too low."""
        (x0, y0) = three[2]
        for number in range(1, POINTS - self.taken + 1):
            x1, y1 = self._next(fmuladd(number, 0.2, x0))
            if divided(y1 - y0, x1 - x0) > 0:
                return [(x0, y0), (x1, y1)]
            x0, y0 = x1, y1
        self.m.warn("MNCROS    ", "Cannot find slope of the right sign")
        raise _Ended(LOST)

    def _bent(self, three: list[Point], best: int) -> None:
        """Parabolas through three points, the odd one out replaced each time."""
        while True:
            slope = self._crossed(three)
            self.tolerance(self.along)
            x, y = three[best]
            if abs(self.along - x) < self.near and abs(y - self.aim) < self.close:
                return
            if self.taken >= POINTS:
                raise _Ended(LOST)
            best = self._inside(three, slope)
            three[best] = self._next(self.along)

    def _crossed(self, three: list[Point]) -> float:
        """Where the parabola crosses the level going up, and how steeply."""
        c0, c1, c2 = parabola([p[0] for p in three], [p[1] for p in three])
        square = fmuladd(c1, c1, -(c2 * 4 * (c0 - self.aim)))
        if square <= 0:
            raise _Ended(LOST)
        root = math.sqrt(square)
        crossings = [(-c1 + root) / (c2 * 2), (-c1 - root) / (c2 * 2)]
        slopes = [fmuladd(x * 2, c2, c1) for x in crossings]
        which = 1 if slopes[1] > 0 else 0
        self.along = crossings[which]
        return slopes[which]

    def _inside(self, three: list[Point], slope: float) -> int:
        """Hold the next point between the two nearest the level; which point is not one."""
        above = sorted((i for i in range(3) if three[i][1] > self.aim), key=lambda i: three[i][1])
        below = sorted((i for i in range(3) if three[i][1] <= self.aim), key=lambda i: -three[i][1])
        right, left = above[0], below[0]
        out = 3 - right - left
        if max(abs(y - self.aim) for _, y in three) > abs(three[out][1] - self.aim) * 10:
            self.along = self.along * 0.5 + (three[right][0] + three[left][0]) * 0.25
        self._held(three[left][0], three[right][0], slope)
        return out

    def _held(self, left: float, right: float, slope: float) -> None:
        small = self.near * 0.1
        if slope * small > self.close:
            small = self.close / slope
        low, high = left + small, right - small
        self.along = min(max(self.along, low), high) if low <= high else (low + high) * 0.5


def ensure_matrix(m: State) -> None:
    """``MNCUVE``: a minimum and an error matrix, found now where there are none."""
    if m.converged < 1:
        m.say(f" FUNCTION MUST BE MINIMIZED BEFORE CALLING {m.where}")
        m.apsi = m.epsi
        migrad(m)
    if m.covariance < 3:
        second(m)
        errors(m)


class _Kept:
    """The minimum as it was before parameters were fixed away from it, to go back to."""

    def __init__(self, m: State) -> None:
        self.values: dict[str, Any] = {
            name: getattr(m, name)
            for name in ("edm", "amin", "covariance", "converged", "change")
        }
        self.settings = {"strategy": m.strategy, "max_calls": m.max_calls}
        self.x, self.werr, self.globcc = list(m.x), list(m.werr), list(m.globcc)
        self.v = [list(row) for row in m.v]

    def restore(self, m: State, fixed: int) -> None:
        """Release what was fixed, and have everything as it was."""
        m.inner = 1
        for _ in range(fixed):
            release(m)
        m.inner = 0
        m.v = [list(row) for row in self.v]
        m.x, m.werr = list(self.x), list(self.werr)
        m.globcc = list(self.globcc)
        m.leave(m.x)
        vars(m).update(self.values)
        self.settle(m)

    def settle(self, m: State) -> None:
        """The settings that a search changes for itself."""
        vars(m).update(self.settings)


class _Minos:
    """The two errors of one parameter."""

    def __init__(self, m: State, outer: int, other: int) -> None:
        self.m, self.outer, self.other = m, outer, other
        self.kept = _Kept(m)
        self.at = m.inside(outer)
        #: The other parameter's value where the error ends, below and above.
        self.ends = {-1: 0.0, 1: 0.0}

    def run(self) -> None:
        """``MNMNOT``: both errors, unless a lower minimum turns up."""
        m, at = self.m, self.at
        m.lower_found = False
        m.apsi = m.epsi * 0.5
        m.xt = list(m.x)
        m.erp[at] = m.ern[at] = 0.0
        m.leave(m.x)
        self.middle, self.width = m.u[self.outer], m.werr[at]
        if m.kind[self.outer] == 1:
            m.low[self.outer] = fmuladd(-self.width, 100.0, self.middle)
            m.high[self.outer] = fmuladd(self.width, 100.0, self.middle)
        unit = math.sqrt(m.up / m.v[at][at])
        others = [i for i in range(m.npar) if i != at]
        self.shifts = [unit * m.v[at][i] for i in others]
        self.start = [m.x[i] for i in others]
        fix(m, at)
        self._both()

    def _both(self) -> None:
        m, at = self.m, self.at
        for sign in (1, -1):
            value = self._one(sign)
            if value is None:
                self._fallen_through()
                return
            (m.erp if sign > 0 else m.ern)[at] = value
            if self.other >= 0:
                self.ends[sign] = m.u[self.other]
        self.kept.restore(m, 1)

    def _fallen_through(self) -> None:
        """A lower minimum: everything found so far is of the wrong one."""
        m = self.m
        m.lower_found, m.converged = True, 0
        value = m.u[self.outer]
        m.inner = 1
        release(m)
        m.u[self.outer] = value
        m.enter()
        m.edm, m.inner = BIG_EDM, 0
        self.kept.settle(m)

    def _one(self, sign: int) -> float | None:
        """The error on one side, or nothing where the search came upon a lower minimum."""
        m, outer, name = self.m, self.outer, self.m.names[self.outer]
        word = "POSI" if sign > 0 else "NEGA"
        if m.level > 1:
            m.say(f" DETERMINATION OF {word}TIVE MINOS ERROR FOR PARAMETER {outer + 1} {name}")
        limit = m.calls + self.kept.settings["max_calls"]
        m.strategy = max(self.kept.settings["strategy"] - 1, 0)
        value = min(fmuladd(sign, self.width, self.middle), m.high[outer])
        value = max(value, m.low[outer])
        m.u[outer] = value
        shift = value - self.middle
        along, how = 0.0, LIMIT
        if self._moves(shift, value):
            part = shift / self.width
            m.x = [fmuladd(part, d, x) for x, d in zip(self.start, self.shifts, strict=True)]
            if m.level > 1:
                m.say(f" PARAMETER {outer + 1:4d} SET TO{self.middle:11.3e} + {shift:10.3e} = "
                      f"{value:12.3e}")  # fmt: skip
            m.amin = self.kept.values["amin"]
            m.max_calls = limit - m.calls
            along, how = _Crossing(m, [(outer, value, shift)]).search()
            if self.kept.values["amin"] - m.amin > m.up * 0.01:
                return None
        return self._said(word, how, fmuladd(along, shift, value - self.middle))

    def _moves(self, shift: float, value: float) -> bool:
        """Whether a step away from the minimum is one that arithmetic can tell."""
        size = abs(self.middle) + abs(value)
        return not ((shift == 0 and self.middle == 0) or abs(shift) / size < self.m.epsmac)

    def _said(self, word: str, how: int, error: float) -> float:
        """The error, with a line about one that was not found."""
        m, number, name = self.m, self.outer + 1, self.m.names[self.outer]
        lines = {
            FOUND: f"        THE {word}TIVE MINOS ERROR OF PARAMETER {number:3d}  {name:>10s}, IS "
                   f"{error:12.4e}",
            LIMIT: f"    THE {word}TIVE MINOS ERROR OF PARAMETER {number:3d}, {name} EXCEEDS ITS "
                   "LIMIT.",
            LOST: f"                         {word}TIVE MINOS ERROR NOT CALCULATED FOR PARAMETER "
                  f"{number}",
        }  # fmt: skip
        if m.level >= (2 if how == FOUND else 1):
            m.say(lines[how])
        if m.level > 1:
            m.say("     " + "*" * 74)
        return {FOUND: error, LIMIT: UNDEFINED}.get(how, 0.0)


def _asked(m: State, chosen: list[int]) -> Iterator[int]:
    """The parameters whose errors are wanted: those named, or every free one."""
    if not chosen:
        yield from list(m.free)
    for number in chosen[: min(m.npar, 6)]:
        if number == 0:
            break
        if 0 < number <= len(m.u) and number - 1 in m.free:
            yield number - 1
        else:
            m.say(f" PARAMETER NUMBER {number:3d} NOT A VARIABLE. IGNORED.")


#: The status MINOS ends with, by whether any error was found and whether any was not.
ENDS = {
    (True, False): "SUCCESSFUL",
    (False, True): "FAILURE   ",
    (True, True): "PROBLEMS  ",
}


def minos(m: State, chosen: list[int]) -> None:
    """``MNMNOS``: the errors of the parameters named, by their numbers from one, or of all."""
    if m.npar <= 0:
        m.say(" THERE ARE NO MINOS ERRORS TO CALCULATE.")
        return
    began, found = m.calls, []
    for outer in _asked(m, chosen):
        _Minos(m, outer, -1).run()
        if m.lower_found:
            break
        at = m.inside(outer)
        found += [m.erp[at] > 0, m.ern[at] < 0]
    m.where, m.calls_before = "MINOS   ", began
    if m.lower_found:
        _told_of_a_lower(m)
    elif not found:
        m.status = "UNCHANGED "
        m.say(" THERE ARE NO MINOS ERRORS TO CALCULATE.")
    else:
        m.status = ENDS[any(found), not all(found)]
        if m.level >= 0:
            results(m, 4)
        if m.level >= 2:
            correlations(m, False)


def _told_of_a_lower(m: State) -> None:
    m.status = "NEW MINIMU"
    if m.level >= 0:
        results(m, 4)
    m.say(" NEW MINIMUM FOUND.  GO BACK TO MINIMIZATION STEP.")
    m.say(" " + "=" * 49)
    for indent, width in ((50, 1), (50, 1), (50, 1), (47, 7), (48, 5), (49, 3), (50, 1)):
        m.say(" " * indent + "V" * width)
    m.say("")


class _Contour:
    """``MNCONT``: points round the minimum, in the plane of two parameters."""

    def __init__(self, m: State, pair: tuple[int, int], count: int) -> None:
        self.m, self.pair, self.count = m, pair, count
        self.middle = [m.u[outer] for outer in pair]
        self.points: list[list[float]] = []
        self.scale = [0.0, 0.0]

    def corners(self) -> bool:
        """The four ends of the two parameters' errors, anticlockwise from the left."""
        m, found = self.m, []
        for axis, outer in enumerate(self.pair):
            other = self.pair[1 - axis]
            errors_of = _Minos(m, outer, other)
            errors_of.run()
            at = m.inside(outer)
            for sign, error, edge in ((-1, m.ern[at], m.low), (1, m.erp[at], m.high)):
                if error == UNDEFINED:
                    m.warn("MNContour ", "Contour squeezed by parameter limits.")
                    value = edge[outer]
                elif error * sign <= 0:
                    return False
                else:
                    value = self.middle[axis] + error
                point = [0.0, 0.0]
                point[axis], point[1 - axis] = value, errors_of.ends[sign]
                found.append(point)
        left, right, bottom, top = found
        self.points = [left, bottom, right, top]
        self.scale = [1 / (right[0] - left[0]), 1 / (top[1] - bottom[1])]
        return True

    def widest(self) -> int:
        """After which point the gap to the next is the widest."""
        best, gap = 0, 0.0
        for at, (x, y) in enumerate(self.points):
            nx, ny = self.points[(at + 1) % len(self.points)]
            dx, dy = self.scale[0] * (x - nx), self.scale[1] * (y - ny)
            distance = fmuladd(dx, dx, dy * dy)
            if distance > gap:
                best, gap = at, distance
        return best

    def add(self, lowest: float) -> bool:
        """One more point in the widest gap: opposite its middle, or a quarter along it."""
        m, at = self.m, self.widest()
        (x1, y1), (x2, y2) = self.points[at], self.points[(at + 1) % len(self.points)]
        for share in (0.5, 0.75):
            middle = (fmuladd(share, x1, (1 - share) * x2), fmuladd(share, y1, (1 - share) * y2))
            way = (y2 - y1, x1 - x2)
            factor = max(abs(way[0] * self.scale[0]), abs(way[1] * self.scale[1]))
            way = (way[0] / factor, way[1] / factor)
            m.amin = lowest
            line = [(self.pair[i], middle[i], way[i]) for i in (0, 1)]
            along, how = _Crossing(m, line).search()
            if how <= LIMIT:
                self.points.insert(at + 1, [fmuladd(way[i], along, middle[i]) for i in (0, 1)])
                return True
            if share == 0.5:
                m.warn("MNContour ", "Cannot find midpoint, try closer.")
        if m.level >= 0:
            m.say(" MNCONT CANNOT FIND NEXT POINT ON CONTOUR.  ONLY "
                  f"{len(self.points):3d} POINTS FOUND.")  # fmt: skip
        return False

    def fill(self) -> None:
        """As many points as were asked for, both parameters fixed along the way."""
        m, kept = self.m, _Kept(self.m)
        m.apsi = m.epsi * 0.5
        for outer in self.pair:
            fix(m, m.inside(outer))
        while len(self.points) < self.count and self.add(kept.values["amin"]):
            pass
        m.status = "INCOMPLETE" if len(self.points) < self.count else "SUCCESSFUL"
        self.show(kept.values["amin"])
        kept.restore(m, 2)

    def show(self, lowest: float) -> None:
        m, names = self.m, [self.m.names[outer] for outer in self.pair]
        if m.level >= 0:
            m.say(f" Y-AXIS: PARAMETER {self.pair[1] + 1:3d}  {names[1]}")
            m.curve = ([p[0] for p in self.points][1:], [p[1] for p in self.points][1:])
            m.say(f"                         X-AXIS: PARAMETER {self.pair[0] + 1:3d}  {names[0]}")
        if m.level < 1:
            return
        m.say(f"{len(self.points):5d} POINTS ON CONTOUR.   FMIN={lowest:13.5e}   "
              f"ERRDEF={m.up:11.3g}")  # fmt: skip
        m.say("         " + "".join(names * 2))
        half = (len(self.points) + 1) // 2
        shown = [f" {at + 1:5d}{x:13.5e}{y:13.5e}" for at, (x, y) in enumerate(self.points)]
        for at in range(half):
            right = "         " + shown[at + half] if at + half < len(shown) else ""
            m.say(shown[at] + right)


def _refused(m: State, pair: tuple[int, int], count: int) -> str:
    if any(outer not in m.free for outer in pair) or pair[0] == pair[1]:
        return " INVALID PARAMETER NUMBERS."
    return " LESS THAN FOUR POINTS REQUESTED." if count < 4 else ""


def contour(m: State, pair: tuple[int, int], count: int) -> list[list[float]] | None:
    """Points of the contour ``up`` above the minimum; ``None`` for a request in error."""
    began, found = m.calls, _Contour(m, pair, count) if not _refused(m, pair, count) else None
    if found is None:
        m.say(_refused(m, pair, count))
        m.status = "USER ERROR"
    else:
        m.max_calls = (count + 5) * 100 * (m.npar + 1)
        ensure_matrix(m)
        found.middle = [m.u[outer] for outer in pair]
        m.begin("MNContour ", m.status)
        _introduced(m, pair, count)
        if found.corners():
            found.fill()
        else:
            m.say(" MNCONT UNABLE TO FIND FOUR POINTS.")
            m.status = "FAILED"
        m.u[pair[0]], m.u[pair[1]] = found.middle
    m.where, m.calls_before = "MNContour ", began
    return None if found is None else found.points


def _introduced(m: State, pair: tuple[int, int], count: int) -> None:
    if m.level < 0:
        return
    m.say(f" START MNCONTOUR CALCULATION OF {count:4d} POINTS ON CONTOUR.")
    others = [outer for outer in m.free if outer not in pair]
    if len(others) == 1:
        m.say(f" EACH POINT IS A MINIMUM WITH RESPECT TO PARAMETER {others[0] + 1:3d}  "
              f"{m.names[others[0]]}")  # fmt: skip
    elif others:
        m.say(" EACH POINT IS A MINIMUM WITH RESPECT TO THE OTHER "
              f"{len(others):3d} VARIABLE PARAMETERS.")  # fmt: skip
