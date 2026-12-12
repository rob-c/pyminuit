"""Minuit's line search, ``MNLINE``: a minimum along a direction, by parabolas.

It spends at most twelve points, and is content well short of the minimum: what MIGRAD wants
of it is a step downhill and not the bottom.
"""

from __future__ import annotations

from .state import State

__all__ = ["minimise_along", "parabola"]

#: The most points a search takes.
POINTS = 12
#: The furthest steps ever taken, forwards and backwards.
FURTHEST, FURTHEST_BACK = 1e3, -100.0

#: A point of the search: how far along, and the function there.
Point = tuple[float, float]
Triple = tuple[float, float, float]


def parabola(xs: list[float], ys: list[float]) -> Triple:
    """``MNPFIT``: the parabola through three points, as its three coefficients."""
    mean = (xs[0] + xs[1] + xs[2]) / 3.0
    x2 = x3 = x4 = y = xy = x2y = 0.0
    for x, t in zip(xs, ys, strict=True):
        s = x - mean
        s2 = s * s
        x2 += s2
        x3 += s * s2
        x4 += s2 * s2
        y += t
        xy += s * t
        x2y += s2 * t
    c0, c1, c2 = _solved((x2, x3, x4), (y, xy, x2y))
    return c0 + mean * (mean * c2 - c1), c1 - mean * 2 * c2, c2


def _solved(powers: Triple, sums: Triple) -> Triple:
    """The parabola about the mean of its points; nothing where two of them are one."""
    x2, x3, x4 = powers
    y, xy, x2y = sums
    a = (3.0 * x4 - x2 * x2) * x2 - 3.0 * (x3 * x3)
    if a == 0:
        return 0.0, 0.0, 0.0
    c2 = (x2 * (3.0 * x2y - x2 * y) - 3.0 * x3 * xy) / a
    c1 = (xy - x3 * c2) / x2
    return (y - x2 * c2) / 3.0, c1, c2


class _Search:
    """One search: its points, its best and the bounds it keeps the next point within."""

    def __init__(self, m: State, start: list[float], fstart: float, step: list[float],
                 toler: float) -> None:  # fmt: skip
        self.m, self.start, self.step, self.toler = m, start, step, toler
        self.points: list[Point] = [(0.0, fstart)]
        self.best: Point = (0.0, fstart)
        self.tolerance = toler
        self.furthest, self.furthest_back = FURTHEST, FURTHEST_BACK
        self.longest = 5.0

    def smallest(self) -> float:
        """The least step that arithmetic can tell from none."""
        ratios = [abs(x / d) for x, d in zip(self.start, self.step, strict=True) if d != 0]
        least = 0.0
        for ratio in ratios:
            least = ratio if least == 0 else min(least, ratio)
        return (least or self.m.epsmac) * self.m.epsma2

    def value(self, along: float) -> float:
        """The function so far along."""
        found = self.m.at([x + along * d for x, d in zip(self.start, self.step, strict=True)])
        self.points.append((along, found))
        return found

    def keep(self, point: Point) -> bool:
        """Whether this is the best point yet."""
        better = point[1] < self.best[1]
        if better:
            self.best = point
        return better

    def bound(self, along: float) -> None:
        """A point that was no better bounds the search on its side of the best."""
        if along > self.best[0]:
            self.furthest = min(self.furthest, along - self.tolerance)
        if along < self.best[0]:
            self.furthest_back = max(self.furthest_back, along + self.tolerance)

    def downhill(self, slope: float) -> bool:
        """Steps shortened until one goes down; whether there is more to search after it."""
        least = self.smallest()
        _, fstart = self.points[0]
        first = last = self.value(1.0)
        self.keep((1.0, first))
        along = 1.0
        while True:
            along = self._vertex(along, last, slope)
            near = abs(along - 1) < self.tolerance
            if along < least or (near and first < fstart) or len(self.points) >= POINTS:
                return False
            if near:
                along = self.tolerance + 1
            last = self.value(along)
            self.keep((along, last))
            if self.best[1] != fstart:
                return True
            self.tolerance = self.toler * along
            self.furthest = self.longest = along - self.tolerance

    def _vertex(self, along: float, last: float, slope: float) -> float:
        """The vertex of the parabola of a slope at the start and a value further on."""
        bend = (last - self.points[0][1] - slope * along) * 2 / (along * along)
        vertex = -slope / bend if bend != 0 else 1.0
        if vertex < 0 or vertex > self.longest:
            vertex = self.longest
        return max(vertex, self.tolerance)

    def refine(self) -> None:
        """Parabolas through three points, the worst of them replaced each time."""
        three = [self.points[0], self.points[-2], self.points[-1]]
        while len(self.points) < POINTS:
            found = self._accepted(self._next(three), three)
            if found is None:
                return
            worst = max(range(3), key=lambda i: three[i][1])
            three[worst] = found
            if not self.keep(found):
                self.bound(found[0])

    def _next(self, three: list[Point]) -> float:
        """Where the parabola through the three is lowest, or far down where it is not bent."""
        best = self.best[0]
        self.longest = max(self.longest, abs(best) * 2)
        _, c1, c2 = parabola([p[0] for p in three], [p[1] for p in three])
        if c2 <= 0:
            falling = c2 * 2 * best + c1 <= 0
            along = best + self.longest if falling else best - self.longest
        else:
            along = min(-c1 / (c2 * 2), best + self.longest)
            along = max(along, best - self.longest)
        if along > self.furthest:
            return self.furthest
        return self.furthest_back if 0 < along < self.furthest_back else along

    def _accepted(self, along: float, three: list[Point]) -> Point | None:
        """The function there, or nearer the best until it is below the worst of the three.

        Nothing, where a point has been there already or there are no more to be had.
        """
        highest = max(p[1] for p in three)
        while True:
            near = max(self.tolerance, abs(self.tolerance * along))
            if any(abs(along - p[0]) < near for p in three) or len(self.points) >= POINTS:
                return None
            found = self.value(along)
            if found < highest:
                return along, found
            if len(self.points) >= POINTS:
                return None
            self.bound(along)
            along = (along + self.best[0]) * 0.5


def minimise_along(m: State, start: list[float], fstart: float, step: list[float], slope: float,
                   toler: float = 0.05) -> None:  # fmt: skip
    """Leave the parameters at the best point found from ``start`` along ``step``."""
    search = _Search(m, start, fstart, step, toler)
    if search.downhill(slope):
        search.refine()
    along, m.amin = search.best
    for at in range(m.npar):
        m.dirin[at] = step[at] * along
        m.x[at] = start[at] + m.dirin[at]
    m.leave(m.x)
