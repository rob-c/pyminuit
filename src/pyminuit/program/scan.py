"""``SCAN``: the function along one parameter, the others where they are."""

from __future__ import annotations

import math

from .printing import results
from .state import State

__all__ = ["bins", "scan"]

#: The points of a scan where no number is given, and the most there may be.
POINTS, MOST = 41, 98


def _width(low: float, high: float, count: int) -> float:
    """A round width - 1, 2, 2.5 or 5 of something - no less than a ``count``-th of the way."""
    width = (high - low) / count
    power = int(math.log10(width))
    if width <= 1:
        power -= 1
    figure = width * math.pow(10, -power)
    rounded = next((each for each in (2.0, 2.5, 5.0) if figure <= each), 0.0)
    return rounded * math.pow(10, power) if rounded else math.pow(10, power + 1)


def bins(low: float, high: float, wanted: int) -> tuple[float, int, float]:
    """``MNBINS``: round bins over a range - the first edge, how many, and their width."""
    low, high = min(low, high), max(low, high)
    if low == high:
        high = low + 1
    count = max(wanted - 1, 1)
    while True:
        width = _width(low, high, count)
        first = int(low / width) - (1 if low / width < 0 else 0)
        last = int(high / width + 1) - (1 if high / width + 1 < 0 else 0)
        number = last - first
        if wanted <= 5 or number * 2 != wanted:
            return width * first, number, width
        count += 1


def _range(m: State, outer: int, calls: int, taken: int) -> tuple[float, float, int] | None:
    """Where a scan starts, its step and its points; nothing for a range outside the limits.

    The step is for ``calls`` points but ``taken`` is how many there are: the round bins of one
    parameter leave their number behind for those after it, as they do in the original.
    """
    low, high = min(m.words[2:4]), max(m.words[2:4])
    limited = m.kind[outer] > 1
    if low == high and not limited:
        error = m.werr[m.inside(outer)]
        start, number, step = bins(m.u[outer] - error, m.u[outer] + error, calls)
        return start, step, number + 1
    if low == high:
        low, high = m.low[outer], m.high[outer]
    elif limited:
        low, high = max(low, m.low[outer]), min(high, m.high[outer])
        if low >= high:
            return None
    return low, (high - low) / (calls - 1), taken


def _along(m: State, outer: int, calls: int, taken: int) -> int:
    """One parameter's scan, and how many points it took."""
    asked = _range(m, outer, calls, taken)
    if asked is None:
        m.say(f" REQUESTED RANGE OUTSIDE LIMITS FOR PARAMETER  {outer + 1}")
        return taken
    at, step, number = asked
    best = m.u[outer]
    xs, ys = [], []
    for _ in range(number):
        m.u[outer] = at
        value = m.evaluate()
        xs.append(at)
        ys.append(value)
        if value < m.amin:
            m.amin, best, m.status = value, at, "IMPROVED  "
        at += step
    m.u[outer] = best
    m.enter()
    if m.level >= 1:
        m.say(f"1SCAN OF PARAMETER NO. {outer + 1},  {m.names[outer]}")
    m.curve = (xs, ys)
    return number


def scan(m: State) -> None:
    """``MNSCAN``: one parameter, or each in turn, kept at its best if that is lower."""
    calls = int(m.words[1] + 0.01)
    calls = min(calls, MOST) if calls > 1 else POINTS
    m.first_call()
    m.status = "NO CHANGE"
    number = int(m.words[0] + 0.1)
    taken = calls
    for outer in [number - 1] if number > 0 else list(m.free):
        taken = _along(m, outer, calls, taken)
    if m.level >= 0:
        results(m, 5)
