"""First and second derivatives by differences, each with a step that suits it.

``MNDERI`` finds the gradient and, beside it, rough second derivatives; ``MNHES1`` refines
the gradient; ``MNHESS`` finds the whole second-derivative matrix and inverts it into the
error matrix, made positive first where it is not (``MNPSDF``).
"""

from __future__ import annotations

import math

from ..minuit2.fma import fmuladd
from .matrix import eigenvalues, inverted
from .state import UNDEFINED, State

__all__ = ["check_gradient", "errors", "first", "make_positive", "second"]

#: By strategy, the most cycles a first derivative takes, and when its step and it have settled.
FIRST = ((2, 0.5, 0.1), (3, 0.3, 0.05), (5, 0.1, 0.02))
#: The same for a second derivative.
SECOND = ((3, 0.5, 0.1), (5, 0.3, 0.05), (7, 0.1, 0.02))
#: The cycles that refine a first derivative.
REFINING = (1, 2, 6)


def _pair(m: State, at: int, step: float) -> tuple[float, float]:
    """The function a step either side of where one parameter is."""
    here = m.x[at]
    m.x[at] = here + step
    above = m.at(m.x)
    m.x[at] = here - step
    below = m.at(m.x)
    m.x[at] = here
    return above, below


def first(m: State) -> None:
    """``MNDERI``: the gradient, and rough second derivatives, where the parameters are."""
    m.first_call()
    if m.gradient:
        for at, outer in enumerate(m.free):
            m.grd[at] = m.gin[outer]
            if m.kind[outer] > 1:
                half = (m.high[outer] - m.low[outer]) * 0.5
                m.grd[at] = m.gin[outer] * (half * math.cos(m.x[at]))
        return
    for at in range(m.npar):
        _first_of(m, at)
    m.leave(m.x)


def _first_step(m: State, at: int, best: float) -> float:
    """``best``, held between what moved the function last and what arithmetic can tell."""
    step = max(best, abs(m.gstep[at] * 0.1))
    if m.gstep[at] < 0 and step > 0.5:
        step = 0.5
    step = min(step, abs(m.gstep[at]) * 10)
    return max(step, abs(m.epsma2 * m.x[at]) * 8)


def _first_of(m: State, at: int) -> None:
    cycles, settled, agreed = FIRST[m.strategy]
    least = m.epsma2 * 8 * (abs(m.amin) + m.up)
    floor = m.epsma2 + abs(m.grd[at] * m.epsma2)
    before = 0.0
    for _ in range(cycles):
        step = _first_step(m, at, math.sqrt(least / (abs(m.g2[at]) + floor)))
        if abs((step - before) / step) < settled:
            return
        before = step
        m.gstep[at] = math.copysign(step, m.gstep[at] or -1.0)
        above, below = _pair(m, at, step)
        old = m.grd[at]
        m.grd[at] = (above - below) / (step * 2)
        m.g2[at] = (above + below - m.amin * 2) / (step * step)
        if abs(old - m.grd[at]) / (abs(m.grd[at]) + least / step) < agreed:
            return


def _refine(m: State) -> None:
    """``MNHES1``: each first derivative again with smaller steps, and how far off it is."""
    for at in range(m.npar):
        m.dgrd[at] = _refined(m, at)
    m.leave(m.x)


def _refining_step(m: State, at: int, smallest: float) -> float:
    least = m.epsma2 * 4 * (abs(m.amin) + m.up)
    floor = m.epsma2 + abs(m.grd[at] * m.epsma2)
    step = min(abs(m.gstep[at]) * 0.2, math.sqrt(least / (abs(m.g2[at]) + floor)))
    return max(step, smallest)


def _refined(m: State, at: int) -> float:
    smallest = m.epsma2 * 4 * abs(m.x[at])
    step = _refining_step(m, at, smallest)
    change = 1e4
    old = new = blur = 0.0
    for cycle in range(REFINING[m.strategy]):
        above, below = _pair(m, at, step)
        old, new = m.grd[at], (above - below) / (step * 2)
        blur = m.epsmac * (abs(above) + abs(below)) / step
        if new == 0:
            break
        moved = abs((old - new) / new)
        if moved > change and cycle:
            break
        change = moved
        m.grd[at] = new
        m.gstep[at] = math.copysign(step, m.gstep[at] or -1.0)
        if change < 0.05 or abs(old - new) < blur or step < smallest:
            break
        step *= 0.2
    return max(blur, abs(old - new))


def _moved(m: State, at: int, step: float) -> tuple[float, float, float] | None:
    """A step, lengthened until the function changes along it, and the function either side."""
    for _ in range(5):
        above, below = _pair(m, at, step)
        if (above + below - m.amin * 2) * 0.5 != 0:
            return step, above, below
        if m.gstep[at] < 0:
            if step >= 0.5:
                return None
            step *= 10
            step = 0.51 if step > 0.5 else step
        else:
            step *= 10
    return None


def _improvised(m: State, at: int) -> None:
    """A second derivative from the parameter's error, where there is none to start from."""
    m.warn("HESSE", f"Second derivative enters zero, param {m.free[at] + 1}")
    error = m.inner_error(at)
    m.g2[at] = m.up / (error * error)


def _second_of(m: State, at: int, aim: float, above_all: list[float]) -> bool:
    """One parameter's own second derivative; false where the function does not change."""
    cycles, settled, agreed = SECOND[m.strategy]
    if m.g2[at] == 0:
        _improvised(m, at)
    smallest = m.epsma2 * 8 * abs(m.x[at])
    step = abs(m.gstep[at])
    for _ in range(cycles):
        found = _moved(m, at, step)
        if found is None:
            m.warn("HESSE", f"Second derivative zero for parameter{m.free[at] + 1}")
            return False
        step, above, below = found
        old = m.g2[at]
        m.g2[at] = (above + below - m.amin * 2) * 0.5 * 2 / (step * step)
        m.grd[at] = (above - below) / (step * 2)
        m.gstep[at] = math.copysign(step, m.gstep[at] if m.gstep[at] > 0 else -1.0)
        m.dirin[at], above_all[at] = step, above
        last, step = step, math.sqrt(aim * 2 / abs(m.g2[at]))
        if m.gstep[at] < 0:
            step = min(step, 0.5)
        step = max(step, smallest)
        if abs((step - last) / step) < settled or abs((m.g2[at] - old) / m.g2[at]) < agreed:
            break
        step = max(min(step, last * 102), last * 0.1)
    m.v[at][at] = m.g2[at]
    return True


def _mixed(m: State, above: list[float]) -> None:
    """The second derivatives across every two parameters."""
    for i in range(m.npar):
        for j in range(i):
            xi, xj = m.x[i], m.x[j]
            m.x[i], m.x[j] = xi + m.dirin[i], xj + m.dirin[j]
            both = m.at(m.x)
            m.x[i], m.x[j] = xi, xj
            m.v[i][j] = m.v[j][i] = (both + m.amin - above[i] - above[j]) / (
                m.dirin[i] * m.dirin[j]
            )


def second(m: State) -> None:
    """``MNHESS``: the error matrix, from all the second derivatives."""
    m.first_call()
    if m.level >= 2:
        m.say("   START COVARIANCE MATRIX CALCULATION.")
    m.begin("HESSE   ", "OK        ")
    n = m.npar
    m.amin = m.at(m.x)
    aim = math.sqrt(m.epsma2) * (abs(m.amin) + m.up)
    m.v = [[0.0] * n for _ in range(n)]
    above = [0.0] * n
    if not all(_second_of(m, at, aim, above) for at in range(n)) or not _inverted(m, above):
        _diagonal(m)


def _inverted(m: State, above: list[float]) -> bool:
    """The whole matrix, made positive and inverted; false where it cannot be."""
    m.leave(m.x)
    if m.strategy > 0:
        _refine(m)
    m.covariance, m.change = 3, 0.0
    _mixed(m, above)
    m.leave(m.x)
    make_positive(m)
    inverse = inverted(m.v)
    if inverse is None:
        m.warn("HESSE", "Matrix inversion fails.")
        return False
    m.edm = 0.0
    for i in range(m.npar):
        for j in range(i):
            twice = inverse[i][j] * 2
            m.edm = fmuladd(m.grd[i] * twice, m.grd[j], m.edm)
            m.v[i][j] = m.v[j][i] = twice
        m.v[i][i] = inverse[i][i] * 2
        m.edm = fmuladd(inverse[i][i], m.grd[i] * m.grd[i], m.edm)
    if m.level >= 1 and m.covariance == 3 and not m.inner:
        m.say(" COVARIANCE MATRIX CALCULATED SUCCESSFULLY")
    return True


def _diagonal(m: State) -> None:
    """What is left where the matrix could not be had: each parameter's own error."""
    m.covariance, m.change, m.status = 1, 1.0, "FAILED    "
    if m.level >= 0:
        m.say("  MNHESS FAILS AND WILL RETURN DIAGONAL MATRIX. ")
    for i in range(m.npar):
        m.v[i] = [0.0] * m.npar
        m.v[i][i] = 2 / (m.g2[i] if m.g2[i] > 0 else 1)


def make_positive(m: State) -> None:
    """``MNPSDF``: enough added to the matrix's diagonal to make it positive."""
    n, least = m.npar, max(1e-6, m.epsma2)
    _positive_diagonal(m, least)
    scale = [1 / math.sqrt(m.v[i][i]) for i in range(n)]
    scaled = [[m.v[i][j] * scale[i] * scale[j] for j in range(n)] for i in range(n)]
    found = eigenvalues(scaled, least)
    smallest, largest = min(found, default=0.0), max([1.0, *map(abs, found[-1:])])
    if (smallest <= 0 and m.warnings) or m.level >= 2:
        m.say(" EIGENVALUES OF SECOND-DERIVATIVE MATRIX:")
        m.say("       " + "".join(f" {value:11.4e}" for value in found))
    if smallest > least * largest:
        return
    _forced(m, fmuladd(largest, 0.001, -smallest))


def _positive_diagonal(m: State, least: float) -> None:
    """The same added to every element of the diagonal, where one of them is not positive."""
    diagonal = [m.v[i][i] for i in range(m.npar)]
    for i, value in enumerate(diagonal):
        if value <= 0:
            m.warn(m.where, f"Negative diagonal element {i + 1} in Error Matrix")
    if min(diagonal, default=1.0) > 0:
        return
    added = least + 1 - min(diagonal)
    m.warn(m.where, f"{added:g} added to diagonal of error matrix")
    for i in range(m.npar):
        m.v[i][i] += added


def _forced(m: State, added: float) -> None:
    m.covariance = 2 if m.covariance == 3 else m.covariance
    for i in range(m.npar):
        m.v[i][i] *= added + 1
    m.status = "NOT POSDEF"
    m.warn(m.where, f"MATRIX FORCED POS-DEF BY ADDING {added:f} TO DIAGONAL.")


def errors(m: State) -> None:
    """``MNWERR``: each parameter's error and global correlation, from the error matrix."""
    if m.covariance < 1:
        return
    for at, outer in enumerate(m.free):
        m.werr[at] = _outer_error(m, at, outer)
    inverse = inverted(m.v)
    for at in range(m.npar):
        share = inverse[at][at] * m.v[at][at] if inverse is not None else 1.0
        m.globcc[at] = 0.0 if 0 <= share <= 1 else math.sqrt(1 - 1 / share)


def _outer_error(m: State, at: int, outer: int) -> float:
    step = math.sqrt(abs(m.v[at][at] * m.up))
    if m.kind[outer] <= 1:
        return step
    low, width = m.low[outer], m.high[outer] - m.low[outer]
    up = fmuladd(0.5 * (math.sin(m.x[at] + step) + 1), width, low) - m.u[outer]
    down = fmuladd(0.5 * (math.sin(m.x[at] - step) + 1), width, low) - m.u[outer]
    if step > 1:
        up = width
    return 0.5 * (abs(up) + abs(down))


def check_gradient(m: State, forced: bool) -> None:
    """``SET GRADIENT``: the function's own gradient is used, if it agrees with Minuit's."""
    m.gradient = True
    if forced:
        return
    m.gin[:] = [UNDEFINED] * len(m.gin)
    m.leave(m.x)
    m.evaluate(2)
    first(m)
    given, missing = list(m.grd), [m.gin[outer] == UNDEFINED for outer in m.free]
    m.gradient = False
    kept, m.strategy = m.strategy, 2
    _refine(m)
    m.strategy = kept
    m.say(" CHECK OF GRADIENT CALCULATION IN FCN")
    m.say("            PARAMETER      G(IN FCN)   G(MINUIT)  DG(MINUIT)   AGREEMENT")
    m.gradient = True
    for at, outer in enumerate(m.free):
        word = "GOOD"
        if abs(given[at] - m.grd[at]) > m.dgrd[at]:
            word, m.gradient = " BAD", False
        if missing[at]:
            word, m.gradient, given[at] = "NONE", False, 0.0
        m.say(f"       {outer + 1:5d}  {m.names[outer]:>10s}{given[at]:12.4e}{m.grd[at]:12.4e}"
              f"{m.dgrd[at]:12.4e}    {word}")  # fmt: skip
    if any(missing):
        m.say("  AGREEMENT=NONE  MEANS FCN DID NOT CALCULATE THE DERIVATIVE")
    if not m.gradient:
        m.say(" MINUIT DOES NOT ACCEPT DERIVATIVE CALCULATIONS BY FCN")
        m.say(" TO FORCE ACCEPTANCE, ENTER *SET GRAD    1*")
