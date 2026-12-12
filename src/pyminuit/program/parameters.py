"""Parameters defined, fixed, released and given limits.

A fixed parameter keeps what was known of it, for when it is released. The error matrix of
those left is not a piece of the old one: fixing a parameter narrows what correlates with it.
"""

from __future__ import annotations

from ..minuit2.fma import fmuladd
from .state import COLUMNS, State, divided

__all__ = ["define", "fix", "fixed_at", "release", "set_limits"]

#: Limits further apart than this are not worth having.
TOO_FAR = 1e7


def _announce(m: State, outer: int, name: str, value: float, step: float,
              limits: tuple[float, float]) -> None:  # fmt: skip
    if m.level < 0:
        return
    if m.heading:
        m.say(" PARAMETER DEFINITIONS:")
        m.say("    NO.   NAME         VALUE      STEP SIZE      LIMITS")
        m.heading = False
    line = f" {outer + 1:5d} {name:<10s} {value:13.5e}"
    if step <= 0:
        m.say(f"{line}  constant")
    elif limits == (0, 0):
        m.say(f"{line}{step:13.5e}     no limits")
    else:
        m.say(f"{line}{step:13.5e}  {limits[0]:13.5e}{limits[1]:13.5e}")


def _ordered(m: State, outer: int, value: float,
             limits: tuple[float, float]) -> tuple[float, float]:  # fmt: skip
    """The limits, the lower first, with a warning of anything odd about them."""
    low, high = limits
    if high < low:
        low, high = high, low
        m.warn("PARAM DEF", "PARAMETER LIMITS WERE REVERSED.")
        m.heading = m.heading or m.warnings
    if high - low > TOO_FAR:
        m.warn("PARAM DEF", f"LIMITS ON PARAM{outer + 1} TOO FAR APART.")
        m.heading = m.heading or m.warnings
    danger = (high - value) * (value - low)
    if danger < 0:
        m.warn("PARAM DEF", "STARTING VALUE OUTSIDE LIMITS.")
    if danger == 0:
        m.warn("PARAM DEF", "STARTING VALUE IS AT LIMIT.")
    return low, high


def _refused(m: State, outer: int, step: float, limits: tuple[float, float]) -> bool:
    """Whether a definition cannot be had, having said why."""
    if step <= 0:
        return False
    others = m.npar - (1 if outer in m.free else 0)
    if others >= m.room:
        m.say(" MINUIT USER ERROR.   TOO MANY VARIABLE PARAMETERS.")
        return True
    if limits != (0, 0) and limits[0] == limits[1]:
        m.say(" USER ERROR IN MINUIT PARAMETER")
        m.say(" DEFINITION")
        m.say(" UPPER AND LOWER LIMITS EQUAL.")
        return True
    return False


def define(m: State, outer: int, name: str, value: float, step: float,
           limits: tuple[float, float] = (0, 0)) -> int:  # fmt: skip
    """``MNPARM``: a parameter by its number, anew or over again; 1 where it is refused.

    No step makes a constant of it, and two limits of zero are none.
    """
    if not 0 <= outer < 2 * m.room:
        m.say(f" MINUIT USER ERROR.  PARAMETER NUMBER IS {outer + 1:3d}  "
              f"ALLOWED RANGE IS ONE TO {2 * m.room:4d}")  # fmt: skip
        return 1
    was_fixed = fixed_at(m, outer) >= 0
    if was_fixed:
        m.warn("PARAM DEF", "REDEFINING A FIXED PARAMETER.")
        release(m, outer)
    _announce(m, outer, name, value, step, limits)
    if _refused(m, outer, step, limits):
        return 1
    m.begin("PARAMETR", "NEW VALUES")
    _stored(m, outer, name, value, step, limits)
    m.reset(1)
    _placed(m, outer, step)
    if was_fixed and step > 0:
        fix(m, m.inside(outer))
    return 0


def _stored(m: State, outer: int, name: str, value: float, step: float,
            limits: tuple[float, float]) -> None:  # fmt: skip
    """What a definition says, with room made for numbers passed over."""
    limited = step > 0 and limits != (0, 0)
    if limited:
        limits = _ordered(m, outer, value, limits)
    for _ in range(len(m.u), outer + 1):
        for column, nothing in ((m.u, 0.0), (m.low, 0.0), (m.high, 0.0), (m.gin, 0.0)):
            column.append(nothing)
        m.kind.append(-1)
        m.names.append(")UNDEFINED")
    m.names[outer], m.u[outer] = name, value
    m.low[outer], m.high[outer] = limits
    m.kind[outer] = 0 if step <= 0 else 4 if limited else 1


def _placed(m: State, outer: int, step: float) -> None:
    """A parameter among the free ones, in order, with its first guesses - or not among them."""
    at = m.inside(outer)
    if at >= 0:
        m.free.pop(at)
        for column in COLUMNS:
            getattr(m, column).pop(at)
    if step <= 0:
        return
    at = sum(1 for each in m.free if each < outer)
    m.free.insert(at, outer)
    x, value = m.to_inner(m.u[outer], outer)
    above = abs(m.to_inner(value + step, outer)[0] - x)
    below = abs(m.to_inner(value - step, outer)[0] - x)
    width = (above + below) * 0.5
    gstep = max(m.epsma2 * 8 * abs(x), width * 0.1)
    if m.kind[outer] > 1:
        gstep = -min(gstep, 0.5)
    g2 = divided(m.up * 2, width * width)
    guesses = {"x": x, "xt": x, "dirin": width, "werr": step, "grd": g2 * width, "g2": g2,
               "gstep": gstep}  # fmt: skip
    for column in COLUMNS:
        getattr(m, column).insert(at, guesses[column])


def fixed_at(m: State, outer: int) -> int:
    """Where a parameter is among the fixed ones, or -1."""
    return next((at for at, each in enumerate(m.fixed) if each[0] == outer), -1)


def fix(m: State, at: int) -> None:
    """``MNFIXP``: a free parameter fixed where it is, and the error matrix of the rest."""
    kept = {column: getattr(m, column).pop(at) for column in COLUMNS}
    m.fixed.append((m.free.pop(at), kept))
    if m.covariance <= 0 or not m.npar:
        return
    m.v = _narrowed(m.v, at)


def _narrowed(v: list[list[float]], at: int) -> list[list[float]]:
    """An error matrix with one parameter fixed, so without what it lent the others."""
    column = [row[at] for row in v]
    share = 1 / column[at]
    rest = [i for i in range(len(column)) if i != at]
    return [[fmuladd(-(column[min(i, j)] * column[max(i, j)]), share, v[i][j]) for j in rest]
            for i in rest]  # fmt: skip


def release(m: State, outer: int | None = None) -> None:
    """``MNFREE``: one parameter released, or the last one fixed."""
    if not m.fixed:
        m.say(" CALL TO MNFREE IGNORED.  THERE ARE NO FIXED PARAMETERS")
        m.enter()
        return
    at = len(m.fixed) - 1 if outer is None else fixed_at(m, outer)
    which, kept = m.fixed.pop(at)
    place = sum(1 for each in m.free if each < which)
    m.free.insert(place, which)
    kept["dirin"] = kept["werr"]
    for column in COLUMNS:
        getattr(m, column).insert(place, kept[column])
    m.doubt()
    if m.level - m.inner >= 1:
        m.say(" " * 19 + f"PARAMETER {which + 1:4d}  {m.names[which]} RESTORED TO VARIABLE.")
    m.enter()


def set_limits(m: State, number: int, low: float, high: float) -> None:
    """``SET LIMITS``: of one parameter, or of all for number 0; two the same take them away."""
    m.begin("SET LIM ", "NO CHANGE ")
    low, high = min(low, high), max(low, high)
    changed = False
    if number == 0:
        for outer in range(len(m.u)):
            if m.kind[outer] > 0 and not (m.kind[outer] == 1 and low == high):
                changed = _limit_free(m, outer, low, high) or changed
    elif 0 < number <= 2 * m.room:
        changed = _limit_one(m, number - 1, low, high)
    if changed:
        m.status = "NEW LIMITS"
        m.enter()
        m.reset(1)


def _limit_free(m: State, outer: int, low: float, high: float) -> bool:
    """One of all the parameters; a fixed one is left as it is."""
    at = m.inside(outer)
    if at < 0:
        if m.level >= 0:
            m.say(f"           LIMITS NOT CHANGED FOR FIXED PARAMETER:{outer + 1:4d}")
        return False
    if low == high:
        if m.level > 0:
            m.say(f" LIMITS REMOVED FROM PARAMETER  :{outer + 1:3d}")
        m.gstep[at] = abs(m.gstep[at] * m.slope(at))
        m.kind[outer] = 1
        return True
    _limited(m, outer, low, high)
    m.gstep[at] = -0.1
    return True


def _limited(m: State, outer: int, low: float, high: float) -> None:
    m.low[outer], m.high[outer], m.kind[outer] = low, high, 4
    if m.level > 0:
        m.say(f" PARAMETER {outer + 1:3d} LIMITS SET TO  {low:15.5g}{high:15.5g}")


def _limit_one(m: State, outer: int, low: float, high: float) -> bool:
    if not m.known(outer) or m.kind[outer] == 0:
        m.say(f" PARAMETER {outer + 1:3d} IS NOT VARIABLE.")
        return False
    at = m.inside(outer)
    if at < 0:
        m.say(f" REQUEST TO CHANGE LIMITS ON FIXED PARAMETER:{outer + 1:3d}")
    kept = m.fixed[fixed_at(m, outer)][1] if at < 0 else None
    if low != high:
        _limited(m, outer, low, high)
        _stepped(m, at, kept, -0.1)
        return True
    if m.kind[outer] == 1:
        m.say(f" NO LIMITS SPECIFIED.  PARAMETER {outer + 1:3d} IS ALREADY UNLIMITED.  NO CHANGE.")
        return False
    _unlimited(m, outer, at, kept)
    return True


def _unlimited(m: State, outer: int, at: int, kept: dict[str, float] | None) -> None:
    """Limits taken away from one parameter, whose step was of an angle until now."""
    if m.level > 0:
        m.say(f" LIMITS REMOVED FROM PARAMETER  {outer + 1:2d}")
    if kept is not None:
        _stepped(m, at, kept, abs(kept["gstep"]))
    else:
        slope = max(m.slope(at), 0.01)
        _stepped(m, at, kept, abs(m.gstep[at] * slope))
        m.grd[at] *= slope
    m.kind[outer] = 1


def _stepped(m: State, at: int, kept: dict[str, float] | None, step: float) -> None:
    """The step of a parameter's derivative, free or set aside."""
    if kept is None:
        m.gstep[at] = step
    else:
        kept["gstep"] = step
