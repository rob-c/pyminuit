"""What Minuit prints of where it is: the parameters with their errors, and the matrices.

The two tables are ``MNPRIN``'s and ``MNMATU``'s, column for column.
"""

from __future__ import annotations

import math

from .derivatives import errors
from .state import BIG_EDM, COVARIANCE, UNDEFINED, State

__all__ = ["correlations", "error_matrix", "results"]

#: The heads of the three columns after a value, upper and lower line, by kind of table.
HEADS = {
    1: (("", "      PHYSICAL", " LIMITS       "),
        ("      ERROR   ", "    NEGATIVE  ", "    POSITIVE  ")),
    2: (("", "    INTERNAL  ", "    INTERNAL  "),
        ("      ERROR   ", "    STEP SIZE ", "      VALUE   ")),
    3: (("", "       STEP   ", "      FIRST   "),
        ("      ERROR   ", "       SIZE   ", "   DERIVATIVE ")),
    4: (("    PARABOLIC ", "        MINOS ", "ERRORS        "),
        ("      ERROR   ", "   NEGATIVE   ", "   POSITIVE   ")),
}  # fmt: skip

#: How many numbers of the error matrix go on a line of 120 columns, and how many correlations.
ACROSS, CORRELATIONS = 11, 16


def _headline(m: State, at: float) -> None:
    """The function's value, where it came from and how near the minimum it is."""
    value = " unknown       " if at == UNDEFINED else f"{at:g}"
    edm = " unknown  " if m.edm == BIG_EDM else f"{m.edm:g}"
    m.say(f" FCN={value} FROM {m.where:>8s}  STATUS={m.status:>10s} "
          f"{m.calls - m.calls_before:6d} CALLS   {m.calls:9d} TOTAL")  # fmt: skip
    matrix = f"    {COVARIANCE[m.covariance]}"
    if m.covariance not in (0, 2) and m.change != 0:
        matrix = f"ERROR MATRIX UNCERTAINTY {min(m.change, 1) * 100:5.1f} per cent"
    m.say(f"                     EDM={edm}    STRATEGY={m.strategy:2d}  {matrix}")


def _minos_error(value: float) -> str:
    if value == 0:
        return " "
    return "   at limit   " if value == UNDEFINED else f"{value:14.5e}"


def _columns(m: State, kind: int, at: int) -> tuple[str, str]:
    """The last two columns of a free parameter's line."""
    outer = m.free[at]
    if kind == 1:
        return f"{m.low[outer]:14.5e}", f"{m.high[outer]:14.5e}"
    if kind == 2:
        return f"{m.dirin[at]:14.5e}", f"{m.x[at]:14.5e}"
    if kind == 4:
        return _minos_error(m.ern[at]), _minos_error(m.erp[at])
    limited = m.kind[outer] > 1 and abs(math.cos(m.x[at])) < 0.001
    return f"{m.dirin[at]:14.5e}", "** at limit **" if limited else f"{m.grd[at]:14.5e}"


def _still(m: State, kind: int, outer: int) -> str:
    """What stands after the value of a parameter that is not free."""
    if m.kind[outer] == 4 and kind == 1:
        return f"     fixed    {m.low[outer]:14.5e}{m.high[outer]:14.5e}"
    return "     fixed    " if m.kind[outer] > 0 else "   constant   "


def _line(m: State, kind: int, outer: int) -> None:
    """One parameter."""
    start = f"{outer + 1:4d}  {m.names[outer]:<10s}{m.u[outer]:14.5e}"
    at = m.inside(outer)
    if at < 0:
        m.say(start + _still(m, kind, outer))
        return
    start += f"{m.werr[at]:14.5e}"
    if kind == 1 and m.kind[outer] <= 1:
        m.say(start)
        return
    first, last = _columns(m, kind, at)
    m.say(f"{start}{first:<14s}{last:<14s}")
    if m.kind[outer] > 1 and kind != 3 and abs(math.cos(m.x[at])) < 0.001:
        m.say("                                 WARNING -   - ABOVE PARAMETER IS AT LIMIT.")


def _heads(m: State, kind: int) -> None:
    """The table's two heading lines, which say what the errors are worth."""
    (head, *upper), lower = HEADS[kind]
    if kind != 4:
        head = (" CURRENT GUESS", "  APPROXIMATE ", "  APPROXIMATE ", "")[m.covariance]
    m.say(f"  EXT PARAMETER              {head:<14s}{upper[0]:<14s}{upper[1]:<14s}")
    m.say("  NO.   NAME      VALUE      {:<14s}{:<14s}{:<14s}".format(*lower))


def results(m: State, kind: int, value: float | None = None) -> None:
    """``MNPRIN``: the minimum, and a line for each parameter.

    ``kind`` says what stands after the errors: 0 no table at all, 1 the limits, 2 the internal
    values, 3 the derivatives, 4 the MINOS errors, and 5 whichever the error matrix is fit for.
    ``value`` is what to give as the function's, which is the minimum's if it is not said.
    """
    if not m.u:
        m.say(" THERE ARE CURRENTLY NO PARAMETERS DEFINED")
        return
    if kind == 5:
        kind = min(m.covariance + 1, 3)
    _headline(m, m.amin if value is None else value)
    if kind == 0:
        return
    _heads(m, kind)
    for outer in filter(m.known, range(len(m.u))):
        _line(m, kind, outer)
    if m.up != m.default_up:
        m.say(f"                               ERR DEF= {m.up:g}")


def error_matrix(m: State, size: int, level: int) -> list[list[float]]:
    """``MNEMAT``: the error matrix of the external values, printed at ``level`` 2."""
    if level >= 2:
        m.say(f" EXTERNAL ERROR MATRIX.    NDIM={size:4d}    NPAR={m.npar:3d}    ERR DEF={m.up:g}")
    n = min(size, m.npar)
    if n < m.npar and level >= 0:
        m.say(" USER-DIMENSIONED  ARRAY EMAT NOT BIG ENOUGH. REDUCED MATRIX CALCULATED.")
    if level >= 1 and n > ACROSS:
        m.say(" ELEMENTS ABOVE DIAGONAL ARE NOT PRINTED.")
    matrix = _external(m, n)
    if level >= 2:
        _show(m, matrix)
    return matrix


def _external(m: State, n: int) -> list[list[float]]:
    slopes = [m.slope(at) for at in range(n)]
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            matrix[i][j] = matrix[j][i] = slopes[i] * m.v[i][j] * slopes[j] * m.up
    return matrix


def _show(m: State, matrix: list[list[float]]) -> None:
    """The matrix's rows, only as far as the diagonal where a whole one does not fit."""
    for i, row in enumerate(matrix):
        shown = row[: i + 1] if len(matrix) >= ACROSS else row
        numbers = [f"{value:10.3e} " for value in shown]
        # each further line of a long row begins again from the row's first number
        for end in range(ACROSS, len(numbers) + ACROSS, ACROSS):
            m.say(" " + "".join(numbers[:end]))


def correlations(m: State, with_errors: bool) -> None:
    """``MNMATU``: the correlations between the free parameters, after the matrix itself."""
    quality = COVARIANCE[m.covariance]
    if m.covariance < 1:
        m.say(quality)
        return
    if m.npar == 0:
        m.say(" MNMATU: NPAR=0")
        return
    if with_errors:
        error_matrix(m, m.room, 2)
        if m.covariance < 3:
            m.say(quality)
    if m.npar <= 1:
        return
    _coefficients(m)
    if m.covariance < 3:
        m.say(f" {quality}")


def _coefficients(m: State) -> None:
    errors(m)
    per_line = CORRELATIONS
    m.say(" PARAMETER  CORRELATION COEFFICIENTS  ")
    m.say("       NO.  GLOBAL" + "".join(f" {outer + 1:6d}" for outer in m.free[:per_line]))
    for i, outer in enumerate(m.free):
        row = [m.v[i][j] / math.sqrt(abs(m.v[i][i] * m.v[j][j])) for j in range(m.npar)]
        numbers = [f" {value:6.3f}" for value in row]
        m.say(f"      {outer + 1:3d}  {m.globcc[i]:7.5f} " + "".join(numbers[:per_line]))
        for start in range(per_line, i + 1, per_line):
            part = numbers[start : start + per_line]
            m.say("                   " + "".join(part))
