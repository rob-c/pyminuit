"""The two pieces of linear algebra Minuit does: an inverse, and eigenvalues.

Both are the Fortran's own, operation for operation: an inverse differing in its last digit
moves every step that follows it. Where ``TMinuit`` adds a product in one expression the
compiler makes it one rounding on some machines, and :func:`fmuladd` is that.
"""

from __future__ import annotations

import math

from ..minuit2.fma import fmuladd

__all__ = ["eigenvalues", "inverted"]

Matrix = list[list[float]]

#: The sum of squares below which a row counts as already reduced.
TINY = 1e-35
#: The most sweeps spent on one eigenvalue, which settles in two or three.
SWEEPS = 100


def inverted(a: Matrix) -> Matrix | None:
    """The inverse of a symmetric matrix, or ``None`` for one that is not positive."""
    n = len(a)
    if not a or any(a[i][i] <= 0 for i in range(n)):
        return None
    scale = [1 / math.sqrt(a[i][i]) for i in range(n)]
    m = _scaled(a, scale)
    for k in range(n):
        if m[k][k] == 0:
            return None
        _pivoted(m, k)
    return _scaled(m, scale)


def _scaled(m: Matrix, scale: list[float]) -> Matrix:
    """A symmetric matrix, by its upper triangle, with its rows and columns scaled."""
    size = range(len(m))
    return [[m[min(i, j)][max(i, j)] * scale[min(i, j)] * scale[max(i, j)] for j in size]
            for i in size]  # fmt: skip


def _pivoted(m: Matrix, k: int) -> None:
    """One parameter swept out of the upper triangle."""
    n = len(m)
    q, pp = [0.0] * n, [1.0] * n
    q[k] = 1 / m[k][k]
    m[k][k] = 0.0
    for j in range(k):
        pp[j] = m[j][k]
        q[j] = m[j][k] * q[k]
        m[j][k] = 0.0
    for j in range(k + 1, n):
        pp[j] = m[k][j]
        q[j] = -m[k][j] * q[k]
        m[k][j] = 0.0
    for j in range(n):
        row, p = m[j], pp[j]
        for i in range(j, n):
            row[i] = fmuladd(p, q[i], row[i])


def _reduced_row(a: Matrix, i: int, off: list[float]) -> None:
    """Householder's reflection of row ``i``, and what it does to the rows above."""
    f = a[i][i - 1]
    rest = 0.0
    for k in range(i - 1):
        rest = fmuladd(a[i][k], a[i][k], rest)
    h = fmuladd(f, f, rest)
    if rest <= TINY:
        off[i] = f
        return
    g = -math.sqrt(h) if f >= 0 else math.sqrt(h)
    off[i] = g
    h = fmuladd(-f, g, h)
    a[i][i - 1] = f - g
    f = 0.0
    for j in range(i):
        column = a[i][j] / h
        g = 0.0
        for k in range(j + 1):
            g = fmuladd(a[j][k], a[i][k], g)
        for k in range(j + 1, i):
            g = fmuladd(a[k][j], a[i][k], g)
        off[j] = g / h
        f = fmuladd(g, column, f)
    _subtracted(a, i, off, f / (h + h))


def _subtracted(a: Matrix, i: int, off: list[float], hh: float) -> None:
    for j in range(i):
        f = a[i][j]
        g = fmuladd(-hh, f, off[j])
        off[j] = g
        for k in range(j + 1):
            a[j][k] = fmuladd(-g, a[i][k], fmuladd(-f, off[k], a[j][k]))


def _rotated(diagonal: list[float], off: list[float], low: int, high: int) -> None:
    """One shifted QL sweep from ``high`` down to ``low``, which splits the matrix there."""
    h = diagonal[high]
    c, s = 1.0, 0.0
    for i in range(high - 1, low - 1, -1):
        g, held = c * off[i], c * h
        off[i + 1], s, c = _rotation(h, off[i], s)
        h = fmuladd(c, diagonal[i], -(s * g))
        diagonal[i + 1] = fmuladd(s, fmuladd(c, g, s * diagonal[i]), held)
    off[low], diagonal[low] = s * h, c * h


def _rotation(h: float, off: float, s: float) -> tuple[float, float, float]:
    """The rotation that takes an element off the diagonal, and what is left there."""
    if abs(h) >= abs(off):
        ratio = off / h
        r = math.sqrt(fmuladd(ratio, ratio, 1.0))
        return s * h * r, ratio / r, 1 / r
    ratio = h / off
    r = math.sqrt(fmuladd(ratio, ratio, 1.0))
    return s * off * r, 1 / r, ratio / r


def _shift(diagonal: list[float], off: list[float], at: int) -> float:
    """What the sweep takes off the diagonal, from the corner's own eigenvalues."""
    p = (diagonal[at + 1] - diagonal[at]) / (off[at] * 2)
    r = math.sqrt(fmuladd(p, p, 1.0))
    return diagonal[at] - off[at] / (p - r if p < 0 else p + r)


def eigenvalues(matrix: Matrix, precision: float) -> list[float]:
    """The eigenvalues of a symmetric matrix, given by its lower triangle, in order."""
    n = len(matrix)
    a = [list(row) for row in matrix]
    off = [0.0] * n
    for i in range(n - 1, 0, -1):
        _reduced_row(a, i, off)
    diagonal = [a[i][i] for i in range(n)]
    off = [*off[1:], 0.0]
    largest = shifted = 0.0
    for at in range(n):
        largest = max(largest, precision * (abs(diagonal[at]) + abs(off[at])))
        shifted = _settled(diagonal, off, at, largest, shifted)
        diagonal[at] += shifted
    return sorted(diagonal)


def _settled(diagonal: list[float], off: list[float], at: int, largest: float,
             shifted: float) -> float:  # fmt: skip
    """Sweeps until one eigenvalue stands alone, and all that has been taken off the rest."""
    n = len(diagonal)
    split = next((m for m in range(at, n) if abs(off[m]) <= largest), at)
    for _ in range(SWEEPS if at + 1 < n else 0):
        if abs(off[at]) <= largest:
            break
        h = _shift(diagonal, off, at)
        for i in range(at, n):
            diagonal[i] -= h
        shifted += h
        _rotated(diagonal, off, at, split)
    return shifted
