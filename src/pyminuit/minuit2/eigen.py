"""The eigenvalues of a symmetric matrix, as ``mneig`` finds them.

Householder's reduction and shifted QL sweeps, which the Fortran, ``TMinuit`` and Minuit2's
``mneigen`` all do alike, operation for operation. The sweeps stop at a tolerance - Minuit2's
is a millionth - so a small eigenvalue is only as good as that, and it is that value, not the
true one, by which a Hessian is made positive definite: an exact solver moves the fit.
"""

from __future__ import annotations

import math

from .fma import fmuladd

__all__ = ["eigenvalues"]

Matrix = list[list[float]]

#: The sum of squares below which a row counts as already reduced.
TINY = 1e-35
#: The most sweeps spent on one eigenvalue, which settles in two or three.
SWEEPS = 100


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
