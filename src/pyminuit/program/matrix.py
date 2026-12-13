"""The inverse Minuit takes of a symmetric matrix; its eigenvalues are :mod:`..minuit2.eigen`'s.

It is the Fortran's own, operation for operation: an inverse differing in its last digit
moves every step that follows it. Where ``TMinuit`` adds a product in one expression the
compiler makes it one rounding on some machines, and :func:`fmuladd` is that.
"""

from __future__ import annotations

import math

from ..minuit2.eigen import eigenvalues
from ..minuit2.fma import fmuladd

__all__ = ["eigenvalues", "inverted"]

Matrix = list[list[float]]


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
