"""Unbinned negative log-likelihood cost functions over arbitrary Python callables."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .binned import GAUSS_NODES, GAUSS_WEIGHTS, Array, Cost, _evaluate, eval_log, running

__all__ = ["unbinned_nll"]


def _normaliser(model: Any, bounds: Sequence[tuple[float, float]]) -> Callable[[Array], float]:
    """Gauss-Legendre integral of ``model(x, params)`` over ``bounds``."""
    grids = [0.5 * (high - low) * GAUSS_NODES + 0.5 * (high + low) for low, high in bounds]
    weights = [0.5 * (high - low) * GAUSS_WEIGHTS for low, high in bounds]
    if len(bounds) == 1:
        points, weight = grids[0], weights[0]
    else:
        mesh = np.meshgrid(*grids, indexing="ij")
        points = np.stack([g.ravel() for g in mesh], axis=1)
        weight = np.prod(np.meshgrid(*weights, indexing="ij"), axis=0).ravel()

    def area(params: Array) -> float:
        return float(np.sum(_evaluate(model, points, params) * weight))

    return area


def unbinned_nll(
    samples: Any,
    model: Any,
    bounds: Sequence[tuple[float, float]] | None = None,
    *,
    extended: bool = False,
) -> Cost:
    """Unbinned negative log-likelihood ``-sum log(f(x_i; p) / norm(p))``.

    When ``bounds`` is given, ``model`` is normalised numerically over ``bounds`` via a
    10-point Gauss-Legendre rule per axis (or, with ``extended=True``, adds ``norm(p)``
    to ``-sum log f(x_i; p)`` as an extended maximum-likelihood cost).
    """
    arr = np.asarray(samples, dtype=np.float64)
    norm = None if bounds is None else _normaliser(model, bounds)
    count = len(arr)

    def cost(params: Array) -> float:
        values = _evaluate(model, arr, params)
        if norm is None:
            return -running(0.0, eval_log(values))
        area = norm(params)
        if area <= 0.0 or not np.isfinite(area):
            return 1e300
        if extended:
            return area - running(0.0, eval_log(values))
        return count * float(np.log(area)) - running(0.0, eval_log(values))

    return cost
