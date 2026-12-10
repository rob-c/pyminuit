"""The linear fitter: least squares solved exactly, for a function linear in its parameters.

``TH1::Fit`` does not hand a ``polN`` to Minuit. ``TLinearFitter`` writes
the chi-square of a function ``f = sum p_k g_k(x)`` as a quadratic in the
parameters, whose minimum is the solution of the normal equations, and
solves them: no starting values, no steps, no tolerance - the parameters,
the chi-square and the covariance are exact to rounding. That is the
answer MIGRAD converges towards, and this gives it for any formula or
model that is linear in its parameters, not only the ones ROOT recognises:
whether it is linear is asked of the function itself, by evaluating it.

The solution is by least squares on the weighted design matrix, which is
the normal equations' answer computed stably; a fixed parameter's term is
moved to the other side first, as ``TLinearFitter::FixParameter`` has it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .binned import _evaluate
from .data import FitData

__all__ = ["design", "solve"]

#: How closely the function must equal its linear expansion to be taken as linear.
TOLERANCE = 1e-9


def design(function: Any, points: Any, values: Any) -> tuple[Any, Any] | None:
    """The offset ``f(x; 0)`` and the columns ``g_k(x)``, or ``None`` if it is not linear.

    Each column is the function with one parameter at one and the others
    at zero, less the offset; the function is linear if it equals the
    offset plus the columns weighted by two quite different parameter sets.
    """
    npar = len(values)
    with np.errstate(all="ignore"):
        offset = _evaluate(function, points, np.zeros(npar))
        columns = np.stack(
            [_evaluate(function, points, np.eye(npar)[k]) - offset for k in range(npar)], axis=1
        )
        trials = (np.asarray(values, dtype=np.float64), 0.75 + 1.25 * np.arange(npar))
        for trial in trials:
            found = _evaluate(function, points, trial)
            expected = offset + columns @ trial
            scale = np.max(np.abs(expected), initial=1.0)
            if not np.all(np.isfinite(found)) or not np.allclose(
                found, expected, rtol=TOLERANCE, atol=TOLERANCE * scale
            ):
                return None
    return offset, columns


#: How many times the trimmed refit is repeated: ROOT stops when the set settles, and in this
#: formulation it settles asymptotically, so a fixed count is both simpler and equivalent to
#: within the tolerance of the fit.
TRIMMING_PASSES = 20


def trimmed(
    data: FitData, basis: tuple[Any, Any], values: Any, fixed: Any, fraction: float
) -> tuple[Any, Any, float]:
    """Least trimmed squares: refit on the best ``fraction`` of the points, until they settle.

    ROOT's ``ROB`` option drops the worst points by a least-trimmed-squares search; the
    fraction defaults to ``(npoints + nparameters + 1) / 2`` when the option names none.
    """
    size = data.size
    keep = size if not fraction else round(fraction * size)
    keep = max(min(keep, size), len(np.asarray(values)) + 1)
    offset, columns = basis
    if keep >= size:  # nothing to trim: the plain least-squares answer is already it
        return solve(data, basis, values, fixed)
    chosen = np.ones(size, dtype=bool)
    params, _covariance, _chi2 = solve(data, basis, values, fixed)
    for _ in range(TRIMMING_PASSES):
        residual = np.abs(data.y - offset - columns @ params)
        order = np.argsort(residual, kind="stable")
        chosen = np.zeros(size, dtype=bool)
        chosen[order[:keep]] = True
        params, _covariance, _chi2 = _on(data, offset, columns, chosen, values, fixed)
    params, covariance, _trimmed = _on(data, offset, columns, chosen, values, fixed)
    #: ROOT reports the chi-square over every point, outliers included, at the trimmed minimum.
    weights = np.ones(data.size) if data.error is None else 1.0 / np.asarray(data.error)
    residual = (np.asarray(data.y) - offset - columns @ params) * weights
    return params, covariance, float(np.sum(residual**2))


def _on(
    data: FitData, offset: Any, columns: Any, chosen: Any, values: Any, fixed: Any
) -> tuple[Any, Any, float]:
    """The least-squares answer for the points ``chosen``, the basis sliced with them."""
    error = None if data.error is None else np.asarray(data.error)[chosen]
    weight = np.ones(int(chosen.sum())) if error is None else 1.0 / error
    free = ~np.asarray(fixed, dtype=bool)
    params = np.asarray(values, dtype=np.float64).copy()
    target = np.asarray(data.y)[chosen] - offset[chosen] - columns[chosen][:, ~free] @ params[~free]
    matrix = columns[chosen][:, free] * weight[:, None]
    solution, *_ = np.linalg.lstsq(matrix, target * weight, rcond=None)
    params[free] = solution
    inverse = np.linalg.pinv(matrix.T @ matrix)
    covariance = np.zeros((len(params), len(params)))
    covariance[np.ix_(free, free)] = inverse
    residual = (np.asarray(data.y)[chosen] - offset[chosen] - columns[chosen] @ params) * weight
    return params, covariance, float(np.sum(residual**2))


def solve(data: FitData, basis: tuple[Any, Any], values: Any, fixed: Any) -> tuple[Any, Any, float]:
    """The parameters, their covariance and the chi-square at the least-squares minimum."""
    offset, columns = basis
    weights = np.ones(data.size) if data.error is None else 1.0 / data.error
    free = ~np.asarray(fixed, dtype=bool)
    params = np.asarray(values, dtype=np.float64).copy()
    target = data.y - offset - columns[:, ~free] @ params[~free]
    matrix = columns[:, free] * weights[:, None]
    solution, *_ = np.linalg.lstsq(matrix, target * weights, rcond=None)
    params[free] = solution
    inverse = np.linalg.pinv(matrix.T @ matrix)
    covariance = np.zeros((len(params), len(params)))
    covariance[np.ix_(free, free)] = inverse
    residual = (data.y - offset - columns @ params) * weights
    return params, covariance, float(np.add.accumulate(np.concatenate(([0.0], residual**2)))[-1])
