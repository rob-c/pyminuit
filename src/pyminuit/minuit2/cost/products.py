"""What Fumili asks of a sum over points: its gradient, and a Hessian of first derivatives.

The second derivative of a sum of squares is twice the sum of the products of the residuals'
first derivatives, and a term with the model's second derivative, which the residuals' signs
all but cancel: Fumili leaves it out, and so needs no second derivative at all. These are
``FitUtil::EvaluateChi2Residual`` and ``EvaluatePoissonBinPdf`` as Fumili sums them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from .binned import Array, Predictor, _pearson_inverse, arithmetic_quiet, running
from .data import FitData

__all__ = ["Products", "Slopes", "chi2_products", "forward", "poisson_products"]

#: The gradient and the Hessian of a sum at a point of its parameters.
Products = Callable[[Array], tuple[list[float], list[list[float]]]]
#: How what is expected at each point changes with each parameter.
Slopes = Callable[[Array], list[Array]]

#: ``SimpleGradientCalculator``'s step: at least so much of a parameter, and no less than
#: eight times its precision of it.
STEP, PRECISION = 2.0e-8, 1.0e-8


def forward(predict: Predictor) -> Slopes:
    """``SimpleGradientCalculator``: one step forward in each parameter, for a model whose own
    derivatives nobody asked for."""

    def slopes(params: Array) -> list[Array]:
        values = np.asarray(params, dtype=np.float64)
        here = predict(values)
        found = []
        for at, value in enumerate(values):
            step = max(STEP * abs(value), 8.0 * PRECISION * (abs(value) + PRECISION))
            there = values.copy()
            there[at] += step
            found.append((predict(there) - here) / step)
        return found

    return slopes


def _summed(slopes: list[Array], pull: Array, bend: Array
            ) -> tuple[list[float], list[list[float]]]:  # fmt: skip
    """``pull`` times each slope, and ``bend`` times each product of two, over the points."""
    size = len(slopes)
    hessian = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i, size):
            hessian[i][j] = hessian[j][i] = running(0.0, bend * slopes[i] * slopes[j])
    return [running(0.0, pull * slope) for slope in slopes], hessian


def chi2_products(data: FitData, predict: Predictor, slopes: Slopes) -> Products:
    """Of :func:`.binned.chi2`: the residuals' slopes, by the error Pearson's has too."""
    inverse = np.ones(data.size) if data.error is None else 1.0 / data.error

    def products(params: Array) -> tuple[list[float], list[list[float]]]:
        f = predict(params)
        weight = _pearson_inverse(data, f) if data.options.exp_errors else inverse
        with arithmetic_quiet(over="ignore", invalid="ignore"):
            leaning = [-weight * slope for slope in slopes(params)]
            return _summed(leaning, 2.0 * np.nan_to_num((data.y - f) * weight), 2.0)

    return products


def poisson_products(data: FitData, predict: Predictor, slopes: Slopes) -> Products:
    """Of :func:`.binned.poisson`: where nothing is expected and something was seen, as steep
    as the root of the largest number."""
    steep = np.where(data.y > 0, np.sqrt(sys.float_info.max), 0.0)

    def products(params: Array) -> tuple[list[float], list[list[float]]]:
        f = np.maximum(predict(params), 0.0)
        above = np.where(f > 0, f, 1.0)
        pull: Any = np.where(f > 0, 1.0 - data.y / above, np.where(data.y > 0, steep, 1.0))
        bend: Any = np.where(f > 0, data.y / (above * above), steep)
        with arithmetic_quiet(over="ignore", invalid="ignore"):
            return _summed(slopes(params), pull, bend)

    return products
