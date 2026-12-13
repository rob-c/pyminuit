"""What a fit minimises: ``FitUtil``'s chi-squares and Poisson likelihood, term for term.

* :func:`chi2` is ``EvaluateChi2``: ``((y - f) / e)^2`` summed over the
  points, with ``e`` the point's error - one with ``W`` - or, for Pearson's
  chi-square (``P``), the root of what the function expects, over the
  bin's effective weight when that is ``PW``;
* :func:`effective_chi2` is ``EvaluateChi2Effective``, for a graph with
  errors in x: the error in y widened by the x error times the function's
  slope there - Richardson's derivative, with ROOT's step - and, for
  asymmetric errors, the lower error where the function is below the point
  and the upper where it is above;
* :func:`poisson` is ``EvaluatePoissonLogL``: ``f - y + y log(y / f)`` per
  bin, which with the saturated model's constant is half Baker and
  Cousins's chi-square, and ``WL``'s weighted version of it; without the
  ``f - y`` it is the multinomial likelihood of ``MULTI``.

A term that comes out infinite or NaN is capped at ``DBL_MAX / n``, as ROOT
caps it, and the terms are added in order, as ROOT's loop adds them - or, with
the threads :func:`threads` tells of, in as many pieces as there are threads
and then piece by piece, as ROOT adds them under ``EnableImplicitMT``. The
function is evaluated at the bin centres, or integrated over each bin with
``I`` - a 21-point Gauss-Kronrod rule on the bin in one dimension, the
10-point Gauss rule on each axis of it in more, where ROOT's integrator is
adaptive and would agree to its tolerance of 1e-9 - and multiplied by the
bin's size with ``WIDTH``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any

import numpy as np

from .data import ASYM_ERROR, FitData

__all__ = [
    "Array",
    "Cost",
    "GRADIENT_STEP",
    "GAUSS_NODES",
    "GAUSS_WEIGHTS",
    "KRONROD_NODES",
    "KRONROD_WEIGHTS",
    "PRECISION",
    "Predictor",
    "STEP_FRACTION",
    "TINY",
    "chi2",
    "chi2_gradient",
    "chi2_hessian",
    "effective_chi2",
    "eval_log",
    "use_fused_arrays",
    "poisson",
    "poisson_gradient",
    "poisson_hessian",
    "running",
    "threads",
    "use_quiet",
]

Array = Any
Cost = Callable[[Array], float]
Gradient = Callable[[Array], Array]
Hessian = Callable[[Array], list[list[float]]]

#: Half-interval Kronrod 21-point rule nodes and weights on [-1, 1].
KRONROD_NODES = (
    0.995657163025808080735527280689003,
    0.973906528517171720077964012084452,
    0.930157491355708226001207180059508,
    0.865063366688984510732096688423493,
    0.780817726586416897063717578345042,
    0.679409568299024406234327365114874,
    0.562757134668604683339000099272694,
    0.433395394129247190799265943165784,
    0.294392862701460198131126603103866,
    0.148874338981631210884826001129720,
    0.0,
)
KRONROD_WEIGHTS = (
    0.011694638867371874278064396062192,
    0.032558162307964727478818972459390,
    0.054755896574351996031381300244580,
    0.075039674810919952767043140916190,
    0.093125454583697605535065465083366,
    0.109387158802297641899210590325805,
    0.123491976262065851077808771084993,
    0.134709217311473325928054001771707,
    0.142775938577060080797094273138717,
    0.147739104901338491374841515972068,
    0.149445554002916905664936468389821,
)
_NODES = np.concatenate(
    [-np.asarray(KRONROD_NODES[:-1]), [0.0], np.asarray(KRONROD_NODES[-2::-1])]
)
_KRONROD = np.concatenate(
    [np.asarray(KRONROD_WEIGHTS[:-1]), [KRONROD_WEIGHTS[-1]], np.asarray(KRONROD_WEIGHTS[-2::-1])]
)

_QUIET_FN: Callable[..., Any] = np.errstate


def use_quiet(factory: Callable[..., Any]) -> None:
    """Install a custom errstate context manager factory (e.g. a nested no-op guard)."""
    global _QUIET_FN
    _QUIET_FN = factory


def arithmetic_quiet(**how: Any) -> Any:
    """Suppress NumPy floating-point warnings through the installed context factory."""
    return _QUIET_FN(**how)


#: How many threads a sum over the points is shared between, as :func:`threads` says.
_THREADS = [0]
#: The points each thread is given at the least, once there are as many for every one.
SHARE = 1000


@contextmanager
def threads(count: int) -> Iterator[None]:
    """What is minimised inside sums as ROOT's ``count`` threads would; none is one sum.

    Nothing here runs on a thread: it is the order of the additions that shows, since the last
    digits of a minimum, and all of those of its EDM, are the rounding of them."""
    before, _THREADS[0] = _THREADS[0], int(count)
    try:
        yield
    finally:
        _THREADS[0] = before


def _shared(terms: Array) -> float:
    """``MapReduce``'s sum: of ``setAutomaticChunking``'s pieces, each summed in order, and
    then of the sums."""
    size, count = len(terms), _THREADS[0]
    if count < 1 or not size:
        return running(0.0, terms)
    chunks = count if size // count < SHARE else size // SHARE
    step = (size + chunks - 1) // chunks
    return running(0.0, [running(0.0, terms[at : at + step]) for at in range(0, size, step)])


def running(start: float, values: Any) -> float:
    """Sequential left-to-right sum matching a C++ accumulation loop bit for bit."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if not len(arr):
        return float(start)
    return float(np.add.accumulate(np.concatenate(([float(start)], arr)))[-1])


def _separately(a: Array, b: Array, c: Array) -> Array:
    """``a * b + c`` with the product rounded first, as NumPy's operators do it."""
    return a * b + c


#: How a product is added to a term, over whole arrays: what :func:`use_fused_arrays` was given.
_PRODUCT: list[Callable[[Array, Array, Array], Array]] = [_separately]


def use_fused_arrays(fn: Callable[[Array, Array, Array], Array] | None) -> None:
    """Install ``a * b + c`` of arrays as the compiled likelihood rounds it; ``None`` undoes it.

    The scalar operation is this package's own, but a correctly rounded one of arrays is a
    library's work, and this package needs none: one that has it hands it over here.
    """
    _PRODUCT[0] = fn or _separately


def _evaluate(function: Any, points: Any, params: Any) -> Array:
    """Evaluate either an object with ``.evaluate(points, params)`` or a plain callable."""
    fn = getattr(function, "evaluate", function)
    return np.asarray(fn(points, params), dtype=np.float64)


def _rejected(function: Any) -> Any:
    """Optional point-rejection mask hook (returns ``None`` for plain callables)."""
    hook = getattr(function, "rejected_points", None)
    return None if hook is None else hook()

#: ``2 * DBL_MIN``: below this ``Util::EvalLog`` continues the logarithm by a straight line.
TINY = 2.0 * sys.float_info.min
#: ``EvaluateChi2Effective``'s step: 1% of the x error, never below ``8e-8 (|x| + 1e-8)``.
STEP_FRACTION, PRECISION = 0.01, 1e-8
#: ``WrappedMultiTF1``'s step in a parameter, in units of its error when it has one.
GRADIENT_STEP = 1e-3
#: The 10-point Gauss rule on [-1, 1], nodes and weights, for integrating over a cell.
GAUSS_NODES, GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(10)


def eval_log(x: Array) -> Array:
    """``ROOT::Math::Util::EvalLog``: the logarithm, continued linearly below ``2 DBL_MIN``."""
    x = np.asarray(x, dtype=np.float64)
    with arithmetic_quiet(divide="ignore", invalid="ignore", over="ignore"):
        line = x / TINY + np.log(TINY) - 1.0
        return np.where(x <= TINY, line, np.log(np.maximum(x, TINY)))


def _cell_rule(data: FitData) -> tuple[Array, Array]:
    """The points to evaluate over every cell, and each one's weight, summing to one per cell."""
    low, high = data.x, data.upper
    half, centre = 0.5 * (high - low), 0.5 * (high + low)
    if data.ndim == 1:
        nodes, weights = _NODES, 0.5 * _KRONROD
        points = centre[:, :1] + half[:, :1] * nodes
        return points.reshape(-1), np.tile(weights, len(low))
    grids = np.meshgrid(*([GAUSS_NODES] * data.ndim), indexing="ij")
    nodes = np.stack([grid.ravel() for grid in grids], axis=1)
    weight = np.prod(np.meshgrid(*([GAUSS_WEIGHTS] * data.ndim), indexing="ij"), axis=0).ravel()
    points = centre[:, None, :] + half[:, None, :] * nodes[None, :, :]
    return points.reshape(-1, data.ndim), np.tile(weight / 2.0**data.ndim, len(low))


class Predictor:
    """What the function says each point should be, for a set of parameters."""

    __slots__ = ("function", "data", "_points", "_weights", "_scale")

    def __init__(self, function: Any, data: FitData) -> None:
        self.function = function
        self.data = data
        options = data.options
        self._weights: Array = None
        self._scale: Array = 1.0
        if options.integral:
            self._points, self._weights = _cell_rule(data)
        elif options.bin_volume:
            centres = 0.5 * (data.upper + data.x)
            self._points = centres[:, 0] if data.ndim == 1 else centres
        else:
            self._points = data.coordinates()
        if options.bin_volume:
            volume = np.prod(np.abs(data.upper - data.x), axis=1)
            self._scale = volume / data.ref_volume if options.norm_bin_volume else volume

    def __call__(self, params: Array) -> Array:
        return self._over_cells(_evaluate(self.function, self._points, params))

    def _over_cells(self, values: Array) -> Array:
        """A value at every point as one for each bin, integrated or scaled as the options say."""
        if self._weights is not None:
            values = (values * self._weights).reshape(self.data.size, -1).sum(axis=1)
        scale = self._scale
        return values if np.ndim(scale) == 0 and float(scale) == 1.0 else values * scale

    def gradient(self, params: Array) -> list[Array]:
        """``WrappedMultiTF1::ParameterGradient``: how what each point should be changes with
        each parameter - two central differences, Richardson-combined, and nothing at all for
        a parameter the function holds fixed."""
        values = np.asarray(params, dtype=np.float64)
        fixed = getattr(self.function, "fixed", None)
        errors = getattr(self.function, "parameter_errors", None)
        found = []
        for at in range(len(values)):
            if fixed is not None and fixed[at]:
                found.append(np.zeros(self.data.size))
                continue
            error = 0.0 if errors is None else float(errors[at])
            step = GRADIENT_STEP * error if error != 0 else GRADIENT_STEP
            found.append(self._over_cells(self._partial(values, at, step)))
        return found

    def curvature(self, params: Array) -> Array | None:
        """The function's second derivatives by its parameters at each point, if it has them,
        of shape ``(parameters, parameters, size)``; no bin's integral of them is taken."""
        found = getattr(self.function, "curvature", None)
        if found is None or self._weights is not None:
            return None
        second = found(self._points, np.asarray(params, dtype=np.float64))
        return None if second is None else second * self._scale

    def _partial(self, values: Array, at: int, step: float) -> Array:
        """``TF1::GradientPar``: the difference over ``step`` and over half of it, combined."""

        def moved(by: float) -> Array:
            there = values.copy()
            there[at] += by
            return _evaluate(self.function, self._points, there)

        wide = moved(step) - moved(-step)
        narrow = 2 * (moved(step / 2) - moved(-step / 2))
        return 1 / (2.0 * step) * (4 * narrow - wide) / 3.0


def _capped(terms: Array, n: int, summed: Callable[[Array], float] = _shared) -> float:
    """The sum, each term capped at ``DBL_MAX / n`` - which also catches a NaN."""
    ceiling = sys.float_info.max / max(n, 1)
    terms = np.where(terms < ceiling, terms, ceiling)
    return summed(terms)


def _pearson_inverse(data: FitData, f: Array) -> Array:
    """Pearson's ``1/e``: ``sqrt(w / f)``, ``w`` the bin's inverse weight for ``PW``."""
    weight: Array = 1.0
    if data.options.exp_errors and not data.options.errors1 and data.weighted:
        inverse = 1.0 / data.error
        global_weight = data.sum_content / data.sum_error2
        weight = np.where(data.y != 0, data.y * inverse * inverse, global_weight)
    with arithmetic_quiet(divide="ignore", invalid="ignore"):
        return np.sqrt(np.where(f > 0, weight / np.where(f > 0, f, 1.0), 0.0))


def chi2(data: FitData, predict: Predictor) -> Cost:
    """``EvaluateChi2``: Neyman's chi-square, or Pearson's with option ``P``."""
    inverse = np.ones(data.size) if data.error is None else 1.0 / data.error

    def cost(params: Array) -> float:
        f = predict(params)
        weight = _pearson_inverse(data, f) if data.options.exp_errors else inverse
        rejected = _rejected(predict.function)
        if rejected is not None and len(rejected) == data.size:  # TF1::RejectPoint's
            weight = np.where(rejected, 0.0, weight)
        with arithmetic_quiet(over="ignore", invalid="ignore"):
            terms = ((data.y - f) * weight) ** 2
        return _capped(np.where(weight > 0, terms, 0.0), data.size)

    return cost


def chi2_gradient(data: FitData, predict: Predictor) -> Gradient:
    """``EvaluateChi2Gradient``: the gradient of Neyman's chi-square by the model's own.

    ROOT weighs each point by its error here whatever the options, so a Pearson chi-square
    minimised with its gradient is led astray by it, as ROOT's is.
    """
    error = np.ones(data.size) if data.error is None else data.error
    inverse = np.where(error != 0, 1.0 / np.where(error != 0, error, 1.0), 1.0)

    def gradient(params: Array) -> Array:
        f, slopes = predict(params), predict.gradient(params)
        taken = np.isfinite(f)
        with arithmetic_quiet(over="ignore", invalid="ignore"):
            lead = -2.0 * (data.y - f) * inverse * inverse
        found = []
        for slope in slopes:
            taken = taken & np.isfinite(slope)  # a point is left at its first bad derivative
            with arithmetic_quiet(over="ignore", invalid="ignore"):
                found.append(running(0.0, np.where(taken, lead * slope, 0.0)))
        return np.array(found)

    return gradient


def _summed(slopes: list[Array], of_slopes: Array, second: Array | None, of_second: Array
            ) -> list[list[float]]:  # fmt: skip
    """Over the points, ``of_slopes`` times two slopes and ``of_second`` times the second
    derivative, for every two parameters - and nothing where the model has no second
    derivative to give, which is what ROOT's ``Hessian`` leaves of a bin's integral."""
    size = len(slopes)
    if second is None:
        return [[0.0] * size for _ in range(size)]
    with arithmetic_quiet(over="ignore", invalid="ignore"):
        return [[running(0.0, of_second * second[k][j] + of_slopes * slopes[k] * slopes[j])
                 for j in range(size)] for k in range(size)]  # fmt: skip


def chi2_hessian(data: FitData, predict: Predictor) -> Hessian:
    """``FitMethodFunction::Hessian`` of ``EvaluateChi2Residual``: the chi-square's own."""
    inverse = np.ones(data.size) if data.error is None else 1.0 / data.error

    def hessian(params: Array) -> list[list[float]]:
        f = predict(params)
        weight = _pearson_inverse(data, f) if data.options.exp_errors else inverse
        squared = 2.0 * weight * weight
        return _summed(predict.gradient(params), squared, predict.curvature(params),
                       -squared * (data.y - f))  # fmt: skip

    return hessian


def _slope(function: Any, x: Array, ex: Array, params: Array, axis: int | None = None) -> Array:
    """``RichardsonDerivator::Derivative1`` at each point, stepped as ROOT steps it - along
    ``axis`` of points of several coordinates."""
    along = x if axis is None else x[:, axis]
    h = np.maximum(STEP_FRACTION * np.abs(ex), 8.0 * PRECISION * (np.abs(along) + PRECISION))

    def at(step: Array) -> Array:
        if axis is None:
            return _evaluate(function, x + step, params)
        moved = x.copy()
        moved[:, axis] += step
        return _evaluate(function, moved, params)

    d0 = at(h) - at(-h)
    d2 = at(h / 2) - at(-h / 2)
    return (1 / (2.0 * h)) * (8 * d2 - d0) / 3.0


def _widened(function: Any, x: Array, ex: Array, e2: Array, params: Array) -> Array:
    """``e2`` with each coordinate's error carried through the function, axis by axis, each
    term squared and added in turn - the rounding ROOT's stored chi-squares agree with."""
    columns = [(ex, None)] if ex.ndim == 1 else [(ex[:, k], k) for k in range(ex.shape[1])]
    e2 = e2.copy()
    for errors, axis in columns:
        sloped = errors != 0
        if sloped.any():
            slope = _slope(function, x[sloped], errors[sloped], params, axis)
            e2[sloped] += (errors[sloped] * slope) ** 2
    return e2


def effective_chi2(data: FitData, function: Any) -> Cost:
    """``EvaluateChi2Effective``: the y error widened by the x error times the slope."""
    x, ex = data.coordinates(), data.xerr

    def cost(params: Array) -> float:
        f = _evaluate(function, x, params)
        residual = data.y - f
        ey = data.error
        if data.kind == ASYM_ERROR:
            ey = np.where(residual < 0, data.yhigh, data.ylow)
        e2 = _widened(function, x, ex, ey * ey, params)
        with arithmetic_quiet(divide="ignore", over="ignore", invalid="ignore"):
            terms = np.where(e2 > 0, 1.0 / np.where(e2 > 0, e2, 1.0), 0.0) * residual * residual
        # ``EvaluateChi2Effective`` is one loop, whatever threads there are
        return _capped(terms, data.size, partial(running, 0.0))

    return cost


def poisson(
    data: FitData, predict: Predictor, extended: bool = True, squares: bool = False
) -> Cost:
    """``EvaluatePoissonLogL``: the Poisson likelihood with the saturated model's constant.

    ``squares`` is the weighted likelihood's second pass, the one its
    errors come from: each bin's likelihood weighted by its effective
    weight, ``e^2 / y``, and an empty bin by the histogram's average one.
    """
    y = data.y
    filled = y > 0
    log_y = np.where(filled, eval_log(np.where(filled, y, 1.0)), 0.0)
    weights: Array = None
    if squares:
        error = data.error if data.error is not None else np.ones(data.size)
        average = data.sum_error2 / data.sum_content
        weights = np.where(y != 0, error * error / np.where(y != 0, y, 1.0), average)

    def cost(params: Array) -> float:
        f = np.maximum(predict(params), 0.0)
        if weights is None:
            start = f - y if extended else np.zeros(data.size)
            terms = np.where(filled, _PRODUCT[0](y, log_y - eval_log(f), start), start)
        else:
            with arithmetic_quiet(divide="ignore", invalid="ignore"):
                ratio = eval_log(f / np.where(y != 0, y, 1.0))
            terms = np.where(y != 0, -weights * y * ratio, 0.0)
            if extended:
                terms = _PRODUCT[0](weights, f - y, terms)
        return _shared(terms)

    return cost


def poisson_gradient(data: FitData, predict: Predictor) -> Gradient:
    """``EvaluatePoissonLogLGradient``: the gradient of the Poisson likelihood by the model's own.

    Where the model is not positive the likelihood has no gradient; ROOT pushes back with one
    all but as large as a number can be, and so does this.
    """
    largest = sys.float_info.max

    def gradient(params: Array) -> Array:
        f, slopes = predict(params), predict.gradient(params)
        above = f > 0
        pull = 1.0 - data.y / np.where(above, f, 1.0)
        bound = largest / (4 * data.size)
        with arithmetic_quiet(over="ignore"):
            return np.array([
                running(0.0, np.where(above, slope * pull,
                                      -np.clip(np.sqrt(largest) * slope, -bound, bound)))
                for slope in slopes
            ])  # fmt: skip

    return gradient


def poisson_hessian(data: FitData, predict: Predictor) -> Hessian:
    """``FitMethodFunction::Hessian`` of ``EvaluatePoissonBinPdf``: the likelihood's own."""
    beyond = np.where(data.y > 0, np.sqrt(sys.float_info.max), 0.0)  # where it has no value

    def hessian(params: Array) -> list[list[float]]:
        f = np.maximum(predict(params), 0.0)
        above = np.where(f > 0, f, 1.0)
        pull = np.where(f > 0, 1.0 - data.y / above, np.where(data.y > 0, beyond, 1.0))
        bend = np.where(f > 0, data.y / (above * above), beyond)
        return _summed(predict.gradient(params), bend, predict.curvature(params), pull)

    return hessian
