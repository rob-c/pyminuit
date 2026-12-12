"""Where a fit of a built-in shape starts: ``InitGaus``, ``Init2DGaus`` and ``InitExpo``.

``h->Fit("gaus")`` works without being told where the peak is because
``HFit::Fit`` looks at the points first: for a Gaussian - or a Landau, which
it treats the same way - the mean and RMS of the points weighted by their
values, and a height halfway between the largest value and what a Gaussian
of that RMS and area would have; for an exponential, the line through the
logarithms of the values at the two ends. It also bounds the Gaussian's
width to between zero and ten RMS, and that bound stays on the function
afterwards. Option ``B`` skips all of this and starts from the parameters
and limits the function already has.

These are ROOT's routines, statement for statement, over the fit's points
in the order ``FillData`` made them: the smallest gap between successive
points is the "bin width", as ROOT takes it, and a multiply and an add written
together are rounded once where ROOT's compiler fuses them: MIGRAD starts here, so
a last digit lost in the guess is one lost in every error of the fit.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..fma import fmuladd
from .data import FitData

__all__ = ["initial", "peak_seed_2d"]

#: ``sqrt(2 pi)`` as ``InitGaus`` writes it, to seven figures.
SQRT_PI = 2.506628
#: ``2 pi``: the area under a unit-height Gaussian of two variables, whose peak in a cell of
#: sides ``wx`` and ``wy`` is ``wx*wy*N/(2 pi sigma_x sigma_y)``.
TWO_PI = 6.283185307179586
#: ``TFormula::fNumber`` of the shapes that are started from the data.
GAUSSIAN, GAUSSIAN_2D, BIGAUSSIAN, EXPONENTIAL, LANDAU, LANDAU_2D = 100, 110, 112, 200, 400, 410


def _moments(x: Any, values: Any) -> tuple[float, float, float, float] | None:
    """The weighted sums ``InitGaus`` makes: the total, the mean, the RMS and the finest step."""
    n = len(x)
    rangex = float(x[-1] - x[0])
    width = rangex if rangex > 0 else 1.0
    sumx = sumx2 = allcha = 0.0
    for i in range(n):
        val, xi = float(values[i]), float(x[i])
        sumx = fmuladd(val, xi, sumx)
        sumx2 = fmuladd(val * xi, xi, sumx2)
        allcha += val
        if i > 0 and xi - float(x[i - 1]) < width:
            width = xi - float(x[i - 1])
    if allcha <= 0:
        return None
    mean = sumx / allcha
    rms = fmuladd(-mean, mean, sumx2 / allcha)
    rms = math.sqrt(rms) if rms > 0 else width * n / 4
    return allcha, mean, rms, width


def init_gaus(data: FitData, function: Any) -> None:
    """``InitGaus``: a Gaussian's height, mean and width from the points' moments."""
    if not data.size:
        return
    found = _moments(data.x[:, 0], data.y)
    if found is None:
        return
    allcha, mean, rms, width = found
    valmax = max(0.0, float(np.max(data.y)))
    constant = 0.5 * (valmax + width * allcha / (SQRT_PI * rms))
    function.set_parameters(constant, mean, rms)
    function.set_limits(2, 0.0, 10 * rms)


def init_2d_gaus(data: FitData, function: Any) -> None:
    """``Init2DGaus``: the same along x and along y, the height the product of the two.

    This is ROOT's own start, number for number, and it is known to be far too high - a
    height squared, and along x nought besides - so a likelihood fit begun here can miss
    the minimum exactly as ROOT's does; :func:`peak_seed_2d` and option ``B`` give a start
    that works.
    """
    if not data.size:
        return
    along_x = _moments(data.x[:, 0], data.y)
    along_y = _moments(data.x[:, 1], data.y)
    if along_x is None or along_y is None:
        return
    allcha, meanx, rmsx, widthx = along_x
    _, meany, rmsy, widthy = along_y
    valmax = max(0.0, float(np.max(data.y)))
    constant = (
        0.5
        * (valmax + widthx * allcha / (SQRT_PI * rmsx))
        * (valmax + widthy * allcha / (SQRT_PI * rmsy))
    )
    function.set_parameters(constant, meanx, rmsx, meany, rmsy)
    function.set_limits(2, 0.0, 10 * rmsx)
    function.set_limits(4, 0.0, 10 * rmsy)


def _peak_axis(column: Any, values: Any) -> tuple[float, float, float, float] | None:
    """One axis of a two-variable peak: the counts, the mean, the spread, a cell's width.

    The width is the finest step between one point and the next that is *not* nought: the
    points of a ``TH2`` come row by row, so along x the step to the next point is nought
    everywhere, and only a step that moves is a cell's width.
    """
    values = np.asarray(values, dtype=np.float64)
    column = np.asarray(column, dtype=np.float64)
    if not values.size:
        return None
    allcha = float(np.add.accumulate(values)[-1])
    if allcha <= 0:
        return None
    mean = float(np.add.accumulate(values * column)[-1]) / allcha
    rms = float(np.add.accumulate(values * column * column)[-1]) / allcha - mean * mean
    steps = np.diff(column)
    moved = steps[steps > 0]
    width = float(moved.min()) if len(moved) else float(np.max(column) - np.min(column))
    width = width if width > 0 else 1.0
    return allcha, mean, (math.sqrt(rms) if rms > 0 else width * len(column) / 4), width


def peak_seed_2d(x: Any, y: Any, contents: Any) -> dict[str, float]:
    """A start for a two-variable Gaussian family that the fit can be trusted from.

    ROOT's own start for these shapes (:func:`init_2d_gaus`) multiplies the height along x
    by the height along y, which is a height squared, and measures the spread along x from
    steps that are all nought; the peak is therefore seeded hundreds of times too high and
    a likelihood fit begun there never finds the minimum. A peak of two variables has one
    height, and it stands on an area of ``2 pi sigma_x sigma_y``, so this averages the
    tallest cell with the height that area gives and takes the points' own means and
    spreads - the same moments ROOT uses, with the width along an axis the finest step
    that is not nought, which is a cell's width.

    A caller sets the five parameters (and ``rho`` on a ``bigaus``) on its ``TF2`` and fits
    with option ``B``, which tells either engine to keep the start it was given; the fit
    then finds the minimum, and a macro written by the workbench replays it in ROOT.
    """
    along_x = _peak_axis(x, contents)
    along_y = _peak_axis(y, contents)
    if along_x is None or along_y is None:
        raise ValueError(
            "a two-variable peak cannot be seeded from points that hold no counts: fit a "
            "histogram with entries inside the fit's range."
        )
    allcha, mean_x, sigma_x, width_x = along_x
    _, mean_y, sigma_y, width_y = along_y
    values = np.asarray(contents, dtype=np.float64)
    cross = float(np.add.accumulate(values * np.asarray(x) * np.asarray(y))[-1]) / allcha
    tilt = cross - mean_x * mean_y
    rho = tilt / (sigma_x * sigma_y) if sigma_x > 0 and sigma_y > 0 else 0.0
    valmax = max(0.0, float(np.max(values)))
    return {
        "constant": 0.5
        * (valmax + width_x * width_y * allcha / (TWO_PI * sigma_x * sigma_y)),
        "mean_x": mean_x,
        "sigma_x": sigma_x,
        "mean_y": mean_y,
        "sigma_y": sigma_y,
        "rho": max(-0.9, min(0.9, rho)),
    }


def init_expo(data: FitData, function: Any) -> None:
    """``InitExpo``: the exponential through the values at the lowest and highest x."""
    if not data.size:
        return
    x, values = data.x[:, 0], data.y
    low = high = 0
    for i in range(1, data.size):
        if x[i] < x[low]:
            low = i
        elif x[i] > x[high]:
            high = i
    xmin, xmax = float(x[low]), float(x[high])
    vmin, vmax = float(values[low]), float(values[high])
    if vmin <= 0 < vmax:
        vmin = vmax
    elif vmax <= 0 < vmin:
        vmax = vmin
    elif vmin <= 0 and vmax <= 0:
        vmin = vmax = 1.0
    slope = math.log(vmax / vmin) / (xmax - xmin)
    function.set_parameters(fmuladd(-slope, xmin, math.log(vmin)), slope)


#: The starting guess for each shape ROOT starts from the data.
INITIALISERS = {
    GAUSSIAN: init_gaus,
    LANDAU: init_gaus,
    GAUSSIAN_2D: init_2d_gaus,
    BIGAUSSIAN: init_2d_gaus,
    LANDAU_2D: init_2d_gaus,
    EXPONENTIAL: init_expo,
}


def initial(data: FitData, function: Any, number: int) -> None:
    """Start a built-in shape where ``HFit::Fit`` starts it, or leave it as it is."""
    initialiser = INITIALISERS.get(number)
    if initialiser is not None:
        initialiser(data, function)
