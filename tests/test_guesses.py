"""A fit's starting values, to the last digit ROOT 6.40.04's ``HFitInterface`` gives them.

MIGRAD's every step follows from where it starts, so a guess that is out by a rounding puts
the errors of a fit out in the sixth figure, which is one a fit prints.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from pyminuit.minuit2 import fma
from pyminuit.minuit2.cost import (
    VALUE_ERROR,
    DataOptions,
    FitData,
    init_2d_gaus,
    init_expo,
    init_gaus,
)

#: Points ROOT made and what it guessed from them, on arm64: each ``x`` and value in turn, then
#: the parameters.
LINE = [
    -2.3600000000000003, 51.619607840664685, -0.8800000000000001, 472.7862404382322,
    0.5999999999999999, 715.5295490038116, 2.08, 262.09943239670247, 3.5599999999999996,
    14.490695288870484,
]
GAUS, EXPO = [
    740.8168843637237, 0.32191825979084965, 1.168782495713365,
], [
    3.4374604038317123, -0.21459372601159724,
]
#: The same in two variables: ``x``, ``y`` and the value.
PLANE = [
    -2.175, -1.6999999999999997, 8.815613346872851, -2.175, -0.4999999999999999,
    55.59162555402145, -2.175, 0.7000000000000001, 39.30421476624906, -2.175, 1.9,
    8.068376064766198, -2.175, 3.1, 1.929711505305022, -0.32499999999999996, -1.6999999999999997,
    65.62699340330437, -0.32499999999999996, -0.4999999999999999, 360.540893655736,
    -0.32499999999999996, 0.7000000000000001, 327.977004222339, -0.32499999999999996, 1.9,
    63.26400280953385, -0.32499999999999996, 3.1, 2.971079710870981, 1.5250000000000001,
    -1.6999999999999997, 50.29735637595877, 1.5250000000000001, -0.4999999999999999,
    212.5626276000403, 1.5250000000000001, 0.7000000000000001, 220.45716846967116,
    1.5250000000000001, 1.9, 54.88094076141715, 1.5250000000000001, 3.1, 2.859472998417914,
    3.375, -1.6999999999999997, 1.4808037166949362, 3.375, -0.4999999999999999,
    15.86844354798086, 3.375, 0.7000000000000001, 16.687331651803106, 3.375, 1.9,
    2.9226087918505073, 3.375, 3.1, 0.0,
]
GAUS_2D = [
    -488093.33126571384, 0.28827888108972777, 1.2002090990069643, 0.10293984678124299,
    0.9437648700312211,
]


class Started:
    """What a guess is put into."""

    def set_parameters(self, *values: float) -> None:
        self.values = values

    def set_limits(self, at: int, low: float, high: float) -> None:
        assert (low, high) == (0.0, 10 * self.values[at])


def guessed(initialiser, flat, dimension):
    table = np.array(flat).reshape(-1, dimension + 1)
    data = FitData(x=table[:, :dimension], y=table[:, dimension], error=None, kind=VALUE_ERROR,
                   options=DataOptions())  # fmt: skip
    function = Started()
    initialiser(data, function)
    return list(function.values)


@pytest.mark.parametrize(
    ("initialiser", "points", "dimension", "roots"),
    [(init_gaus, LINE, 1, GAUS), (init_expo, LINE, 1, EXPO), (init_2d_gaus, PLANE, 2, GAUS_2D)],
)
def test_a_guess_is_roots_where_its_compiler_fuses_and_a_rounding_from_it_where_not(
    initialiser, points, dimension, roots, monkeypatch
) -> None:
    monkeypatch.setattr(fma, "CONTRACTS", True)
    fused = guessed(initialiser, points, dimension)
    # the exponential's logarithm is the C library's, and the oracle's is macOS's
    assert fused == (roots if sys.platform == "darwin" else pytest.approx(roots, rel=1e-14))
    monkeypatch.setattr(fma, "CONTRACTS", False)
    separate = guessed(initialiser, points, dimension)
    assert separate != roots
    assert separate == pytest.approx(roots, rel=1e-13)
