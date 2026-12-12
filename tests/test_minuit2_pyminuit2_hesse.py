"""``MnHesse``'s refined gradient, whose steps the next HESSE starts from."""

from __future__ import annotations

import pytest

from pyminuit.minuit2 import migrad

#: The slope the function has at each step the refinement takes: a fifth of the last one's.
SLOPES = {0.2: 2.0, 0.04: 0.5, 0.008: 0.01}


def _slope(x: list[float]) -> float:
    """A function whose slope depends on how far from nought it is measured."""
    return SLOPES[round(abs(x[0]), 6)] * x[0]


@pytest.mark.parametrize(
    ("cycles", "gradient", "step"), [(1, 2.0, 0.2), (2, 0.5, 0.04), (3, 0.5, 0.04)]
)
def test_only_a_third_cycle_is_given_up_for_moving_the_gradient_more(
    cycles: int, gradient: float, step: float
) -> None:
    """``HessianGradientCalculator`` gives a cycle up when ``change > chgold && j > 1``: the
    second moves the derivative by three times itself after a half, and is kept; the third, by
    49 times, is not. Minuit2's default strategy makes two, and rf211's second HESSE starts
    from the steps the first left - ROOT's from the second cycle's."""
    grd, g2, gst = [1.0], [1.0], [1.0]
    migrad._refined_cycle(_slope, [0.0], 0, 1.0, grd, g2, gst, cycles)  # type: ignore[arg-type]
    assert grd == [pytest.approx(gradient)] and gst == [pytest.approx(step)]
