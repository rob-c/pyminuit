"""Minuit2's builder primitives, each checked against the formula it comes from."""

import pytest

from pyminuit.minuit2 import builder


def test_the_seed_metric_is_two_up_times_the_step_squared():
    """MnSeedGenerator starts in the coordinates the caller gave steps in."""
    metric = builder.seed_metric([0.1, 0.2], up=1.0)
    assert [[round(each, 12) for each in row] for row in metric] == [[0.02, 0.0], [0.0, 0.08]]
    assert builder.seed_metric([0.5], up=4.0)[0][0] == pytest.approx(2.0)


def test_a_step_of_zero_scales_to_one_rather_than_to_nothing():
    assert builder.seed_metric([0.0])[0][0] == 2.0


def test_the_line_search_finds_the_foot_of_a_known_parabola():
    """``f(x) = -2x + 4x**2`` has its foot at 0.25, and ``f(0.5) = 0`` is the point ahead."""
    assert builder.parabola(0.0, -2.0, 0.5, 0.0) == pytest.approx(0.25)


def test_a_line_that_does_not_turn_upward_has_no_foot():
    assert builder.parabola(0.0, -2.0, 0.5, -2.5) is None


def test_an_update_on_the_right_curvature_leaves_the_metric_alone():
    """For ``f = x**2`` the inverse Hessian is a half and the gradient changes by twice the step,
    so the Davidon formula is a fixed point there: it neither grows nor shrinks the step."""
    assert builder.davidon([[0.5]], [1.0], [2.0])[0][0] == pytest.approx(0.5)


def test_a_wrong_curvature_is_brought_to_the_surfaces_own_one():
    """Starting a half above it, the same step lands on the half: the formula corrects it."""
    assert builder.davidon([[1.0]], [1.0], [2.0])[0][0] == pytest.approx(0.5)


def test_a_step_that_is_not_positively_curved_teaches_nothing():
    metric = [[1.0, 0.0], [0.0, 1.0]]
    assert builder.davidon(metric, [1.0, 0.0], [-2.0, 0.0]) == metric


def test_a_negative_direction_is_lifted_back_to_positive_definite():
    """Minuit2's MnPosDef does the same rather than stepping uphill."""
    made = builder.nearest_positive_definite([[-1.0, 0.0], [0.0, 2.0]])
    assert made[0][0] > 0.0 and made[1][1] == pytest.approx(2.0)


def test_a_healthy_metric_is_left_exactly_as_it_was():
    """A diagonal entry already above its row's off-diagonal weight needs no repair."""
    assert builder.nearest_positive_definite([[2.0, 1.0], [1.0, 2.0]]) == [[2.0, 1.0], [1.0, 2.0]]


def test_the_three_point_parabola_is_the_one_through_its_points():
    """Through (0,0), (1,1), (2,4) the parabola is exactly y = x**2."""
    assert builder.three_point_parabola((0.0, 0.0), (1.0, 1.0), (2.0, 4.0)) == (1.0, 0.0, 0.0)


def test_the_line_search_lands_on_a_known_minimum_in_five_calls():
    """MnLineSearch on (x-3)**2 from x=0 with Minuit's own first step reaches the foot.

    The first trial is one whole step, then the two-point parabola proposes, then the
    three-point one: five evaluations, and the last digit of the answer is the minimum's.
    """
    calls = [0]

    def f(values: list[float]) -> float:
        calls[0] += 1
        return (values[0] - 3.0) ** 2

    slam, found = builder.line_search(f, [0.0], [0.12], -0.72)
    assert slam * 0.12 == pytest.approx(3.0, abs=1e-12)
    assert found == pytest.approx(0.0, abs=1e-28)
    assert calls[0] == 5


def test_the_line_search_returns_where_it_stood_when_the_step_worsens():
    """A step that raises the function from the start leaves xvmin at zero, as Minuit's does.

    The minimum of ``(x+1)**2`` is at ``-1``; a step of ``+0.5`` walks away from it, and after
    Minuit's twelve trials every proposal has been worse, so the answer is the point it stood at.
    """
    calls = [0]

    def f(values: list[float]) -> float:
        calls[0] += 1
        return (values[0] + 1.0) ** 2

    slam, found = builder.line_search(f, [0.0], [0.5], 1.0)
    assert slam == 0.0 and found == pytest.approx(1.0)


def test_the_fused_multiply_add_rounds_once_and_its_fallback_rounds_twice():
    """The compiled libraries contract their multiply-then-adds, and this is that arithmetic.

    ``0.1 * 10 - 1`` is above zero only when the product is kept exact inside the
    rounding: the separate operators round ``0.1 * 10`` to exactly one first.
    """
    from pyminuit.minuit2 import fma as fma_module

    assert fma_module.fma(0.1, 10.0, -1.0) == 5.551115123125783e-17
    assert fma_module._separate_fma(0.1, 10.0, -1.0) == 0.0


def test_the_three_point_parabola_is_the_factory_s_centroid_shifted_one():
    """``MnParabolaFactory`` shifts the coordinates by their centroid before fitting.

    The parabola through ``(0, 0)``, ``(1, 1)`` and ``(2, 4)`` is ``x**2`` either way;
    the shifted fit must also answer it, which is what the line search steps on.
    """
    assert builder.three_point_parabola((0.0, 0.0), (1.0, 1.0), (2.0, 4.0)) == (1.0, 0.0, 0.0)
