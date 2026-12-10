"""Standalone tests for pyminuit.fumili's Gauss-Newton minimisation."""

from __future__ import annotations

import numpy as np
import pytest

import pyminuit.fumili


def _sum_of_squares(values: np.ndarray) -> float:
    return float((values[0] - 2.0) ** 2 + 4.0 * (values[1] + 1.5) ** 2)


def test_quadratic_minimum_and_errors_match_analytic_answer() -> None:
    found = pyminuit.fumili.minimize(_sum_of_squares, [0.0, 0.0], errors=[0.1, 0.1])
    assert found.valid
    assert found.values == pytest.approx([2.0, -1.5], abs=1e-5)
    assert found.errors == pytest.approx([1.0, 0.5], rel=1e-3)
    assert found.fval == pytest.approx(0.0, abs=1e-9)
    assert isinstance(found, pyminuit.fumili.FumiliResult)


def test_up_scales_parameter_errors_as_sqrt_up() -> None:
    found = pyminuit.fumili.minimize(_sum_of_squares, [0.0, 0.0], up=0.25)
    assert found.valid
    assert found.errors == pytest.approx([0.5, 0.25], rel=1e-3)


def test_parameter_limits_and_fixed_parameters_are_respected() -> None:
    bounded = pyminuit.fumili.minimize(
        lambda v: float((v[0] - 5.0) ** 2), [0.0], limits=[(0.0, 2.0)]
    )
    assert bounded.values[0] == pytest.approx(2.0, abs=1e-4)

    partial = pyminuit.fumili.minimize(_sum_of_squares, [0.0, 0.0], fixed=[False, True])
    assert partial.values[0] == pytest.approx(2.0, abs=1e-5)
    assert partial.values[1] == 0.0

    all_fixed = pyminuit.fumili.minimize(_sum_of_squares, [0.5, 0.5], fixed=[True, True])
    assert all_fixed.values == pytest.approx([0.5, 0.5])


def test_saddle_and_singular_hessian_do_not_crash() -> None:
    saddle = pyminuit.fumili.minimize(lambda v: float(v[0] * v[0] - v[1] * v[1]), [1.0, 1.0])
    assert isinstance(saddle, pyminuit.fumili.FumiliResult)

    flat = pyminuit.fumili.minimize(lambda v: float((v[0] + v[1] - 1.0) ** 2), [0.0, 0.0])
    assert flat.fval == pytest.approx(0.0, abs=1e-6)

    inv = pyminuit.fumili._inverted(np.array([[2.0, 2.0], [2.0, 2.0]]))
    assert inv.shape == (2, 2)
