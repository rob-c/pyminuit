"""A matrix made positive definite as ROOT 6.40.04's Minuit2 makes it, and what a fit is told.

``data/posdef.txt`` is what ``data/posdef.C`` printed there on macOS arm64: 24 symmetric
matrices, and what ``MnPosDef`` made of each with its flag and its ``Dcovar``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pyminuit.minuit2 import fma, migrad

PRINTED = [
    line.split() for line in (Path(__file__).parent / "data" / "posdef.txt").read_text().split("\n")
]
CASES = list(zip(PRINTED[0::2], PRINTED[1::2], strict=False))


def _triangle(values: list[str]) -> list[list[float]]:
    """The lower triangle of a symmetric matrix from its values row by row."""
    rows: list[list[float]] = []
    while values:
        size = len(rows) + 1
        rows.append([float(value) for value in values[:size]])
        values = values[size:]
    return rows


def _square(rows: list[list[float]]) -> list[list[float]]:
    size = range(len(rows))
    return [[rows[max(i, j)][min(i, j)] for j in size] for i in size]


@pytest.mark.parametrize("given, found", CASES)
def test_a_matrix_is_made_positive_definite_as_minuit2_makes_it(given, found, monkeypatch) -> None:
    monkeypatch.setattr(fma, "CONTRACTS", True)
    made, dcovar, kept = migrad._pos_def(_square(_triangle(given[1:])), 0.25)
    assert [row[: i + 1] for i, row in enumerate(made)] == _triangle(found[3:])
    assert (int(not kept), dcovar) == (int(found[1]), float(found[2]))


def test_the_matrices_cover_those_left_alone_and_those_repaired() -> None:
    assert len(CASES) == 24 and {found[1] for _, found in CASES} == {"0", "1"}


def test_a_single_parameters_metric_that_was_not_positive_is_not_to_be_trusted() -> None:
    assert migrad._pos_def([[-2.0]], 0.25) == ([[1.0]], 1.0, False)
    assert migrad._pos_def([[2.0]], 0.25) == ([[2.0]], 0.25, True)
    made, dcovar, kept = migrad._pos_def([[float("nan")]], 0.25)
    assert made[0][0] != made[0][0] and (dcovar, kept) == (1.0, False)


def _state(**values) -> migrad._State:
    return migrad._State([1.0], 3.0, [0.1], [2.0], [0.01], [[0.5]], 0.25, 0.1, 7, **values)


class Counted:
    """As much of a counted function as a failed Hessian asks for."""

    calls = 9


def test_a_failed_hessian_leaves_a_covariance_with_nothing_known_of_it() -> None:
    """``MinimumError`` of any status but good has a ``Dcovar`` of one, whatever the last was."""
    failed = migrad._failed(Counted(), _state(), [4.0], 1, False)
    spent = migrad._failed(Counted(), _state(), [4.0], 1, True)
    lost = migrad._failed_inverse(_state(), [4.0], 1, 9)
    assert [one.dcovar for one in (failed, spent, lost)] == [1.0, 1.0, 1.0]
    assert (failed.hesse_failed, spent.reached_limit, lost.invert_failed) == (True, True, True)


def test_a_hessian_that_had_to_be_repaired_says_so_in_its_dcovar() -> None:
    sides = [0.1, 0.1], [1.0, 1.0], [0.01, 0.01]
    state = migrad._State([1.0, 1.0], 3.0, *sides, [[1.0, 0.0], [0.0, 1.0]], 0.25, 0.1, 7)

    def inverted(hessian: list[list[float]]) -> migrad._State:
        return migrad._inverted(Counted(), state, hessian, *sides, {"force": 1.0})

    repaired, good = inverted([[1.0, 2.0], [2.0, 1.0]]), inverted([[2.0, 0.0], [0.0, 2.0]])
    assert (repaired.made_pos_def, repaired.dcovar) == (True, 1.0)
    assert (good.pos_def, good.dcovar) == (True, 0.0)
