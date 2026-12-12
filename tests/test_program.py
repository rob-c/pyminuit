"""Minuit, the program: what it answers, and the corners ROOT's printout does not reach."""

from __future__ import annotations

import math

import pytest

from pyminuit.errors import UnsupportedFeatureError
from pyminuit.program import Program, State, commands, migrad
from pyminuit.program.derivatives import errors
from pyminuit.program.line import parabola
from pyminuit.program.matrix import eigenvalues, inverted
from pyminuit.program.migrad import _Run
from pyminuit.program.minos import LOST, _Crossing, _Ended
from pyminuit.program.printing import error_matrix
from pyminuit.program.scan import bins
from pyminuit.program.simplex import _Simplex
from pyminuit.program.state import divided


def bowl(npar, gradient, values, flag):
    return (values[0] - 1) ** 2 + 4 * (values[1] + 2) ** 2


def program(function=bowl, say=None):
    made = Program(function, say=say or (lambda line: None))
    made.define(0, "x", 0, 0.1)
    made.define(1, "y", 0, 0.1)
    return made


def test_a_minimum_gives_each_parameter_its_value_and_its_error():
    minuit = program()
    assert minuit.execute("MIGRAD") == 0
    assert minuit.value(0) == pytest.approx((1, 1), abs=1e-3)
    assert minuit.value(1) == pytest.approx((-2, 0.5), abs=1e-3)
    minuit.execute("FIX", [2])
    assert minuit.value(1) == (pytest.approx(-2, abs=1e-3), 0.0)


def test_minos_errors_come_with_the_parabolic_one_and_the_global_correlation():
    minuit = program()
    assert minuit.minos_errors(0) == (0, 0, 0, 0)
    minuit.execute("MIGRAD")
    minuit.execute("MINOS")
    assert minuit.minos_errors(1) == pytest.approx((0.5, -0.5, 0.5, 0), abs=1e-3)
    assert minuit.minos_errors(7) == (0, 0, 0, 0)


def test_a_blank_command_and_one_that_is_not_kept_are_told_apart():
    said = []
    minuit = program(say=said.append)
    assert minuit.execute("    ") == 1
    assert said[-1] == " BLANK COMMAND IGNORED."
    with pytest.raises(UnsupportedFeatureError, match="IMProve is not available"):
        minuit.execute("IMPROVE")
    with pytest.raises(UnsupportedFeatureError, match="SET TITLE is not available"):
        minuit.execute("SET TITLE")


def test_a_field_that_only_begins_like_a_number_is_as_much_of_one_as_it_is():
    minuit = program()
    minuit.command("SET PAR 1 -")
    assert minuit.u[0] == 0
    minuit.command("SET PAR 1 2.5e")
    assert minuit.u[0] == 2.5


def test_a_fit_that_fails_is_tried_by_simplex_within_the_calls_there_are():
    minuit = program(lambda npar, gradient, values, flag: abs(math.floor(values[0] * 4)) + 1.0)
    minuit.execute("SET STR", [0])
    assert minuit.execute("MINIMIZE", [26]) in (0, 4)
    assert minuit.execute("MIGRAD", [1]) == 4


def test_a_corner_stretched_too_far_is_taken_back_to_where_it_was_better():
    values = iter([1.0, 5.0])
    minuit = program(lambda *given: next(values))
    walk = _Simplex(minuit)
    walk.corners, walk.values = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [10.0, 9.0, 8.0]
    walk.high, walk.low, minuit.amin = 0, 2, 8.0
    walk.stretch([0.5, 0.5], [1.0, 1.0], 5.25)
    assert (walk.corners[0], walk.values[0]) == ([1.5, 1.5], 1.0)
    assert next(values, None) is None


def test_a_seek_in_silence_still_moves_to_what_it_finds():
    said = []
    minuit = program(say=said.append)
    minuit.execute("SET PRINT", [-1])
    said.clear()
    minuit.execute("SEEK", [50, 20])
    assert said == []
    assert minuit.amin < bowl(2, [], [0, 0], 4)
    assert minuit.amin == bowl(2, [], minuit.u, 4)


def test_a_simplex_out_of_calls_is_not_followed_by_another_fit(monkeypatch):
    minuit = program()

    def fails(m):
        m.converged = -1

    monkeypatch.setattr(commands, "migrad", fails)
    assert minuit.execute("MINIMIZE", [1]) == 4
    assert minuit.exhausted


def test_minos_is_begun_again_from_each_lower_minimum_until_the_calls_run_out(monkeypatch):
    minuit, found = program(), []

    def finds_a_lower(m, chosen):
        m.lower_found = len(found) < 2
        found.append(list(chosen))

    minuit.execute("MIGRAD")
    monkeypatch.setattr(commands, "minos", finds_a_lower)
    assert minuit.execute("MINOS", [500, 1]) == 0
    assert found == [[1, 0, 0, 0, 0, 0]] * 3


def test_a_contour_whose_next_point_is_not_to_be_found_is_left_incomplete(monkeypatch):
    said = []
    minuit = program(say=said.append)
    minuit.execute("MIGRAD")
    search = _Crossing.search
    monkeypatch.setattr(
        _Crossing, "search", lambda self: (0.0, LOST) if len(self.line) > 1 else search(self)
    )
    assert minuit.execute("MNCONTOUR", [1, 2, 8]) == 4
    assert " MNCONT CANNOT FIND NEXT POINT ON CONTOUR.  ONLY   4 POINTS FOUND." in said
    assert minuit.status == "INCOMPLETE"
    minuit.execute("SET PRINT", [-1])
    said.clear()
    minuit.execute("MNCONTOUR", [1, 2, 8])
    assert not [line for line in said if "CANNOT FIND NEXT" in line]


def test_a_crossing_is_lost_where_the_curve_stays_below_or_the_points_run_out():
    minuit = program()
    minuit.execute("MIGRAD")
    crossing = _Crossing(minuit, [(0, 1.0, 1.0)])
    with pytest.raises(_Ended):
        crossing._crossed([(0, -5.0), (1, -4.5), (2, -5.0)])
    far = [(0, -9.0), (1, 3.5), (2, 60.0)]
    with pytest.raises(_Ended):
        crossing._again(far, 0, 0)
    crossing.taken = 15
    with pytest.raises(_Ended):
        crossing._bent([(0, 0.0), (1, 1.5), (3, 9.5)], 0)


def test_a_second_derivative_of_nothing_is_guessed_from_the_error():
    minuit = program()
    minuit.execute("SET LIM", [1, -3, 3])
    minuit.g2 = [0.0, 0.0]
    minuit.execute("HESSE")
    assert minuit.value(1)[1] == pytest.approx(0.5, abs=1e-3)


def test_a_migrad_stuck_without_a_strategy_takes_one_up_in_silence():
    said = []
    minuit = program(say=said.append)
    minuit.execute("SET PRINT", [-1])
    minuit.strategy, minuit.edm = 0, 1.0
    run = _Run(minuit)
    minuit.amin = 1.0
    said.clear()
    assert migrad._stuck(run) is migrad._fallen
    assert (minuit.strategy, said) == (1, [])
    run.mended = True
    assert migrad._mend(run, migrad._step, migrad._failed) is migrad._failed


def test_a_step_that_changes_nothing_leaves_the_matrix_as_it_is():
    minuit = program()
    minuit.execute("MIGRAD")
    run, before = _Run(minuit), [list(row) for row in minuit.v]
    migrad._mended(run, 0.0, 1.0)
    assert minuit.v == before


def test_a_function_that_is_not_there_is_nothing():
    assert State().evaluate() == 0.0


def test_a_division_by_nothing_is_infinite_as_arithmetic_has_it():
    assert divided(3, 2) == 1.5
    assert divided(1, 0) == math.inf
    assert divided(-1, 0.0) == -math.inf
    assert divided(1, -0.0) == -math.inf
    assert math.isnan(divided(0, 0))


def test_the_matrices_are_inverted_and_have_their_eigenvalues():
    (first, across), (_, last) = inverted([[4, 2], [2, 3]])
    assert (first, across, last) == pytest.approx((0.375, -0.25, 0.5))
    assert inverted([]) is None
    assert inverted([[1, 0], [0, -1]]) is None
    assert inverted([[1.0, 1.0], [1.0, 1.0]]) is None
    assert eigenvalues([[2, 0, 0], [1, 2, 0], [0, 1, 2]], 1e-12) == pytest.approx(
        [2 - 2**0.5, 2, 2 + 2**0.5]
    )


def test_eigenvalues_that_never_settle_are_given_up_on():
    assert len(eigenvalues([[math.nan, 0], [math.nan, 1]], 1e-12)) == 2


def test_a_parabola_goes_through_its_three_points():
    assert parabola([0, 1, 3], [1, 2, 10]) == pytest.approx((1, 0, 1))
    assert parabola([1, 1, 1], [1, 2, 3]) == (0, 0, 0)


def test_round_bins_cover_a_range():
    assert bins(0, 0.93, 41) == (0, 38, 0.025)
    assert bins(2, 2, 5) == (2.0, 5, 0.25)
    assert bins(3, -3, 5)[2] == 2.0
    assert bins(0, 34 / 7, 20) == (0.0, 20, 0.25)


def test_a_matrix_bigger_than_the_room_for_it_is_cut_down():
    said = []
    minuit = program(say=said.append)
    minuit.execute("MIGRAD")
    assert len(error_matrix(minuit, 1, 1)) == 1
    assert said[-1].startswith(" USER-DIMENSIONED  ARRAY EMAT NOT BIG ENOUGH")
    assert error_matrix(minuit, 2, 0)[1][1] == pytest.approx(0.25, abs=1e-3)


def test_errors_are_not_made_of_no_matrix():
    minuit = program()
    errors(minuit)
    assert minuit.werr == [0.1, 0.1]
