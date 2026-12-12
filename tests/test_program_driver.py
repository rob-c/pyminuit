"""Minuit driven by calls: the commands it is given are those of ROOT's minimiser interface."""

from __future__ import annotations

import pytest

from pyminuit.program import Driver, Program
from pyminuit.program.printing import results


def bowl(values):
    return (values[0] - 1) ** 2 + 4 * (values[1] + 2) ** 2 + values[0] * values[1]


@pytest.fixture(autouse=True)
def alone(monkeypatch):
    monkeypatch.setattr(Driver, "shared", None)


def driver(method="migrad", function=bowl, **settings):
    made = Driver(method)
    for name, value in settings.items():
        setattr(made, name, value)
    made.set_function(function, 2)
    made.set_variable(0, "x", 0, 0.1)
    made.set_variable(1, "y", 0, 0.1)
    return made


def test_a_minimum_is_found_with_its_errors_and_their_matrix():
    fit = driver()
    assert fit.minimise()
    assert fit.status == 0
    assert fit.values == pytest.approx([32 / 15, -34 / 15], abs=1e-3)
    assert fit.covariance[0] == pytest.approx([16 / 15, -2 / 15], abs=1e-3)
    assert fit.errors == pytest.approx([(16 / 15) ** 0.5, (4 / 15) ** 0.5], abs=1e-3)
    assert fit.minimum == pytest.approx(bowl([32 / 15, -34 / 15]), abs=1e-6)
    assert (fit.matrix_status, fit.edm < 1e-3, fit.calls > 10) == (3, True, True)


def test_nothing_is_known_before_a_minimisation():
    fit = driver()
    assert (fit.minimum, fit.edm, fit.matrix_status, fit.calls) == (0, 1, 0, 0)
    with pytest.raises(ValueError, match="set_function comes first"):
        Driver().minimise()


def test_a_quiet_fit_says_nothing_until_its_results_are_asked_for(capsys):
    fit = driver()
    fit.minimise()
    assert capsys.readouterr().out == ""
    fit.print_results()
    assert "   DERIVATIVE" in capsys.readouterr().out
    fit.level = 3
    fit.print_results()
    assert "MINOS ERRORS" in capsys.readouterr().out
    fit.level = 1
    fit.minimise()
    assert "**MIGRAD           0        0.01" in capsys.readouterr().out


def test_fits_of_as_many_variables_share_a_program_and_others_do_not():
    first = driver()
    first.minimise()
    again = driver()
    assert again.program is first.program
    assert again.calls == 0
    other = Driver()
    other.set_function(lambda v: v[0] ** 2, 1)
    assert other.program is Driver.shared is not first.program


def test_the_program_is_made_by_whoever_says_how(monkeypatch):
    made = []
    monkeypatch.setattr(Driver, "make", staticmethod(lambda room: made.append(room) or Program()))
    driver()
    assert made == [2]


def test_a_fixed_variable_stays_where_it_is_and_has_no_error():
    fit = driver()
    fit.set_variable(1, "y", 0, 0.1, fixed=True)
    fit.minimise()
    assert fit.values == [pytest.approx(1, abs=1e-4), 0]
    assert fit.errors[1] == 0
    assert fit.covariance[1] == [0, 0]
    assert fit.minos(1) == (True, 0, 0)


def test_a_fit_of_nothing_free_is_the_function_there():
    fit = driver()
    fit.set_variable(0, "x", 3, 0.1, fixed=True)
    fit.set_variable(1, "y", 0, 0.1, fixed=True)
    assert fit.minimise()
    assert (fit.minimum, fit.values) == (bowl([3, 0]), [3, 0])


def test_limits_hold_and_one_alone_has_the_other_far_away():
    fit = driver()
    fit.set_variable(0, "x", 0, 0.1, (-1, 1.5))
    fit.set_variable(1, "y", 0, 0.1, (-1, None))
    fit.minimise()
    assert fit.values == pytest.approx([1.5, -1], abs=2e-3)
    fit.precision = 1e-14
    assert fit.minimise()
    fit.set_variable(1, "y", 0, 0.1, (None, 4))
    assert (fit.program.low[1], fit.program.high[1]) == (4 - 1e7, 4)


def test_the_functions_own_gradient_is_used_where_there_is_one():
    def gradient(values, into):
        into[0] = 2 * (values[0] - 1) + values[1]
        into[1] = 8 * (values[1] + 2) + values[0]

    fit = Driver()
    fit.set_function(bowl, 2, gradient)
    fit.set_variable(0, "x", 0, 0.1)
    fit.set_variable(1, "y", 0, 0.1)
    assert fit.minimise()
    assert fit.values == pytest.approx([32 / 15, -34 / 15], abs=1e-3)
    assert fit.program.gradient


@pytest.mark.parametrize("method", ["minimize", "simplex", "scan", "seek"])
def test_each_method_goes_downhill(method):
    fit = driver(method, strategy=0)
    assert fit.minimise()
    assert fit.minimum < bowl([0, 0])
    if method == "seek":
        fit.tolerance = 2.0
        assert fit.minimise()


def test_an_error_matrix_is_made_where_there_is_none_or_one_is_asked_for():
    walked = driver("simplex")
    walked.minimise()
    assert walked.matrix_status == 3
    asked = driver(strategy=0, valid_errors=True)
    asked.minimise()
    assert asked.matrix_status == 3
    assert asked.hesse()
    assert asked.errors[0] == pytest.approx((16 / 15) ** 0.5, abs=1e-3)


def test_a_matrix_that_cannot_be_had_is_in_the_status():
    fit = driver("simplex", lambda values: 3.0)
    assert fit.minimise()
    assert fit.status == 200


def test_a_fit_out_of_calls_has_failed_but_has_values():
    fit = driver(max_calls=8)
    assert not fit.minimise()
    assert (fit.status, len(fit.values), fit.covariance) == (4, 2, [])


def test_minos_errors_follow_the_error_definition_and_the_precision():
    fit = driver(error_def=4.0, precision=1e-14)
    fit.minimise()
    worked, low, high = fit.minos(0)
    assert (worked, low, high) == (True, pytest.approx(-2.066, abs=1e-2),
                                   pytest.approx(2.066, abs=1e-2))  # fmt: skip
    assert fit.status == 0


def test_minos_errors_that_end_at_a_limit_are_partly_to_be_had():
    fit = driver()
    fit.set_variable(0, "x", 1, 0.1, (-9, 2.5))
    fit.minimise()
    worked, low, high = fit.minos(0)
    assert (worked, high) == (True, 0)
    assert low < -0.9
    assert fit.status == 70


def test_minos_errors_never_found_for_want_of_calls_are_not_to_be_had(monkeypatch):
    fit = driver()
    fit.minimise()
    monkeypatch.setattr(fit.program, "execute", lambda command, numbers=(): 4)
    assert fit.minos(0)[0] is False
    assert fit.status == 40


def test_a_contour_goes_round_the_minimum():
    fit = driver()
    fit.minimise()
    points = fit.contour(0, 1, 8)
    assert len(points) == 8
    assert [bowl(point) - fit.minimum for point in points] == pytest.approx([1] * 8, abs=0.02)
    assert fit.contour(0, 0, 8) == []


def test_a_scan_is_over_what_is_asked_or_two_errors_either_way():
    fit = driver()
    fit.minimise()
    xs, ys = fit.scan(0, 5, -1, 3)
    assert xs == pytest.approx([-1, 0, 1, 2, 3])
    assert ys[0] == pytest.approx(bowl([-1, fit.values[1]]))
    xs, _ = fit.scan(0, 3)
    assert xs[0] == pytest.approx(fit.values[0] - 2 * fit.errors[0])


def test_a_table_gives_the_value_it_is_told_to(capsys):
    fit = driver()
    fit.minimise()
    results(fit.program, 3, 12.5)
    assert capsys.readouterr().out.startswith(" FCN=12.5 FROM MIGRAD")
