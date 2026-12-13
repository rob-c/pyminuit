"""Tests for pyminuit.minuit2.cost: chi2/Poisson, unbinned NLL, linear/LTS, Barlow-Beeston."""

from __future__ import annotations

import numpy as np
import pytest

from pyminuit.minuit2 import MnMigrad, MnUserParameters
from pyminuit.minuit2.cost import (
    VALUE_ERROR,
    DataOptions,
    FitData,
    FractionCost,
    Predictor,
    chi2,
    design,
    effective_chi2,
    eval_log,
    parse,
    poisson,
    solve,
    trimmed,
    unbinned_nll,
    use_fused_arrays,
)
from pyminuit.minuit2.cost.binned import threads


def _gauss(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p[0] * np.exp(-0.5 * ((x - p[1]) / p[2]) ** 2)


def test_binned_chi2_and_poisson_recover_gaussian_with_migrad() -> None:
    x = np.linspace(-4.0, 4.0, 41)
    truth = np.array([120.0, 0.3, 1.1])
    y = _gauss(x, truth)
    err = np.sqrt(np.maximum(y, 1.0))
    data = FitData(x=x[:, None], y=y, error=err, kind=VALUE_ERROR, options=DataOptions())
    pred = Predictor(_gauss, data)

    for cost_fn in (chi2(data, pred), poisson(data, pred)):
        up = MnUserParameters()
        for name, val, step in (("A", 100.0, 5.0), ("mu", 0.0, 0.1), ("sigma", 1.0, 0.1)):
            up.Add(name, val, step)
        res = MnMigrad(lambda p, fn=cost_fn: fn(np.asarray(p)), up)()
        assert res.IsValid()
        found = [float(res.UserParameters().Value(i)) for i in range(3)]
        assert found == pytest.approx(truth.tolist(), abs=2e-2)


def test_effective_chi2_handles_x_and_y_errors() -> None:
    x = np.linspace(0.0, 4.0, 9)
    y = 2.0 * x + 1.0
    data = FitData(
        x=x[:, None], y=y, error=np.full_like(y, 0.2), kind=2, options=DataOptions(),
        xerr=np.full_like(x, 0.1),
    )
    fn = effective_chi2(data, lambda pts, p: p[0] * pts + p[1])
    assert fn(np.array([2.0, 1.0])) == pytest.approx(0.0, abs=1e-12)
    assert fn(np.array([2.5, 1.0])) > 0.0


def test_linear_and_robust_lts_solve_exact_polynomial() -> None:
    x = np.linspace(0.0, 10.0, 21)
    y = 3.0 + 2.0 * x - 0.5 * x * x
    data = FitData(
        x=x[:, None], y=y, error=np.ones_like(y), kind=VALUE_ERROR, options=DataOptions(),
    )
    model = lambda pts, p: p[0] + p[1] * pts + p[2] * pts * pts  # noqa: E731
    basis = design(model, data.coordinates(), np.zeros(3))
    assert basis is not None
    params, cov, val = solve(data, basis, np.zeros(3), np.zeros(3, dtype=bool))
    assert params == pytest.approx([3.0, 2.0, -0.5], abs=1e-10)
    assert val == pytest.approx(0.0, abs=1e-12)
    assert cov.shape == (3, 3)

    corrupted = y.copy()
    corrupted[0] += 500.0
    corrupted[-1] -= 400.0
    noisy = FitData(
        x=x[:, None], y=corrupted, error=np.ones_like(y), kind=VALUE_ERROR, options=DataOptions(),
    )
    rparams, _rcov, rchi2 = trimmed(noisy, basis, np.zeros(3), np.zeros(3, dtype=bool), 0.8)
    assert rparams == pytest.approx([3.0, 2.0, -0.5], abs=1e-8)
    assert rchi2 == pytest.approx(500.0**2 + 400.0**2, abs=1e-6)


def test_unbinned_nll_and_barlow_beeston_fraction_cost() -> None:
    rng = np.random.default_rng(7)
    samples = rng.normal(1.5, 0.8, 400)

    def norm_gauss(x: np.ndarray, p: np.ndarray) -> np.ndarray:
        s = abs(p[1])
        return np.exp(-0.5 * ((x - p[0]) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))

    nll = unbinned_nll(samples, norm_gauss)
    up = MnUserParameters()
    up.Add("mu", 1.0, 0.1)
    up.Add("sigma", 1.0, 0.1)
    up.SetLimits("sigma", 0.05, 5.0)
    res = MnMigrad(lambda p: nll(np.asarray(p)), up)()
    assert res.IsValid()
    assert res.UserParameters().Value(0) == pytest.approx(float(np.mean(samples)), abs=1e-3)

    exp_samples = np.linspace(0.1, 2.0, 40)
    bounded = unbinned_nll(exp_samples, lambda x, p: np.exp(-p[0] * x), [(0.0, 2.0)])
    assert np.isfinite(bounded(np.array([1.0])))
    ext = unbinned_nll(exp_samples, lambda x, p: p[0] * np.exp(-x), [(0.0, 2.0)], extended=True)
    assert np.isfinite(ext(np.array([50.0])))

    t0 = np.array([100.0, 80.0, 40.0, 10.0, 5.0])
    t1 = np.array([5.0, 15.0, 50.0, 90.0, 110.0])
    data = 0.3 * t0 + 0.7 * t1
    fc = FractionCost(data, np.vstack([t0, t1]))
    fup = MnUserParameters()
    fup.Add("f0", 0.5, 0.01)
    fup.SetLimits("f0", 0.0, 1.0)
    fup.Add("f1", 0.5, 0.01)
    fup.SetLimits("f1", 0.0, 1.0)
    fres = MnMigrad(lambda p: fc.objective(np.asarray(p)), fup)()
    assert fres.IsValid()
    vals = np.array([fres.UserParameters().Value(0), fres.UserParameters().Value(1)])
    total, fitted = fc.predictions(vals)
    assert fc.chisquare(total, fitted) < 1e-4
    assert eval_log(np.array([0.0, 1.0])).shape == (2,)
    assert parse("QLR").quiet is True


@pytest.mark.parametrize("squares", [False, True])
@pytest.mark.parametrize("extended", [False, True])
def test_a_likelihood_s_products_are_added_by_what_is_installed(squares, extended) -> None:
    data = FitData(
        x=np.array([[0.5], [1.5], [2.5]]), y=np.array([3.0, 0.0, 7.0]),
        error=np.sqrt([3.0, 1.0, 14.0]), kind=VALUE_ERROR, options=DataOptions(),
        sum_content=10.0, sum_error2=18.0,
    )
    cost = poisson(data, Predictor(lambda x, p: p[0] + p[1] * x, data), extended, squares)
    usual = cost(np.array([1.0, 2.0]))
    added = []

    def fused(a, b, c):
        added.append(np.broadcast_shapes(np.shape(a), np.shape(b), np.shape(c)))
        return a * b + c

    use_fused_arrays(fused)
    try:
        assert cost(np.array([1.0, 2.0])) == usual
        assert added == ([(3,)] if extended or not squares else [])
    finally:
        use_fused_arrays(None)
    assert cost(np.array([1.0, 2.0])) == usual
    assert len(added) < 2


@pytest.mark.parametrize(
    ("option", "robust"),
    [("Q", None), ("Q ROB", 0.0), ("rob=0.75 Q", 0.75), ("QROB=1.0", 0.0), ("ROB=0.", 0.0)],
)
def test_a_trimmed_fit_is_asked_for_with_a_fraction_or_without(option, robust) -> None:
    """Without one, or with one that does not begin with a nought, the fitter chooses."""
    assert parse(option, graph=True).robust == robust
    assert parse(option, graph=False).robust is None
def _in_order(terms: list[float]) -> float:
    total = 0.0
    for term in terms:
        total += term
    return total


def _terms(size: int) -> tuple[FitData, list[float]]:
    """Points whose chi-square's terms are ``y**2``, and those terms."""
    y = np.sqrt(np.arange(1.0, size + 1.0)) / 3.0
    data = FitData(x=np.arange(size)[:, None], y=y, error=np.ones(size), kind=VALUE_ERROR,
                   options=DataOptions())  # fmt: skip
    return data, [float(one) ** 2 for one in y]


@pytest.mark.parametrize(("size", "count", "step"), [(30, 4, 8), (3, 4, 1), (4500, 4, 1125),
                                                     (4500, 2, 1125)])  # fmt: skip
def test_threads_sum_the_points_in_pieces_and_then_the_pieces(size, count, step) -> None:
    """``setAutomaticChunking``: a piece for each thread, or for each thousand points when every
    thread would have more than that."""
    data, terms = _terms(size)
    cost = chi2(data, Predictor(lambda x, p: np.zeros(len(x)), data))
    pieces = [_in_order(terms[at : at + step]) for at in range(0, size, step)]
    with threads(count):
        assert cost(np.zeros(1)) == _in_order(pieces)
    assert cost(np.zeros(1)) == _in_order(terms)


def test_no_points_sum_to_nothing_however_many_threads_there_are() -> None:
    data, _ = _terms(0)
    with threads(3):
        assert chi2(data, Predictor(lambda x, p: np.zeros(0), data))(np.zeros(1)) == 0.0


def test_a_fit_that_fails_leaves_the_next_one_summed_in_order() -> None:
    data, terms = _terms(30)
    with pytest.raises(ZeroDivisionError), threads(4):
        raise ZeroDivisionError
    cost = chi2(data, Predictor(lambda x, p: np.zeros(len(x)), data))
    assert cost(np.zeros(1)) == _in_order(terms)
