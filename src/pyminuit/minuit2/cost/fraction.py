"""Fitting the fractions of Monte Carlo templates to a data histogram - ROOT's ``TFractionFitter``.

The data's bins are Poisson counts, and so is every template's, so the fit varies
both within their statistics: the likelihood is Barlow and Beeston's (Comp. Phys.
Comm. 77 (1993) 219), and its per-bin template factors are solved for analytically
rather than handed to Minuit, leaving one free parameter per template - the
fraction of the data it accounts for. Minuit then minimises that profile
likelihood, which is a negative log-likelihood and so has an error definition of
0.5 rather than 1: one standard deviation is an increase of one half.

What the fit answers with is not the weighted sum of the templates - the factors
of the per-bin solve are what the data prefers, and they are the "smeared"
templates :meth:`FractionFit.predictions` hands back.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..fma import fmuladd as _default_fma

__all__ = [
    "ERRORDEF",
    "STEP",
    "NEWTON_STEP",
    "NEWTON_TURNS",
    "SOLVED",
    "STOPPED",
    "FractionCost",
    "use_fma",
    "use_log",
]

#: The error definition of a negative log-likelihood: ``TFractionFitter``'s ``SetErrorDef(0.5)``.
ERRORDEF = 0.5
#: ROOT's first step for a fraction parameter (``TFractionFitter``'s ``defaultStep``).
STEP = 0.01
#: ``FindPrediction``'s largest Newton step, and how many turns the solve may take.
NEWTON_STEP = 0.2
NEWTON_TURNS = 100000
#: What counts as a solved bin for ``FindPrediction``: the function's value, and its step.
SOLVED = 1e-12
STOPPED = 1e-13


_fma = _default_fma
_clog = math.log


def use_fma(fn: Any) -> None:
    """Install a custom fused multiply-add implementation."""
    global _fma
    _fma = fn


def use_log(fn: Any) -> None:
    """Install a custom natural-logarithm implementation."""
    global _clog
    _clog = fn


class FractionCost:
    """The profile likelihood of some data's bin contents as fractions of some templates.

    ``data`` holds the contents of the bins being fitted, ``templates`` one row per
    template over the same bins, and ``weights`` - optional - one row per template
    of per-bin factors, as ``TFractionFitter::SetWeight`` sets them. Every array is
    plain numbers: which bins those are, and what a histogram is, belongs to the
    caller (see :class:`xrdroot.pyroot.core.fractionfit.TFractionFitter`).
    """

    __slots__ = ("data", "templates", "weights", "integral", "integrals", "measured")

    def __init__(self, data: Any, templates: Any, weights: Any = None) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.templates = np.asarray(templates, dtype=np.float64).reshape(-1, self.data.size)
        if weights is None:
            self.weights = np.ones_like(self.templates)
        else:
            self.weights = np.asarray(weights, dtype=np.float64).reshape(self.templates.shape)
        self.integral = float(self.data.sum())
        #: Each template's integral over the fitted bins, weights left out, as ROOT has it.
        self.integrals = self.templates.sum(axis=1)
        #: Each template's integral over the fitted bins as weighted: ``ComputeFCN``'s ``tot``.
        self.measured = (self.weights * self.templates).sum(axis=1)

    @property
    def npar(self) -> int:
        """The number of fractions, one per template."""
        return int(self.templates.shape[0])

    def fractions(self, params: Any) -> np.ndarray[Any, Any]:
        """What each fit parameter is a fraction of: the data's integral over the template's own."""
        return np.asarray(params, dtype=np.float64) * self.integral / self.measured

    def objective(self, params: Any) -> float:
        """The negative log-likelihood of the data and the templates at their fitted bins.

        Both terms ROOT's ``ComputeFCN`` sums: each template bin's Poisson likelihood
        at the factor the per-bin solve found for it, and the data's at the total
        those factors predict. The sum is one running scalar, accumulated in
        ``ComputeFCN``'s own order - a bin's sources one by one, then the bin's own
        two terms - with the multiply-then-adds the oracle's compiled library
        contracts into fused multiply-adds where it fuses
        (:func:`xrdroot.cppstd.contraction.fmuladd`), and
        the logarithm the C library's (:func:`xrdroot.random.libm.log`). Any other
        order rounds differently, and a likelihood whose bins are solved by a
        Newton iteration has kinks where one last place moves the answer a
        fraction's width: the fit's degenerate valleys make a different rounding a
        different function. ``predictions`` keeps the vectorised solve for the
        plots and the chi-square, which are tolerance-level answers.
        """
        fractions = self.fractions(params)
        strengths = (self.weights * fractions[:, None]).T.tolist()
        data = self.data.tolist()
        weights = self.weights.tolist()
        seen = fractions.tolist()
        result = 0.0
        for at in range(self.data.size):
            d = data[at]
            counts = self.templates[:, at].tolist()
            power = strengths[at]
            ti, k0, aki = _prediction(d, counts, power)
            prediction = 0.0
            for mc in range(len(counts)):
                each = _smeared(counts, weights, seen, mc, at, ti, k0, aki)
                prediction = _fma(seen[mc] * weights[mc][at], each, prediction)
                result -= each
                if counts[mc] > 0 and each > 0:
                    result = _fma(counts[mc], float(_clog(each)), result)
            result -= prediction
            if d > 0 and prediction > 0:
                result = _fma(d, float(_clog(prediction)), result)
        return -result

    def predictions(self, params: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The data each bin is predicted to hold, and each template as the fit smears it.

        ``GetPlot`` draws the first and ``GetMCPrediction`` the second: a template's
        fitted bin is its content over one plus its strength times the bin's
        ``t_i``, or - where the bin's leading source holds no events - the share
        ``A_ki`` the per-bin solve worked out instead.
        """
        fractions = self.fractions(params)
        strengths = self.weights * fractions[:, None]
        t, leading, shared = self.solutions(strengths)
        same = (leading >= 0)[None, :] & (
            fractions[:, None] == fractions[np.maximum(leading, 0)][None, :]
        )
        fitted = np.zeros_like(self.templates)
        np.divide(
            self.templates,
            1.0 + self.weights * fractions[:, None] * t[None, :],
            out=fitted,
            where=self.templates > 0,
        )
        fitted = np.where(same, shared[None, :], fitted)
        total = (fractions[:, None] * self.weights * fitted).sum(axis=0)
        return total, fitted

    def solutions(self, strengths: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], Any]:
        """``FindPrediction`` for every fitted bin: ``t_i``, the leading source and ``A_ki``.

        The leading source is the one with the largest strength, which is ``-1`` where
        none of them is - a bin the data leaves empty, or one solved by Newton's method.

        A bin the data leaves empty needs no solve - its prediction is the data's
        own, zero - and a bin whose leading sources hold no events at all is
        solved in closed form, as the paper's paragraph 5 has it; every other bin
        has its ``t_i`` found by Newton's method.
        """
        empty = np.floor(self.data + 0.5) == 0  # TMath::Nint(d_i) == 0, as ROOT tests it
        top = strengths.max(axis=0)
        closed, leading, shared = self._closed(strengths, top, strengths == top)
        t = np.where(closed, -1.0 / top, 0.0)
        newton = ~empty & ~closed
        t[newton] = self._newton(
            self.data[newton], self.templates[:, newton], strengths[:, newton], top[newton]
        )
        t[empty] = 1.0
        return t, np.where(closed, leading, -1), shared

    def _closed(self, strengths: Any, top: Any, leading: Any) -> tuple[Any, Any, Any]:
        """The bins whose leading sources hold no events: whether it works, and its ``A_ki``.

        ROOT's ``FindPrediction`` asks for the largest strength ``p_j`` and the
        sources sharing it; when none of those sources has an event in the bin, the
        bin is predicted from the ones that do. A negative ``A_ki`` means the data
        cannot be described that way, and the bin goes to Newton's method instead.
        """
        gap = top - strengths
        with np.errstate(divide="ignore", invalid="ignore"):
            others = np.where(leading, 0.0, self.templates * strengths / gap).sum(axis=0)
            shared = (self.data / (1.0 + top) - others) / leading.sum(axis=0)
        found = (self.templates * leading).sum(axis=0) == 0  # contentsMax == 0
        found &= (shared > 0) & (top > 0)
        return found, np.argmax(strengths, axis=0), np.where(found, shared, 0.0)

    def _newton(
        self, data: Any, counts: Any, strengths: Any, top: Any, turns: int = NEWTON_TURNS
    ) -> np.ndarray[Any, Any]:
        """Solve each bin's ``t_i`` by Newton's method, as ``FindPrediction`` does.

        From zero with a step of at most 0.2, restarting from zero with a tenth of
        the step whenever ``t_i`` leaves the range the paper allows it: below
        ``-1/p_max`` the equation has no solution, and at 1 its right-hand side
        diverges. ``t_i`` cannot be smaller than that bound, so this is what keeps
        the iteration inside the interval where the likelihood is defined. ``turns`` is
        how many of them it may take before giving up, as ROOT warns that it has.
        """
        t = np.zeros(strengths.shape[1])
        step = np.full(strengths.shape[1], NEWTON_STEP)
        floor = -1.0 / top
        todo = np.ones(strengths.shape[1], dtype=bool)
        for _ in range(turns):
            if not todo.any():
                break
            out = todo & ((t >= 1.0) | (t < floor))
            t[out] = 0.0
            step[out] /= 10.0
            t, todo = self._turn(data, counts, strengths, t, step, todo)
        return t

    def _turn(
        self, data: Any, counts: Any, strengths: Any, t: Any, step: Any, todo: Any
    ) -> tuple[np.ndarray[Any, Any], Any]:
        """One Newton step for the bins still being solved, and the bins still to solve after it."""
        value = -data / (1.0 - t)
        slope = value / (1.0 - t)
        with np.errstate(
            divide="ignore", invalid="ignore"
        ):  # a strength of zero leaves its template out
            rate = 1.0 / (t + 1.0 / strengths)
            value += (counts * rate).sum(axis=0)
            slope -= (counts * rate * rate).sum(axis=0)
            settled = todo & (np.abs(value) < SOLVED)
            delta = np.clip(np.where(settled, 0.0, -value / slope), -step, step)
        moved = todo & ~settled
        t = np.where(moved, t + delta, t)
        done = settled | (moved & (np.abs(delta) < STOPPED))
        return t, todo & ~done

    def chisquare(self, total: Any, fitted: Any) -> float:
        """``ComputeChisquareLambda``: -2 ln(L of the fit / L of the data as its own model).

        The ratio is 1 for a perfect fit, so this is a goodness of fit that follows
        a chi-square distribution with the fit's degrees of freedom.
        """
        total = np.asarray(total, dtype=np.float64)
        fitted = np.asarray(fitted, dtype=np.float64)
        predicted = float(_ln(total, self.data).sum() + _ln(fitted, self.templates).sum())
        measured = float(
            _ln(self.data, self.data).sum() + _ln(self.templates, self.templates).sum()
        )
        return -2.0 * predicted + 2.0 * measured


def _prediction(d: float, counts: list[float], power: list[float]) -> tuple[float, int, float]:
    """``FindPrediction`` for one bin: ``t_i``, the leading source and ``A_ki``.

    A bin the data leaves empty needs no solve - its prediction is the data's own,
    zero - and a bin whose leading sources hold no events at all is solved in
    closed form, as the paper's paragraph 5 has it, where the share comes out
    positive; every other bin has its ``t_i`` found by Newton's method. The
    leading source is the one with the largest strength, which is ``-1`` for a
    closed-form bin's sources only where none shares the lead.
    """
    if np.floor(d + 0.5) == 0:  # TMath::Nint(d_i) == 0, as ROOT tests it
        return 1.0, -1, 0.0
    k0 = int(np.argmax(power))
    top = power[k0]
    shared = _shared_prediction(d, counts, power, top, k0)
    if shared is not None:
        return -1.0 / top, k0, shared
    return _solved_bin(d, counts, power, -1.0 / top), -1, 0.0


def _shared_prediction(
    d: float, counts: list[float], power: list[float], top: float, k0: int
) -> float | None:
    """The closed-form ``A_ki`` for a bin whose leading sources hold no events.

    ``None`` means the bin is not one of those, or the share it works out to is
    negative - the data cannot be described that way - and Newton's method takes
    the bin instead. The other sources' terms are subtracted one by one, as the
    oracle's library does, not summed first.
    """
    sources, contents = 1, counts[k0]
    for par in range(len(power)):
        if par != k0 and power[par] == top:
            sources += 1
            contents += counts[par]
    if contents != 0:  # contentsMax != 0
        return None
    aki = d / (1.0 + top)
    for par in range(len(power)):
        if par != k0 and power[par] != top:
            aki -= counts[par] * power[par] / (top - power[par])
    return aki / sources if aki > 0 else None


def _solved_bin(
    d: float, counts: list[float], power: list[float], floor: float,
    turns: int = NEWTON_TURNS,
) -> float:  # fmt: skip
    """One bin's ``t_i`` by Newton's method, as ``FindPrediction`` does, one bin at a time.

    From zero with a step of at most 0.2, restarting from zero with a tenth of the
    step whenever ``t_i`` leaves the range the paper allows it: below the floor
    the equation has no solution, and at 1 its right-hand side diverges. Each
    cycle's function value and slope carry the fused multiply-adds the oracle's
    compiled library emits for ``func += a * r`` and ``deriv -= a * r * r``.
    ``turns`` is how many it may take before giving up, as ROOT warns that it has.
    """
    ti, step = 0.0, NEWTON_STEP
    for _ in range(turns):
        if ti >= 1.0 or ti < floor:
            step /= 10.0
            ti = 0.0
        value = -d / (1.0 - ti)
        slope = value / (1.0 - ti)
        for par in range(len(power)):
            rate = 1.0 / (ti + 1.0 / power[par])
            value = _fma(counts[par], rate, value)
            slope = _fma(-(counts[par] * rate), rate, slope)
        if abs(value) < SOLVED:
            break
        delta = -value / slope
        if abs(delta) > step:
            delta = step if delta > 0 else -step
        ti += delta
        if abs(delta) < STOPPED:
            break
    return ti


def _smeared(
    counts: list[float],
    weights: list[list[float]],
    fractions: list[float],
    mc: int,
    at: int,
    ti: float,
    k0: int,
    aki: float,
) -> float:
    """One source's prediction for one bin, as ``ComputeFCN``'s per-source branch has it.

    A source the bin's per-bin solve shared its strength with answers the share
    itself; any other answers its content over one plus its strength times the
    bin's ``t_i`` - a denominator the oracle's library contracts into one fused
    multiply-add - or nothing, where it holds no events.
    """
    if k0 >= 0 and fractions[mc] == fractions[k0]:
        return aki
    if counts[mc] <= 0:
        return 0.0
    return counts[mc] / _fma(weights[mc][at] * fractions[mc], ti, 1.0)


def _ln(values: Any, counts: Any) -> np.ndarray[Any, Any]:
    """``counts * ln(values) - values`` per bin, as ROOT sums it: an empty value adds nothing."""
    values = np.asarray(values, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    nonzero = values != 0
    with np.errstate(divide="ignore"):
        logged = np.where(nonzero, np.log(np.where(nonzero, values, 1.0)), 0.0)
    return np.where(nonzero, counts * logged - values, 0.0)
