"""Minuit2's MIGRAD, ported source for source from ROOT 6.40.

`MnMigrad` in this package is a descent of its own: it reaches the right minimum, but
not by *Minuit2's* path, and the tests that pin a ROOT fit's last digits or its call
count of 74 measure the difference. This module is the whole of Minuit2's own chain
instead - `MnSeedGenerator`, `Numerical2PGradientCalculator`, `MnLineSearch`,
`DavidonErrorUpdator`, `MnPosDef`, `MnHesse` and `VariableMetricBuilder` - in the
internal coordinates `MnUserTransformation` defines, with every function call counted
as `MnFcn` counts them. Each function names the `.cxx` it is transcribed from, so a
divergence can be looked up rather than argued about.

The pieces here are deliberately not shared with `builder.py`'s checked arithmetic
beyond the line search, whose two phase objects are this port already: seven measured
attempts showed that a differently-tuned descent cannot take Minuit2's pieces one at a
time, so this module takes them all at once or not at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .builder import line_search
from .eigen import eigenvalues
from .fma import fmuladd
from .printing import error, warn

#: ``MnMachinePrecision``: ``4 * DBL_EPSILON``.
EPS = 4.0 * 2.220446049250313e-16

#: A measured gradient: its first derivatives, second, and the steps that measured them.
_Gradient = tuple[list[float], list[float], list[float]]
#: ...and ``Eps2 = 2 * sqrt(Eps)``, the step sizes' own floor.
EPS2 = 2.0 * math.sqrt(EPS)

#: How many elements the compiled library's vectorised reductions take at a time: two lanes
#: interleaved four deep. Over those blocks a strict reduction rounds each product before it
#: adds it in order; only the scalar tail past them fuses its multiply-adds.
VECTOR_BLOCK = 8


def _strategy(level: int) -> dict[str, float]:
    """``MnStrategy``'s three tables, as the builder and the Hessian read them."""
    tables = {
        0: (2, 0.5, 0.1, 3, 0.5, 0.1, 1, math.inf),
        1: (3, 0.3, 0.05, 5, 0.3, 0.05, 2, 0.05),
        2: (5, 0.1, 0.02, 7, 0.1, 0.02, 6, -math.inf),
    }
    cycles, step_tol, tol, h_cycles, h_step, h_g2, h_grad, recompute = tables[max(0, min(2, level))]
    return {"cycles": cycles, "step_tol": step_tol, "tol": tol, "h_cycles": h_cycles,
            "h_step": h_step, "h_g2": h_g2, "h_grad": h_grad, "recompute": recompute,
            "refine": level > 0, "force": True,
            "initial_hessian": level == 2}  # fmt: skip


@dataclass
class _State:
    """``MinimumState``: one point of the descent, in internal coordinates."""

    x: list[float]
    fval: float
    grad: list[float]
    g2: list[float]
    gstep: list[float]
    metric: list[list[float]]
    dcovar: float
    edm: float
    nfcn: int
    #: ``MinimumError``'s status, as the covariance flags read it.
    analytical: bool = False
    available: bool = True
    pos_def: bool = True
    made_pos_def: bool = False
    not_pos_def: bool = False
    reached_limit: bool = False
    #: ``MnHesseFailed`` and ``MnInvertFailed``: a Hessian that could not be measured, or
    #: not inverted. Neither is a valid error, but both are an available one, whose
    #: diagonal ``Minuit2Minimizer::Hesse`` reads its failure code from.
    hesse_failed: bool = False
    invert_failed: bool = False
    #: ``MinimumError::Hessian()``, where an updator stored one beside its inverse: Fumili's.
    hessian: list[list[float]] | None = None

    @property
    def valid(self) -> bool:
        """``MinimumState::IsValid()``: an error one of the good statuses gives."""
        return self.available and (self.pos_def or self.made_pos_def or self.not_pos_def)


#: ``long double``, the type Minuit2's parameter transformations compute in. Where it is
#: wider than a double - x87's 80 bits on x86-64 Linux, a 128-bit quad on Linux arm64 -
#: NumPy's ``longdouble`` is the same type, and its ``sin``, ``asin`` and ``sqrt`` are the
#: C library's ``sinl``, ``asinl`` and ``sqrtl``; where it is a double, as on macOS, the
#: transformations are double arithmetic that the compiler contracts into fused
#: multiply-adds. A start that goes in and comes back out of the transformation at
#: ``1.2`` comes back ``1.2`` in the wide type and ``1.2000000000000002`` in a double that
#: is not contracted, so the type is the platform's and not a choice made here.
WIDE = bool(np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant)
_LD = np.longdouble


def _sin_int2ext(value: float, upper: float, lower: float) -> float:
    """``SinParameterTransformation::Int2ext``, for a parameter bounded both ways.

    The width's product with the shifted sine fuses into the add on the lower limit,
    as the compiled library contracts it - a plain product and add rounds twice, which
    is a last place in the external coordinate every function call sees.
    """
    if WIDE:
        return float(_LD(lower) + 0.5 * (_LD(upper) - _LD(lower)) * (np.sin(_LD(value)) + 1.0))
    return fmuladd(0.5 * (upper - lower), math.sin(value) + 1.0, lower)


def _sin_ext2int(value: float, upper: float, lower: float) -> float:
    """``SinParameterTransformation::Ext2int``, kept off the transformation's ends."""
    piby2 = 2.0 * math.atan(1.0)
    distnn = 8.0 * math.sqrt(EPS2)
    if WIDE:
        wide = 2.0 * (_LD(value) - _LD(lower)) / (_LD(upper) - _LD(lower)) - 1.0
        if wide * wide > 1.0 - EPS2:
            return piby2 - distnn if wide > 0.0 else -piby2 + distnn
        return float(np.arcsin(wide))
    yy = 2.0 * (value - lower) / (upper - lower) - 1.0
    if yy * yy > 1.0 - EPS2:
        return piby2 - distnn if yy > 0.0 else -piby2 + distnn
    return math.asin(yy)


def _root_of_square_plus_one(value: float) -> Any:
    """``std::sqrt(value * value + 1.)`` in ``long double``: one fused multiply-add under
    the root where that is a double, as the compiled library contracts it."""
    if WIDE:
        return np.sqrt(_LD(value) * _LD(value) + 1.0)
    return math.sqrt(fmuladd(value, value, 1.0))


def _root_of_square_less_one(yy: Any) -> float:
    """``yy2 < 1. ? 0 : std::sqrt(yy2 - 1)``, the square-root transformations' inverse."""
    yy2 = yy * yy
    if yy2 < 1.0:
        return 0.0
    return float(np.sqrt(yy2 - 1.0)) if WIDE else math.sqrt(yy2 - 1.0)


def _sqrt_low_int2ext(value: float, lower: float) -> float:
    """``SqrtLowParameterTransformation::Int2ext``, for a lower bound only."""
    if WIDE:
        return float(_LD(lower) - 1.0 + _root_of_square_plus_one(value))
    return float(lower - 1.0 + _root_of_square_plus_one(value))


def _sqrt_low_ext2int(value: float, lower: float) -> float:
    yy = (_LD(value) - _LD(lower) + 1.0) if WIDE else value - lower + 1.0
    return _root_of_square_less_one(yy)


def _sqrt_up_int2ext(value: float, upper: float) -> float:
    """``SqrtUpParameterTransformation::Int2ext``, for an upper bound only."""
    if WIDE:
        return float(_LD(upper) + 1.0 - _root_of_square_plus_one(value))
    return float(upper + 1.0 - _root_of_square_plus_one(value))


def _sqrt_up_ext2int(value: float, upper: float) -> float:
    yy = (_LD(upper) - _LD(value) + 1.0) if WIDE else upper - value + 1.0
    return _root_of_square_less_one(yy)


class _Trafo:
    """``MnUserTransformation``: the internal coordinates, over the free parameters.

    A parameter bounded both ways is moved through ``sin``, one with a single bound
    through a square root, and the rest are their own internal coordinates. The
    gradient and the covariance are scaled between the two by the transformation's
    own derivatives, which is what keeps a bounded parameter's error the error a
    reader sees rather than the internal one.
    """

    def __init__(self, parameters: Any) -> None:
        self._all = list(parameters.Params())
        self._free = [(index, each) for index, each in enumerate(self._all)
                      if not each.fixed and not each.IsConst()]  # fmt: skip
        self._starts = [each.value for each in self._all]

    def __len__(self) -> int:
        return len(self._free)

    def ext_of_int(self, i: int) -> int:
        return self._free[i][0]

    def parameter(self, external: int) -> Any:
        return self._all[external]

    def initial(self) -> list[float]:
        """``IntParameters``: the internal values the free parameters stand at."""
        return [self._ext2int(index, each.value) for index, each in self._free]

    def _ext2int(self, external: int, value: float) -> float:
        each = self._all[external]
        if each.lower is not None and each.upper is not None:
            return _sin_ext2int(value, each.upper, each.lower)
        if each.lower is not None:
            return _sqrt_low_ext2int(value, each.lower)
        if each.upper is not None:
            return _sqrt_up_ext2int(value, each.upper)
        return value

    def int2ext(self, i: int, value: float) -> float:
        """``Int2ext``, by internal index."""
        each = self._free[i][1]
        if each.lower is not None and each.upper is not None:
            return _sin_int2ext(value, each.upper, each.lower)
        if each.lower is not None:
            return _sqrt_low_int2ext(value, each.lower)
        if each.upper is not None:
            return _sqrt_up_int2ext(value, each.upper)
        return value

    def dint2ext(self, i: int, value: float) -> float:
        """``DInt2Ext``: ``dPext/dPint``, which scales the gradient."""
        each = self._free[i][1]
        if each.lower is not None and each.upper is not None:
            return float(0.5 * (each.upper - each.lower) * math.cos(value))
        if each.lower is not None:
            return value / math.sqrt(value * value + 1.0)
        if each.upper is not None:
            return -value / math.sqrt(value * value + 1.0)
        return 1.0

    def d2int2ext(self, i: int, value: float) -> float:
        """``D2Int2Ext``: ``d^2Pext/dPint^2``, which a Hessian takes from the gradient."""
        each = self._free[i][1]
        if each.lower is not None and each.upper is not None:
            return float(-0.5 * (each.upper - each.lower) * math.sin(value))
        bent = 1.0 / (value * value + 1.0) ** 1.5
        if each.lower is not None:
            return bent
        return -bent if each.upper is not None else 0.0

    def external(self, internal: list[float]) -> list[float]:
        """``operator()(pstates)``: the whole external vector, fixed ones kept."""
        made = list(self._starts)
        for i, value in enumerate(internal):
            made[self.ext_of_int(i)] = self.int2ext(i, value)
        return made

    def int2ext_error(self, i: int, value: float, err: float) -> float:
        """``Int2extError``: an internal error measured on the external scale."""
        each = self._free[i][1]
        if each.lower is None and each.upper is None:
            return err
        ui = self.int2ext(i, value)
        du1 = self.int2ext(i, value + err) - ui
        du2 = self.int2ext(i, value - err) - ui
        if each.lower is not None and each.upper is not None and err > 1.0:
            du1 = each.upper - each.lower
        return 0.5 * (abs(du1) + abs(du2))

    def int2ext_covariance(self, vec: list[float],
                           cov: list[list[float]]) -> list[list[float]]:  # fmt: skip
        """``Int2extCovariance``: the Jacobian of the transformation, both ways."""
        scales = [self.dint2ext(i, vec[i]) for i in range(len(vec))]
        return [[scales[i] * cov[i][j] * scales[j] for j in range(len(vec))]
                for i in range(len(vec))]  # fmt: skip


class _Counted:
    """``MnFcn``: the function in internal coordinates, every call counted."""

    def __init__(self, fcn: Any, trafo: _Trafo, start: int = 0) -> None:
        self._fcn, self._trafo = fcn, trafo
        self.calls = int(start)

    def up(self) -> float:
        """``Up()``: the change in the function that means one standard deviation."""
        given = getattr(self._fcn, "Up", None)
        return float(given()) if given is not None else 1.0

    def __call__(self, internal: list[float]) -> float:
        self.calls += 1
        return float(self._fcn(self._trafo.external(internal)))


def _initial_gradient(x: list[float], trafo: _Trafo, errordef: float
                      ) -> tuple[list[float], list[float], list[float]]:  # fmt: skip
    """``calculateInitialGradient``: the first guess, from the steps the user gave.

    No function call is made: the gradient is the curvature a step of the user's own
    size implies, ``2 * errordef / dirin**2``, and the step itself is a tenth of the
    range the two sizes span. It is only ever a guess - the two-point gradient then
    replaces it - but it is the guess Minuit2 makes, and the first cycle's step is
    measured against it.
    """
    grad, g2, gstep = [0.0] * len(x), [0.0] * len(x), [0.0] * len(x)
    for i in range(len(x)):
        external, each = trafo.ext_of_int(i), trafo.parameter(trafo.ext_of_int(i))
        var, werr = x[i], abs(each.error)
        save1 = trafo.int2ext(i, var)
        vplu = trafo._ext2int(external, _capped(save1, werr, each, +1.0)) - var
        vmin = trafo._ext2int(external, _capped(save1, werr, each, -1.0)) - var
        gsmin = 8.0 * EPS2 * (abs(var) + EPS2)
        dirin = max(0.5 * (abs(vplu) + abs(vmin)), gsmin)
        g2[i] = 2.0 * errordef / (dirin * dirin)
        gstep[i] = max(gsmin, 0.1 * dirin)
        if each.IsLimited() and gstep[i] > 0.5:
            gstep[i] = 0.5
        grad[i] = g2[i] * dirin
    return grad, g2, gstep


def _capped(save1: float, werr: float, each: Any, sign: float) -> float:
    """One step up or down, onto the nearer bound when it would leave the range."""
    save2 = save1 + sign * werr
    if sign > 0.0 and each.upper is not None and save2 > each.upper:
        return float(each.upper)
    if sign < 0.0 and each.lower is not None and save2 < each.lower:
        return float(each.lower)
    return save2


def _gradient_step(g2: float, epspri: float, gstep: float, dfmin: float, vrysml: float,
                   at: float, limited: bool) -> float:  # fmt: skip
    """The two-point gradient's own step: as large as the curvature can afford.

    ``epspri`` comes in rather than being recomputed: the C++ takes it once per
    parameter, from the gradient the cycles started with, and keeps it for every
    cycle after - a cycle that has measured a steeper derivative does not tighten
    its own step size (the term is a floor against a vanishing curvature, not a
    live estimate of one). Recomputing it from the fresh derivative moves the
    step a few parts in ``1e8``, which the step-tolerance then reads as settled -
    and on a surface with kinks, that is enough to cross one.
    """
    optstp = math.sqrt(dfmin / (abs(g2) + epspri))
    step = max(optstp, abs(0.1 * gstep))
    if limited and step > 0.5:
        step = 0.5
    step = min(step, 10.0 * abs(gstep))
    return max(step, max(vrysml, 8.0 * abs(EPS2 * at)))


def _two_point(fcn: _Counted, x: list[float], fval: float, trafo: _Trafo,
               table: dict[str, float], previous: tuple[list[float], list[float], list[float]]
               ) -> tuple[list[float], list[float], list[float]]:  # fmt: skip
    """``Numerical2PGradientCalculator``: the central-difference gradient, two points
    per parameter per cycle, each cycle's step taken from the curvature the last one
    measured until the two agree as closely as the strategy asks."""
    grad, g2, gstep = list(previous[0]), list(previous[1]), list(previous[2])
    dfmin = 8.0 * EPS2 * (abs(fval) + fcn.up())
    vrysml = 8.0 * EPS * EPS
    for i in range(len(x)):
        _cycled(fcn, x, fval, i, dfmin, vrysml, grad, g2, gstep, trafo, table)
    return grad, g2, gstep


def _cycled(fcn: _Counted, x: list[float], fval: float, i: int, dfmin: float,
            vrysml: float, grad: list[float], g2: list[float], gstep: list[float],
            trafo: _Trafo, table: dict[str, float]) -> None:  # fmt: skip
    """One parameter's share of the two-point gradient: cycles until it settles."""
    each = trafo.parameter(trafo.ext_of_int(i))
    xtf, stepb4 = x[i], 0.0
    epspri = EPS2 + abs(grad[i] * EPS2)  # once, from the gradient the cycles start with
    for _ in range(int(table["cycles"])):
        step = _gradient_step(g2[i], epspri, gstep[i], dfmin, vrysml, xtf, each.IsLimited())
        if abs((step - stepb4) / step) < table["step_tol"]:
            break
        gstep[i], stepb4 = step, step
        fs1, fs2 = _pair(fcn, x, i, xtf, step)
        before = grad[i]
        grad[i] = 0.5 * (fs1 - fs2) / step
        g2[i] = (fs1 + fs2 - 2.0 * fval) / step / step
        if abs(before - grad[i]) / (abs(grad[i]) + dfmin / step) < table["tol"]:
            break


def _pair(fcn: _Counted, x: list[float], i: int, xtf: float,
          step: float) -> tuple[float, float]:  # fmt: skip
    """The function one step either side of a coordinate, the coordinate put back."""
    x[i] = xtf + step
    fs1 = fcn(x)
    x[i] = xtf - step
    fs2 = fcn(x)
    x[i] = xtf
    return fs1, fs2


def _analytical(fcn: Any, x: list[float], trafo: _Trafo) -> tuple[list[float], None, None]:
    """``AnalyticalGradientCalculator``: the function's own derivatives, scaled into
    the internal coordinates. It makes no call and carries no second derivative."""
    given = fcn.Gradient(trafo.external(x))
    grad = [trafo.dint2ext(i, x[i]) * float(given[trafo.ext_of_int(i)])
            for i in range(len(x))]  # fmt: skip
    return grad, None, None


def _user_hessian(fcn: Any) -> Any:
    """The FCN's own second derivatives, which Minuit2 asks for only beside its gradient."""
    return getattr(fcn, "_hessian", None) if _user_gradient(fcn) else None


def _analytical_hessian(fcn: Any, x: list[float], trafo: _Trafo) -> list[list[float]]:
    """``AnalyticalGradientCalculator::Hessian``: the FCN's own, in internal coordinates,
    where a bounded parameter's bend adds its gradient's share to the diagonal."""
    outside = trafo.external(x)
    given, slopes = fcn._hessian(outside), fcn.Gradient(outside)
    size = len(x)
    made = [[0.0] * size for _ in range(size)]
    scale = [trafo.dint2ext(i, x[i]) for i in range(size)]
    for i in range(size):
        at = trafo.ext_of_int(i)
        for j in range(i, size):
            made[i][j] = made[j][i] = (
                scale[i] * float(given[at][trafo.ext_of_int(j)]) * scale[j]
            )
        made[i][i] += trafo.d2int2ext(i, x[i]) * float(slopes[at])
    return made


def _known_slopes(fcn: _Counted, x: list[float], trafo: _Trafo) -> _Gradient:
    """The gradient and the curvature the FCN says itself, and for a step the length of one
    that ``NegativeG2LineSearch`` takes where no gradient was measured with any."""
    hessian = _analytical_hessian(fcn._fcn, x, trafo)
    grad, _, _ = _analytical(fcn._fcn, x, trafo)
    return grad, [hessian[i][i] for i in range(len(x))], [1.0] * len(x)


def _user_gradient(fcn: Any) -> bool:
    """``ModularFunctionMinimizer``'s choice: the FCN's own gradient when it has one."""
    if getattr(fcn, "_gradient", None) is not None:
        return True
    asked = getattr(fcn, "HasGradient", None)
    return bool(asked()) if callable(asked) else False


def _gradient_of(fcn: _Counted, trafo: _Trafo, table: dict[str, float], analytical: bool,
                 x: list[float], fval: float, previous: _State) -> _State:  # fmt: skip
    """The builder's gradient at a point: the FCN's own, or the two-point one."""
    if analytical:
        grad, g2, gstep = _analytical(fcn._fcn, x, trafo)
        return _State(x, fval, grad, previous.g2 if g2 is None else g2,
                      previous.gstep if gstep is None else gstep, previous.metric,
                      previous.dcovar, previous.edm, fcn.calls, analytical=True)
    grad, g2, gstep = _two_point(fcn, x, fval, trafo, table,
                                  (previous.grad, previous.g2, previous.gstep))
    return _State(x, fval, grad, g2, gstep, previous.metric, previous.dcovar,
                  previous.edm, fcn.calls)  # fmt: skip


def _edm(grad: list[float], metric: list[list[float]]) -> float:
    """``VariableMetricEDMEstimator``: half the gradient seen through the metric.

    The C++ is ``0.5 * similarity(g, V)`` - the packed product of ``V`` with the
    gradient, then one fused running scalar - which is not the same roundings as a
    plain triple sum over the whole matrix.
    """
    return 0.5 * _dot(grad, _dspmv(metric, 1.0, grad))


def _dual(update: list[list[float]], delgam: float, gvg: float, dx: list[float],
          vg: list[float]) -> None:  # fmt: skip
    """The dual-BFGS arm ``delgam > gvg`` adds: ``gvg * outer(dx/delgam - vg/gvg)``.

    The vector is evaluated arm by arm - ``vg`` scaled by ``1/gvg`` first, ``dx`` fused
    into it with the ``1/delgam`` product - and its outer product carries ``gvg`` as
    the scale, all as the expression templates evaluate it.
    """
    weight = [fmuladd(1.0 / delgam, moved, held * (-(1.0 / gvg)))
              for moved, held in zip(dx, vg, strict=True)]  # fmt: skip
    _spr(update, gvg, weight)


def _combined(update: list[list[float]], metric: list[list[float]]) -> None:
    """``vUpd += v0`` over the triangle, mirrored into the square the descent keeps.

    Minuit2 stores the packed triangle only; the full square here needs the lower
    half copied too, which is safe in the same pass because every mirror reads an
    upper entry an earlier row has already added.
    """
    for row in range(len(update)):
        for column in range(len(update)):
            if column >= row:
                update[row][column] = update[row][column] + metric[row][column]
            else:
                update[row][column] = update[column][row]


def _davidon(metric: list[list[float]], dcovar: float, dx: list[float],
             dg: list[float]) -> tuple[list[list[float]], float]:  # fmt: skip
    """``DavidonErrorUpdator::Update``, through the library's own kernels.

    The C++ writes the update with expression templates, which fold the divisions into
    per-arm scales and evaluate through four kernels: the packed product for ``v0 * dg``,
    the rank-one update for each outer product, and the fused running scalar for both
    inner products.  An expression's arms are evaluated back to front - the negated
    ``vg`` outer product lands first and the ``dx`` one accumulates onto it, and the
    dual-BFGS arm's vector is likewise ``vg/gvg`` scaled first with ``dx/delgam`` fused
    into it - and since a fused multiply-add does not commute, the order is the value.
    A numpy formula for the same algebra rounds differently at the last place in four
    of six elements on the fraction fit's very first update, which is a different probe
    point two iterations later.

    ``Dcovar`` tracks how much of the metric this update replaced, which is what decides
    whether a Hessian is worth recomputing at the end.
    """
    delgam = _dot(dx, dg)
    if delgam == 0.0:
        warn("DavidonErrorUpdator",
             "delgam = 0 : cannot update - return same matrix (details in info log)")
        return metric, dcovar
    if delgam < 0.0:
        # The library only says so here - it does not return, and the rank-two update
        # below is still what the metric gets, which is why a descent that runs through
        # this warning is bit for bit the one that never printed it.
        warn("DavidonErrorUpdator",
             "delgam < 0 : first derivatives increasing along search line (details in info log)")
    vg = _dspmv(metric, 1.0, dg)
    gvg = _dot(dg, vg)
    if gvg <= 0.0:
        warn("DavidonErrorUpdator", "gvg <= 0 : cannot update - return same matrix")
        return metric, dcovar
    update = [[0.0] * len(dx) for _ in range(len(dx))]
    _spr(update, -(1.0 / gvg), vg)
    _spr(update, 1.0 / delgam, dx)
    if delgam > gvg:
        _dual(update, delgam, gvg, dx, vg)
    sum_update = _abs_triangle(update)
    _combined(update, metric)
    total = _abs_triangle(update)
    return update, 0.5 * (dcovar + (sum_update / total if total else 0.0))


def _abs_triangle(matrix: Any) -> float:
    """``sum_of_elements``: the absolute values of the triangle a symmetric matrix stores.

    Minuit2's own helper sums ``std::abs`` over the ``n(n+1)/2`` elements a symmetric
    matrix keeps, which is why a ``Dcovar`` is never negative however much of the
    metric an update replaces - and a descent whose update cancelled half its metric
    keeps iterating instead of reading a negative share as a stop. The sum runs in the order
    the packed storage keeps them, column by column down to the diagonal, one at a time.
    """
    rows = np.asarray(matrix, dtype=float).tolist()
    total = 0.0
    for column in range(len(rows)):
        for row in range(column + 1):
            total += abs(rows[row][column])
    return total


def _listed(matrix: Any) -> list[list[float]]:
    """A numpy matrix back as the plain lists the descent keeps."""
    return [[float(each) for each in row] for row in matrix]


def _least_diagonal(work: list[list[float]]) -> float:
    """``MnPosDef``'s scan: the least diagonal entry, and a warning for each that is
    not positive - the message's own index and value in it, as the library's has."""
    dgmin = work[0][0]
    for i in range(len(work)):
        if work[i][i] <= 0.0:
            warn("MnPosDef", "non-positive diagonal element in covariance matrix[", i, "] =",
                 work[i][i])
        if work[i][i] < dgmin:
            dgmin = work[i][i]
    return dgmin


def _pos_def(metric: list[list[float]], dcovar: float
             ) -> tuple[list[list[float]], float, bool]:  # fmt: skip
    """``MnPosDef``: the metric made positive definite, eigenvalue by eigenvalue.

    A diagonal that has slipped below zero is lifted by what it lacks; the scaled
    matrix's eigenvalues then decide whether more is needed. The answer says whether
    it had to repair anything, which the covariance flags report; a repaired metric is
    not one to trust, and its ``Dcovar`` is one, ``MinimumError``'s for any status but good.
    """
    work = [list(row) for row in metric]
    if len(work) == 1:
        return _single_pos_def(work, dcovar)
    dgmin = _least_diagonal(work)
    dg = 0.5 + max(1e-12, EPS2) - dgmin if dgmin <= 0.0 else 0.0
    if dgmin <= 0.0:
        warn("MnPosDef", "Added to diagonal of Error matrix a value", dg)
    scaled = _correlations(work, dg, len(work))
    low, high = _eigen_ends(scaled)
    if low > max(1e-12, EPS2) * max(abs(high), 1.0):
        return work, dcovar, True
    added = fmuladd(0.001, max(abs(high), 1.0), -low)
    for i in range(len(work)):
        work[i][i] *= 1.0 + added
    return work, 1.0, False


def _single_pos_def(work: list[list[float]], dcovar: float
                    ) -> tuple[list[list[float]], float, bool]:  # fmt: skip
    """The one-by-one case: a healthy entry is the metric, and one below ``Eps`` is a one.

    A NaN is neither, and ``MnPosDef`` carries it through the general arithmetic into a
    NaN it calls made positive definite - which ``Invert`` then refuses, so a function
    that is NaN all round ends in a failed inversion, not a covariance of one.
    """
    if work[0][0] < EPS:
        return [[1.0]], 1.0, False
    if work[0][0] >= EPS:
        return work, dcovar, True
    return [[math.nan]], 1.0, False


#: ``precis`` of Minuit2's ``mneigen``: what counts as nothing off the diagonal.
EIGEN_TOLERANCE = 1e-6


def _correlations(work: list[list[float]], dg: float, size: int) -> list[list[float]]:
    """The diagonal lifted by what it lacks, and the correlation-scaled matrix that exposes.

    Each diagonal entry is lifted by ``dg`` and never allowed below zero - a zero becomes
    one, as ``MnPosDef`` does - and the scaled matrix is the metric divided by the square
    roots of its diagonal, whose eigenvalues decide whether more lifting is needed.
    """
    scaled = [[0.0] * size for _ in range(size)]
    scale: list[float] = []
    for i in range(size):
        work[i][i] = max(work[i][i] + dg, 0.0) or 1.0
        scale.append(1.0 / math.sqrt(work[i][i]))
        for j in range(i + 1):
            scaled[i][j] = scaled[j][i] = work[i][j] * scale[i] * scale[j]
    return scaled


def _eigen_ends(matrix: list[list[float]]) -> tuple[float, float]:
    """The smallest and largest eigenvalue of a symmetric matrix, as ``mneigen`` leaves them."""
    values = eigenvalues(matrix, EIGEN_TOLERANCE)
    return values[0], values[-1]


def _seed(fcn: _Counted, trafo: _Trafo, table: dict[str, float], analytical: bool,
          covariance: list[list[float]] | None = None) -> _State:  # fmt: skip
    """``MnSeedGenerator``: the first state, its metric and its EDM.

    The metric is the inverse of the curvature the two-point gradient measured -
    ``1/g2``, or one where the curvature is nothing - and ``Dcovar`` starts at one,
    which says the metric is a guess. An FCN with its own gradient but no second
    derivative is seeded numerically all the same, because the seed needs a curvature;
    the builder then uses the FCN's gradient. One with both is asked for both. A start
    that carries a covariance is seeded from that instead (:func:`_seeded_from`).
    """
    x = trafo.initial()
    fval = fcn(x)
    grad, g2, gstep = _seed_gradient(fcn, trafo, x, fval, table)
    if covariance is not None and len(covariance) == len(x):
        return _seeded_from(fcn, (x, fval, grad, g2, gstep), covariance, analytical)
    metric = [[0.0] * len(x) for _ in range(len(x))]
    for i in range(len(x)):
        metric[i][i] = 1.0 / g2[i] if g2[i] > EPS else 1.0
    state = _State(x, fval, grad, g2, gstep, metric, 1.0, _edm(grad, metric), fcn.calls,
                   analytical=analytical)
    del analytical
    state = _without_negative_g2(fcn, trafo, table, state)
    if table["initial_hessian"]:
        # ``ComputeInitialHessian``: the high strategy seeds from a measured Hessian rather
        # than the curvature guesses, which is what walks the bound cases to their edges.
        return _hesse(fcn, state, trafo, table, 200 + 100 * len(x) + 5 * len(x) * len(x))
    return state


def _seeded_from(fcn: _Counted, point: tuple[list[float], float, list[float], list[float],
                                              list[float]],
                 covariance: list[list[float]], analytical: bool) -> _State:  # fmt: skip
    """``MnSeedGenerator`` over a state that carries an internal covariance.

    That covariance is the metric, and trusted - ``Dcovar`` is nothing - save a diagonal
    element too small to be one, which the curvature's ``1/g2`` (or one) stands in for;
    neither the negative-curvature walk nor a seeding Hessian is run. This is how each
    MINOS probe starts from the one before it: ``MnApplication`` keeps the minimum's
    user state, covariance and all, and the next MIGRAD is seeded from it.
    """
    x, fval, grad, g2, gstep = point
    metric = [[float(value) for value in row] for row in covariance]
    for i, row in enumerate(metric):
        if not row[i] > EPS:
            row[i] = 1.0 / g2[i] if g2[i] > EPS else 1.0
    return _State(x, fval, grad, g2, gstep, metric, 0.0, _edm(grad, metric), fcn.calls,
                  analytical=analytical)  # fmt: skip


def _seed_gradient(fcn: _Counted, trafo: _Trafo, x: list[float], fval: float,
                   table: dict[str, float]) -> _Gradient:  # fmt: skip
    """The seed's gradient: the initial guess first, then the two-point rule - or what the
    FCN says itself, where it says its second derivatives too."""
    if _user_hessian(fcn._fcn) is not None:
        return _known_slopes(fcn, x, trafo)
    previous = _initial_gradient(x, trafo, fcn.up())
    return _two_point(fcn, x, fval, trafo, table, previous)


def _without_negative_g2(fcn: _Counted, trafo: _Trafo, table: dict[str, float],
                         state: _State) -> _State:  # fmt: skip
    """``NegativeG2LineSearch``: a curvature that came out negative is made positive.

    A second derivative below zero at the start means the seed sits on a bump or a
    flat fold; Minuit walks each such coordinate the way its gradient points until
    the curvature comes back positive, and only then starts descending.
    """
    if not any(each <= 0.0 for each in state.g2):
        return state
    return _walked_negative(fcn, trafo, table, state)


def _offends(grad: float, g2: float) -> bool:
    """Whether a coordinate's curvature came out negative enough to walk it.

    A curvature at or below zero is walked unless both it and the gradient are nothing
    at all, which is where Minuit2's own loop steps over the coordinate.
    """
    return g2 <= 0.0 and not (abs(grad) < EPS and abs(g2) < EPS)


#: What a walk hands back: where it landed, the value there, and the fresh gradient.
_Walked = tuple[list[float], float, list[float], list[float], list[float]]


def _walked_along(fcn: _Counted, trafo: _Trafo, table: dict[str, float], x: list[float],
                  fval: float, grad: list[float], g2: list[float], gstep: list[float],
                  i: int) -> _Walked:  # fmt: skip
    """One offending coordinate walked the way its gradient points, and the state there.

    The gradient is measured again where the walk lands, as ``NegativeG2LineSearch``
    does before its scan restarts from the first coordinate.
    """
    step = [0.0] * len(x)
    step[i] = gstep[i] if grad[i] < 0 else -gstep[i]
    gdel = step[i] * grad[i]
    slam, moved = line_search(fcn, x, step, gdel, f0=fval)
    x = [at + slam * move for at, move in zip(x, step, strict=True)]
    if _user_hessian(fcn._fcn) is not None:
        return x, moved, *_known_slopes(fcn, x, trafo)
    grad, g2, gstep = _two_point(fcn, x, moved, trafo, table, (grad, g2, gstep))
    return x, moved, grad, g2, gstep


def _walked_negative(fcn: _Counted, trafo: _Trafo, table: dict[str, float],
                     state: _State) -> _State:  # fmt: skip
    """The walk itself: one line search per offending coordinate, then a new gradient.

    Each offending coordinate is walked alone, the gradient is measured again at the
    place it lands, and the scan restarts from the first coordinate - up to ``2n``
    rounds, as ``NegativeG2LineSearch`` does. The metric is then rebuilt from the
    curvature the walk ended with - which is what makes the seed's first step point
    along the valley the walk found, and not the one it started on.
    """
    x, fval = list(state.x), state.fval
    grad, g2, gstep = list(state.grad), list(state.g2), list(state.gstep)
    rounds, walking = 0, True
    while walking and rounds <= 2 * len(x):
        walking = False
        for i in range(len(x)):
            if _offends(grad[i], g2[i]):
                x, fval, grad, g2, gstep = _walked_along(fcn, trafo, table, x, fval,
                                                         grad, g2, gstep, i)  # fmt: skip
                walking = True
                break
        rounds += 1
    metric = [[0.0] * len(x) for _ in range(len(x))]
    for i in range(len(x)):
        metric[i][i] = 1.0 / g2[i] if abs(g2[i]) > EPS else 1.0
    edm = _edm(grad, metric)
    known = _user_hessian(fcn._fcn) is not None
    return _State(x, fval, grad, g2, gstep, metric, 1.0, edm, fcn.calls, analytical=known,
                  pos_def=edm >= 0.0, not_pos_def=edm < 0.0)  # fmt: skip


def _hesse(fcn: _Counted, state: _State, trafo: _Trafo, table: dict[str, float],
           maxcalls: int) -> _State:  # fmt: skip
    """``MnHesse::ComputeNumerical``: the Hessian at a point, then its inverse.

    The diagonal is measured with steps the gradient's own steps suggest, cycled
    until the curvature stops moving; the off-diagonal is one mixed difference per
    pair, measured from the same steps. The result is made positive definite before
    it is inverted, which is the covariance the minimum is reported with.
    """
    if state.analytical and _user_hessian(fcn._fcn) is not None:
        return _hesse_known(fcn, state, trafo)
    n = len(state.x)
    x, amin = list(state.x), fcn(state.x)
    aimsag = math.sqrt(EPS2) * (abs(amin) + fcn.up())
    g2, gst, grd = _hesse_gradient(fcn, trafo, table, state, x, amin)
    dirin, yy = list(gst), [0.0] * n
    vhmat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        spent = _diagonal(fcn, x, amin, aimsag, i, g2, grd, gst, dirin, yy, trafo, table)
        if spent is None:
            return _failed(fcn, state, g2, n, False)
        vhmat[i][i] = g2[i]
        if fcn.calls > maxcalls:
            return _failed(fcn, state, g2, n, True)
    _refined(fcn, trafo, table, x, amin, grd, g2, gst)
    _off_diagonal(fcn, x, amin, vhmat, dirin, yy, n)
    return _inverted(fcn, state, vhmat, grd, g2, gst, table)


def _hesse_known(fcn: _Counted, state: _State, trafo: _Trafo) -> _State:
    """``MnHesse``'s ``ComputeAnalytical``: the FCN's own Hessian inverted, and no call made -
    nor owned to, where the state's own count is behind the function's."""
    made = _analytical_hessian(fcn._fcn, state.x, trafo)
    g2 = [made[i][i] for i in range(len(made))]
    found = _inverted(fcn, state, made, list(state.grad), g2, list(state.gstep), {"force": True})
    found.analytical, found.nfcn = True, state.nfcn
    return found


def _hesse_gradient(fcn: _Counted, trafo: _Trafo, table: dict[str, float], state: _State,
                    x: list[float], amin: float) -> _Gradient:  # fmt: skip
    """The gradient a Hessian starts from: a fresh two-point one when analytical."""
    if not state.analytical:
        return list(state.g2), list(state.gstep), list(state.grad)
    previous = _initial_gradient(x, trafo, fcn.up())
    grd, g2, gst = _two_point(fcn, x, amin, trafo, table, previous)
    return g2, gst, grd


def _diagonal(fcn: _Counted, x: list[float], amin: float, aimsag: float, i: int,
              g2: list[float], grd: list[float], gst: list[float], dirin: list[float],
              yy: list[float], trafo: _Trafo, table: dict[str, float]) -> bool | None:  # fmt: skip
    """One diagonal element: cycles of a central second difference until it settles.

    ``None`` says the sag never left zero - the Hessian cannot be measured there.
    """
    xtf = x[i]
    dmin = 8.0 * EPS2 * (abs(xtf) + EPS2)
    d = max(abs(gst[i]), dmin)
    for _ in range(int(table["h_cycles"])):
        pair = _sag(fcn, x, amin, i, xtf, d, trafo)
        if pair is None:
            return None
        fs1, fs2, d = pair
        before = g2[i]
        g2[i] = (fs1 + fs2 - 2.0 * amin) / (d * d)
        grd[i] = (fs1 - fs2) / (2.0 * d)
        gst[i] = d
        dirin[i] = d
        yy[i] = fs1
        dlast = d
        d = math.sqrt(2.0 * aimsag / abs(g2[i]))
        if trafo.parameter(i).IsLimited():
            d = min(0.5, d)
        d = max(d, dmin)
        if abs((d - dlast) / d) < table["h_step"]:
            break
        if abs((g2[i] - before) / g2[i]) < table["h_g2"]:
            break
        d = min(d, 10.0 * dlast)
        d = max(d, 0.1 * dlast)
    return True


def _sag(fcn: _Counted, x: list[float], amin: float, i: int, xtf: float, d: float,
         trafo: _Trafo) -> tuple[float, float, float] | None:  # fmt: skip
    """The pair a sag needs, the step growing while it measures zero."""
    for _ in range(5):
        fs1, fs2 = _pair(fcn, x, i, xtf, d)
        if fs1 + fs2 - 2.0 * amin != 0.0:
            return fs1, fs2, d
        if trafo.parameter(i).IsLimited():
            if d > 0.5:
                return None
            d = min(d * 10.0, 0.51)
            continue
        d *= 10.0
    return None


def _refined(fcn: _Counted, trafo: _Trafo, table: dict[str, float], x: list[float],
             amin: float, grd: list[float], g2: list[float], gst: list[float]) -> None:  # fmt: skip
    """``HessianGradientCalculator``: the first derivatives measured again at the
    Hessian's own steps, so the reported gradient and the Hessian agree."""
    if not table["refine"]:
        return
    dfmin = 4.0 * EPS2 * (abs(amin) + fcn.up())
    for i in range(len(x)):
        _refined_cycle(fcn, x, i, dfmin, grd, g2, gst, int(table["h_grad"]))


def _refined_cycle(fcn: _Counted, x: list[float], i: int, dfmin: float, grd: list[float],
                   g2: list[float], gst: list[float], cycles: int) -> None:  # fmt: skip
    """One parameter's refined gradient, its step shrinking until the derivative holds.

    The cycle count is the strategy's own ``HessianGradientNCycles`` - two at strategy 1 -
    and not a constant: it is what keeps a HESSE at the default strategy to ROOT's call
    count, a third cycle apiece being two evaluations per parameter the C++ never makes.
    A derivative that moved by more than it did the time before is given up on only from the
    third cycle: the one a descent leaves behind can be off by any amount.
    """
    xtf = x[i]
    dmin = 4.0 * EPS2 * (xtf + EPS2)
    epspri = EPS2 + abs(grd[i] * EPS2)
    d = 0.2 * abs(gst[i])
    d = min(d, math.sqrt(dfmin / (abs(g2[i]) + epspri)))
    d = max(d, dmin)
    chgold, dgmin, grdold, grdnew = 10000.0, 0.0, 0.0, 0.0
    for cycle in range(cycles):
        fs1, fs2 = _pair(fcn, x, i, xtf, d)
        grdold, grdnew = grd[i], (fs1 - fs2) / (2.0 * d)
        dgmin = EPS * (abs(fs1) + abs(fs2)) / d
        if grdnew == 0.0:
            break
        change = abs((grdold - grdnew) / grdnew)
        if change > chgold and cycle > 1:
            break
        chgold = change
        grd[i], gst[i] = grdnew, d
        if change < 0.05 or abs(grdold - grdnew) < dgmin or d < dmin:
            break
        d *= 0.2


def _pair_index(at: int, offset: int, n: int) -> tuple[int, int, int]:
    """The pair ``MnHesse``'s loop visits next, and the offset its walk carries.

    The C++ walks the upper triangle with one running ``offset`` that jumps each time
    the inner index wraps - the arithmetic of its single loop, kept exactly.
    """
    i = (at + offset) // (n - 1)
    grown = offset + i if (at + offset) % (n - 1) == 0 else offset
    j = (at + grown) % (n - 1) + 1
    return i, j, grown


def _mixed(fcn: _Counted, x: list[float], amin: float, dirin: list[float],
           yy: list[float], i: int, j: int) -> float:  # fmt: skip
    """One mixed second difference: the curvature in two coordinates at once."""
    fs1 = fcn(x)
    return (fs1 + amin - yy[i] - yy[j]) / (dirin[i] * dirin[j])


def _off_diagonal(fcn: _Counted, x: list[float], amin: float, vhmat: list[list[float]],
                  dirin: list[float], yy: list[float], n: int) -> None:  # fmt: skip
    """The mixed second differences, one evaluation per pair, in Minuit2's order."""
    if n <= 1:
        return
    offset = 0
    last = n * (n - 1) // 2 - 1
    for at in range(n * (n - 1) // 2):
        i, j, offset = _pair_index(at, offset, n)
        if (i + 1) == j or at == 0:
            x[i] += dirin[i]
        x[j] += dirin[j]
        vhmat[i][j] = vhmat[j][i] = _mixed(fcn, x, amin, dirin, yy, i, j)
        x[j] -= dirin[j]
        if j % (n - 1) == 0 or at == last:
            x[i] -= dirin[i]


def _inverted(fcn: _Counted, state: _State, vhmat: list[list[float]], grd: list[float],
              g2: list[float], gst: list[float], table: dict[str, float]) -> _State:  # fmt: skip
    """The Hessian made positive definite and inverted: the covariance, and the EDM."""
    n = len(vhmat)
    fixed, _, kept = _pos_def(vhmat, 1.0)
    if not table["force"]:
        fixed = [list(row) for row in vhmat]
    inverse = _inverse(fixed)
    if inverse is None:
        return _failed_inverse(state, g2, n, fcn.calls)
    inverse = _symmetrised(inverse)
    edm = _edm(grd, inverse)
    # A Hessian ``MnPosDef`` had to change is ``MnMadePosDef`` when the strategy forces it
    # positive and ``MnNotPosDef`` when it was inverted as measured.
    forced = bool(table["force"])
    return _State(list(state.x), state.fval, grd, g2, gst, inverse, 0.0 if kept else 1.0, edm,
                  fcn.calls, pos_def=kept, made_pos_def=not kept and forced,
                  not_pos_def=not kept and not forced)  # fmt: skip


def _symmetrised(matrix: list[list[float]]) -> list[list[float]]:
    """The matrix with its two triangles averaged, as a symmetric storage keeps it.

    ``MnAlgebraicSymMatrix`` keeps one triangle, so the inverse the C++ computes cannot
    differ from its own transpose; a general inversion's rounding can, by a last bit,
    which a reader comparing ``Covariance()(0, 1)`` with ``(1, 0)`` sees.
    """
    return [[0.5 * (matrix[row][column] + matrix[column][row])
             for column in range(len(matrix))] for row in range(len(matrix))]  # fmt: skip


def _diagonal_inverse(g2: list[float], n: int) -> list[list[float]]:
    """The diagonal ``MnHesse`` falls back to: ``1/g2``, or one where it is nothing."""
    metric = [[0.0] * n for _ in range(n)]
    for j in range(n):
        each = 1.0 if g2[j] < EPS2 else 1.0 / g2[j]
        metric[j][j] = 1.0 if each < EPS2 else each
    return metric


def _failed(fcn: _Counted, state: _State, g2: list[float], n: int, exhausted: bool
            ) -> _State:  # fmt: skip
    """``MnHesseFailed``, or the call limit: the diagonal of ``1/g2`` is the answer."""
    return _State(list(state.x), state.fval, state.grad, g2, state.gstep,
                  _diagonal_inverse(g2, n), 1.0, state.edm, fcn.calls,
                  available=False, pos_def=False, reached_limit=exhausted,
                  hesse_failed=not exhausted)  # fmt: skip


def _failed_inverse(state: _State, g2: list[float], n: int, calls: int) -> _State:
    """``MnInvertFailed``: the diagonal again, which at least is positive."""
    return _State(list(state.x), state.fval, state.grad, g2, state.gstep,
                  _diagonal_inverse(g2, n), 1.0, state.edm, calls,
                  available=False, pos_def=False, invert_failed=True)  # fmt: skip


def squeezed(covariance: list[list[float]], index: int) -> list[list[float]]:
    """``MnCovarianceSqueeze``: the covariance once parameter ``index`` is fixed.

    The parameter is struck out of the Hessian - the covariance's inverse - and what is
    left inverted back, which is the covariance of the rest *with that one held*, not
    the covariance with its row and column struck out. A matrix that will not invert
    either way is answered with a diagonal, as Minuit2 warns and does.
    """
    keep = [i for i in range(len(covariance)) if i != index]
    hessian = _inverse(covariance)
    if hessian is None:
        return _diagonal_of([covariance[i][i] for i in keep])
    reduced = _symmetrised(_struck_out(hessian, keep))
    back = _inverse(reduced)
    if back is None:
        return _diagonal_of([1.0 / reduced[a][a] for a in range(len(keep))])
    return _symmetrised(back)


def _struck_out(matrix: list[list[float]], keep: list[int]) -> list[list[float]]:
    """The rows and columns of ``matrix`` that ``keep`` names, in order."""
    return [[matrix[i][j] for j in keep] for i in keep]


def _diagonal_of(values: list[float]) -> list[list[float]]:
    """The square matrix with ``values`` down its diagonal and nothing else."""
    size = len(values)
    return [[values[a] if a == b else 0.0 for b in range(size)] for a in range(size)]


def _inverse(matrix: list[list[float]]) -> list[list[float]] | None:
    """``Invert``: the inverse, or nothing for a matrix it cannot turn.

    A one-by-one matrix inverts only if its entry is above zero - so a curvature that came
    out NaN, from a function that is NaN all round, is a failed inversion and HESSE's code
    2 - and a larger one goes to ``mnvert``, step for step: scaled to a unit diagonal, swept
    a pivot at a time with no pivoting, and scaled back, each ``+=`` of a product one
    multiply-add fused where the library's is. A diagonal below zero, or a pivot of zero,
    is ``mnvert``'s refusal.
    """
    if len(matrix) == 1:
        return [[1.0 / matrix[0][0]]] if matrix[0][0] > 0.0 else None
    if any(matrix[i][i] < 0.0 for i in range(len(matrix))):
        return None
    scale = [_unit_scale(matrix[i][i]) for i in range(len(matrix))]
    upper = _scaled_upper(matrix, scale)
    for pivot in range(len(matrix)):
        if upper[pivot][pivot] == 0.0:
            return None
        _sweep(upper, pivot)
    return _mirrored(_scaled_upper(upper, scale))


def _unit_scale(diagonal: float) -> float:
    """``1/sqrt(a(i, i))``: a zero diagonal scales by C's infinity, as the library's does,
    and the sweep goes on in NaN rather than refusing."""
    return 1.0 / math.sqrt(diagonal) if diagonal else math.inf


def _scaled_upper(matrix: list[list[float]], scale: list[float]) -> list[list[float]]:
    """``a(i, j) *= s(i) * s(j)`` over the upper triangle, the lower left at zero."""
    size = len(matrix)
    upper = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i, size):
            upper[i][j] = matrix[i][j] * (scale[i] * scale[j])
    return upper


def _mirrored(upper: list[list[float]]) -> list[list[float]]:
    """The full symmetric matrix an upper triangle stands for."""
    size = len(upper)
    return [[upper[min(i, j)][max(i, j)] for j in range(size)] for i in range(size)]


def _sweep(upper: list[list[float]], k: int) -> None:
    """One pivot of ``mnvert``'s sweep, on the upper triangle it keeps."""
    size = len(upper)
    q, pp = [0.0] * size, [0.0] * size
    q[k], pp[k], upper[k][k] = 1.0 / upper[k][k], 1.0, 0.0
    for j in range(k):
        pp[j], q[j], upper[j][k] = upper[j][k], upper[j][k] * q[k], 0.0
    for j in range(k + 1, size):
        pp[j], q[j], upper[k][j] = upper[k][j], -upper[k][j] * q[k], 0.0
    for j in range(size):
        row = upper[j]
        for column in range(j, size):
            row[column] = fmuladd(pp[j], q[column], row[column])


def _dspmv(metric: list[list[float]], alpha: float, vec: list[float]) -> list[float]:  # fmt: skip
    """``Mndspmv``: the symmetric-packed matrix-vector product, as the library computes it.

    The packed walk is column by column over the upper triangle: the off-diagonal shares
    fold into each output as they come, the diagonal's share and the column's folded
    ``temp2`` land last, and every multiply-then-add is one fused rounding - but for
    ``temp2``'s running sum over the whole blocks of eight the compiled loop vectorises,
    which rounds each product before adding it in order, as :func:`_dot` does.
    """
    size = len(vec)
    out = [0.0] * size
    for column in range(size):
        head = alpha * vec[column]
        tail = 0.0
        whole = column - column % VECTOR_BLOCK
        for row in range(column):
            above = metric[row][column]
            out[row] = fmuladd(head, above, out[row])
            tail = tail + above * vec[row] if row < whole else fmuladd(above, vec[row], tail)
        out[column] = fmuladd(alpha, tail, fmuladd(head, metric[column][column], out[column]))
    return out


def _spr(matrix: list[list[float]], alpha: float, vec: list[float]) -> None:
    """``mndspr``: the rank-one update ``A += alpha * v v'``, column by column.

    Each column's shares are one fused multiply-add against ``alpha * v[column]``, and a
    column whose vector entry is zero is skipped whole, as the Fortran translation does.
    """
    for column in range(len(vec)):
        if vec[column] == 0.0:
            continue
        head = alpha * vec[column]
        for row in range(column + 1):
            matrix[row][column] = fmuladd(vec[row], head, matrix[row][column])


def _newton(state: _State) -> list[float]:
    """The step the metric proposes: ``-V g``, one ``Mndspmv`` with the sign folded in."""
    return _dspmv(state.metric, -1.0, state.grad)


def _dot(left: list[float], right: list[float]) -> float:
    """``inner_product``: ``std::inner_product``'s running scalar, as the library computes it.

    The compiled loop is vectorised eight elements at a time: within those blocks each product
    is rounded and then added in order - a strict reduction keeps the order but not the fusion
    - and only the tail past the last whole block is one fused multiply-add per element.
    """
    total = 0.0
    whole = len(left) - len(left) % VECTOR_BLOCK
    for at, (one, other) in enumerate(zip(left, right, strict=True)):
        total = total + one * other if at < whole else fmuladd(one, other, total)
    return total


def _downhill(state: _State) -> tuple[_State, list[float], float]:
    """The descent's step and its slope, with the metric made positive definite if uphill.

    A slope still above nothing is one that no pos-def fix turned around: the descent ends
    there with the state it has, which ``VariableMetricBuilder`` returns as a valid minimum
    rather than a failure.
    """
    step = _newton(state)
    gdel = _dot(step, state.grad)
    if gdel > 0.0:
        # The library asks this one way only - ``gdel > 0`` - so a slope that is not a
        # number falls through to the line search as it does there, rather than reading
        # as the safe branch a ``not greater`` spelling would give it.
        warn("VariableMetricBuilder", "Matrix not pos.def, gdel =", gdel, "> 0")
        state = _straightened(state)
        step = _newton(state)
        gdel = _dot(step, state.grad)
        warn("VariableMetricBuilder", "gdel =", gdel)
    return state, step, gdel


def _advanced(fcn: _Counted, trafo: _Trafo, table: dict[str, float], analytical: bool,
              states: list[_State], state: _State
              ) -> tuple[str, _State, float | None]:  # fmt: skip
    """One iteration of the descent: a line search, and the state it earned.

    The outcome is ``"went"`` - a state was accepted, and the loop continues with it and
    its corrected EDM; ``"stopped"`` - the loop ends and the tail decides the verdict;
    or ``"valid"`` - the descent ends here with the state it has, which
    ``VariableMetricBuilder`` returns as a valid minimum rather than a failure.
    """
    if _dot(state.grad, state.grad) <= 0.0:
        return "stopped", state, None
    state, step, gdel = _downhill(state)
    if gdel > 0.0:
        states.append(state)
        return "valid", state, None
    slam, moved = line_search(fcn, state.x, step, gdel, f0=state.fval)
    if abs(moved - state.fval) <= abs(state.fval) * EPS:
        warn("VariableMetricBuilder", "No improvement in line search")
        return "stopped", state, None
    stepped, edm, immediate = _stepped(fcn, trafo, table, analytical, state,
                                       (slam, moved), step)  # fmt: skip
    if stepped is None:
        states.append(state)
        return "valid", state, None
    states.append(stepped)
    if immediate:
        return "valid", stepped, None
    return "went", stepped, edm


def _verdict(calls: int, maxfcn: int, edm: float, fval: float,
             edmval: float) -> tuple[bool, bool, bool]:  # fmt: skip
    """The builder's own tail, after the loop: the flags the minimum reports.

    The calls answer first. Then an EDM that is still above what was asked is judged
    one last time: a fit whose steps move the function less than the last bit of its
    own value is limited by the machine rather than unconverged, which the library
    says in a message of its own and answers as a valid minimum.
    """
    if calls >= maxfcn:
        warn("VariableMetricBuilder", "Call limit exceeded")
        return True, False, False
    over = edm > edmval and edm >= 10.0 * edmval
    if over and edm < abs(EPS2 * fval):
        warn("VariableMetricBuilder",
             "Edm is limited by Machine accuracy - return current minimum")
    above = over and edm >= abs(EPS2 * fval)
    if above:
        warn("VariableMetricBuilder", "Iterations finish without convergence; Edm", edm,
             "Requested", edmval)
    return False, above, edm > edmval


def _descend(fcn: _Counted, trafo: _Trafo, table: dict[str, float], analytical: bool,
             seed: _State, maxfcn: int, edmval: float
             ) -> tuple[list[_State], bool, bool, bool]:  # fmt: skip
    """``VariableMetricBuilder::Minimum``, the inner loop: line searches and Davidon
    updates until the EDM is under what was asked or the calls run out.

    The third answer is the tail's verdict: the EDM still above ten times what was
    asked and above the machine limit, which the outer loop treats as a failure only
    after the first pass. The fourth says the descent stalled - no step it can take
    moves the function - while the EDM was still above what was asked, which is the
    one state of a descent a fresh Hessian can do something about.
    """
    states = [seed]
    state = seed
    edm = seed.edm * (1.0 + 3.0 * seed.dcovar)
    while True:
        # ``VariableMetricBuilder`` asks the call counter before each iteration, so a fit
        # under a caller's cap stops where ROOT's does - one iteration past the cap, with
        # the state that iteration reached - and the verdict names the limit.
        if fcn.calls > maxfcn:
            break
        outcome, state, fresh = _advanced(fcn, trafo, table, analytical, states, state)
        if fresh is not None:
            edm = fresh
        if outcome == "valid":
            return states, False, False, False
        if outcome == "went" and edm > edmval and fcn.calls < maxfcn:
            continue
        # A line search that got nowhere leaves the state it started from, whose metric may
        # have been made positive definite for it: the errors are read off that one.
        states[-1] = state
        break
    limited, above, stalled = _verdict(fcn.calls, maxfcn, edm, states[-1].fval, edmval)
    return states, limited, above, stalled


def _straightened(state: _State) -> _State:
    """``MnPosDef`` at a point whose metric has stopped descending, its EDM left as it was."""
    metric, dcovar, _ = _pos_def(state.metric, state.dcovar)
    return _State(state.x, state.fval, state.grad, state.g2, state.gstep, metric, dcovar,
                  state.edm, state.nfcn, analytical=state.analytical)  # fmt: skip


def _stepped(fcn: _Counted, trafo: _Trafo, table: dict[str, float], analytical: bool,
             state: _State, moved: tuple[float, float], step: list[float]
             ) -> tuple[_State | None, float, bool]:  # fmt: skip
    """One accepted step: the gradient there, the EDM it implies, the metric updated.

    The third answer says the descent stops here whatever the EDM: a NaN EDM, or one no
    positive-definite fix helps, ends the minimisation with the state it has - which
    ``VariableMetricBuilder`` returns as a valid minimum, not as a failure.
    """
    slam, fval = moved
    x = [at + slam * move for at, move in zip(state.x, step, strict=True)]
    gradient = _gradient_of(fcn, trafo, table, analytical, x, fval, state)
    edm = _edm(gradient.grad, state.metric)
    if math.isnan(edm):
        warn("VariableMetricBuilder", "Edm is NaN; stop iterations")
        return None, edm, True
    if edm < 0.0:
        warn("VariableMetricBuilder", "Matrix not pos.def., try to make pos.def.")
        fixed = _straightened(state)
        edm = _edm(gradient.grad, fixed.metric)
        if edm < 0.0:
            warn("VariableMetricBuilder", "Matrix still not pos.def.; stop iterations")
            return fixed, edm, True
        metric, dcovar = fixed.metric, fixed.dcovar
    else:
        metric, dcovar = state.metric, state.dcovar
    dx = [a - b for a, b in zip(x, state.x, strict=True)]
    dg = [a - b for a, b in zip(gradient.grad, state.grad, strict=True)]
    metric, dcovar = _davidon(metric, dcovar, dx, dg)
    made = _State(x, fval, gradient.grad, gradient.g2, gradient.gstep, metric, dcovar,
                  edm, fcn.calls, analytical=gradient.analytical)  # fmt: skip
    return made, edm * (1.0 + 3.0 * dcovar), False


@dataclass
class _Result:
    """What `migrad` answers: the last internal state, and the flags ROOT reports."""

    state: _State
    valid: bool
    above_max_edm: bool
    reached_limit: bool
    calls: int
    fval: float
    edm: float
    iterations: int


def _refreshed(fcn: _Counted, state: _State, trafo: _Trafo, table: dict[str, float],
               maxfcn: int, stalled: bool) -> _State | None:  # fmt: skip
    """The measured Hessian that replaces a metric Minuit2 stopped trusting, or nothing.

    The gate is the last state's ``Dcovar`` against the strategy's recompute threshold.
    A descent that stalls without improving is the case that always passes it: the
    reduced state the builder records for such a break carries a fresh ``Dcovar`` of
    one, which is what opens the gate in the library too - the stall and the gate are
    the same event there, read off a state rather than a flag.
    """
    if not (state.dcovar > table["recompute"] or stalled):
        return None
    return _hesse(fcn, state, trafo, table, maxfcn)


def _iterates(edm: float, edmval: float, floor: float) -> bool:
    """Whether one more descent pass follows a fresh Hessian, from the EDM it reported.

    ``VariableMetricBuilder`` continues only when the fresh EDM is still above what was
    asked, and then only if it is at least the machine-accuracy floor the function's own
    value sets - below that floor no EDM stepping can tell a step from standing still,
    and the builder reports "reached machine accuracy" and stops.  An ask below the
    floor is not by itself a reason to go on: a converged EDM is done.
    """
    return edm > edmval and edm >= floor


def _continues(states: list[_State], fresh: _State,
               edmval: float) -> tuple[bool, float]:  # fmt: skip
    """A fresh Hessian's state appended, and whether one more descent pass follows.

    No pass follows a Hessian that failed: the loop ends with the state it measured,
    which is what ``VariableMetricBuilder`` breaks out with.
    """
    states.append(fresh)
    if not fresh.valid:
        return False, fresh.edm
    return _iterates(fresh.edm, edmval, abs(EPS2 * fresh.fval)), fresh.edm


def _kept(states: list[_State], seed: _State, calls: int) -> _State:
    """The last state of a descent. A first line search that gets nowhere is kept as a state
    of its own, with its calls; a later one is dropped, and ROOT's minimum, whose count is its
    last state's, never owns to the calls that one made."""
    if states[-1] is seed and calls > seed.nfcn:
        states.append(replace(seed, nfcn=calls))
    return states[-1]


def _minimum(fcn: _Counted, trafo: _Trafo, table: dict[str, float], analytical: bool,
             seed: _State, maxfcn: int, tolerance: float) -> _Result:  # fmt: skip
    """``VariableMetricBuilder::Minimum``, the outer loop: descend, then - when the
    metric has been changing - a Hessian, and once more if the EDM says so."""
    if seed.edm < 0.0:
        error("VariableMetricBuilder", "Initial matrix not pos.def.")
        return _Result(seed, False, False, False, fcn.calls, seed.fval, seed.edm, 0)
    edmval = tolerance * 0.002
    states = [seed]
    state, edm, passes, iterate = seed, seed.edm, 0, True
    ceiling = maxfcn
    while iterate:
        iterate = False
        states, limited, above, stalled = _descend(fcn, trafo, table, analytical, states[-1],
                                                  ceiling, edmval)  # fmt: skip
        state = _kept(states, seed, fcn.calls)
        if limited:
            return _result(states, state.edm, edmval, True)
        if passes > 0 and above:
            return _result(states, state.edm, edmval, False)
        edm = state.edm
        fresh = _refreshed(fcn, state, trafo, table, maxfcn, stalled)
        if fresh is not None:
            iterate, edm = _continues(states, fresh, edmval)
            state = fresh
        if passes == 0:
            ceiling = int(maxfcn * 1.3)
        passes += 1
    return _result(states, edm, edmval, False)


def _result(states: list[_State], edm: float, edmval: float,
            limited: bool) -> _Result:  # fmt: skip
    """``FunctionMinimum``'s own verdict, from the last state the builder kept.

    An EDM that is not a number is read as above the maximum - an all-infinite function
    leaves the EDM a NaN, which no comparison ranks as small, and Minuit2 reports that
    minimum invalid rather than converged.
    """
    state = states[-1]
    above = not edm <= 10.0 * edmval
    reached = limited or state.reached_limit
    valid = state.valid and not above and not reached
    return _Result(state, valid, above and not reached, reached, state.nfcn, state.fval,
                   edm, max(0, len(states) - 1))  # fmt: skip


def migrad(fcn: Any, parameters: Any, strategy: int, tolerance: float,
          maxfcn: int = 0, covariance: list[list[float]] | None = None) -> _Result:  # fmt: skip
    """``MnMigrad``: the whole of Minuit2's chain, from the parameters as given.

    The tolerance is scaled by the function's own ``up`` and floored at the machine
    precision, as ``ModularFunctionMinimizer`` does; the call limit is Minuit's own
    ``200 + 100n + 5n²`` unless the caller passed one, which zero asks for here, as
    ``MnApplication::operator()(maxfcn, tolerance)`` reads it. ``covariance`` is the
    internal covariance a user state carries, which seeds the descent when it is given.
    The answer is the final internal state, from which the caller maps values, errors
    and the covariance back out.
    """
    trafo = _Trafo(parameters)
    table = _strategy(int(strategy))
    analytical = _user_gradient(fcn)
    counted = _Counted(fcn, trafo)
    n = len(trafo)
    if n == 0:
        # Everything fixed: the function is evaluated once where the parameters stand, and
        # that value is the minimum - the profile walk MINOS makes at each fixed point
        # reads it, so it is the value and not a NaN.
        stood = _State([], counted(list(range(0))), [], [], [], [], 1.0, 0.0, counted.calls)
        return _Result(stood, True, False, False, counted.calls, stood.fval, 0.0, 0)
    maxfcn = int(maxfcn) or 200 + 100 * n + 5 * n * n
    # ``ModularFunctionMinimizer`` scales the tolerance by the function's own ``up`` and
    # floors it at ``Eps2``: an ask below the machine's own square-root-epsilon cannot be
    # told from zero by EDM stepping, and the builder's "reached machine accuracy"
    # branch is what answers it.  A fit asked for 1e-12 therefore runs at the floor,
    # which is the point every oracle pin measures.
    effective = float(tolerance) * counted.up()
    if effective < EPS2:
        effective = EPS2
    seed = _seed(counted, trafo, table, analytical, covariance)
    return _minimum(counted, trafo, table, analytical, seed, maxfcn, effective)


def hesse(fcn: Any, parameters: Any, strategy: int, start: int,
          internal: Any = None, maxfcn: int = 0) -> _State:  # fmt: skip
    """``MnHesse`` at where the parameters stand, the count carried on from ``start``.

    A minimum's own state - the one a finished ``MnMigrad`` kept - brings its gradient
    with it, so the Hessian starts from that and measures nothing twice: the 23-call
    Hessian of ``Quad4FMain``. A bare parameter state has no gradient, so one is measured
    first and the function evaluated twice, which is ``MnHesse``'s other overload.
    """
    trafo = _Trafo(parameters)
    table = _strategy(int(strategy))
    counted = _Counted(fcn, trafo, start)
    if internal is not None:
        default = 200 + 100 * len(internal.x) + 5 * len(internal.x) ** 2
        return _hesse(counted, internal, trafo, table, int(maxfcn) or default)
    x = trafo.initial()
    fval = counted(x)
    previous = _initial_gradient(x, trafo, counted.up())
    grad, g2, gstep = _two_point(counted, x, fval, trafo, table, previous)
    state = _State(x, fval, grad, g2, gstep, [], 1.0, 0.0, start)
    return _hesse(counted, state, trafo, table,
                  200 + 100 * len(x) + 5 * len(x) * len(x))  # fmt: skip
