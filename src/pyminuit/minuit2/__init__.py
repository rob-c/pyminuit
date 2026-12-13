"""``pyminuit.minuit2``: Minuit2's C++ API in Python, with no ROOT and no runtime compile.

The names are Minuit2's - ``MnUserParameters``, ``MnMigrad``, ``MnHesse``, ``MnMinos``,
``MnScan``, ``MnSimplex``, ``FunctionMinimum`` - and the algorithm is Minuit's: a
variable-metric (BFGS) descent whose step is the inverse Hessian, with a line search that
fits a parabola to the function along the step and jumps to its minimum, and Minuit's EDM -
``g B g / 2`` - as the convergence test. ``MnHesse`` gives the covariance Minuit gives,
``2 * up`` times the inverse Hessian, and ``MnMinos`` the profile interval either side.

Every number here is checked against CERN ROOT's own Minuit2: the fixtures in
``tests/test_pyminuit2_oracle.py`` are ROOT's answers for the same problems, recorded in
``docs/architecture/pyminuit.minuit2-is-a-pure-python-minuit2-verified-against-a-standalone.md``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

from .fumili import fumili as _fumili_of
from .migrad import _Trafo
from .migrad import hesse as _hesse_of
from .migrad import migrad as _migrad_of
from .migrad import squeezed as _squeezed
from .printing import MnPrint
from .simplex import simplex as _simplex_of

__all__ = [
    "FCNBase",
    "FunctionMinimum",
    "MinimumError",
    "MinuitParameter",
    "MnFumiliMinimize",
    "MnHesse",
    "MnMigrad",
    "MnPrint",
    "MnContours",
    "MnMinos",
    "MnScan",
    "MnSimplex",
    "MnStrategy",
    "MnUserCovariance",
    "MnUserParameterState",
    "MnUserParameters",
]

#: Minuit's default ``up``: a chi-square, so one unit of it is one standard deviation.
UP = 1.0

#: ``MnMachinePrecision::Eps``, four times the double's own: what a parabola's
#: discriminant is tested against, as ``MnFunctionCross`` tests it.
EPS = 4.0 * 2.220446049250313e-16

#: How many steps a descent may take, and how far a line search may halve.
MAX_STEPS = 500
MAX_SHRINKS = 40


class FCNBase:
    """``FCNBase``: the function a minimiser is given, and the ``up`` it is measured in."""

    def __call__(self, values: Any) -> float:
        raise NotImplementedError("a function evaluates itself")

    def Up(self) -> float:
        """``Up()``: the change in the function that means one standard deviation."""
        return UP


@dataclass
class MinuitParameter:
    """``MinuitParameter``: one parameter, as Minuit keeps it, with its limits if it has any."""

    number: int
    name: str
    value: float
    error: float = 0.1
    fixed: bool = False
    lower: float | None = None
    upper: float | None = None
    #: Whether it was added with no error at all, which holds it at its value for good -
    #: Minuit2's own ``fConst`` flag, decided when the parameter is made and never revisited,
    #: so a minimum reported with a zero error does not silently const the parameter.
    const: bool = False

    def IsFixed(self) -> bool:
        """``IsFixed()``: whether ``Fix()`` holds the parameter."""
        return self.fixed

    def IsConst(self) -> bool:
        """``IsConst()``: whether it was added with no error at all, which holds it at its value."""
        return self.const

    def IsLimited(self) -> bool:
        """``IsLimited()``: whether it has bounds."""
        return self.lower is not None or self.upper is not None

    #: ``iminuit``'s binding reads these as *attributes*, not calls - the C++ getter's name
    #: without its parentheses - so they are properties here and the methods follow below.
    @property
    def is_fixed(self) -> bool:
        """``IsFixed()`` as the binding exposes it: an attribute, not a call."""
        return self.fixed

    @property
    def is_const(self) -> bool:
        """``IsConst()`` as the binding exposes it."""
        return self.IsConst()

    @property
    def has_limits(self) -> bool:
        """``HasLimits()`` as the binding exposes it: either bound is set."""
        return self.IsLimited()

    @property
    def has_lower_limit(self) -> bool:
        """``HasLowerLimit()``: whether a lower bound was given."""
        return self.lower is not None and self.lower > -math.inf

    @property
    def has_upper_limit(self) -> bool:
        """``HasUpperLimit()``: whether an upper bound was given."""
        return self.upper is not None and self.upper < math.inf

    @property
    def lower_limit(self) -> float:
        """``LowerLimit()`` as the binding exposes it: a value, not a call."""
        return self.LowerLimit()

    @property
    def upper_limit(self) -> float:
        """``UpperLimit()`` as the binding exposes it."""
        return self.UpperLimit()

    def LowerLimit(self) -> float:
        """``LowerLimit()``: the low end, or ``-inf`` when it is unbounded below."""
        return -math.inf if self.lower is None else self.lower

    def UpperLimit(self) -> float:
        """``UpperLimit()``: the high end, or ``+inf``."""
        return math.inf if self.upper is None else self.upper

    def _transformed(self, forwarded: float) -> float:
        """Minuit's ``MinimTransformVariable``: the internal value the minimiser moves.

        A parameter bounded on both sides is moved through ``sin``; bounded on one side
        through a square root, which is ``MnUserTransformation``'s three cases.
        """
        if self.lower is not None and self.upper is not None:
            span, middle = self.upper - self.lower, 0.5 * (self.upper + self.lower)
            return math.asin(max(-1.0, min(1.0, (forwarded - middle) / (0.5 * span))))
        if self.lower is not None:
            return math.sqrt(max(0.0, forwarded - self.lower))
        if self.upper is not None:
            return math.sqrt(max(0.0, self.upper - forwarded))
        return forwarded

    def _forwarded(self, internal: float) -> float:
        """The external value of one internal value, the inverse of :meth:`_transformed`.

        The internal coordinate is clamped to the range the transformation is monotone on -
        ``sin`` folds back beyond a quarter turn - which is what Minuit's ``SinParameter-
        Transformation`` does for the same reason.
        """
        if self.lower is not None and self.upper is not None:
            span, middle = self.upper - self.lower, 0.5 * (self.upper + self.lower)
            clamped = max(-0.5 * math.pi, min(0.5 * math.pi, internal))
            return middle + 0.5 * span * math.sin(clamped)
        if self.lower is not None:
            return self.lower + internal * internal
        if self.upper is not None:
            return self.upper - internal * internal
        return internal


class MnUserCovariance:
    """``MnUserCovariance``: the covariance matrix, by index pair or by one index."""

    def __init__(self, values: Any = None, size: int = 0) -> None:
        self._values: list[list[float]] = [[0.0] * size for _ in range(size)]
        if values is not None:
            self._values = [[float(value) for value in row] for row in values]

    def Nrow(self) -> int:
        """``Nrow()``: how many parameters the matrix has."""
        return len(self._values)

    def __call__(self, row: int, column: int = -1) -> float:
        if row >= self.Nrow():
            return 0.0
        if column < 0 or column >= self.Nrow():
            return self._values[row][row]
        return self._values[row][column]

    def Diagonal(self) -> list[float]:
        """``Diagonal()``: the variances."""
        return [self._values[index][index] for index in range(self.Nrow())]


class MnUserParameters:
    """``MnUserParameters``: the parameters by name, with their errors and fixed flags."""

    def __init__(self) -> None:
        self._parameters: list[MinuitParameter] = []

    def Add(self, name: str, value: float, error: float = 0.1) -> MinuitParameter:
        """``Add(name, value, error)``: one more parameter, returned."""
        made = MinuitParameter(len(self._parameters), str(name), float(value), float(error),
                               const=float(error) <= 0.0)  # fmt: skip
        self._parameters.append(made)
        return made

    def __getitem__(self, name: Any) -> MinuitParameter:
        return self._named(name)

    def _named(self, name: Any) -> MinuitParameter:
        if isinstance(name, int):
            return self._parameters[name]
        for parameter in self._parameters:
            if parameter.name == str(name):
                return parameter
        raise KeyError(f"no parameter named {name!r}")

    def Fix(self, name: Any) -> None:
        """``Fix(name)``: hold the parameter at its value."""
        self._named(name).fixed = True

    def Release(self, name: Any) -> None:
        """``Release(name)``: let it vary again."""
        self._named(name).fixed = False

    def SetValue(self, name: Any, value: float) -> None:
        """``SetValue(name, x)``: a parameter's value, held inside its limits.

        ``MinuitParameter::SetValue`` puts a value past a limit on the limit, so a probe
        a contour or MINOS walk sends beyond one - a backward step along a direction
        that leaves the range the other way - is evaluated there, never outside it.
        """
        parameter = self._named(name)
        value = float(value)
        if parameter.lower is not None and value < parameter.lower:
            value = parameter.lower
        elif parameter.upper is not None and value > parameter.upper:
            value = parameter.upper
        parameter.value = value

    def SetError(self, name: Any, error: float) -> None:
        """``SetError(name, e)``: a parameter's error."""
        self._named(name).error = float(error)

    def SetLimits(self, name: Any, lower: Any = None, upper: Any = None) -> None:
        """``SetLimits(name, lo, hi)``: bounds, either of which may be left out - or infinite,
        which is no bound: Minuit2 keeps a parameter on one side of a bound by a square root,
        and the sine it uses between two has no width to take when one is not there."""
        parameter = self._named(name)
        parameter.lower = None if lower is None or math.isinf(lower) else float(lower)
        parameter.upper = None if upper is None or math.isinf(upper) else float(upper)

    def Value(self, name: Any) -> float:
        """``Value(name)``: that value."""
        return self._named(name).value

    def Error(self, name: Any) -> float:
        """``Error(name)``: that error."""
        return self._named(name).error

    def __len__(self) -> int:
        return len(self._parameters)

    def Params(self) -> list[MinuitParameter]:
        """``Params()``: every parameter, in number order."""
        return list(self._parameters)

    def free(self) -> list[MinuitParameter]:
        """The parameters a minimiser may move - Minuit's ``VariableParameters``."""
        return [parameter for parameter in self._parameters
                if not parameter.fixed and not parameter.IsConst()]

    def values(self) -> list[float]:
        """The free parameters' values, in number order."""
        return [parameter.value for parameter in self.free()]

    def SetValues(self, values: Any) -> None:
        """``SetValues(x)``: every free parameter set at once."""
        for parameter, value in zip(self.free(), values, strict=True):
            parameter.value = float(value)


class MnUserParameterState:
    """``MnUserParameterState``: the parameters as they stand, and the covariance if known."""

    def __init__(self, parameters: MnUserParameters | None = None,
                 covariance: MnUserCovariance | None = None) -> None:
        self._parameters = parameters if parameters is not None else MnUserParameters()
        self._covariance = covariance

    def Par(self, name: Any) -> float:
        """``Par(name)``: a parameter's value."""
        return self._parameters.Value(name)

    def Error(self, name: Any) -> float:
        """``Error(name)``: its error, as the last Hessian gave it."""
        return self._parameters.Error(name)

    def Params(self) -> list[MinuitParameter]:
        """``Params()``: every parameter."""
        return self._parameters.Params()

    def Covariance(self) -> MnUserCovariance:
        """``Covariance()``: the matrix a ``MnHesse`` computed, zero before one has run."""
        if self._covariance is None:
            return MnUserCovariance(size=len(self._parameters))
        return self._covariance

    def HasCovariance(self) -> bool:
        """``HasCovariance()``: whether the state carries a valid covariance - none before a
        HESSE, and none after one that failed."""
        return self._covariance is not None

    def IsValid(self) -> bool:
        """``IsValid()``: whether the state came from a minimum that converged."""
        return True

    def __len__(self) -> int:
        return len(self._parameters)


class MnStrategy:
    """``MnStrategy``: Minuit's three strategies, each with its own gradient budget."""

    #: How many gradient calls each strategy takes before the metric is trusted.
    CYCLES: ClassVar[tuple[int, int, int]] = (1, 2, 3)

    def __init__(self, strategy: int = 1) -> None:
        self._strategy = max(0, min(2, int(strategy)))

    def Strategy(self) -> int:
        """``Strategy()``: 0 low, 1 medium, 2 high."""
        return self._strategy

    def GradientNCycles(self) -> int:
        """``GradientNCycles()``: that strategy's gradient budget."""
        return self.CYCLES[self._strategy]


class MinimumError:
    """``MinimumError``: the status the last state's covariance was left in.

    Minuit2 keeps one status per error - positive definite, made so, not so, the Hessian
    failed, its inversion failed, the call limit reached - and every flag
    ``Minuit2Minimizer`` reports is read off it: a status that is not a valid error is
    still an *available* one, which is why a failed HESSE has a covariance quality of 0
    and not -1, and why its code is 3 unless the inversion is what failed.
    """

    def __init__(self, state: Any) -> None:
        self._state = state

    def IsAvailable(self) -> bool:
        """``IsAvailable()``: a status was set; only a minimum with no internal state has none."""
        return self._state is not None

    def IsValid(self) -> bool:
        """``IsValid()``: available and positive definite, made so, or inverted as it was."""
        return self._state is not None and bool(self._state.valid)

    def IsPosDef(self) -> bool:
        """``IsPosDef()``: the Hessian was positive definite as measured."""
        return self.IsValid() and bool(self._state.pos_def)

    def IsMadePosDef(self) -> bool:
        """``IsMadePosDef()``: ``MnPosDef`` had to shift its diagonal."""
        return self.IsValid() and bool(self._state.made_pos_def)

    def IsAccurate(self) -> bool:
        """``IsAccurate()``: positive definite, and the metric moved less than a tenth."""
        return self.IsPosDef() and float(self._state.dcovar) < 0.1

    def Dcovar(self) -> float:
        """``Dcovar()``: how far the metric last moved, and nothing once HESSE has measured it."""
        return 0.0 if self._state is None else float(self._state.dcovar)

    def HesseFailed(self) -> bool:
        """``HesseFailed()``: a second derivative could not be measured."""
        return self._state is not None and bool(self._state.hesse_failed)

    def InvertFailed(self) -> bool:
        """``InvertFailed()``: the Hessian was measured but would not invert."""
        return self._state is not None and bool(self._state.invert_failed)


class FunctionMinimum:
    """``FunctionMinimum``: what a minimiser found, with Minuit's EDM and the state."""

    def __init__(self, fval: float, state: MnUserParameterState, edm: float, valid: bool,
                 ncalls: int, iterations: int, internal: Any = None,
                 above_max_edm: bool = False, up: float = UP,
                 reached_limit: bool = False) -> None:  # fmt: skip
        self._fval, self._state = float(fval), state
        self._edm, self._valid = float(edm), bool(valid)
        self._ncalls, self._iterations = int(ncalls), int(iterations)
        #: The port's last internal state, which ``MnHesse`` starts from rather than measuring
        #: the gradient again - the state a ``FunctionMinimum`` hands ``MnHesse`` in Minuit2.
        self._internal = internal
        self._above_max_edm = bool(above_max_edm)
        #: The error definition the user state's errors are measured in.
        self._up = float(up)
        #: Whether the builder ran out of calls - a flag of its own in Minuit2, which
        #: ``Minuit2Minimizer`` reports as status 4 whatever else is true of the minimum.
        self._reached_limit = bool(reached_limit)

    def IsValid(self) -> bool:
        """``IsValid()``: whether the descent reached Minuit's EDM."""
        return self._valid

    def IsAboveMaxEdm(self) -> bool:
        """``IsAboveMaxEdm()``: the builder's own verdict that the EDM ended more than ten
        times above the one asked for - which an EDM between the two is not, though it is
        above the ask: Minuit2 calls that minimum converged, and ``Minuit2Minimizer`` gives
        it status 0, not 3 (roofit/rf602_chi2fit.py)."""
        return self._above_max_edm

    def HasReachedCallLimit(self) -> bool:
        """``HasReachedCallLimit()``: the builder's own verdict that its calls ran out."""
        return self._reached_limit

    def SetErrorDef(self, up: float) -> None:
        """``SetErrorDef(up)``: the user state again, its errors and covariance measured in a
        new ``up`` - the same Hessian, read at another error definition.

        MINOS starts one error out, so a crossing asked for at another level - a 95%
        interval's 1.92 - must start one error *at that level* out, as Minuit2's does
        once ``Minuit2Minimizer::GetMinosError`` has called this
        (roostats/StandardProfileLikelihoodDemo.C). The parameters are copied, not
        changed where they stand: a state handed out before keeps the errors it had. A
        minimum with no internal state - one a caller put together - has nothing to
        rescale, and stays as it is; so does one already at that ``up``, whose errors may
        be a later ``MnHesse``'s, as ``GetMinosError`` asks only when the two differ.
        """
        if self._internal is None or float(up) == self._up:
            return
        parameters = copy.deepcopy(self._state._parameters)
        self._state = _user_state(parameters, self._internal, float(up))
        self._up = float(up)

    def Error(self) -> MinimumError:
        """``Error()``: the last state's error, whose status every covariance flag reads."""
        return MinimumError(self._internal)

    def HasCovariance(self) -> bool:
        """``HasCovariance()``: the last state's error is available."""
        return self.Error().IsAvailable()

    def HasValidCovariance(self) -> bool:
        """``HasValidCovariance()``: the last state's error is a valid one."""
        return self.Error().IsValid()

    def HasPosDefCovar(self) -> bool:
        """``HasPosDefCovar()``: the covariance was positive definite as measured."""
        return self.Error().IsPosDef()

    def HasMadePosDefCovar(self) -> bool:
        """``HasMadePosDefCovar()``: the covariance had to be made positive definite."""
        return self.Error().IsMadePosDef()

    def HasAccurateCovar(self) -> bool:
        """``HasAccurateCovar()``: positive definite, and settled."""
        return self.Error().IsAccurate()

    def HesseFailed(self) -> bool:
        """``HesseFailed()``: the last Hessian could not be measured."""
        return self.Error().HesseFailed()

    def FVal(self) -> float:
        """``FVal()``: the function at the minimum."""
        return self._fval

    def Edm(self) -> float:
        """``Edm()``: Minuit's estimated distance to the minimum, in ``up`` units."""
        return self._edm

    def UserState(self) -> MnUserParameterState:
        """``UserState()``: the parameters, and the covariance once ``MnHesse`` has run."""
        return self._state

    def UserParameters(self) -> MnUserParameters:
        """``UserParameters()``: the parameters the caller built, at their final values."""
        return self._state._parameters

    def MinuitParameters(self) -> list[MinuitParameter]:
        """``MinuitParameters()``: every parameter, with its error."""
        return self._state.Params()

    def NCalls(self) -> int:
        """``NCalls()``: how many times the function was evaluated."""
        return self._ncalls

    def NFcn(self) -> int:
        """``NFcn()``: that count under ROOT's other name."""
        return self._ncalls

    def NIterations(self) -> int:
        """``NIterations()``: how many steps the descent took."""
        return self._iterations


class _Problem:
    """The function as the minimiser calls it, over the free parameters only."""

    def __init__(self, fcn: Any, parameters: MnUserParameters) -> None:
        self._fcn, self._parameters = fcn, parameters
        self.calls = 0

    def value(self, free: list[float]) -> float:
        """The function at the internal coordinates given, mapped out and fixed ones put back.

        A bounded parameter is moved internally and mapped through its transformation, which
        is what keeps it inside its limits however far the minimiser steps.
        """
        self.calls += 1
        full, remaining = [], iter(free)
        for parameter in self._parameters.Params():
            held = parameter.fixed or parameter.IsConst()
            full.append(parameter.value if held else next(remaining))
        return float(self._fcn(full))

    def gradient(self, free: list[float], step: float = 1e-5) -> list[float]:
        """The gradient, Richardson-extrapolated from two central differences.

        One central difference is accurate to ``h^2``; taking it at ``h`` and at ``h/2`` and
        combining them as ``(4 d(h/2) - d(h)) / 3`` cancels that term, which is what lets a
        weakly-curved parameter - a Gaussian's amplitude, say - settle to ``1e-10`` instead of
        the ``1e-7`` a single difference reaches.
        """
        made = []
        for index in range(len(free)):
            made.append(self._extrapolated(free, index, step))
        return made

    def _difference(self, free: list[float], index: int, step: float) -> float:
        """One central difference of the function in one coordinate."""
        forward, backward = list(free), list(free)
        forward[index] += step
        backward[index] -= step
        return (self.value(forward) - self.value(backward)) / (2 * step)

    def _extrapolated(self, free: list[float], index: int, step: float) -> float:
        """The two-step Richardson estimate of that coordinate's derivative."""
        coarse = self._difference(free, index, step)
        fine = self._difference(free, index, 0.5 * step)
        return (4.0 * fine - coarse) / 3.0


def _inverse(matrix: list[list[float]]) -> list[list[float]] | None:
    """The inverse by Gauss-Jordan elimination, or nothing for a singular matrix."""
    size = len(matrix)
    work = [list(map(float, matrix[row])) + [float(row == column) for column in range(size)]
            for row in range(size)]  # fmt: skip
    for column in range(size):
        if not _pivoted(work, column):
            return None
        _cleared(work, column)
    return [row[size:] for row in work]


def _pivoted(work: list[list[float]], column: int) -> bool:
    """Swap the largest remaining pivot into this column, or say the matrix is singular."""
    best = max(range(column, len(work)), key=lambda row: abs(work[row][column]))
    if abs(work[best][column]) < 1e-300:
        return False
    work[column], work[best] = work[best], work[column]
    return True


def _cleared(work: list[list[float]], column: int) -> None:
    """Scale the pivot row to one and take its column out of every other row."""
    work[column] = [value / work[column][column] for value in work[column]]
    for row in range(len(work)):
        factor = work[row][column]
        if row != column and factor:
            work[row] = [a - factor * b for a, b in zip(work[row], work[column], strict=True)]


class MnMigrad:
    """``MnMigrad``: Minuit's variable-metric minimiser, with its line search and EDM."""

    def __init__(self, fcn: Any, parameters: MnUserParameters,
                 strategy: Any = 1, tolerance: float = 0.1) -> None:  # fmt: skip
        self._fcn = fcn
        self._problem = _Problem(fcn, parameters)
        self._parameters = parameters
        self._strategy = MnStrategy(strategy.Strategy() if isinstance(strategy, MnStrategy)
                                    else int(strategy))  # fmt: skip
        self._tolerance = float(tolerance)
        self._metric: list[list[float]] = []

    def _direction(self, gradient: list[float]) -> list[float]:
        """``-B g``: steepest descent as the inverse Hessian sees it."""
        size = len(gradient)
        return [-sum(self._metric[row][column] * gradient[column] for column in range(size))
                for row in range(size)]  # fmt: skip

    def _search(self, values: list[float], direction: list[float], value: float,
                slope: float) -> tuple[list[float], float]:  # fmt: skip
        """The parabolic line search: halve until it descends, then jump to the parabola's foot."""
        alpha, trial, trial_value = 1.0, values, value
        for _ in range(MAX_SHRINKS):
            # A step that would leave a parameter's bounds is clamped onto them, which is
            # how a probe that asks for more than the range is answered.
            trial = [value + alpha * move for value, move in zip(values, direction, strict=True)]
            trial_value = self._problem.value(trial)
            if trial_value <= value + 1e-4 * alpha * slope:
                break
            alpha *= 0.5
        forbidden = 2.0 * (trial_value - value - slope * alpha)
        if forbidden > 0:
            foot = -slope * alpha * alpha / forbidden
            if 0.1 * alpha < foot < 10 * alpha:
                candidate = [value + foot * move
                             for value, move in zip(values, direction, strict=True)]  # fmt: skip
                candidate_value = self._problem.value(candidate)
                if candidate_value < trial_value:
                    return candidate, candidate_value
        return trial, trial_value

    def _bfgs(self, moved: list[float], change: list[float]) -> None:
        """BFGS's update of the inverse Hessian."""
        size = len(moved)
        curvature = sum(moved[index] * change[index] for index in range(size))
        if curvature <= 1e-30:
            return
        scaled = [sum(self._metric[row][column] * change[column] for column in range(size))
                  for row in range(size)]  # fmt: skip
        spread = sum(change[index] * scaled[index] for index in range(size))
        if spread > 1e-300:
            self._shifted(moved, scaled, curvature, spread)

    def _shifted(self, moved: list[float], scaled: list[float], curvature: float,
                 spread: float) -> None:  # fmt: skip
        """The BFGS correction itself: ``s s'/(y s) - (B y)(B y)'/(y B y)``."""
        size = len(moved)
        for row in range(size):
            for column in range(size):
                self._metric[row][column] += (moved[row] * moved[column] / curvature
                                              - scaled[row] * scaled[column] / spread)  # fmt: skip

    def _start(self) -> tuple[list[float], float, list[float]]:
        """The starting point in the parameters' own coordinates, the function there, the gradient.

        The metric is seeded from the diagonal of the Hessian, which is what Minuit's
        ``MnSeedGenerator`` does: without it a parameter whose scale differs from its
        neighbours is stepped far too fast.
        """
        values = self._clamped(self._parameters.values())
        self._metric = self._seeded(values)
        return values, self._problem.value(values), self._problem.gradient(values)

    def _clamped(self, values: list[float]) -> list[float]:
        """The values inside their parameters' limits, which is how a bound is kept."""
        made = []
        for parameter, value in zip(self._parameters.free(), values, strict=True):
            low, high = parameter.LowerLimit(), parameter.UpperLimit()
            made.append(max(low, min(high, float(value))))
        return made

    def _projected(self, gradient: list[float], values: list[float]) -> list[float]:
        """The gradient with any component pointing out of a bound at which it sits removed.

        That is Minuit's "parameter at limit": the descent may not push a parameter past its
        bound, so the component along that push is not a direction to move in.
        """
        made = []
        for parameter, slope, value in zip(self._parameters.free(), gradient, values, strict=True):
            at_low = value <= parameter.LowerLimit()
            at_high = value >= parameter.UpperLimit()
            made.append(0.0 if (at_low and slope > 0) or (at_high and slope < 0) else slope)
        return made

    def _seeded(self, values: list[float]) -> list[list[float]]:
        """The inverse of the Hessian's diagonal, which scales one coordinate against another.

        The difference step is relative to the parameter, not absolute. A fixed ``1e-4`` is
        catastrophic once a value is of order 600: the second difference of a chi-square over
        that step is rounding, not curvature, so the metric comes out wrong and the fit stalls
        inside its starting point.
        """
        size = len(values)
        centre = self._problem.value(values)
        metric = [[0.0] * size for _ in range(size)]
        for index in range(size):
            step = 1e-4 * max(1.0, abs(values[index]))
            forward, backward = list(values), list(values)
            forward[index] += step
            backward[index] -= step
            curvature = (self._problem.value(forward) - 2.0 * centre
                         + self._problem.value(backward)) / (step * step)  # fmt: skip
            metric[index][index] = 1.0 / max(abs(curvature), 1e-12)
        return metric

    #: Minuit2's remembered constant from its variable-metric builder: the EDM it calls arrived
    #: is ``0.002`` of the tolerance times ``errordef``, not the tolerance itself. Stopping at
    #: the tolerance instead leaves a weakly curved parameter a whole error away from the
    #: minimum, which is what a Gaussian's mean and a small chi-square both then report.
    EDM_CRITERION = 0.002

    def _settled(self, edm: float) -> bool:
        """Whether Minuit's EDM says the descent has arrived."""
        return edm < self.EDM_CRITERION * self._tolerance * UP

    def _swept(self, values: list[float], value: float, gradient: list[float]) -> Any:
        """The variable-metric descent from one point, answering where it stopped and whether it
        settled."""
        edm, steps, valid = math.inf, 0, False
        while steps < MAX_STEPS and not self._settled(edm):
            direction = self._direction(gradient)
            edm = 0.5 * abs(sum(gradient[index] * direction[index]
                                for index in range(len(direction))))  # fmt: skip
            if self._settled(edm):
                valid = True
                break
            stepped = self._step(values, direction, value, edm, gradient)
            if stepped is None:
                break
            values, value, gradient = stepped
            steps += 1
        return values, value, gradient, edm, steps, valid

    def _restarted(self, values: list[float], edm: float) -> Any:
        """A descent that did not settle is run again from where it stopped.

        One pass can stall in its starting point when the surface bends before the search has
        measured it - a Gaussian fit from amplitude 600 leaves its mean where it started. Seeding
        the metric at the new point and descending again is what Minuit's own callers do, and it
        is a restart, not a second algorithm.
        """
        for parameter, found in zip(self._parameters.free(), values, strict=True):
            parameter.value = float(found)
        values, value, gradient = self._start()
        values, value, gradient, again, steps, valid = self._swept(values, value, gradient)
        return values, value, again if valid else edm, steps, valid

    def __call__(
        self, maxfcn: Any = 0, covariance: list[list[float]] | None = None
    ) -> FunctionMinimum:
        """Minuit2's own MIGRAD, from the seed to the final Hessian, counted as it counts.

        The descent is the port of ``VariableMetricBuilder`` in :mod:`pyminuit.minuit2.migrad` -
        the internal coordinates, the two-point gradient, the line search's parabolas and
        the Davidon update with its dual term - so the call count and the last digits are
        ROOT 6.40's for the same function from the same start. ``maxfcn`` is the caller's
        call limit, zero asking for Minuit's own default, as ``MnApplication`` reads it, and
        ``covariance`` the internal one of the state the descent goes on from, if it has one.
        """
        result = _migrad_of(self._fcn, self._parameters, self._strategy.Strategy(),
                            self._tolerance, int(maxfcn), covariance)  # fmt: skip
        return _reported(self._fcn, self._parameters, result.state, result.fval, result.edm,
                         result.valid, result.calls, result.iterations,
                         result.above_max_edm)  # fmt: skip

    #: How many Newton steps the polish at the end may take over.
    POLISH_STEPS = 8

    def _cross(self, values: list[float], row: int, column: int, step: float) -> float:
        """One off-diagonal second difference of the Hessian, which a line's slope needs."""
        corners = []
        for first, second in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            point = list(values)
            point[row] += first * step
            point[column] += second * step
            corners.append(self._problem.value(point))
        return (corners[0] - corners[1] - corners[2] + corners[3]) / (4.0 * step * step)

    def _curved(self, values: list[float], step: float = 1e-4) -> list[list[float]]:
        """The whole Hessian by central differences.

        Migrad converges on the EDM, which is a statement about the *function's* value, so it
        stops while a parameter is still a fraction of its error from the minimum. Newton steps
        on a full Hessian take that out - but only a full one: a straight line's slope and
        intercept are strongly correlated, so a diagonal Hessian's step overshoots them both.
        """
        size = len(values)
        centre = self._problem.value(values)
        made = [[0.0] * size for _ in range(size)]
        for row in range(size):
            forward, backward = list(values), list(values)
            forward[row] += step
            backward[row] -= step
            made[row][row] = (self._problem.value(forward) - 2.0 * centre
                              + self._problem.value(backward)) / (step * step)  # fmt: skip
            for column in range(row + 1, size):
                made[row][column] = made[column][row] = self._cross(values, row, column, step)
        return made

    def _polished(self, values: list[float], value: float) -> tuple[list[float], float]:
        """Newton steps at the end, which take the rounding out of the last place.

        Migrad stops when the EDM is under its tolerance, and that leaves a few times ``1e-7``
        on the table; alternately it stops a whole parameter error short on a valley. Newton
        steps on the full Hessian land on the minimum itself, so long as each one improves.
        """
        for _ in range(self.POLISH_STEPS):
            if not values:
                return values, value
            inverse = _inverse(self._curved(values))
            if inverse is None:
                return values, value
            gradient = self._problem.gradient(values)
            size = len(values)
            step = [sum(inverse[row][column] * gradient[column] for column in range(size))
                    for row in range(size)]  # fmt: skip
            moved = self._clamped([at - delta for at, delta in zip(values, step, strict=True)])
            moved_value = self._problem.value(moved)
            if not moved_value < value:
                return values, value
            values, value = moved, moved_value
        return values, value

    def _seeded_hessian(self, values: list[float], step: float = 1e-4) -> list[list[float]]:
        """The Hessian's diagonal only, as a diagonal matrix: enough for one Newton step."""
        size = len(values)
        centre = self._problem.value(values)
        made = [[0.0] * size for _ in range(size)]
        for index in range(size):
            forward, backward = list(values), list(values)
            forward[index] += step
            backward[index] -= step
            made[index][index] = (self._problem.value(forward) - 2.0 * centre
                                  + self._problem.value(backward)) / (step * step)  # fmt: skip
        return made

    def _step(self, values: list[float], direction: list[float], value: float, edm: float,
              gradient: list[float]) -> tuple[list[float], float, list[float]] | None:  # fmt: skip
        """One accepted descent step, or nothing when the line search cannot improve."""
        trial, trial_value = self._search(values, direction, value, -2.0 * edm)
        if trial_value >= value:
            return None
        trial_gradient = self._projected(self._problem.gradient(trial), trial)
        moved = [new - old for new, old in zip(trial, values, strict=True)]
        change = [new - old for new, old in zip(trial_gradient, gradient, strict=True)]
        self._bfgs(moved, change)
        return trial, trial_value, trial_gradient


def _inside_box(parameters: Any, index: int, value: float) -> bool:
    """Whether a contour point's coordinate is within the parameter's own bounds.

    Minuit2's walk turns back at a bound and comes home short, which its callers read
    as a contour that could not be drawn; the sampled ellipse answers the same by
    leaving the points that fall outside out.
    """
    entry = parameters.Params()[index]
    if entry.has_lower_limit and value < entry.lower_limit:
        return False
    if entry.has_upper_limit and value > entry.upper_limit:
        return False
    return True


class MnContours:
    """``MnContours``: the points round a minimum where the function has risen by ``up``.

    Over a ``FunctionMinimum`` it is Minuit2's own walk (``MnContours::Contour``): MINOS
    on each parameter gives the two ends of each, MIGRAD with one end held finds where
    the other parameter sits there, and each further point is the crossing found along
    the perpendicular through the middle of the widest gap - so every point is on the
    likelihood's own contour, at the error definition the function answers now, not on
    the covariance's ellipse. A bare state has no minimum to walk from - ``TMinuit``'s
    ``mncont`` hands one over - and is answered with that ellipse.
    """

    #: How many points the contour is found at when the caller does not say, as
    #: ``MnContours::operator()``'s default.
    POINTS = 20

    def __init__(self, fcn: Any, state: Any, tolerance: Any = 0.1, strategy: Any = 1) -> None:
        self._fcn, self._state = fcn, state
        self._tolerance = float(tolerance)
        self._strategy = int(getattr(strategy, "Strategy", lambda: strategy)())

    def __call__(self, first: Any, second: Any, points: Any = None) -> list[tuple[float, float]]:
        count = int(points or self.POINTS)
        minimum = getattr(self._state, "_src", self._state)
        if isinstance(minimum, FunctionMinimum) and minimum._internal is not None:
            walk = _Contour(self._fcn, minimum, self._strategy)
            return walk.points(str(first), str(second), count)
        return self._ellipse(str(first), str(second), count)

    def _ellipse(self, first: str, second: str, count: int) -> list[tuple[float, float]]:
        """The covariance's ellipse at one ``up``, its points inside the parameters' bounds."""
        parameters = self._state._parameters
        names = [parameter.name for parameter in parameters.Params()]
        rows = [names.index(first), names.index(second)]
        covariance = self._state.Covariance()
        centre = [parameters.Value(first), parameters.Value(second)]
        a, b = math.sqrt(max(covariance(rows[0]), 0.0)), math.sqrt(max(covariance(rows[1]), 0.0))
        rho = 0.0
        if a > 0 and b > 0:
            rho = covariance(rows[0], rows[1]) / (a * b)
        made = []
        for index in range(count):
            # Minuit2's contour walk leaves from the crossing on the first parameter's
            # minus side - the point its callers pin as the first of the set
            angle = math.pi + 2.0 * math.pi * index / count
            x = a * math.cos(angle)
            y = b * (rho * math.cos(angle) + math.sqrt(max(0.0, 1 - rho * rho)) * math.sin(angle))
            point = (centre[0] + math.sqrt(UP) * x, centre[1] + math.sqrt(UP) * y)
            inside_x = _inside_box(parameters, rows[0], point[0])
            inside_y = _inside_box(parameters, rows[1], point[1])
            if inside_x and inside_y:
                made.append(point)
        return made


class MnSimplex(MnMigrad):
    """``MnSimplex``: Nelder and Mead's simplex, as Minuit2's ``SimplexBuilder`` runs it.

    The search is the port in :mod:`pyminuit.minuit2.simplex`. Its minimum carries no covariance -
    Minuit2's simplex state has none, which ``Minuit2Minimizer`` reports as status 5 - and
    each parameter's error is the simplex's own spread scaled to one standard deviation,
    which is what ``MnUserParameterState`` reads when there is no covariance to read.
    """

    def __call__(self, maxfcn: Any = 0) -> FunctionMinimum:
        found = _simplex_of(self._fcn, self._parameters, self._tolerance, int(maxfcn))
        trafo = _Trafo(self._parameters)
        for i, parameter in enumerate(self._parameters.free()):
            parameter.value = trafo.int2ext(i, found.x[i])
            parameter.error = trafo.int2ext_error(i, found.x[i], found.dirin[i])
        return FunctionMinimum(found.fval, MnUserParameterState(self._parameters), found.edm,
                               found.valid, found.calls, found.iterations,
                               above_max_edm=found.above_max_edm, up=_up_of(self._fcn),
                               reached_limit=found.reached_limit)  # fmt: skip


class MnScan(MnMigrad):
    """``MnScan``: Minuit's one-at-a-time scan, which is a fallback for a poor start."""

    def __call__(self, points: Any = 41) -> FunctionMinimum:
        values = self._parameters.values()
        best, best_value = list(values), self._problem.value(values)
        for _ in range(2):
            for index in range(len(values)):
                step = 0.05 * max(1.0, abs(best[index]))
                for offset in range(int(points)):
                    trial = list(best)
                    trial[index] = best[index] + (offset - int(points) // 2) * step
                    value = self._problem.value(trial)
                    if value < best_value:
                        best, best_value = trial, value
        self._parameters.SetValues(best)
        return FunctionMinimum(best_value, MnUserParameterState(self._parameters), 0.0,
                               True, self._problem.calls, 1)  # fmt: skip


class MnHesse:
    """``MnHesse``: the covariance from the Hessian at a minimum, in Minuit's units."""

    def __init__(self, fcn: Any, state: Any, tolerance: Any = 0.1) -> None:
        self._fcn = fcn
        # Minuit2 has two ``MnHesse`` constructors: over a bare ``MnUserParameterState``,
        # which measures a gradient first, and over a ``FunctionMinimum``, which starts
        # from the gradient MIGRAD left in it. A minimum's own ``UserState()`` is a bare
        # state here, as in the C++ - it carries no gradient - so which path runs is
        # decided by what was handed over, exactly as the overloads decide it.
        self._held = state._state if isinstance(state, FunctionMinimum) else state
        self._internal = getattr(state, "_internal", None)
        self._tolerance = float(tolerance)
        #: The minimum handed over, which the Hessian's state then updates, as in Minuit2.
        self._minimum = state if isinstance(state, FunctionMinimum) else None

    def _hessian(self, values: list[float], problem: _Problem, step: float = 1e-4) -> Any:
        """The Hessian by central differences, which is the one Minuit's ``MnHesse`` builds."""
        size = len(values)
        made = [[0.0] * size for _ in range(size)]
        centre = problem.value(values)
        for row in range(size):
            made[row][row] = self._diagonal(values, problem, centre, row, step)
            for column in range(row + 1, size):
                value = self._mixed(values, problem, row, column, step)
                made[row][column] = made[column][row] = value
        return made

    @staticmethod
    def _diagonal(values: list[float], problem: _Problem, centre: float, at: int,
                  step: float) -> float:  # fmt: skip
        forward, backward = list(values), list(values)
        forward[at] += step
        backward[at] -= step
        return (problem.value(forward) - 2.0 * centre + problem.value(backward)) / (step * step)

    @staticmethod
    def _mixed(values: list[float], problem: _Problem, row: int, column: int,
               step: float) -> float:  # fmt: skip
        """One off-diagonal second difference: ``f(+,+) - f(+,-) - f(-,+) + f(-,-)``."""
        corners = []
        for first, second in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            point = list(values)
            point[row] += first * step
            point[column] += second * step
            corners.append(problem.value(point))
        return (corners[0] - corners[1] - corners[2] + corners[3]) / (4 * step * step)

    def __call__(self, maximum_calls: Any = 0) -> MnUserParameterState:
        """``MnHesse::ComputeNumerical`` at where the parameters stand, counted from zero.

        The Hessian is measured in the internal coordinates with steps the gradient's own
        steps suggest, then made positive definite and inverted - the port in
        :mod:`pyminuit.minuit2.migrad`, which is the covariance ROOT's own ``MnHesse`` gives. A
        minimum's own state brings its gradient with it, so nothing is measured twice; a
        bare state has none, so one is measured first, as ``MnHesse``'s other overload does.
        ``maximum_calls`` is the caller's limit, zero asking for Minuit's own default.
        """
        parameters = self._held._parameters
        # Over a minimum, ``MnFcn`` carries on from the minimum's own count, so a caller's cap
        # is on the calls the minimisation and the Hessian have made together - a MIGRAD
        # that already spent it leaves the Hessian one diagonal before it gives up.
        start = self._minimum.NCalls() if self._minimum is not None else 0
        found = _hesse_of(self._fcn, parameters, 1, start, self._internal,
                          int(maximum_calls))  # fmt: skip
        made = _reported(self._fcn, parameters, found, found.fval, found.edm, True,
                         found.nfcn, 0)  # fmt: skip
        if self._minimum is not None:
            # ``MnHesse::operator()(fcn, FunctionMinimum &)``: the minimum takes the Hessian's
            # state as its own, so a MINOS after it kicks along, and seeds its probes from,
            # this covariance rather than the one MIGRAD ended with.
            # ``FunctionMinimum::Add`` makes the new state the last one: the EDM is the one the
            # Hessian's covariance gives, the minimum is as valid as that state, and the
            # builder's above-maximum and call-limit verdicts are cleared.
            self._minimum._internal = found
            self._minimum._state = made.UserState()
            self._minimum._up = made._up
            self._minimum._edm = found.edm
            self._minimum._valid = bool(found.valid)
            self._minimum._above_max_edm = False
            self._minimum._ncalls = found.nfcn
        return made.UserState()


class MnFumiliMinimize(MnMigrad):
    """``MnFumiliMinimize``: the minimum by Fumili, :func:`pyminuit.minuit2.fumili.fumili`."""

    def __call__(self, maxfcn: Any = 0) -> FunctionMinimum:
        """The FCN's ``Fumili(values)`` is asked for its gradient and Hessian at each point."""
        result = _fumili_of(self._fcn, self._parameters, self._strategy.Strategy(),
                            self._tolerance, int(maxfcn))  # fmt: skip
        return _reported(self._fcn, self._parameters, result.state, result.fval, result.edm,
                         result.valid, result.calls, result.iterations,
                         result.above_max_edm)  # fmt: skip


def _reported(fcn: Any, parameters: MnUserParameters, state: Any, fval: float, edm: float,
              valid: bool, calls: int, iterations: int,
              above_max_edm: bool = False) -> FunctionMinimum:  # fmt: skip
    """A port result mapped out to the parameters, their errors and the covariance.

    ``MnUserParameterState``'s own arithmetic, from ``MnUserTransformation``: the values
    come back through ``int2ext``, an error through ``int2extError`` of the internal one,
    and the covariance is the inverse Hessian scaled by ``2 * up`` - which is the factor
    that makes a chi-square's errors the errors a reader expects.
    """
    up = _up_of(fcn)
    return FunctionMinimum(fval, _user_state(parameters, state, up), edm, valid,
                           calls, iterations, internal=state,
                           above_max_edm=above_max_edm, up=up)  # fmt: skip


def _user_state(parameters: MnUserParameters, state: Any, up: float) -> MnUserParameterState:
    """The internal state ``state`` mapped out into ``parameters``, its errors in ``up``.

    An error that is not a valid one - a Hessian that failed, would not invert, or ran out
    of calls - gives no covariance, and each error is the parameters' own ``Dirin()``
    instead, as ``MnUserParameterState``'s constructor takes it. A descent's points are
    built without one, so that is zero: what RooFit reports for a fit whose every call
    was invalid.
    """
    trafo = _Trafo(parameters)
    if not state.valid:
        for i, parameter in enumerate(parameters.free()):
            parameter.value = trafo.int2ext(i, state.x[i])
            parameter.error = trafo.int2ext_error(i, state.x[i], 0.0)
        return MnUserParameterState(parameters)
    for i, parameter in enumerate(parameters.free()):
        parameter.value = trafo.int2ext(i, state.x[i])
        inside = math.sqrt(2.0 * up * max(state.metric[i][i], 0.0))
        parameter.error = trafo.int2ext_error(i, state.x[i], inside)
    scaled = 2.0 * up
    outside = trafo.int2ext_covariance(state.x, state.metric)
    covariance = MnUserCovariance([[scaled * each for each in row] for row in outside])  # fmt: skip
    return MnUserParameterState(parameters, covariance)


def _carried_migrad(fcn: Any, walked: MnUserParameters, strategy: int, tolerance: float,
                    carried: list[list[float]] | None) -> tuple[Any, list[list[float]] | None]:
    """One MIGRAD of an application that keeps its state from one run to the next.

    ``MnApplication`` keeps the minimum's user state - ``fState = min.UserState()`` - so
    the next run starts from its values, its errors (which set the first gradient's
    steps) and its covariance, the last two only where the minimum's error matrix is a
    valid one. The values are left in ``walked``; the covariance the next run is seeded
    from is answered beside the minimum.
    """
    found = _migrad_of(fcn, walked, strategy, tolerance, covariance=carried)
    state = found.state
    if state.valid:
        _user_state(walked, state, _up_of(fcn))
        return found, state.metric
    trafo = _Trafo(walked)
    for i, parameter in enumerate(walked.free()):
        parameter.value = trafo.int2ext(i, state.x[i])
    return found, None


class _End(NamedTuple):
    """``MinosError``'s view of one end: the error, whether it sits on the limit, and
    whether the crossing was found - an end at the limit is a found one, as Minuit2's
    ``CrossParLimit`` is a valid ``MnCross``."""

    error: float
    at_limit: bool
    valid: bool


class _AtLimit(Exception):
    """``MnCross::CrossParLimit``: MINOS walked onto the parameter's limit still below its aim."""


def _up_of(fcn: Any) -> float:
    """The function's own ``up``, which is what an error is measured in."""
    given = getattr(fcn, "Up", None)
    return float(given()) if given is not None else UP


class MnMinos:
    """``MnMinos``: Minuit's profile interval, which scans one parameter with the rest free.

    The scan is Minuit2's own, ``MnMinos::FindCrossValue`` over ``MnFunctionCross``: the
    other parameters are kicked along the covariance line to where they are expected to
    sit at the crossing, the scanned parameter is fixed at one error out, and a warm
    MIGRAD re-minimises the rest at each probe while a straight line and then a parabola
    predict where the likelihood rises by ``up``. A bisection from cold - one whole
    minimisation per probe point - answers the same crossing in a hundred times the
    calls, which is why the prediction walks are what they are.
    """

    def __init__(self, name: Any, fcn: Any, state: Any,
                 tolerance: Any = 0.1, strategy: Any = 1) -> None:  # fmt: skip
        self._name, self._fcn = str(name), fcn
        # As ``MnHesse``: Minuit2's ``MnMinos`` is constructed over a ``FunctionMinimum``,
        # whose internal state carries the gradient and the covariance the walk starts
        # from - never over a bare state, which has neither.
        self._state = state._state if isinstance(state, FunctionMinimum) else state
        self._internal = getattr(state, "_internal", None)
        self._tolerance = float(tolerance)
        self._strategy = int(getattr(strategy, "Strategy", lambda: strategy)())
        #: The internal covariance the next probe's MIGRAD is seeded from, as the state
        #: ``MnFunctionCross``'s one ``MnMigrad`` carries from probe to probe holds it.
        self._carried: list[list[float]] | None = None

    #: ``MnFunctionCross``'s own numbers: the tolerances are fixed at 0.01 whatever the
    #: caller's tolerance - which only scales the MIGRAD tolerance inside, as ``mgr_tlr``.
    WALK_TOLERANCE = 0.01
    MAX_ITERATIONS = 30

    def __call__(self, maximum_calls: Any = 0, precision: Any = None) -> Any:
        up = self._up()
        centre = self._state._parameters.Value(self._name)
        above, below = self.ends(int(maximum_calls))
        return (centre + below.error, up), (centre + above.error, up)

    def ends(self, maximum_calls: int = 0) -> tuple[_End, _End]:
        """The upper end and the lower, in the order walked: each end's error, and whether
        its crossing was found."""
        return self._end(1, maximum_calls), self._end(-1, maximum_calls)

    def _end(self, direction: int, maxcalls: int) -> _End:
        """One end of the interval with ``MinosError``'s two verdicts on it: whether the walk
        stopped on the parameter's limit, and whether it found its crossing at all - which a
        new minimum, a probe Minuit2 could not minimise or a walk that ran out of steps
        each deny, and which ``MnContours`` reads before it walks anywhere.

        The error is the state's times one more than the crossing's ``aopt`` - which is
        itself measured in units of that error, from the point one error out - the
        error cut back to the room the parameter's limit leaves. A crossing past the
        limit is the limit itself, and an invalid crossing falls back to the Hessian
        error, as Minuit2's own ``MinosError`` does.
        """
        entry = self._state._parameters[self._name]
        bound = entry.UpperLimit() if direction > 0 else entry.LowerLimit()
        try:
            crossing = self._crossing(direction, maxcalls)
        except _AtLimit:
            return _End(bound - entry.value, True, True)
        if crossing is None:
            return _End(direction * entry.error, False, False)
        room = min(entry.error, direction * (bound - entry.value))
        return _End(direction * room * (1.0 + crossing), False, True)

    def _up(self) -> float:
        """The function's own error definition, which is what a MINOS crossing is measured in."""
        return _up_of(self._fcn)

    def _crossing(self, direction: int, maxcalls: int) -> float | None:
        """``FindCrossValue``: the crossing one way, as ``aopt`` in units of the error."""
        held = self._state._parameters
        val, error = self._start(direction)
        internal = self._internal
        if internal is None:
            return None
        walked = self._kicked(held, internal, direction)
        self._carried = self._fixed_covariance(walked, internal)
        walked.Fix(self._name)
        walked.SetValue(self._name, val)
        if maxcalls <= 0:
            nvar = len(walked.free())
            maxcalls = 2 * (nvar + 1) * (200 + 100 * nvar + 5 * nvar * nvar)
        return self._walk(walked, val, error, internal.fval, maxcalls)

    def _start(self, direction: int) -> tuple[float, float]:
        """Where the walk starts, one error out but not past the limit, and that step."""
        entry = self._state._parameters[self._name]
        bound = entry.UpperLimit() if direction > 0 else entry.LowerLimit()
        val = entry.value + direction * entry.error
        val = min(val, bound) if direction > 0 else max(val, bound)
        error = val - entry.value
        if abs(error) < EPS and abs(bound - val) < EPS:
            # ``MnFunctionCross``: a parameter whose minimum sits on its limit has no room
            # to walk that way, and the crossing is the limit before any MIGRAD is run.
            raise _AtLimit
        return val, error

    def _fixed_covariance(self, walked: MnUserParameters,
                          internal: Any) -> list[list[float]] | None:  # fmt: skip
        """``upar.Fix(par)``: the user state keeps its covariance, less the scanned parameter,
        and the first probe's MIGRAD is seeded from what is left."""
        free = [each.name for each in walked.free()]
        if self._name not in free or len(internal.metric) != len(free):
            return None
        return _squeezed(internal.metric, free.index(self._name))

    def _kicked(self, held: MnUserParameters, internal: Any, direction: int) -> MnUserParameters:
        """The other parameters moved along the covariance line to where the crossing sits.

        One unit of the scanned parameter's error is ``sqrt(up / m(ind, ind))`` of its
        internal coordinate, and the covariance says how every other one moves with it -
        the kick that starts each probe where MINOS expects the crossing, not back at the
        minimum. ``m`` is ``MinimumError::Matrix()``, which is *twice* the inverse
        Hessian the state keeps, so the kick is a root two longer than the inverse
        Hessian alone would make it (roostats/StandardProfileLikelihoodDemo.C).
        """
        walked = _walked_copy(held)
        metric = internal.metric
        names = [each.name for each in walked.free()]
        if self._name not in names or len(metric) <= 1:
            return walked
        ind = names.index(self._name)
        trafo = _Trafo(held)
        diagonal = max(abs(2.0 * metric[ind][ind]), 1e-300)
        xunit = math.sqrt(self._up() / diagonal)
        for i in range(len(internal.x)):
            if i == ind:
                continue
            xdev = xunit * (2.0 * metric[ind][i])
            unew = trafo.int2ext(i, internal.x[i] + direction * xdev)
            other = walked[trafo.ext_of_int(i)]
            if other.IsLimited():
                unew = min(max(unew, other.LowerLimit()), other.UpperLimit())
            walked.SetValue(trafo.ext_of_int(i), unew)
        return walked

    def _probe(self, walked: MnUserParameters) -> Any:
        """One warm MIGRAD of the free parameters - ``migrad(maxcalls, mgr_tlr)`` - which
        leaves its found values in ``walked`` so the next probe starts from them."""
        found, self._carried = _carried_migrad(self._fcn, walked, max(0, self._strategy - 1),
                                               0.5 * self._tolerance, self._carried)  # fmt: skip
        return found

    def _probe_at(self, walked: MnUserParameters, pmid: float, pdir: float,
                  aopt: float) -> Any:  # fmt: skip
        """A probe with the scanned parameter fixed at ``pmid + aopt pdir``."""
        walked.SetValue(self._name, pmid + aopt * pdir)
        return self._probe(walked)

    def _probe_held(self, walked: MnUserParameters, pmid: float, pdir: float, aopt: float,
                    aulim: float, amin: float) -> tuple[float, Any]:  # fmt: skip
        """A probe at ``aopt``, held back to the parameter's limit if it would pass it.

        ``MnFunctionCross``'s ``CrossParLimit``: a probe held on the limit whose
        likelihood is still below the aim has no crossing inside the range, and MINOS's
        end is the limit itself - raised, as the C++ returns straight out of the walk.
        """
        limset = aopt > aulim
        aopt = min(aopt, aulim)
        found = self._probe_at(walked, pmid, pdir, aopt)
        if limset and self._usable(found, amin) and found.fval < amin + self._up():
            raise _AtLimit
        return aopt, found

    def _usable(self, found: Any, amin: float) -> bool:
        """Whether a probe's minimum can carry the walk on: valid, and no new minimum found."""
        return (bool(found.valid) and not found.reached_limit
                and found.fval >= amin - self.WALK_TOLERANCE * self._up())  # fmt: skip

    def _walk(self, walked: MnUserParameters, pmid: float, pdir: float, amin: float,
              maxcalls: int) -> float | None:  # fmt: skip
        """``MnFunctionCross``: the crossing of ``amin + up``, as ``aopt`` in ``pdir`` units."""
        up = self._up()
        aim = amin + up
        tlf = self.WALK_TOLERANCE * up
        aulim = self._aulim(walked[self._name], pmid, pdir)
        found = self._probe(walked)
        if not self._usable(found, amin):
            return None
        if aulim < self.WALK_TOLERANCE and found.fval < aim:
            raise _AtLimit  # the first probe is already on the limit, and still below the aim
        flsb0 = max(found.fval, amin + 0.1 * up)
        if abs(flsb0 - aim) < tlf:
            return math.sqrt(up / (flsb0 - amin)) - 1.0
        aopt = min(1.0, max(-0.5, math.sqrt(up / (flsb0 - amin)) - 1.0))
        aopt, found = self._probe_held(walked, pmid, pdir, aopt, aulim, amin)
        if not self._usable(found, amin):
            return None
        alsb, flsb = [0.0, aopt, 0.0], [flsb0, found.fval, 0.0]
        return self._line(walked, pmid, pdir, amin, aim, alsb, flsb, 2, aulim)

    def _aulim(self, entry: Any, pmid: float, pdir: float) -> float:
        """The largest step the parameter's own limit allows, as ``MnFunctionCross`` clamps it."""
        aulim = 100.0
        if not entry.IsLimited() or abs(pdir) < 1e-300:
            return aulim
        if pdir > 0 and entry.UpperLimit() > -math.inf:
            aulim = min(aulim, (entry.UpperLimit() - pmid) / pdir)
        if pdir < 0 and entry.LowerLimit() < math.inf:
            aulim = min(aulim, (entry.LowerLimit() - pmid) / pdir)
        return aulim

    def _line(self, walked: MnUserParameters, pmid: float, pdir: float, amin: float,
              aim: float, alsb: list[float], flsb: list[float], ipt: int,
              aulim: float) -> float | None:  # fmt: skip
        """``L460``: straight-line predictions of the crossing until three points are had."""
        while ipt <= self.MAX_ITERATIONS:
            answer = self._line_once(walked, pmid, pdir, amin, aim, alsb, flsb, ipt, aulim)
            if not isinstance(answer, tuple):
                return answer
            ipt, verdict = answer
            if verdict == "parabola":
                return self._parabola(walked, pmid, pdir, amin, aim, alsb, flsb, ipt, aulim)
            if verdict == "slope":
                alsb[1], flsb[1] = alsb[2], flsb[2]
        return None

    def _line_once(self, walked: MnUserParameters, pmid: float, pdir: float, amin: float,
                   aim: float, alsb: list[float], flsb: list[float], ipt: int,
                   aulim: float) -> tuple[int, str] | float | None:  # fmt: skip
        """One pass of ``L460``: a prediction, a probe at it, and what three points say."""
        slope = self._rising(walked, pmid, pdir, amin, alsb, flsb, ipt, aulim)
        if slope is None:
            return None
        predicted = self._predicted(aim, alsb, flsb, slope)
        if predicted is not None:
            return predicted
        if ipt > self.MAX_ITERATIONS:
            return None
        aopt = _clamped_among(alsb, alsb[1] + (aim - flsb[1]) / slope)
        aopt, found = self._probe_held(walked, pmid, pdir, aopt, aulim, amin)
        if not self._usable(found, amin):
            return None
        alsb[2], flsb[2] = aopt, found.fval
        verdict = self._three_points(aim, alsb, flsb)
        if verdict is None:
            return None
        return ipt + 1, verdict

    def _rising(self, walked: MnUserParameters, pmid: float, pdir: float, amin: float,
                alsb: list[float], flsb: list[float], ipt: int,
                aulim: float) -> float | None:  # fmt: skip
        """The slope toward the crossing: the line's own, or the outward search's.

        A slope that does not rise - negative, or the nothing of two probes that
        agreed - is not a line to read a crossing off, so the search steps outward
        until the likelihood does rise, as ``L300`` does for the C++'s negatives.
        """
        slope = (flsb[1] - flsb[0]) / (alsb[1] - alsb[0]) if alsb[1] != alsb[0] else 0.0
        if slope > 0:
            return slope
        return self._slope(walked, pmid, pdir, amin, alsb, flsb, ipt, aulim)

    def _predicted(self, aim: float, alsb: list[float], flsb: list[float],
                   slope: float) -> float | None:  # fmt: skip
        """The straight-line crossing, when it has arrived at the tolerance."""
        aopt = alsb[1] + (aim - flsb[1]) / slope
        return aopt if self._arrived(aim, alsb, flsb, aopt) else None

    def _slope(self, walked: MnUserParameters, pmid: float, pdir: float, amin: float,
               alsb: list[float], flsb: list[float], ipt: int, aulim: float) -> float | None:
        """``L300``: step outward by fifths until the likelihood rises toward the crossing."""
        for it in range(self.MAX_ITERATIONS - ipt):
            alsb[0], flsb[0] = alsb[1], flsb[1]
            aopt, found = self._probe_held(walked, pmid, pdir, alsb[0] + 0.2 * (it + 1),
                                           aulim, amin)  # fmt: skip
            if not self._usable(found, amin):
                return None
            alsb[1], flsb[1] = aopt, found.fval
            if alsb[1] != alsb[0] and (flsb[1] - flsb[0]) / (alsb[1] - alsb[0]) > 0:
                return (flsb[1] - flsb[0]) / (alsb[1] - alsb[0])
        return None

    def _arrived(self, aim: float, alsb: list[float], flsb: list[float], aopt: float) -> bool:
        """The straight-line prediction's convergence test: both ends near the crossing."""
        tlf = self.WALK_TOLERANCE * self._up()
        tla = self.WALK_TOLERANCE * max(1.0, abs(aopt))
        fdist = min(abs(aim - flsb[0]), abs(aim - flsb[1]))
        adist = min(abs(aopt - alsb[0]), abs(aopt - alsb[1]))
        return adist < tla and fdist < tlf

    def _three_points(self, aim: float, alsb: list[float],
                      flsb: list[float]) -> str | None:  # fmt: skip
        """What the third point says: a parabola, a new line, the slope again, or nothing.

        The odd point out is replaced by the third and the line through the first two
        taken again; only when all three sit below the aim does the walk return to the
        slope search, and when all sit above with the third the best, there is nothing to
        walk toward.
        """
        noless = sum(1 for value in flsb if value < aim)
        ibest = min(range(3), key=lambda i: abs(flsb[i] - aim))
        if noless in (1, 2):
            return "parabola"
        if ibest == 2:
            iworst = max(range(3), key=lambda i: abs(flsb[i] - aim))
            alsb[iworst], flsb[iworst] = alsb[2], flsb[2]
            return "line"
        if noless == 3:
            return "slope"
        return None

    def _parabola(self, walked: MnUserParameters, pmid: float, pdir: float, amin: float,
                  aim: float, alsb: list[float], flsb: list[float], ipt: int,
                  aulim: float) -> float | None:  # fmt: skip
        """``L500``: a parabola through the three points predicts the crossing, until it lands."""
        up = self._up()
        tlf = self.WALK_TOLERANCE * up
        ibest = _closest(aim, flsb)
        while ipt <= self.MAX_ITERATIONS:
            coeffs = _parabola_of(alsb, flsb)
            if coeffs is None:
                return None
            aopt, slope = _parabola_root(coeffs, aim)
            if aopt is None:
                return None
            tla = self.WALK_TOLERANCE * max(1.0, abs(aopt))
            if abs(aopt - alsb[ibest]) < tla and abs(flsb[ibest] - aim) < tlf:
                return aopt
            ends = _bracket(aim, flsb)
            if NO_POINT in ends:
                return None  # nothing brackets the crossing any more
            aopt = self._window(aim, alsb, flsb, aopt, slope, tlf, tla, ends)
            aopt, found = self._probe_held(walked, pmid, pdir, aopt, aulim, amin)
            if not self._usable(found, amin):
                return None
            ipt += 1
            # The odd point out is replaced by the new one, which the next pass then asks
            # about first - Minuit2's ``ibest = iout``.
            ibest = ends[2]
            alsb[ibest], flsb[ibest] = aopt, found.fval
        return None

    def _window(self, aim: float, alsb: list[float], flsb: list[float], aopt: float,
                slope: float, tlf: float, tla: float,
                ends: tuple[int, int, int]) -> float:  # fmt: skip
        """The parabola's next point, held between the two that bracket the crossing - the
        parameter's limit is the probe's to hold it to."""
        ileft, iright, iout = ends
        if max(abs(value - aim) for value in flsb) > 10.0 * abs(flsb[iout] - aim):
            aopt = 0.5 * (aopt + 0.5 * (alsb[iright] + alsb[ileft]))
        smalla = 0.1 * tla
        if slope * smalla > tlf:
            smalla = tlf / slope
        left, right = alsb[ileft] + smalla, alsb[iright] - smalla
        aopt = min(max(aopt, left), right)
        if left > right:
            aopt = 0.5 * (left + right)
        return aopt


def _clamped_among(alsb: list[float], aopt: float) -> float:
    """A prediction held among the points it came from.

    ``MnFunctionCross`` clamps into a band one wide around the two points before it
    looks at the limit, and the limit only ever pulls a step back, never pushes it out -
    which the probe does, as :meth:`MnMinos._probe_held`.
    """
    return min(max(aopt, min(alsb[0], alsb[1]) - 1.0), max(alsb[0], alsb[1]) + 1.0)


def _walked_copy(parameters: MnUserParameters) -> MnUserParameters:
    """A working copy of the parameters, as ``MnUserParameterState``'s copy constructor makes."""
    made = MnUserParameters()
    for entry in parameters.Params():
        made.Add(entry.name, entry.value, entry.error)
        if entry.IsFixed():
            made.Fix(entry.name)
        if entry.IsLimited():
            made.SetLimits(entry.name, entry.LowerLimit(), entry.UpperLimit())
    return made


#: ``MnFunctionCross``'s "no such point" index: one past the three it keeps.
NO_POINT = 3


def _closest(aim: float, flsb: list[float]) -> int:
    """The point nearest the aim, as the three-point stage finds it: the third unless an
    earlier one is strictly nearer."""
    ibest = 2
    for i in range(3):
        if abs(flsb[i] - aim) < abs(flsb[ibest] - aim):
            ibest = i
    return ibest


def _bracket(aim: float, flsb: list[float]) -> tuple[int, int, int]:
    """``L500``'s ``ileft``, ``iright`` and ``iout``: the best point below the aim, the best
    above it, and the other one on the side that has two - which is the one replaced, so
    the crossing stays bracketed. Either side may have none, :data:`NO_POINT`."""
    sides = {True: NO_POINT, False: NO_POINT}
    iout = NO_POINT
    for i in range(3):
        above = flsb[i] > aim
        kept = sides[above]
        if kept == NO_POINT:
            sides[above] = i
        elif flsb[i] > flsb[kept] if above else flsb[i] < flsb[kept]:
            iout = i  # further from the aim than the one kept on its side
        else:
            sides[above], iout = i, kept
    return sides[False], sides[True], iout


def _parabola_of(xs: list[float], ys: list[float]) -> tuple[float, float, float] | None:
    """The parabola through three points, as ``MnParabolaFactory`` builds it: ``(a, b, c)``."""
    if any(xs[i] == xs[j] for i in range(3) for j in range(i + 1, 3)):
        return None
    d1 = (ys[1] - ys[0]) / (xs[1] - xs[0])
    d2 = (ys[2] - ys[1]) / (xs[2] - xs[1])
    a = (d2 - d1) / (xs[2] - xs[0])
    b = d1 - a * (xs[0] + xs[1])
    c = ys[0] - xs[0] * (a * xs[0] + b)
    return a, b, c


def _parabola_root(coeffs: tuple[float, float, float],
                   aim: float) -> tuple[float | None, float]:  # fmt: skip
    """The root with a positive slope - the crossing the parabola rises to, never falls to."""
    a, b, c = coeffs
    determ = b * b - 4.0 * a * (c - aim)
    if determ < EPS or a == 0.0:
        return None, 0.0
    root = math.sqrt(determ)
    first, second = (-b + root) / (2.0 * a), (-b - root) / (2.0 * a)
    s1, s2 = b + 2.0 * first * a, b + 2.0 * second * a
    return (second, s2) if s2 > 0 else (first, s1)


class _Cross(MnMinos):
    """``MnFunctionCross`` over several parameters held together, as ``MnContours`` runs it.

    MINOS walks one parameter out from one error; a contour walks two at once from the
    middle of two points already on it, along the perpendicular. The search is the same -
    a warm MIGRAD of the rest at each probe, a straight line and then a parabola toward
    ``fmin + up`` - so only where a probe puts the held parameters, and how far their
    limits let the walk go, are this class's own. Each walk starts again from the state
    the cross was made over, as each call of the C++ makes a new ``MnMigrad`` from it.
    """

    def __init__(self, fcn: Any, held: list[str], strategy: int, amin: float) -> None:
        super().__init__(held[0], fcn, None, 0.1, strategy)
        self._held, self._amin = held, amin
        self._mid: list[float] = []
        self._way: list[float] = []
        self._walked = MnUserParameters()

    def run(self, start: MnUserParameters, carried: list[list[float]] | None, mid: list[float],
            way: list[float]) -> tuple[float | None, bool]:  # fmt: skip
        """The crossing from ``mid`` along ``way``: ``aopt`` (``None`` where there is none),
        and whether the walk stopped on a limit, where ``MnCross`` answers ``aopt`` zero."""
        self._mid, self._way, self._carried = mid, way, carried
        self._walked = _walked_copy(start)
        for name, value in zip(self._held, mid, strict=True):
            self._walked.Fix(name)
            self._walked.SetValue(name, value)
        try:
            return self._walk(self._walked, 0.0, 1.0, self._amin, 0), False
        except _AtLimit:
            return 0.0, True

    def _probe_at(self, walked: MnUserParameters, pmid: float, pdir: float,
                  aopt: float) -> Any:  # fmt: skip
        """A probe with every held parameter at ``mid + aopt way``."""
        for name, mid, way in zip(self._held, self._mid, self._way, strict=True):
            walked.SetValue(name, mid + aopt * way)
        return self._probe(walked)

    def _aulim(self, entry: Any, pmid: float, pdir: float) -> float:
        """The largest step every held parameter's limits allow together."""
        return min(MnMinos._aulim(self, self._walked[name], mid, way)
                   for name, mid, way in zip(self._held, self._mid, self._way, strict=True))


def _held_covariance(free: list[str], metric: list[list[float]],
                     held: list[str]) -> list[list[float]]:  # fmt: skip
    """``MnUserParameterState::Fix`` of each of ``held`` in turn: the internal covariance
    of the rest with those held, which seeds the MIGRAD that runs over them."""
    names, covariance = list(free), metric
    for name in dict.fromkeys(held):
        at = names.index(name)
        covariance = _squeezed(covariance, at)
        names.pop(at)
    return covariance


class _Contour:
    """``MnContours::Contour`` over one minimum, step by step.

    Minuit2 stops a contour after ``100 (npoints + 5) (nvar + 1)`` calls; that cap is not
    counted here, and a contour that would have hit it is walked to its end.
    """

    def __init__(self, fcn: Any, minimum: FunctionMinimum, strategy: int) -> None:
        self._fcn, self._minimum, self._strategy = fcn, minimum, strategy
        self._params = minimum.UserParameters()
        self._free = [each.name for each in self._params.free()]
        self._metric = minimum._internal.metric
        self._amin = minimum.FVal()
        self._up = _up_of(fcn)
        #: ``ustate``: the state the border crossings run over, which each of them changes,
        #: as the C++ lambdas change the one state their ``MnFunctionCross`` holds.
        self._ustate = _walked_copy(self._params)
        self._uheld: list[str] = []

    def points(self, px: str, py: str, npoints: int) -> list[tuple[float, float]]:
        """The contour's points in Minuit2's order, or as many as it found before it failed."""
        ex, ey = self._minos(px), self._minos(py)
        if ex is None or ey is None:
            return []
        found = self._first(px, py, ex, ey)
        if found is None:
            return []
        return self._filled(px, py, found, (ex[1].error - ex[0].error, ey[1].error - ey[0].error),
                            npoints)  # fmt: skip

    def _minos(self, name: str) -> tuple[_End, _End] | None:
        """``MnMinos::Minos``: the upper end and then the lower, or nothing if either failed."""
        minos = MnMinos(name, self._fcn, self._minimum, 0.1, self._strategy)
        upper = minos._end(1, 0)
        lower = minos._end(-1, 0)
        if not (upper.valid and lower.valid):
            return None
        return lower, upper

    def _first(self, px: str, py: str, ex: tuple[_End, _End],
               ey: tuple[_End, _End]) -> list[tuple[float, float]] | None:  # fmt: skip
        """The first four points - each MINOS end with the other parameter minimised there -
        and the second point at a limit's corner where an end sits on one."""
        valx, valy = self._params.Value(px), self._params.Value(py)
        along_x = self._along(px, py, (valx + ex[0].error, valx + ex[1].error), ex, (False, True))
        along_y = self._along(py, px, (valy + ey[0].error, valy + ey[1].error), ey, (True, False))
        if along_x is None or along_y is None:
            return None
        made = [(valx + ex[0].error, y) for y in along_x[0]]
        made += [(x, valy + ey[0].error) for x in along_y[0]]
        made += [(valx + ex[1].error, y) for y in along_x[1]]
        made += [(x, valy + ey[1].error) for x in along_y[1]]
        return made

    def _along(self, fixed: str, other: str, values: tuple[float, float],
               ends: tuple[_End, _End],
               orders: tuple[bool, bool]) -> list[list[float]] | None:  # fmt: skip
        """``migrad0``: ``other`` minimised with ``fixed`` held at each end in turn, the one
        application carrying its state from the lower end to the upper."""
        walked = _walked_copy(self._params)
        carried: list[list[float]] | None = _held_covariance(self._free, self._metric, [fixed])
        walked.Fix(fixed)
        entry = self._params[fixed]
        made = []
        for value, end, order, limit in zip(values, ends, orders,
                                            (entry.LowerLimit(), entry.UpperLimit()),
                                            strict=True):  # fmt: skip
            walked.SetValue(fixed, value)
            found, carried = _carried_migrad(self._fcn, walked, max(0, self._strategy - 1),
                                             0.1, carried)  # fmt: skip
            if not found.valid:
                return None
            others = [walked.Value(other)]
            if end.at_limit:
                others = self._border(fixed, other, limit, (walked, found.fval), order)
                if not others:
                    return None
            made.append(others)
        return made

    def _border(self, p1: str, p2: str, limit: float, minp2: tuple[MnUserParameters, float],
                order: bool) -> list[float]:  # fmt: skip
        """``findContourPointsAtBorder``: with ``p1`` on its limit, where ``p2`` crosses the
        contour either way from its minimum there - one point, or both in order."""
        self._ustate.SetValue(p1, limit)
        self._ustate.Fix(p1)
        self._uheld.append(p1)
        walked, fval = minp2
        delta = self._amin + self._up - fval
        pmid, pdir = walked.Value(p2), walked.Error(p2) * delta / self._up
        found = [each for each in (self._crossed(p2, pmid, pdir), self._crossed(p2, pmid, -pdir))
                 if each is not None]  # fmt: skip
        if len(found) == 2 and abs(found[0] - found[1]) <= 1e-4 * self._params.Error(p2):
            found = found[:1]
        return sorted(found, reverse=not order)

    def _crossed(self, name: str, start: float, direction: float) -> float | None:
        """``findCrossValue``: the one-parameter crossing over ``ustate``, ``name`` held."""
        self._ustate.Fix(name)
        self._uheld.append(name)
        carried = _held_covariance(self._free, self._metric, self._uheld)
        cross = _Cross(self._fcn, [name], self._strategy, self._amin)
        aopt, _ = cross.run(self._ustate, carried, [start], [direction])
        return None if aopt is None else start + aopt * direction

    def _filled(self, px: str, py: str, made: list[tuple[float, float]],
                widths: tuple[float, float], npoints: int) -> list[tuple[float, float]]:
        """The rest of the points, each in the widest gap, until there are ``npoints``."""
        upar = _walked_copy(self._params)
        upar.Fix(px)
        upar.Fix(py)
        carried = _held_covariance(self._free, self._metric, [px, py])
        cross = _Cross(self._fcn, [px, py], self._strategy, self._amin)
        scales = (1.0 / widths[0], 1.0 / widths[1])
        limits = (self._params[px], self._params[py])
        for _ in range(len(made), npoints):
            gap = _widest(made, scales, limits)
            if not _inserted(made, gap, cross, (upar, carried), scales):
                break
        return made


def _on_limit(entry: MinuitParameter, value: float) -> bool:
    """Whether a coordinate sits exactly on its parameter's limit."""
    return entry.IsLimited() and value in (entry.LowerLimit(), entry.UpperLimit())


def _widest(made: list[tuple[float, float]], scales: tuple[float, float],
            limits: tuple[MinuitParameter, MinuitParameter]) -> tuple[int, int]:  # fmt: skip
    """The two neighbours furthest apart in units of the MINOS widths, the closing pair
    (last, first) first - a gap that runs along a limit is no gap, as the C++ has it."""
    def distance(one: tuple[float, float], two: tuple[float, float]) -> float:
        dx, dy = one[0] - two[0], one[1] - two[1]
        return scales[0] ** 2 * dx * dx + scales[1] ** 2 * dy * dy

    gap = (len(made) - 1, 0)
    widest = distance(made[-1], made[0])
    for at in range(len(made) - 1):
        one, two = made[at], made[at + 1]
        dist = distance(one, two)
        along = [one[k] == two[k] and _on_limit(limits[k], one[k]) for k in (0, 1)]
        if any(along):
            dist = 0.0
        if dist > widest:
            widest, gap = dist, (at, at + 1)
    return gap


#: The weights ``MnContours`` tries the gap's midpoint at, in the order it tries them:
#: the middle, then nearer the first point, then nearer the second.
_WEIGHTS = (0.5, 0.75, 0.25)


def _inserted(made: list[tuple[float, float]], gap: tuple[int, int], cross: _Cross,
              start: tuple[MnUserParameters, list[list[float]]],
              scales: tuple[float, float]) -> bool:  # fmt: skip
    """A new point found in the gap and put between its two ends - ``False`` when no
    weight finds one, or the crossing stops on a limit, which is not on the contour."""
    one, two = made[gap[0]], made[gap[1]]
    xdir, ydir = two[1] - one[1], one[0] - two[0]
    scale = max(abs(xdir * scales[0]), abs(ydir * scales[1]))
    way = [xdir / scale, ydir / scale]
    for a1 in _WEIGHTS:
        mid = [a1 * one[0] + (1.0 - a1) * two[0], a1 * one[1] + (1.0 - a1) * two[1]]
        aopt, at_limit = cross.run(start[0], start[1], mid, way)
        if aopt is not None and not at_limit:
            point = (mid[0] + aopt * way[0], mid[1] + aopt * way[1])
            made.insert(gap[1] if gap[1] else len(made), point)
            return True
    return False
