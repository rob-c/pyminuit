"""``pyminuit.core``: the ``iminuit._core`` names, over :mod:`pyminuit2`.

``iminuit`` is a Swift wrapper around Minuit2's C++ classes, and ``iminuit._core`` is the
part of it a caller reaches for the classes rather than the convenience wrapper:
``FCN``, ``MnUserParameters``, ``MnStrategy``, ``MnMigrad``, ``MnSimplex``, ``MnScan``,
``MnHesse``, ``MnMinos``, ``MnContours`` and ``MnPrint``. This module answers those
names from :mod:`pyminuit2`, which is Minuit2's algorithms in Python, so a caller written
against ``iminuit._core`` runs with no compiled extension and no ROOT.

Two shapes are the wrapper's and not Minuit2's, and they are built here: ``iminuit``'s
applications are called ``app(maxfcn, tolerance)`` and answer a record whose fields are
attributes (``is_valid``, ``fval``, ``edm``, ``state``), and ``MnMinos``/``MnContours``
answer the record a ``MinosError``/``ContoursError`` is made of.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from . import minuit2 as pyminuit2

__all__ = [
    "FCN",
    "FCNGradientBase",
    "FunctionMinimum",
    "MinuitParameter",
    "MnContours",
    "MnFumiliMinimize",
    "MnHesse",
    "MnMigrad",
    "MnMinimize",
    "MnMinos",
    "MnPrint",
    "MnScan",
    "MnSimplex",
    "MnStrategy",
    "MnUserCovariance",
    "MnUserParameterState",
    "MnUserParameters",
    "UP",
]

#: The change in the function that means one standard deviation, Minuit2's own default.
UP = 1.0


class FCN:
    """``FCN(f)``: the function an application minimises, as ``iminuit`` hands it over.

    ``iminuit`` wraps a Python callable into Minuit2's ``FCNBase``; what a caller then
    needs of it is ``Value(v)`` - the function at the vector ``v`` - and ``Up()``.
    A gradient may be given, and an application that needs one asks for ``Gradient``; beside
    it ``hessian``, which answers a point with the matrix of second derivatives there.
    """

    def __init__(self, fcn: Any, gradient: Any = None, *rest: Any, **given: Any) -> None:
        self._fcn, self._gradient = fcn, gradient
        self._hessian = given.get("hessian")
        #: ``FumiliFCNBase``: both at once, the Hessian as Fumili takes it.
        self._fumili = given.get("fumili")
        # ``iminuit``'s ``FCN`` takes ``errordef`` and, past it, the ``up`` it is measured in;
        # a caller that passes it positionally would otherwise leave the module default in place.
        last = rest[-1] if rest else None
        self._up = float(given.get("up", last if isinstance(last, (int, float)) else UP))
        #: A caller whose errordef can change after the wrap - ``SetErrorDef`` - passes the
        #: source instead, so ``Up()`` reads the value MINOS should be crossing at now.
        self._up_source = given.get("up_source")
        #: Minuit2 counts the calls in a mutable field the caller reads, not a method.
        self._nfcn = 0

    def __call__(self, values: Any) -> float:
        return self.Value(values)

    def Value(self, values: Any) -> float:
        """``Value(v)``: the function there, and one more call counted."""
        self._nfcn += 1
        return float(self._fcn(list(values)))

    def Up(self) -> float:
        """``Up()``: ``errordef`` - 1 for a chi-square, 0.5 for a likelihood."""
        return float(self._up_source()) if self._up_source is not None else self._up

    def Gradient(self, values: Any) -> list[float]:
        """``Gradient(v)``: the caller's own gradient, or a central difference of the function."""
        if self._gradient is not None:
            return [float(each) for each in self._gradient(list(values))]
        return _gradient(self.Value, list(values))

    def Fumili(self, values: Any) -> tuple[Any, Any]:
        """``EvaluateAll(v)``: the gradient, and the Hessian of products of first derivatives."""
        if self._fumili is None:
            raise TypeError("Fumili needs a function that says its gradient and its Hessian: "
                            "make the FCN with fumili=, a callable that answers with both.")
        found: tuple[Any, Any] = self._fumili(list(values))
        return found

    def NCalls(self) -> int:
        return self._nfcn


#: ``FCNGradientBase``: a function that can be asked for its gradient.
FCNGradientBase = FCN


def _gradient(value: Any, values: list[float], step: float = 1e-5) -> list[float]:
    """The gradient by a central difference per coordinate."""
    made = []
    for index in range(len(values)):
        forward, backward = list(values), list(values)
        forward[index] += step
        backward[index] -= step
        made.append((value(forward) - value(backward)) / (2.0 * step))
    return made


@dataclass
class Found:
    """The minimum, in the shape ``iminuit``'s applications answer: fields, not methods."""

    is_valid: bool
    fval: float
    edm: float
    errordef: float
    ncalls: int
    state: Any
    #: Which of Minuit2's covariance checks failed, as ``Minuit2Minimizer`` reads them.
    has_posdef_covar: bool = True
    has_made_posdef_covar: bool = False
    hesse_failed: bool = False
    is_above_max_edm: bool = False
    has_reached_call_limit: bool = False
    #: ``iminuit`` reads whether a covariance was built, and the state it came from.
    has_covariance: bool = True
    #: Whether that covariance is a valid one, and whether it is accurate - Minuit2's
    #: ``HasValidCovariance()`` and ``HasAccurateCovar()``, which ``CovMatrixStatus`` reads.
    has_valid_covariance: bool = True
    has_accurate_covar: bool | None = None
    #: ``Error().Dcovar()``: not zero while the covariance is MIGRAD's running estimate, which
    #: is when ``Minuit2Minimizer`` runs HESSE for a fit that asks for valid errors.
    dcovar: float = 0.0
    #: ``Error().InvertFailed()``: the Hessian was measured but would not invert, which is
    #: the one failure ``Minuit2Minimizer::Hesse`` scores 2 rather than 3.
    invert_failed: bool = False
    _src: Any = None

    def IsValid(self) -> bool:
        return self.is_valid

    @property
    def _parameters(self) -> Any:
        """``pyminuit2`` reads a state's ``_parameters``; a minimum answers for its own."""
        return getattr(self.state, "_parameters", self.state)

    def Params(self) -> list[Any]:
        """``Params()``: the minimum's parameter records, as a state lists them."""
        return list(self._parameters.Params())

    def Covariance(self) -> Any:
        """``Covariance()``: the covariance the minimum was found with, as its state holds it."""
        held = getattr(self.state, "Covariance", None)
        if held is not None:
            return held()
        return _CovarianceView(getattr(self.state, "covariance", None) or [])


def _found(minimum: Any, up: float, goal: float) -> Found:
    """``pyminuit2``'s ``FunctionMinimum`` as the record an ``iminuit`` caller reads."""
    state = minimum.UserState()
    edm = float(minimum.Edm())
    covariance = state.Covariance() if hasattr(state, "Covariance") else None
    made = Found(
        is_valid=bool(minimum.IsValid()),
        fval=float(minimum.FVal()),
        edm=edm,
        errordef=float(up),
        ncalls=int(minimum.NCalls()),
        state=state,
        has_posdef_covar=_positive_definite(covariance),
        is_above_max_edm=bool(goal) and edm > goal,
    )
    made._src = minimum
    if getattr(minimum, "_internal", None) is not None:
        _flagged(made, minimum)
    return made


def _rehessed(found: Found, minimum: Any) -> None:
    """A record brought up to the minimum ``MnHesse`` added its state to.

    ``FunctionMinimum::Add`` clears the builder's above-maximum and call-limit verdicts,
    so a minimum is after HESSE exactly as valid as the Hessian's state, and its EDM is
    the one that state's covariance gives - which is what RooFit's result then reports.
    """
    found.state = minimum.UserState()
    found.edm = float(minimum.Edm())
    found.is_valid = bool(minimum.IsValid())
    found.is_above_max_edm = False
    found.has_reached_call_limit = False
    found.ncalls = int(minimum.NCalls())
    _flagged(found, minimum)


def _flagged(made: Found, minimum: Any) -> None:
    """The covariance flags of a minimum the port found, read off its last state's error.

    ``Minuit2Minimizer`` reads every one of them from the ``MinimumError`` status, not from
    the matrix: a HESSE that failed leaves a diagonal that is positive definite and still
    not a valid covariance, and a matrix made positive definite is not a positive definite
    one. A minimum a caller assembled has no internal state, and keeps the matrix's word.
    """
    made.has_posdef_covar = minimum.HasPosDefCovar()
    made.has_made_posdef_covar = minimum.HasMadePosDefCovar()
    made.hesse_failed = minimum.HesseFailed()
    made.has_covariance = minimum.HasCovariance()
    made.has_valid_covariance = minimum.HasValidCovariance()
    made.has_accurate_covar = minimum.HasAccurateCovar()
    made.dcovar = minimum.Error().Dcovar()
    made.invert_failed = minimum.Error().InvertFailed()


def _positive_definite(covariance: Any) -> bool:
    """Is the covariance positive definite, which Minuit2 reports as ``HasPosDefCovar()``?"""
    if covariance is None:
        return False
    size = covariance.Nrow() if hasattr(covariance, "Nrow") else 0
    if not size:
        return False
    matrix = [[float(covariance(row, column)) for column in range(size)] for row in range(size)]
    return all(entry > 0.0 for entry in _cholesky_diagonal(matrix))


def _cholesky_diagonal(matrix: list[list[float]]) -> Iterator[float]:
    """The diagonal of the Cholesky factor, or a non-positive entry where it does not exist."""
    size = len(matrix)
    work = [row[:] for row in matrix]
    for pivot in range(size):
        entry = work[pivot][pivot] - sum(work[pivot][k] ** 2 for k in range(pivot))
        if entry <= 0.0:
            yield entry
            continue
        root = math.sqrt(entry)
        yield root
        for row in range(pivot + 1, size):
            work[row][pivot] = (work[row][pivot] - sum(
                work[row][k] * work[pivot][k] for k in range(pivot))) / root  # fmt: skip


@dataclass
class MinosRecord:
    """What ``MnMinos`` answers: one parameter's interval, as ``MinosError`` reads it."""

    number: int
    lower: float
    upper: float
    minimum: float
    is_valid: bool
    lower_valid: bool
    upper_valid: bool
    nfcn: int = 0
    at_lower_limit: bool = False
    at_upper_limit: bool = False

    #: ``MinosError`` reads the field under this name.
    @property
    def min(self) -> float:
        return self.minimum


class _Configured:
    """An application a caller builds and then calls: ``app(maxfcn, tolerance)``."""

    def __init__(self, fcn: Any, state: Any, strategy: Any = 1, tolerance: Any = 0.1) -> None:
        self._fcn = fcn if isinstance(fcn, FCN) else FCN(fcn)
        self._state = state
        self._strategy = int(strategy.Strategy() if hasattr(strategy, "Strategy") else strategy)
        self._tolerance = float(tolerance)

    def _parameters(self) -> Any:
        """The parameters the state - or a minimum's record - carries."""
        return _parameters_of(self._state)

    def _goal(self) -> float:
        """The EDM the minimisation aims below: ``0.002 * tolerance * up``, as Minuit2 sets it."""
        return 0.002 * self._tolerance * float(self._fcn.Up())

    def _done(self, minimum: Any) -> Found:
        return _found(minimum, float(self._fcn.Up()), self._goal())


class MnMigrad(_Configured):
    """``MnMigrad``: MIGRAD, Minuit2's variable-metric method."""

    ENGINE: Any = pyminuit2.MnMigrad
    #: The internal covariance an earlier minimum left, which seeds the next descent.
    carried: list[list[float]] | None = None

    def _descend(self, made: Any, maxfcn: int) -> Any:
        """The engine run, from the covariance carried if there is one."""
        return made(maxfcn, covariance=self.carried)

    def __call__(self, maxfcn: Any = 0, tolerance: Any = 0.1) -> Found:
        """``app(maxfcn, tolerance)``: minimise. The engine caps its own steps, so ``maxfcn``
        only says whether a caller asked for a cap at all, which the call-limit flag reports."""
        made = self.ENGINE(self._fcn, self._parameters(), pyminuit2.MnStrategy(self._strategy),
                           float(tolerance) if tolerance else self._tolerance)  # fmt: skip
        minimum = self._descend(made, int(maxfcn))
        # Minuit2's MIGRAD ends with its own Hessian when the strategy asks for one, so the
        # minimum already carries the covariance and each parameter its error; a second
        # Hessian here would spend the calls a caller's ``NFcn`` counts for the same matrix.
        found = self._done(minimum)
        # Whether the EDM is above the maximum is MIGRAD's own verdict, ten times the goal
        # the call's tolerance set: an EDM a little over the goal is a converged minimum.
        found.is_above_max_edm = minimum.IsAboveMaxEdm()
        found.has_reached_call_limit = bool(maxfcn) and found.ncalls >= int(maxfcn)
        if found.has_reached_call_limit:
            # A cap the fit ran past is a minimum Minuit does not believe: iminuit folds
            # its reached-limit flag into ``is_valid``, and ROOT's contour refuses it.
            found.is_valid = False
        return found


    def SetTolerance(self, tolerance: Any) -> None:
        self._tolerance = float(tolerance)

    def Strategy(self) -> int:
        return self._strategy


class MnFumiliMinimize(MnMigrad):
    """``MnFumiliMinimize``: Newton's steps on the Hessian a sum over points all but knows."""

    ENGINE = pyminuit2.MnFumiliMinimize

    def _descend(self, made: Any, maxfcn: int) -> Any:
        """Fumili measures its Hessian anew at every point, the first one too."""
        return made(maxfcn)


class MnSimplex(_Configured):
    """``MnSimplex``: Nelder and Mead's simplex, which needs no derivatives."""

    def __call__(self, maxfcn: Any = 0, tolerance: Any = 0.1) -> Found:
        made = pyminuit2.MnSimplex(self._fcn, self._parameters(),
                                   pyminuit2.MnStrategy(self._strategy),
                                   float(tolerance) if tolerance else self._tolerance)
        minimum = made(int(maxfcn))
        # Minuit2's simplex ends with no covariance and runs no Hessian of its own: the
        # minimum is reported as it stands, which ``Minuit2Minimizer`` calls status 5, and
        # the errors are the simplex's spread. The verdicts are the builder's own - an EDM
        # above ``tolerance * up``, or calls past the limit - not MIGRAD's.
        found = self._done(minimum)
        found.has_covariance = False
        found.is_above_max_edm = minimum.IsAboveMaxEdm()
        found.has_reached_call_limit = minimum.HasReachedCallLimit()
        return found


class MnMinimize(MnMigrad):
    """``MnMinimize``: MIGRAD, and the simplex method if it does not converge."""

    def __call__(self, maxfcn: Any = 0, tolerance: Any = 0.1) -> Found:
        found = super().__call__(maxfcn, tolerance)
        if found.is_valid:
            return found
        return MnSimplex(self._fcn, found.state, self._strategy)(maxfcn, tolerance)


class MnScan(MnMigrad):
    """``MnScan``: each parameter stepped, keeping the lowest point - Minuit2's ``MnScan``."""

    def __call__(self, maxfcn: Any = 0, tolerance: Any = 0.1) -> Found:
        made = pyminuit2.MnScan(self._fcn, self._parameters(),
                                pyminuit2.MnStrategy(self._strategy))  # fmt: skip
        return self._done(made())


class MnHesse:
    """``MnHesse``: the covariance from the Hessian at a minimum."""

    def __init__(self, fcn: Any, state: Any, strategy: Any = 1, tolerance: Any = 0.1) -> None:
        self._fcn = fcn if isinstance(fcn, FCN) else FCN(fcn)
        self._state = state
        self._strategy = int(strategy.Strategy() if hasattr(strategy, "Strategy") else strategy)
        self._tolerance = float(tolerance)

    def __call__(self, maxcalls: Any = 0) -> Any:
        # A ``Found`` keeps the minimum it was built from; handing that on is the
        # ``MnHesse(fcn, minimum)`` overload, which reuses the gradient MIGRAD measured.
        inner = getattr(self._state, "_src", None) or getattr(self._state, "_state", self._state)
        made = pyminuit2.MnHesse(self._fcn, inner, self._tolerance)
        state = made(int(maxcalls))
        if isinstance(self._state, Found) and isinstance(inner, pyminuit2.FunctionMinimum):
            # The minimum took the Hessian's state as its last one, so the record a caller
            # reads it through says what that state says: its EDM, its validity, its flags.
            _rehessed(self._state, inner)
        return state


class MnMinos:
    """``MnMinos(fcn, state, strategy)``: one parameter's MINOS interval, per parameter."""

    def __init__(self, fcn: Any, state: Any, strategy: Any = 1, tolerance: Any = 0.1) -> None:
        self._fcn = fcn if isinstance(fcn, FCN) else FCN(fcn)
        self._state = state
        self._strategy = int(strategy.Strategy() if hasattr(strategy, "Strategy") else strategy)
        self._tolerance = float(tolerance)

    def _parameters(self) -> Any:
        return _parameters_of(self._state)

    def __call__(self, par: Any, maxcalls: Any = 0, tolerance: Any = 0.1) -> MinosRecord:
        parameters = self._parameters()
        entries = parameters.Params()
        number = int(par)
        name = entries[number].name
        # A ``Found`` keeps the minimum it was built from, whose internal state carries
        # the gradient and the covariance the crossing walk starts from.
        inner = getattr(self._state, "_src", None) or self._state
        made = pyminuit2.MnMinos(name, self._fcn, inner,
                                 float(tolerance) if tolerance else self._tolerance,
                                 self._strategy)  # fmt: skip
        # An end whose crossing was not found is given the parabolic error, and says so: ROOT
        # has no MINOS error for a parameter that lacks either.
        upper, lower = made.ends()
        return MinosRecord(
            number=number,
            lower=float(lower.error),
            upper=float(upper.error),
            minimum=float(parameters.Value(name)),
            is_valid=lower.valid and upper.valid,
            lower_valid=lower.valid,
            upper_valid=upper.valid,
            nfcn=int(getattr(self._fcn, "_nfcn", 0)),
        )


class MnContours:
    """``MnContours(fcn, state, strategy)``: the contour of two parameters, at ``up``."""

    def __init__(self, fcn: Any, state: Any, strategy: Any = 1, tolerance: Any = 0.1) -> None:
        self._fcn = fcn if isinstance(fcn, FCN) else FCN(fcn)
        self._state = state
        self._strategy = int(strategy.Strategy() if hasattr(strategy, "Strategy") else strategy)
        self._tolerance = float(tolerance)

    def __call__(self, xpar: Any, ypar: Any, npoints: Any = 20) -> tuple[Any, Any, list[Any]]:
        inner = getattr(self._state, "_state", self._state)
        parameters = getattr(inner, "_parameters", inner)
        names = [entry.name for entry in parameters.Params()]
        made = pyminuit2.MnContours(self._fcn, self._state, self._tolerance, self._strategy)
        # ``pyminuit2`` names its two parameters; Minuit2's ``MnContours`` numbers them.
        points = made(names[int(xpar)], names[int(ypar)], int(npoints))
        # Minuit2's contour carries the two parameters' own MINOS intervals, which is what
        # ``ContoursError`` reports as ``XMinosError()`` and ``YMinosError()``.
        minos = MnMinos(self._fcn, self._state, self._strategy, self._tolerance)
        return minos(int(xpar)), minos(int(ypar)), list(points)


#: ``MnPrint`` is :mod:`pyminuit2`'s own, so the level a fit is asked to print at and the
#: level its engine reads are one variable - a relay that raises it reaches the sites
#: that print, and no fit prints at the level a session starts in.
MnPrint = pyminuit2.MnPrint



class _Trafo:
    """``state.trafo``: a parameter's number from its name, and how many are free."""

    def __init__(self, state: MnUserParameterState) -> None:
        self._state = state

    def index(self, which: Any) -> int:
        """``trafo.index(name)``: the number a name is kept under."""
        names = [entry.name for entry in self._state._parameters.Params()]
        if str(which) not in names:
            raise RuntimeError(f"there is no parameter called {which!r}")
        return names.index(str(which))

    @property
    def variable_parameters(self) -> int:
        """How many parameters the minimiser moves: neither fixed nor a constant."""
        return sum(1 for entry in self._state._parameters.Params()
                   if not entry.fixed and not entry.IsConst())  # fmt: skip


class _CovarianceView:
    """``state.covariance``: ``nrow`` and ``cov[i, j]``, which is how ``iminuit`` reads one."""

    def __init__(self, rows: list[list[float]]) -> None:
        self._rows = rows

    @property
    def nrow(self) -> int:
        return len(self._rows)

    def __getitem__(self, key: Any) -> float:
        row, column = key
        return float(self._rows[int(row)][int(column)])


class MnUserParameterState:
    """The mutable parameter state ``iminuit._core`` hands a caller - ``add``, ``fix``,
    ``covariance`` - over :mod:`pyminuit2`'s parameters and Minuit2's covariance.

    This is the shape ``xrdroot``'s ``ROOT::Minuit2`` layer is written against: a state you
    *build* with ``add`` and *fix* by number, whose ``trafo`` maps a name to a number and
    whose ``covariance`` answers ``nrow`` and ``cov[i, j]``.
    """

    def __init__(self, given: Any = None) -> None:
        given = getattr(given, "state", given)  # a minimum's record names its state
        source = getattr(given, "_parameters", None)
        self._parameters = (
            pyminuit2.MnUserParameters()
            if source is None
            else _copied(source))
        self._covariance: list[list[float]] | None = _rows_of(given)
        self._valid = bool(getattr(given, "is_valid", True))

    def add(self, name: Any, value: Any, error: Any = 0.1, low: Any = None,
            high: Any = None) -> None:  # fmt: skip
        """``add(name, value[, error[, low, high]])``: a parameter, a constant without an error."""
        self._parameters.Add(str(name), float(value), float(error))
        if low is not None and high is not None:
            self._parameters.SetLimits(str(name), float(low), float(high))

    def fix(self, index: Any) -> None:
        """``fix(i)``: hold parameter ``i`` at its value."""
        self._parameters.Fix(self._name(index))

    def release(self, index: Any) -> None:
        """``release(i)``: let parameter ``i`` move again."""
        self._parameters.Release(self._name(index))

    def set_value(self, index: Any, value: Any) -> None:
        """``set_value(i, v)``: a parameter's value, which a minimiser then starts from."""
        self._parameters.SetValue(self._name(index) if not isinstance(index, str) else index,
                                  float(value))  # fmt: skip

    def remove_limits(self, index: Any) -> None:
        """``remove_limits(i)``: both bounds taken away."""
        name = self._name(index) if not isinstance(index, str) else index
        self._parameters.SetLimits(str(name), -math.inf, math.inf)

    def set_lower_limit(self, index: Any, low: Any) -> None:
        """``set_lower_limit(i, low)``: one end of a parameter's bounds."""
        name = index if isinstance(index, str) else self._name(index)
        entry = next(each for each in self._parameters.Params() if each.name == str(name))
        self._parameters.SetLimits(str(name), float(low), entry.UpperLimit())

    def set_upper_limit(self, index: Any, high: Any) -> None:
        """``set_upper_limit(i, high)``: the other end."""
        name = index if isinstance(index, str) else self._name(index)
        entry = next(each for each in self._parameters.Params() if each.name == str(name))
        self._parameters.SetLimits(str(name), entry.LowerLimit(), float(high))

    def set_error(self, index: Any, error: Any) -> None:
        """``set_error(i, e)``: the step a parameter starts with, by number or by name."""
        name = index if isinstance(index, str) else self._name(index)
        self._parameters.SetError(str(name), float(error))

    def set_limits(self, index: Any, low: Any, high: Any) -> None:
        """``set_limits(i, low, high)``: a parameter's bounds, by number or by name."""
        name = index if isinstance(index, str) else self._name(index)
        self._parameters.SetLimits(str(name), float(low), float(high))

    def _name(self, index: Any) -> str:
        return str([entry.name for entry in self._parameters.Params()][int(index)])

    @property
    def trafo(self) -> _Trafo:
        return _Trafo(self)

    @property
    def is_valid(self) -> bool:
        return self._valid

    @property
    def has_covariance(self) -> bool:
        return bool(self._covariance)

    @property
    def covariance(self) -> _CovarianceView:
        """``covariance``: always a view - empty, ``nrow`` 0, before any Hessian has run."""
        return _CovarianceView(self._covariance or [])

    def __getitem__(self, index: Any) -> Any:
        """``state[i]``: Minuit2's state is a sequence of its parameters."""
        if isinstance(index, slice):
            return self._parameters.Params()[index]
        return self._parameters.Params()[int(index)]

    def __iter__(self) -> Any:
        return iter(self._parameters.Params())

    def __len__(self) -> int:
        return len(self._parameters.Params())

    def Params(self) -> list[Any]:
        return self._parameters.Params()

    def Value(self, name: Any) -> float:
        return float(self._parameters.Value(str(name)))

    def values(self) -> list[float]:
        return self._parameters.values()


def _parameters_of(given: Any) -> Any:
    """The ``MnUserParameters`` behind a state, a minimum's record, or a bare parameter list."""
    held = getattr(given, "state", given)
    inner = getattr(held, "_state", held)
    return getattr(inner, "_parameters", inner)


def _copied(source: Any) -> Any:
    """A fresh ``MnUserParameters`` holding what ``source`` holds, limits and fixes and all."""
    made = pyminuit2.MnUserParameters()
    entries = source.Params() if hasattr(source, "Params") else list(source)
    for entry in entries:
        kept = made.Add(entry.name, entry.value, entry.error or 0.1)
        if not entry.error and not entry.const:
            kept.error = 0.0  # no guess: Minuit2 steps such a parameter by its precision
        if entry.LowerLimit() > -math.inf or entry.UpperLimit() < math.inf:
            made.SetLimits(entry.name, entry.LowerLimit(), entry.UpperLimit())
        if entry.fixed:
            made.Fix(entry.name)
    return made


def _held_covariance(given: Any) -> Any:
    """The covariance a state holds, under either of the two names a state answers to.

    ``iminuit``'s state carries a ``covariance`` property; Minuit2's own carries a
    ``Covariance()`` method. A state built by :mod:`pyminuit2` has only the second, so reading
    the first alone loses a covariance that is there.
    """
    held = getattr(given, "covariance", None)
    if held is not None:
        return held
    method = getattr(given, "Covariance", None)
    return method() if method is not None else None


def _held_entry(held: Any, row: int, column: int) -> float:
    """One element, whether the matrix is indexed by a pair or called with one."""
    try:
        return float(held[row, column])
    except TypeError:
        return float(held(row, column))


def _rows_of(given: Any) -> list[list[float]] | None:
    """The covariance rows a given state holds, if it holds any."""
    held = _held_covariance(given)
    if held is None:
        return None
    size = int(getattr(held, "nrow", 0) or 0)
    if not size:
        counted = getattr(held, "Nrow", None)
        size = int(counted()) if counted is not None else 0
    if not size:
        return None
    return [[_held_entry(held, row, column) for column in range(size)] for row in range(size)]

#: The parameters alone are ``pyminuit2``'s own; the *state* is the mutable one above.
MnUserParameters = pyminuit2.MnUserParameters
MnUserCovariance = pyminuit2.MnUserCovariance
MinuitParameter = pyminuit2.MinuitParameter
MnStrategy = pyminuit2.MnStrategy
FunctionMinimum = pyminuit2.FunctionMinimum


@dataclass
class _Unused:
    """A placeholder kept so the module's ``__all__`` and its names stay one set."""

    names: tuple[str, ...] = field(default_factory=tuple)
