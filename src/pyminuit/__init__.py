"""``pyminuit``: Minuit in Python, with no compiled extension and no ROOT.

Two things live here and they are two generations of the same program.

:mod:`pyminuit.minuit1` is **Minuit 1** - the Fortran-derived program CERN's ``TMinuit``
is - written out with its own commands and its own warts: the parameter transformations
``SET LIMITS`` implies, ``MIGRAD``'s variable metric and line search, ``SIMPLEX``,
``HESSE``, ``MINOS``, ``SCAN``, ``CONTOURS``, and the ``SET ERR``/``SET STR`` words that
change them. It is pinned against ROOT's ``TMinuit``, which is the oracle for it.

``Minuit`` is the **``iminuit``-compatible** minimiser - ``Minuit(fcn, values)``,
``.migrad()``, ``.minos()``, ``.values``/``.errors``/``.fval`` - run by
:mod:`pyminuit2`, Minuit2's algorithms in Python. It is what replaced the ``iminuit``
wheel in this project: the same surface, no compiled dependency.

The C++ never runs here. ``src/pyminuit2/oracle`` and ROOT's own ``TMinuit`` are
*oracles*: their answers are recorded as fixtures and compared, and nothing links them.
"""

from __future__ import annotations

from typing import Any

from . import core
from .minuit1 import TMinuit

#: The pair an unbounded parameter's limits are: infinite on both sides.
_INF = float("inf")

__all__ = ["Minuit", "MinosError", "TMinuit", "Minuit1", "core", "migrad"]
__version__ = "2.2.0"

#: Minuit 1 itself, under the name this package gives the first generation.
Minuit1 = TMinuit


class MinosError:
    """``Minuit.merrors[name]``: one parameter's MINOS interval, as ``iminuit`` reports it."""

    def __init__(self, number: int, name: str, lower: float, upper: float, minimum: float,
                 is_valid: bool = True) -> None:  # fmt: skip
        self.number, self.name = int(number), str(name)
        self.lower, self.upper = float(lower), float(upper)
        self.min = float(minimum)
        self.is_valid = bool(is_valid)

    def __repr__(self) -> str:
        return f"MinosError({self.name}: {self.min:+.6g} {self.lower:+.6g} {self.upper:+.6g})"


class _Flags:
    """``Minuit.fmin``: the checks ``Minuit2Minimizer::ExamineMinimum`` reads, as fields."""

    def __init__(self, found: Any = None) -> None:
        self._found = found
        #: The ``FunctionMinimum`` itself, which ``MnContours`` and the other Minuit2 drivers
        #: want whole - iminuit hands it over as ``fmin._src``, so the name is kept.
        self._src = found
        self.is_valid = bool(getattr(found, "is_valid", False))
        self.edm = float(getattr(found, "edm", 0.0))
        self.fval = float(getattr(found, "fval", 0.0))
        self.has_posdef_covar = bool(getattr(found, "has_posdef_covar", False))
        self.has_made_posdef_covar = bool(getattr(found, "has_made_posdef_covar", False))
        self.hesse_failed = bool(getattr(found, "hesse_failed", False))
        self.has_covariance = bool(getattr(found, "has_covariance", False))
        #: A covariance is accurate when it is positive definite and Minuit did not have to
        #: make it so, which is Minuit2's own meaning for the flag; a minimum the port found
        #: says so itself, from how far its last metric moved.
        given = getattr(found, "has_accurate_covar", None)
        self.has_accurate_covar = bool(
            self.has_posdef_covar and not self.has_made_posdef_covar if given is None else given)
        #: How far MIGRAD's estimate of the covariance last moved; nothing after a HESSE.
        self.dcovar = float(getattr(found, "dcovar", 0.0))
        #: Minuit2's ``HasValidCovariance()``, and whether the Hessian failed to invert - what
        #: ``Minuit2Minimizer::Hesse`` reads its failure code from. iminuit has neither.
        self.has_valid_covariance = bool(getattr(found, "has_valid_covariance",
                                                 self.has_covariance))  # fmt: skip
        self.invert_failed = bool(getattr(found, "invert_failed", False))
        #: ``nfcn`` is iminuit's name for the call count, which the minimum keeps as ncalls.
        self.nfcn = int(getattr(found, "nfcn", getattr(found, "ncalls", 0)))
        self.is_above_max_edm = bool(getattr(found, "is_above_max_edm", False))
        self.has_reached_call_limit = bool(getattr(found, "has_reached_call_limit", False))


class Minuit:
    """``Minuit(fcn, values, name=...)``: ``iminuit``'s minimiser, run by ``pyminuit2``.

    ``fcn`` takes the parameter vector as a sequence of floats and answers the function
    to minimise; ``errordef`` is 1 for a chi-square and 0.5 for a negative log-likelihood.
    ``migrad()`` minimises, ``hesse()`` builds the covariance at the minimum, ``minos()``
    profiles each free parameter, and ``values``/``errors``/``covariance``/``fval``/``fmin``
    read what they found. ``limits`` are ``(low, high)`` pairs (infinite for none) and
    ``fixed`` a flag per parameter, exactly as ``iminuit`` takes them.
    """

    def __init__(self, fcn: Any, values: Any = (), name: Any = (), **given: Any) -> None:
        self._fcn = fcn
        self._values = [float(each) for each in values]
        self._names = tuple(name) or tuple(f"x{index}" for index in range(len(self._values)))
        self._errors = [0.1] * len(self._values)
        self._limits = [(-float("inf"), float("inf"))] * len(self._values)
        self._fixed = [False] * len(self._values)
        self._errordef = float(given.get("errordef", 1.0))
        # The error definition must reach the engine: it is the ``up`` every error is
        # measured in - 0.5 for a likelihood, where MINOS crosses at half a unit, and the
        # diagonal of ``2 up H^-1`` is the reported error. Wrapping the function once here,
        # with the value read back live, keeps a later ``SetErrorDef`` honoured too; a raw
        # callable would leave every engine's default ``up = 1`` in its place, which is a
        # root-two in every error and a twice-too-far MINOS crossing.
        # A gradient the caller gives, ``grad``, spares MIGRAD differencing for its own, so a
        # fit with one spends fewer calls and ends somewhere else in the last digits.
        # ``hessian`` beside it spares the seed and HESSE their differences too.
        # ``fumili`` is both as Fumili wants them, which ``fumili()`` cannot do without.
        self._fcn = core.FCN(fcn, given.get("grad"), hessian=given.get("hessian"),
                             fumili=given.get("fumili"),
                             up_source=lambda: self._errordef)  # fmt: skip
        self._raw_fcn = fcn
        self._tol = float(given.get("tol", 0.1))
        self._strategy = int(given.get("strategy", 1))
        self._state: Any = None
        self._found: Any = None
        self._fmin = _Flags()
        self._merrors: dict[str, MinosError] = {}
        self._ncalls = 0
        self._covariance: list[list[float]] | None = None
        if len(self._names) != len(self._values):
            raise ValueError(
                f"{len(self._names)} names for {len(self._values)} values, which is not one name "
                "for each parameter"
            )

    # -- the settings `fit/minuit.py` sets ------------------------------------------

    @property
    def errordef(self) -> float:
        return self._errordef

    @errordef.setter
    def errordef(self, value: float) -> None:
        """A new error definition, which the minimum found already is told of, as iminuit
        tells it: Minuit2 rescales that minimum's errors, and MINOS starts from them."""
        self._errordef = float(value)
        minimum = getattr(self._found, "_src", None)
        if minimum is not None:
            minimum.SetErrorDef(self._errordef)

    @property
    def tol(self) -> float:
        return self._tol

    @tol.setter
    def tol(self, value: float) -> None:
        self._tol = float(value)

    @property
    def strategy(self) -> int:
        return self._strategy

    @strategy.setter
    def strategy(self, value: int) -> None:
        self._strategy = int(value)

    @property
    def values(self) -> list[float]:
        return list(self._values)

    @values.setter
    def values(self, given: Any) -> None:
        self._values = [float(each) for each in given]

    @property
    def errors(self) -> list[float]:
        return list(self._errors)

    @errors.setter
    def errors(self, given: Any) -> None:
        found = [float(each) for each in given]
        if len(found) != len(self._values):
            raise ValueError(f"{len(found)} errors for {len(self._values)} parameters")
        self._errors = found

    @property
    def limits(self) -> list[tuple[float, float]]:
        return list(self._limits)

    @limits.setter
    def limits(self, given: Any) -> None:
        found = [(-_INF, _INF) if pair is None else (float(pair[0]), float(pair[1]))
                 for pair in given]
        if len(found) != len(self._values):
            raise ValueError(f"{len(found)} limits for {len(self._values)} parameters")
        self._limits = found

    @property
    def fixed(self) -> list[bool]:
        return list(self._fixed)

    @fixed.setter
    def fixed(self, given: Any) -> None:
        found = [bool(each) for each in given]
        if len(found) != len(self._values):
            raise ValueError(f"{len(found)} flags for {len(self._values)} parameters")
        self._fixed = found

    @property
    def covariance(self) -> list[list[float]] | None:
        return self._covariance

    @property
    def fval(self) -> float:
        return self._fmin.fval

    @property
    def fmin(self) -> _Flags:
        return self._fmin

    @property
    def valid(self) -> bool:
        return self._fmin.is_valid

    @property
    def nfcn(self) -> int:
        return self._ncalls

    @property
    def merrors(self) -> dict[str, MinosError]:
        return dict(self._merrors)

    @property
    def parameters(self) -> list[str]:
        return list(self._names)

    # -- the minimisation itself ----------------------------------------------------

    def _parameters(self) -> Any:
        """The state built from the settings, which is what ``pyminuit2`` minimises."""
        parameters = core.MnUserParameters()
        for index, name in enumerate(self._names):
            low, high = self._limits[index]
            if low > high:
                raise ValueError(f"the limits of {name} are ({low}, {high}), low above high")
            made = parameters.Add(name, self._values[index], self._errors[index])
            if self._found is not None:
                made.const = False  # an earlier run's error of nothing, and no constant
            if low < high:
                parameters.SetLimits(name, low, high)
            if self._fixed[index]:
                parameters.Fix(name)
        return parameters

    def migrad(self, ncall: Any = None, iterate: Any = 1, use_simplex: bool = False,
               resume: bool = False) -> Any:  # fmt: skip
        """``migrad()``: MIGRAD from the current values; ``iterate`` times, as Minuit2's ``M``.

        ``resume`` goes on from the last minimum as ``Minuit2Minimizer::Minimize`` does when it
        is called again: its covariance, if it has a valid one, is the first metric.
        """
        limit = 0 if ncall is None else int(ncall)
        found = None
        for _ in range(max(1, int(iterate))):
            made = core.MnMigrad(self._fcn, core.MnUserParameterState(self._parameters()),
                                 core.MnStrategy(self._strategy))  # fmt: skip
            made.carried = _carried(self._found) if resume else None
            found = made(limit, self._tol)
            self._absorb(found)
            if use_simplex and not found.is_valid:
                made_simplex = core.MnSimplex(self._fcn, found.state,
                                              core.MnStrategy(self._strategy))  # fmt: skip
                found = made_simplex(limit, self._tol)
                self._absorb(found)
        self._found = found
        return found

    def fumili(self, ncall: Any = None) -> Any:
        """``fumili()``: Minuit2's Fumili from the current values."""
        made = core.MnFumiliMinimize(self._fcn, core.MnUserParameterState(self._parameters()),
                                     core.MnStrategy(self._strategy))  # fmt: skip
        self._absorb(made(0 if ncall is None else int(ncall), self._tol))
        return self._found

    def simplex(self, ncall: Any = None) -> Any:
        """``simplex()``: the minimisation by Nelder and Mead's simplex."""
        made = core.MnSimplex(self._fcn, core.MnUserParameterState(self._parameters()),
                              core.MnStrategy(self._strategy))  # fmt: skip
        self._absorb(made(0 if ncall is None else int(ncall), self._tol))
        return self._found

    def scan(self, ncall: Any = None) -> Any:
        """``scan()``: each parameter stepped, keeping the lowest point."""
        made = core.MnScan(self._fcn, core.MnUserParameterState(self._parameters()),
                           core.MnStrategy(self._strategy))  # fmt: skip
        self._absorb(made(0 if ncall is None else int(ncall), self._tol))
        return self._found

    def hesse(self, ncall: Any = None) -> Any:
        """``hesse(ncall)``: the covariance from the Hessian at the current point.

        ``ncall`` is the call limit, zero meaning none; ``RooMinimizer`` passes the
        ``MaxCalls`` it was configured with, as ROOT's does.
        """
        if self._found is None:
            self.migrad()
        state = core.MnHesse(self._fcn, self._found, core.MnStrategy(self._strategy),
                             self._tol)(0 if ncall is None else int(ncall))  # fmt: skip
        self._found.state = state
        self._absorb(self._found)
        return state

    def minos(self, *names: Any, ncall: Any = None) -> dict[str, MinosError]:
        """``minos()``: MINOS's interval for every free parameter, for those it finds one."""
        if self._found is None:
            self.migrad()
        if not self._fmin.is_valid:
            # ``MnMinos`` walks from a minimum it can trust, and iminuit refuses to start one
            # from any other - which is what ``RooMinimizer`` reads as MINOS giving nothing.
            raise RuntimeError("MINOS needs a valid minimum, and this one is not: run MIGRAD "
                               "to convergence first.")  # fmt: skip
        looking = [str(each) for each in names] or [
            name for name, fixed in zip(self._names, self._fixed, strict=True) if not fixed]
        made = core.MnMinos(self._fcn, self._found, core.MnStrategy(self._strategy),
                            self._tol)  # fmt: skip
        # The intervals asked for are recomputed and the rest stand: a MINOS for one
        # parameter does not wipe another's, just as Minuit2's own per-parameter `MnMinos`
        # calls leave the minimum's other crossings where they were.
        for index, name in enumerate(self._names):
            if name not in looking:
                continue
            record = made(index, 0 if ncall is None else int(ncall), self._tol)
            self._merrors[name] = MinosError(record.number, name, record.lower, record.upper,
                                             record.minimum, record.is_valid)  # fmt: skip
        return dict(self._merrors)

    def mncontour(self, x: Any, y: Any, npoints: Any = 20, *rest: Any) -> list[Any]:
        """``mncontour(x, y, npoints)``: the contour round the minimum in two parameters."""
        if self._found is None:
            self.migrad()
        # The minimum itself, not its state: Minuit2's contour walks from the minimum's
        # MINOS ends, which a bare state has none of.
        made = core.MnContours(self._fcn, self._found, core.MnStrategy(self._strategy),
                               self._tol)  # fmt: skip
        _first, _second, points = made(int(x), int(y), int(npoints))
        return list(points)

    def _absorb(self, found: Any) -> None:
        """Take the minimisation's answer as this object's state."""
        self._found = found
        self._fmin = _Flags(found)
        state = getattr(found, "state", None)
        held = getattr(state, "_parameters", None)
        if held is not None:
            self._values = [float(held.Value(name)) for name in self._names]
            self._errors = [float(held.Params()[at].error) for at in range(len(self._names))]
        self._covariance = _scattered(_covariance_of(state), held, len(self._names))
        self._ncalls = int(getattr(found, "ncalls", self._ncalls))


def _carried(found: Any) -> list[list[float]] | None:
    """The internal covariance of a minimum that has a valid one."""
    state = getattr(getattr(found, "_src", None), "_internal", None)
    return None if state is None or not state.valid else state.metric


def _covariance_of(state: Any) -> list[list[float]] | None:
    """A state's covariance as rows, or nothing where it has none.

    Two shapes are met: :mod:`pyminuit2`'s ``Covariance()``, whose size is ``Nrow()``, and
    this package's own state, whose ``covariance`` answers ``nrow`` and ``cov[i, j]``.
    """
    if not _has_covariance(state):
        return None
    held = state.Covariance() if hasattr(state, "Covariance") else getattr(
        state, "covariance", None)  # fmt: skip
    if held is None:
        return None
    size = int(held.Nrow()) if hasattr(held, "Nrow") else int(getattr(held, "nrow", 0))
    if not size:
        return None
    return [[float(held(row, column)) for column in range(size)] for row in range(size)]


def _has_covariance(state: Any) -> bool:
    """Whether there is a state, and it holds a valid covariance - iminuit has none where
    Minuit2's state has none."""
    return state is not None and bool(getattr(state, "HasCovariance", lambda: True)())


def _scattered(covariance: list[list[float]] | None, held: Any,
               npar: int) -> list[list[float]] | None:  # fmt: skip
    """The free parameters' covariance spread over every parameter, as iminuit reports it.

    Minuit2's ``MnUserCovariance`` holds only the parameters that float; iminuit's
    ``covariance`` is one row and column per parameter, with zeros where one is fixed, and
    RooFit picks its floating block out of that by the parameters' own indices.
    """
    if covariance is None or held is None or len(covariance) == npar:
        return covariance
    free = [at for at, each in enumerate(held.Params()) if _floats(each)]
    made = [[0.0] * npar for _ in range(npar)]
    for row, outer in enumerate(free):
        made[outer] = _spread_row(covariance[row], free, npar)
    return made


def _spread_row(row: list[float], free: list[int], npar: int) -> list[float]:
    """One free parameter's covariance row, at the free parameters' own places."""
    made = [0.0] * npar
    for column, inner in enumerate(free):
        made[inner] = row[column]
    return made


def _floats(parameter: Any) -> bool:
    """Whether Minuit moves the parameter: neither fixed nor a constant."""
    return not (parameter.IsFixed() or parameter.IsConst())


def migrad(fcn: Any, values: Any, **given: Any) -> Any:
    """``migrad(fcn, values)``: a one-call ``Minuit`` that minimises from ``values``."""
    made = Minuit(fcn, values, **given)
    made.migrad()
    return made
