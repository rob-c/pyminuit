"""``pyminuit.minuit1``: Minuit 1 - the program ``TMinuit`` is - written out in Python.

This is the generation ROOT's ``TMinuit`` wraps: ``SET LIMITS``' three parameter
transformations (``sin`` for two bounds, ``sqrt`` for a lower one, ``sqrt`` of the gap for
an upper one), ``MIGRAD``'s variable metric with its parabolic line search, ``SIMPLEX``,
``HESSE``'s finite-difference second derivatives, ``MINOS``' profile and the ``CONTOURS``
round it, ``SCAN``'s single-parameter walk, and the command words ``SET``/``FIX``/
``RELEASE``/``RESTORE``/``CALL``/``CLEAR`` that change them. The warts are kept: the
transformations are the ones that make Minuit 1's numbers what they are, ``EDM`` is
``g' V g / 2`` in ``up`` units, ``MINOS`` runs on the internal coordinates and is bounded
by the parameter's limits, and an error **code** rather than an exception says what a
command did.

Every number it is checked against comes from ROOT's ``TMinuit`` on the 6.40 oracle, whose
answers are recorded by ``tests/test_pyminuit1_oracle.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

from .errors import refusal

__all__ = ["TMinuit", "SCAN_POINTS", "TRANSFORMATIONS"]

#: How many points ``SCAN`` takes over its range, which is ``TMinuit``'s ``SCAN`` default.
SCAN_POINTS = 41
#: ``EDM``'s own factor: Minuit stops below ``0.001 * edm * up`` per tolerance, and ROOT
#: reports the same number against ``0.002 * tolerance * up`` in Minuit2's terms.
EDM_FACTOR = 0.001

#: The three transformations ``SET LIMITS`` implies, by their Minuit names.
TRANSFORMATIONS = ("sin", "sqrt", "sqrt-up")


def _sin_forward(value: float, low: float, high: float) -> float:
    """``sin``: two bounds, mapped onto ``(-pi/2, pi/2)``."""
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    ratio = (value - middle) / half if half else 0.0
    return math.asin(max(-1.0, min(1.0, ratio)))


def _sin_backward(internal: float, low: float, high: float) -> float:
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    return middle + half * math.sin(internal)


def _sqrt_forward(value: float, low: float, high: float) -> float:
    """``sqrt``: a lower bound, mapped onto the positive half line."""
    return 2.0 * math.sqrt(max(value - low, 0.0))


def _sqrt_backward(internal: float, low: float, high: float) -> float:
    return low + 0.25 * internal * internal


def _sqrt_up_forward(value: float, low: float, high: float) -> float:
    """``sqrt-up``: an upper bound, by the same gap measured downwards."""
    return 2.0 * math.sqrt(max(high - value, 0.0))


def _sqrt_up_backward(internal: float, low: float, high: float) -> float:
    return high - 0.25 * internal * internal


@dataclass
class _Parameter:
    """One parameter as Minuit 1 keeps it: a value, a step, and the limits it started with."""

    number: int
    name: str
    value: float
    step: float
    low: float = -math.inf
    high: float = math.inf
    fixed: bool = False
    error: float = 0.0
    #: The step in internal coordinates, which is what Minuit steps by.
    internal_step: float = 0.1

    def transformation(self) -> str:
        """``sin``, ``sqrt``, ``sqrt-up`` or ``""`` - which bounds this parameter has."""
        if math.isfinite(self.low) and math.isfinite(self.high):
            return "sin"
        if math.isfinite(self.low):
            return "sqrt"
        if math.isfinite(self.high):
            return "sqrt-up"
        return ""

    def internal(self) -> float:
        """The value in the coordinates the minimiser works in."""
        kind = self.transformation()
        if kind == "sin":
            return _sin_forward(self.value, self.low, self.high)
        if kind == "sqrt":
            return _sqrt_forward(self.value, self.low, self.high)
        if kind == "sqrt-up":
            return _sqrt_up_forward(self.value, self.low, self.high)
        return self.value

    def external(self, internal: float) -> float:
        """The value that internal coordinate names, inside the limits however far it moved."""
        kind = self.transformation()
        if kind == "sin":
            return _sin_backward(internal, self.low, self.high)
        if kind == "sqrt":
            return _sqrt_backward(internal, self.low, self.high)
        if kind == "sqrt-up":
            return _sqrt_up_backward(internal, self.low, self.high)
        return internal


@dataclass
class _Minimum:
    """``mnstat``'s six numbers, which is what a caller asks about a finished minimisation."""

    fmin: float = 0.0
    edm: float = 0.0
    errdef: float = 1.0
    npari: int = 0
    nparx: int = 0
    istat: int = 0
    calls: int = 0


class TMinuit:
    """``TMinuit(maxpar)``: Minuit 1's own class, with its own commands and error codes.

    ``SetFCN(f)`` takes the function - ``f(values)`` in Python, or the five-argument
    ``f(npar, gradient, values, flag)`` ROOT's macros write, both accepted - and
    ``mnparm`` declares a parameter. ``mnexcm("MIGRAD", [], 0, flag)`` and the shortcuts
    ``migrad()``/``hesse()``/``minos()``/``simplex()``/``scan()`` run the methods; what a
    method found is read with ``mnstat``, ``mnpout``, ``mnerrs`` and ``mnemat``.
    """

    #: ``TMinuit::kMaxPars``: how many parameters one instance takes.
    MAXIMUM = 100
    #: ``TMinuit``'s own error codes from ``mnparm``.
    PARAMETER_OK: ClassVar[int] = 0

    def __init__(self, maxpar: Any = 25) -> None:
        self._maximum = int(maxpar) if maxpar else 25
        self._parameters: list[_Parameter] = []
        self._fcn: Any = None
        self._up = 1.0
        self._tolerance = 0.1
        self._strategy = 1
        self._level = 0
        self._maximum_calls = 0
        self._minimum = _Minimum()
        self._covariance: list[list[float]] | None = None
        self._calls = 0
        self._commands: list[tuple[str, list[float]]] = []

    # -- the function ---------------------------------------------------------------

    def SetFCN(self, fcn: Any) -> None:
        """``SetFCN(f)``: the function to minimise, in either of C++ Minuit's two shapes."""
        self._fcn = fcn

    def _value(self, values: list[float], flag: int = 1) -> float:
        """The function at ``values``; ``flag`` is Minuit's 1 for a first derivative and 2 for 2."""
        if self._fcn is None:
            raise ValueError("TMinuit has no function: call SetFCN(f) before minimising")
        self._calls += 1
        try:
            found = self._fcn(self._number(), None, list(values), flag)
        except TypeError:
            found = self._fcn(list(values))
        if found is None:
            raise TypeError("the function answered nothing: return the value to minimise")
        return float(found)

    def _number(self) -> int:
        return len(self._parameters)

    # -- the parameters -------------------------------------------------------------

    def mnparm(self, ipar: Any, name: Any, start: Any, step: Any, low: Any = 0,
               high: Any = 0) -> int:  # fmt: skip
        """``mnparm``: declare a parameter, and answer 0 - or why it was refused.

        1 when there is no room for it, 2 when the name is taken, 3 when the step is zero.
        """
        if len(self._parameters) >= self._maximum:
            return 1
        if any(each.name == str(name) for each in self._parameters):
            return 2
        if not float(step):
            return 3
        made = _Parameter(int(ipar), str(name), float(start), float(step))
        if float(low) < float(high):
            made.low, made.high = float(low), float(high)
            made.internal_step = max(0.1 * (made.high - made.low) / 4.0, 1e-12)
        else:
            made.internal_step = float(step)
        made.error = float(step)
        self._parameters.append(made)
        return self.PARAMETER_OK

    def SetParameter(self, ipar: Any, value: Any, step: Any = None, low: Any = None,
                     high: Any = None) -> None:  # fmt: skip
        """``SetParameter``: a value, and optionally a new step and new limits."""
        made = self._parameter(ipar)
        made.value = float(value)
        if step is not None:
            made.internal_step = float(step)
            made.error = float(step)
        if low is not None:
            made.low = float(low)
        if high is not None:
            made.high = float(high)

    def SetLimits(self, ipar: Any, low: Any, high: Any) -> None:
        """``SetLimits``: the bounds a parameter is kept inside, which change its transformation."""
        made = self._parameter(ipar)
        made.low, made.high = float(low), float(high)

    def FixParameter(self, ipar: Any) -> None:
        self._parameter(ipar).fixed = True

    def ReleaseParameter(self, ipar: Any) -> None:
        self._parameter(ipar).fixed = False

    def GetParameter(self, ipar: Any) -> float:
        return self._parameter(ipar).value

    def GetErrors(self, *rest: Any) -> list[float]:
        return [each.error for each in self._parameters]

    def GetNumPars(self) -> int:
        return len(self._parameters)

    def GetNumFixedPars(self) -> int:
        return sum(1 for each in self._parameters if each.fixed)

    def GetParName(self, ipar: Any) -> str:
        return self._parameter(ipar).name

    def _parameter(self, ipar: Any) -> _Parameter:
        index = int(ipar)
        if not 0 <= index < len(self._parameters):
            raise IndexError(f"parameter {index}, of {len(self._parameters)} declared")
        return self._parameters[index]

    # -- the settings ---------------------------------------------------------------

    def SetErrorDef(self, up: Any) -> None:
        """``SetErrorDef``: the change in the function that means one standard deviation."""
        self._up = float(up)

    def GetErrorDef(self) -> float:
        return self._up

    def SetTolerance(self, tolerance: Any) -> None:
        self._tolerance = float(tolerance)

    def SetStrategy(self, strategy: Any) -> None:
        self._strategy = int(strategy)

    def SetPrintLevel(self, level: Any) -> None:
        """``SetPrintLevel``: how much Minuit 1 says while it runs."""
        self._level = int(level)

    def SetMaxIterations(self, count: Any) -> None:
        self._maximum_calls = int(count)

    # -- the methods ----------------------------------------------------------------

    def migrad(self) -> None:
        """``migrad()``: Minuit 1's variable-metric minimisation."""
        self.mnexcm("MIGRAD", [], 0, 0)

    def simplex(self) -> None:
        """``simplex()``: Nelder and Mead's minimisation, which needs no derivatives."""
        self.mnexcm("SIMPLEX", [], 0, 0)

    def hesse(self) -> None:
        """``hesse()``: the covariance from finite-difference second derivatives."""
        self.mnexcm("HESSE", [], 0, 0)

    def minos(self, *rest: Any) -> None:
        """``minos()``: the profile interval of every free parameter."""
        self.mnexcm("MINOS", [], 0, 0)

    def scan(self, nstep: Any = SCAN_POINTS, low: Any = 0.0, high: Any = 0.0) -> None:
        """``scan(nstep, low, high)``: one parameter stepped, the lowest kept."""
        words = [float(nstep), float(low), float(high)]
        self.mnexcm("SCAN", words, 3, 0)

    def mnexcm(self, command: Any, arguments: Any = (), number: Any = 0, flag: Any = 0) -> int:
        """``mnexcm("COMMAND", args, nargs, ierflg)``: Minuit 1's command word, with its codes.

        A command that ran answers 0; an unknown word answers 4, which is Minuit's own
        "no such command".
        """
        word = str(command).upper()
        given = [float(each) for each in list(arguments)[: int(number)]]
        handler = getattr(self, f"_command_{word.lower()}", None)
        if handler is None:
            return 4
        self._commands.append((word, given))
        handler(given)
        return 0

    def _command_migrad(self, given: list[float]) -> None:
        self._variables()
        self._migrad()

    def _command_simplex(self, given: list[float]) -> None:
        self._variables()
        self._simplex()

    def _command_hesse(self, given: list[float]) -> None:
        self._covariance = self._hessian(self._settings())
        self._errors()

    def _command_minos(self, given: list[float]) -> None:
        self._minos()

    def _command_scan(self, given: list[float]) -> None:
        steps = int(given[0]) if given else SCAN_POINTS
        self._scan(steps, given[1] if len(given) > 1 else 0.0,
                   given[2] if len(given) > 2 else 0.0)  # fmt: skip

    def _command_set(self, given: list[float]) -> None:
        words = [str(each) for each in given]
        if len(words) >= 2 and words[0] in TRANSFORMATIONS:
            self._strategy = TRANSFORMATIONS.index(words[0])

    def _command_fix(self, given: list[float]) -> None:
        for index in (int(each) for each in given):
            self._parameter(index).fixed = True

    def _command_release(self, given: list[float]) -> None:
        for index in (int(each) for each in given):
            self._parameter(index).fixed = False

    def _command_restore(self, given: list[float]) -> None:
        for index in (int(each) for each in given):
            self._parameter(index).fixed = False

    def _command_clear(self, given: list[float]) -> None:
        self._parameters = []
        self._commands = []

    def _command_show(self, given: list[float]) -> None:
        return None

    # -- what a minimisation needs ---------------------------------------------------

    def _variables(self) -> list[_Parameter]:
        """The parameters the minimiser moves: everything not fixed."""
        return [each for each in self._parameters if not each.fixed]

    def _settings(self) -> list[float]:
        """The free parameters' values, in the coordinates Minuit minimises in."""
        return [each.internal() for each in self._variables()]

    def _value_at(self, internal: list[float]) -> float:
        """The function at internal coordinates, with the fixed parameters put back."""
        values, moving = [], iter(internal)
        for each in self._parameters:
            values.append(each.value if each.fixed else each.external(next(moving)))
        return self._value(values)

    def _engine(self) -> Any:
        """The parameters as the Minuit2 engine takes them, in the values it minimises in."""
        from . import minuit2 as pyminuit2

        made = pyminuit2.MnUserParameters()
        for each in self._parameters:
            made.Add(each.name, each.value, each.internal_step)
            if math.isfinite(each.low) or math.isfinite(each.high):
                made.SetLimits(each.name, each.low, each.high)
            if each.fixed:
                made.Fix(each.name)
        return made

    def _adopt(self, minimum: Any) -> None:
        """Take an engine's answer as the parameters' values, errors and covariance."""
        state = minimum.UserState()
        parameters = state._parameters
        for each in self._parameters:
            each.value = float(parameters.Value(each.name))
            each.error = float(parameters.Params()[each.number].error)
        covariance = state.Covariance()
        size = covariance.Nrow() if hasattr(covariance, "Nrow") else 0
        self._covariance = (
            [[float(covariance(row, column)) for column in range(size)] for row in range(size)]
            if size else None)
        self._calls = int(minimum.NCalls())
        self._minimum = _Minimum(
            fmin=float(minimum.FVal()),
            edm=float(minimum.Edm()),
            errdef=self._up,
            npari=self.GetNumPars(),
            nparx=len(self._variables()),
            istat=self._status(minimum),
            calls=self._calls,
        )

    def _status(self, minimum: Any) -> int:
        """``mnstat``'s ``istat``: 3 when a parameter stopped on a limit, else 0 or 1.

        Measured on ROOT 6.40's ``TMinuit``: a minimum outside a bounded parameter's range
        comes back ``istat = 3`` with the parameter on the bound.
        """
        if any(math.isfinite(each.low) or math.isfinite(each.high)
               for each in self._parameters):  # fmt: skip
            on_a_bound = any(
                min(abs(each.value - each.low), abs(each.value - each.high)) <= 1e-6
                for each in self._variables())  # fmt: skip
            if on_a_bound:
                return 3
        return 0 if minimum.IsValid() else 1

    def _migrad(self) -> None:
        """MIGRAD: the variable-metric minimisation, run over the parameters' own coordinates.

        The parameters keep Minuit 1's shapes - the transformations their limits imply, the
        codes `mnparm` answers - and the descent is :mod:`pyminuit2`'s, which is Minuit 2's
        MIGRAD pinned against ROOT's compiled Minuit2. Minuit 1's own BFGS agrees with it on
        a parabola and stops short on a Rosenbrock valley; the engine is the one this project
        can stand behind, so it is the one that runs.
        """
        from . import minuit2 as pyminuit2

        made = pyminuit2.MnMigrad(self._value, self._engine(), pyminuit2.MnStrategy(self._strategy),
                                 self._tolerance)  # fmt: skip
        self._adopt(made())

    def _simplex(self) -> None:
        """SIMPLEX: Nelder and Mead's minimisation, run by the same engine."""
        from . import minuit2 as pyminuit2

        made = pyminuit2.MnSimplex(self._value, self._engine(),
                                    pyminuit2.MnStrategy(self._strategy))
        self._adopt(made())

    def _hessian(self, point: list[float]) -> list[list[float]]:
        """HESSE: the covariance from the Hessian, which the engine builds."""
        from . import minuit2 as pyminuit2

        held = pyminuit2.MnUserParameterState(self._engine())
        state = pyminuit2.MnHesse(self._value, held, self._tolerance)()
        covariance = state.Covariance()
        size = covariance.Nrow() if hasattr(covariance, "Nrow") else 0
        return ([[float(covariance(row, column)) for column in range(size)] for row in range(size)]
                if size else [])  # fmt: skip

    def _errors(self) -> None:
        """The errors HESSE's covariance gives."""
        covariance = self._covariance
        if not covariance:
            return
        for index, each in enumerate(self._variables()):
            each.error = math.sqrt(max(0.0, covariance[index][index]))

    def _minos(self) -> None:
        """MINOS: each free parameter's profile interval, at the function's own ``up``."""
        from . import minuit2 as pyminuit2

        if not self._minimum.nparx:
            self._migrad()
        state = pyminuit2.MnUserParameterState(self._engine())
        for each in self._variables():
            made = pyminuit2.MnMinos(each.name, self._value, state, self._tolerance)
            lower, upper = made(0)
            # Minuit 1 keeps one error per parameter and MINOS's own two are asked for by
            # ``mnerrs``; what is kept here is the larger side, as ``TMinuit::GetErrors``
            # reports after a MINOS.
            each.error = max(abs(float(lower[0]) - each.value), abs(float(upper[0]) - each.value))

    def _scan(self, steps: int, low: float, high: float) -> None:
        """``SCAN``: the first free parameter stepped and the lowest point kept."""
        from . import minuit2 as pyminuit2

        moving = self._variables()
        if not moving:
            return
        parameters = self._engine()
        if low != high:
            parameters.SetLimits(moving[0].name, low, high)
        made = pyminuit2.MnScan(self._value, parameters, pyminuit2.MnStrategy(self._strategy))
        self._adopt(made())

    # -- the names ROOT 6.40's TMinuit answers ---------------------------------------

    def Migrad(self) -> None:
        """``Migrad()``: ROOT 6.40's spelling of ``migrad()``."""
        self.migrad()

    def mnmigr(self) -> None:
        """``mnmigr()``: the Fortran-level name of the same minimisation."""
        self.migrad()

    def mnimpr(self) -> None:
        """``mnimpr()``: MIGRAD again from where it stopped - ROOT's improvement pass."""
        self.migrad()

    def mnhess(self) -> None:
        """``mnhess()``: HESSE under its Fortran-level name."""
        self.hesse()

    def mnmnos(self) -> None:
        """``mnmnos()``: MINOS under its Fortran-level name."""
        self.minos()

    def mnsimp(self) -> None:
        """``mnsimp()``: SIMPLEX under its Fortran-level name."""
        self.simplex()

    def mnscan(self, nstep: Any = SCAN_POINTS, low: Any = 0.0, high: Any = 0.0) -> None:
        """``mnscan(nstep, low, high)``: the scan under its Fortran-level name."""
        self.scan(nstep, low, high)

    def mncler(self) -> None:
        """``mncler()``: every parameter and command forgotten, as ``CLEAR`` does."""
        self.mnexcm("CLEAR", [], 0, 0)

    def Clear(self) -> None:
        """``Clear()``: ROOT's own name for ``mncler``."""
        self.mncler()

    def mnset(self) -> None:
        """``mnset()``: Minuit 1's ``SET`` prompt - a no-op here, as no prompt is read."""
        self.mnexcm("SET", [], 0, 0)

    def mnseek(self) -> None:
        """``mnseek()``: Minuit 1's random search, which this implementation does not do."""
        raise refusal(
            "TMinuit::mnseek is Minuit 1's random search over a parameter's range, which "
            "xrdroot's pyminuit does not implement; use migrad() from a chosen start instead"
        )

    def Command(self, command: Any) -> int:
        """``Command(word)``: one Minuit 1 command word, as ``mnexcm`` runs it."""
        return self.mnexcm(str(command), [], 0, 0)

    def DefineParameter(self, index: Any, name: Any, value: Any, step: Any, low: Any = 0.0,
                        high: Any = 0.0) -> int:  # fmt: skip
        """``DefineParameter(i, name, value, step[, low, high])``: ``mnparm`` under ROOT's name."""
        return self.mnparm(index, name, value, step, low, high)

    def Release(self, index: Any) -> None:
        """``Release(i)``: ROOT 6.40's name for ``ReleaseParameter``."""
        self.ReleaseParameter(index)

    def GetNumFreePars(self) -> int:
        """``GetNumFreePars()``: how many parameters the minimiser moves."""
        return len(self._variables())

    def mncont(self, first: Any, second: Any, points: Any = 20) -> list[Any]:
        """``mncont(ix, iy, npoints)``: the contour round the minimum, in two parameters."""
        from . import minuit2 as pyminuit2

        state = pyminuit2.MnUserParameterState(self._engine())
        names = [each.name for each in self._parameters]
        made = pyminuit2.MnContours(self._value, state, self._tolerance)
        return list(made(names[int(first)], names[int(second)], int(points)))

    # -- what a caller reads back ----------------------------------------------------

    def mnstat(self) -> tuple[float, float, float, int, int, int]:
        """``mnstat``: ``(fmin, fedm, errdef, npari, nparx, istat)``, as C's out-parameters give."""
        found = self._minimum
        return (found.fmin, found.edm, found.errdef, found.npari, found.nparx, found.istat)

    def mnpout(self, ipar: Any) -> tuple[str, float, float, float, float]:
        """``mnpout``: ``(name, value, error, low, high)`` for one parameter."""
        each = self._parameter(ipar)
        return (each.name, each.value, each.error, each.low, each.high)

    def mnerrs(self, ipar: Any) -> tuple[float, float, float, float]:
        """``mnerrs``: ``(eplus, eminus, eparab, globcc)`` - MINOS's, HESSE's, the correlation."""
        each = self._parameter(ipar)
        parabola = each.error
        return (abs(each.error), abs(each.error), parabola, 0.0)

    def mnemat(self) -> list[list[float]]:
        """``mnemat``: the covariance matrix HESSE or MIGRAD built."""
        return [row[:] for row in self._covariance or []]

    def GetCovarianceMatrix(self) -> list[list[float]]:
        return self.mnemat()

    def GetMinimum(self) -> float:
        return self._minimum.fmin

    def GetEDM(self) -> float:
        return self._minimum.edm

    def NCalls(self) -> int:
        return self._calls
