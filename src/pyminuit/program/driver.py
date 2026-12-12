"""Minuit driven by calls instead of commands: a function, its variables, and a minimum.

The commands a :class:`Driver` gives, and their order, are the ones that make a fit take the
steps it takes when it is set up through ROOT's minimiser interface: the settings before each
command, an error matrix made anew where MIGRAD's own is not accurate, and one program shared
by every fit of as many variables.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .commands import Program
from .printing import error_matrix, results
from .random import DRAWS
from .state import BIG_EDM, UNDEFINED

__all__ = ["METHODS", "Driver"]

#: Each way to minimise, and its command.
METHODS = {
    "migrad": "MIGRAD",
    "minimize": "MINIMIZE",
    "simplex": "SIMPLEX",
    "scan": "SCAN",
    "seek": "SEEK",
}

#: What a limit stands at on the side where a variable has none.
NO_LIMIT = 1e7

#: The status of a MINOS that found fewer errors than it was asked for, whichever way.
NOT_ALL = 7


class Driver:
    """One minimisation, or several of the same function.

    Every driver shares one program unless :attr:`make` says otherwise, so a fit is what
    anything reading :attr:`shared` afterwards finds.
    """

    #: The program of the last fit, and what makes a new one for so many variables.
    shared: Program | None = None
    make: Callable[[int], Program] = staticmethod(lambda room: Program(room=room))

    def __init__(self, method: str = "migrad") -> None:
        self.method = method.lower()
        self.level, self.strategy = 0, 1
        self.max_calls, self.tolerance = 0, 0.01
        self.error_def, self.precision = 1.0, -1.0
        #: Whether an error matrix of HESSE's own is wanted after the minimisation.
        self.valid_errors = False
        self.program: Program | None = None
        self.size = 0
        self.status = -1
        self.values: list[float] = []
        self.errors: list[float] = []
        #: Over every variable, with nothing in a fixed one's row and column.
        self.covariance: list[list[float]] = []
        self._used = False

    # -- the function and its variables ------------------------------------------------

    def set_function(
        self,
        function: Callable[[Any], float],
        size: int,
        gradient: Callable[[Any, list[float]], None] | None = None,
    ) -> None:
        """The function of ``size`` values to minimise; a gradient writes into its second."""
        self.size = size
        program = Driver.shared
        if program is None or program.npar + len(program.fixed) != size:
            program = Driver.shared = Driver.make(size)
            self._used = False
        else:
            self._used = True
        self.program = program
        self._quietly(program)

        def fcn(npar: int, into: list[float], values: list[float], flag: int) -> float:
            found = float(function(values))
            if flag == 2 and gradient is not None:
                gradient(values, into)
            return found

        program.fcn = fcn
        if gradient is None:
            program.execute("SET NOGrad")
        else:
            program.execute("SET GRAD", [1])

    def _quietly(self, program: Program) -> None:
        """The print level, which is one less than the driver's, and no warnings at none."""
        program.execute("SET PRINT", [self.level - 1])
        if self.level <= 0:
            program.execute("SET NOW")

    def _ready(self) -> Program:
        if self.program is None:
            raise ValueError("there is no function to minimise yet: set_function comes first")
        return self.program

    def set_variable(self, at: int, name: str, value: float, step: float,
                     limits: tuple[float | None, float | None] | None = None,
                     fixed: bool = False) -> bool:  # fmt: skip
        """A variable by its number; a limit on one side alone has the other far away."""
        program = self._ready()
        if self._used:
            program.clear()
            DRAWS.seed = 12345
            self._used = False
        if fixed:
            step = 0.1 * abs(value) if value else 0.1
            return not (program.define(at, name, value, step) or program.execute("FIX", [at + 1]))
        low, high = limits or (0.0, 0.0)
        if low is None:
            low = (high or 0.0) - NO_LIMIT
        if high is None:
            high = low + NO_LIMIT
        return not program.define(at, name, value, step, low, high)

    # -- minimising ----------------------------------------------------------------------

    def _settings(self, program: Program, strategy: bool) -> None:
        program.execute("SET Err", [self.error_def])
        self._quietly(program)
        if self.precision > 0:
            program.execute("SET EPS", [self.precision])
        if strategy and 0 <= self.strategy <= 2:
            program.execute("SET STR", [self.strategy])

    def _numbers(self) -> list[float]:
        """What follows the method's command."""
        if self.method == "scan":
            return []
        if self.method == "seek" and self.tolerance < 1:
            return [self.max_calls]
        return [self.max_calls, self.tolerance]

    def minimise(self) -> bool:
        """Run the method; with its minimum, whether it worked."""
        program = self._ready()
        if not program.npar:
            self._read()
            program.amin = program.evaluate()
            return True
        self._settings(program, strategy=True)
        self.status = program.execute(METHODS[self.method], self._numbers())
        self._used = True
        worked = self.status == 0
        wanted = self.valid_errors or (self.strategy >= 1 and self.matrix_status < 3)
        if worked and wanted:
            program.execute("HESSE", [self.max_calls])
            if self.matrix_status < 2:
                self.status += 100 * (self.matrix_status + 1)
        self._read()
        if worked:
            self._read_matrix()
        return worked

    def hesse(self) -> bool:
        """The error matrix from second derivatives where the variables now are."""
        program = self._ready()
        self._settings(program, strategy=False)
        program.execute("HESSE", [self.max_calls])
        self._read()
        self._read_matrix()
        return True

    def _read(self) -> None:
        program = self._ready()
        found = [program.value(at) for at in range(self.size)]
        self.values, self.errors = [v for v, _ in found], [e for _, e in found]

    def _read_matrix(self) -> None:
        program = self._ready()
        self.covariance = [[0.0] * self.size for _ in range(self.size)]
        if len(program.v) != program.npar:  # a method that makes no matrix, and none wanted
            return
        matrix = error_matrix(program, program.npar, program.level)
        for i, row in zip(program.free, matrix, strict=True):
            for j, value in zip(program.free, row, strict=True):
                self.covariance[i][j] = value

    # -- what was found ------------------------------------------------------------------

    @property
    def matrix_status(self) -> int:
        """How good the error matrix is, 0 for none to 3 for an accurate one."""
        program = self._ready()
        return 0 if program.amin == UNDEFINED else program.covariance

    @property
    def minimum(self) -> float:
        """The function at the minimum."""
        amin = self._ready().amin
        return 0.0 if amin == UNDEFINED else amin

    @property
    def edm(self) -> float:
        """How far above the minimum the function may still be."""
        program = self._ready()
        unknown = program.amin == UNDEFINED or program.edm == BIG_EDM
        return program.up if unknown else program.edm

    @property
    def calls(self) -> int:
        """How many times the function has been called."""
        return self._ready().calls

    def minos(self, at: int) -> tuple[bool, float, float]:
        """One variable's errors downwards and upwards, and whether MINOS came to an end.

        An error it did not find is 0 and is told by the status alone, as ROOT has it.
        """
        program = self._ready()
        if at not in program.free:
            return True, 0.0, 0.0
        self._settings(program, strategy=True)
        ended = program.execute("MINOS", [self.max_calls, at + 1])
        worked = ended == 0
        if program.status == "SUCCESSFUL":
            self._read()
        elif worked:
            ended = NOT_ALL
        self.status += 10 * ended
        above, below, _, _ = program.minos_errors(at)
        return worked, below, above

    def contour(self, first: int, second: int, count: int) -> list[list[float]]:
        """Points round the minimum in the plane of two variables, as many as were found."""
        program = self._ready()
        self._settings(program, strategy=False)
        program.contour_of(first, second, count)
        return program.contour

    def scan(self, at: int, count: int, low: float = 0, high: float = 0
             ) -> tuple[list[float], list[float]]:  # fmt: skip
        """The function at so many values of one variable, two errors either way if not said."""
        program = self._ready()
        if low >= high:
            value, error = program.value(at)
            low, high = value - 2 * error, value + 2 * error
        self._quietly(program)
        program.execute("SCAN", [at + 1, count, *([low, high] if high > low else [])])
        return program.curve or ([], [])

    def print_results(self) -> None:
        """Minuit's own table of the minimum, with the MINOS errors for a high print level."""
        results(self._ready(), 4 if self.level > 2 else 3)
