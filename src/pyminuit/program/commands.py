"""The commands, ``MNEXCM``: what drives everything else."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ..errors import refusal
from .derivatives import errors, second
from .migrad import migrad
from .minos import contour, ensure_matrix, minos
from .parameters import define, fix, release
from .printing import correlations, results
from .random import DRAWS
from .scan import scan
from .settings import set_or_show
from .simplex import seek, simplex
from .state import BIG_EDM, UNDEFINED, State

__all__ = ["Program"]

#: The commands, in the order a word is looked for among them, by its first three letters.
NAMES = (
    "MINImize  ", "SEEk      ", "SIMplex   ", "MIGrad    ", "MINOs     ", "SET xxx   ",
    "SHOw xxx  ", "TOP of pag", "FIX       ", "REStore   ", "RELease   ", "SCAn      ",
    "CONtour   ", "HESse     ", "SAVe      ", "IMProve   ", "CALl fcn  ", "STAndard  ",
    "END       ", "EXIt      ", "RETurn    ", "CLEar     ", "HELP      ", "MNContour ",
    "STOp      ", "JUMp      ",
)  # fmt: skip

#: The commands that leave where the last minimum came from as it is.
SILENT = ("SET", "SHO", "TOP", "HEL")

#: The most numbers shown on the line that repeats a command.
SHOWN = 4


class Program(State):
    """Minuit itself: define parameters, then give it commands.

    A command answers 0, or - as the original's error flag - 3 for one that could not be
    understood, 4 for one that did not succeed, and 10 to 12 for one that ends the work.
    """

    def __init__(self, fcn: Callable[[int, list[float], list[float], int], float] | None = None,
                 room: int = 25, say: Callable[[str], None] = print) -> None:  # fmt: skip
        super().__init__(room, say)
        self.fcn = fcn
        #: How many commands there have been.
        self.commands = 0
        #: The points of the last contour.
        self.contour: list[list[float]] = []
        self.draws = DRAWS

    def define(self, outer: int, name: str, value: float, step: float, low: float = 0,
               high: float = 0) -> int:  # fmt: skip
        """Define a parameter, numbered from nothing; 1 where the definition is refused."""
        return define(self, outer, name, value, step, (low, high))

    def value(self, outer: int) -> tuple[float, float]:
        """A parameter's value and its error, which a fixed one has none of."""
        at = self.inside(outer)
        return self.u[outer], self.werr[at] if at >= 0 else 0.0

    def minos_errors(self, outer: int) -> tuple[float, float, float, float]:
        """``MNERRS``: the errors upwards and downwards, the parabolic, the global correlation."""
        at = self.inside(outer)
        if at < 0:
            return 0.0, 0.0, 0.0, 0.0
        above, below = (0.0 if e == UNDEFINED else e for e in (self.erp[at], self.ern[at]))
        square = self.v[at][at] if at < len(self.v) else 0.0
        parabolic = abs(self.slope(at) * abs(self.up * square) ** 0.5)
        return above, below, parabolic, self.globcc[at] if self.covariance >= 2 else 0.0

    def contour_of(self, first: int, second: int, count: int) -> list[list[float]] | None:
        """``MNCONT`` itself: points round the minimum in the plane of two parameters, which
        :attr:`contour` keeps, or ``None`` for a request in error."""
        found = contour(self, (first, second), count)
        self.contour = found or []
        return found

    def execute(self, command: str, numbers: Sequence[float] = ()) -> int:
        """Run a command with its numbers."""
        word = command.upper()
        self._begun(word, numbers)
        if word[:3] == "   ":
            self.say(" BLANK COMMAND IGNORED.")
            return 1
        name = _named(word)
        if not name:
            self.say(f"UNKNOWN COMMAND IGNORED:{command}")
            return 3
        if word[:3] not in SILENT:
            self.where, self.calls_before = name, self.calls
        handler = HANDLERS.get(name[:4].upper())
        if handler is None:
            raise refusal(f"Minuit's command {name.strip()} is not available here.")
        return handler(self, word, [float(n) for n in numbers])

    def _begun(self, word: str, numbers: Sequence[float]) -> None:
        """What every command starts with: its numbers, its limits and a line that repeats it."""
        self.words = [float(n) for n in numbers][: self.room]
        self.words += [0.0] * (self.room - len(self.words))
        self.commands += 1
        if (word[:7] != "SET PRI" or self.words[0] >= 0) and self.level >= 0:
            self._repeat(word, numbers)
        self.max_calls = int(self.words[0])
        if self.max_calls <= 0:
            self.max_calls = self.npar * 100 + 200 + self.npar * self.npar * 5
        self.epsi = self.words[1] if self.words[1] > 0 else self.up * 0.1
        self.lower_found, self.heading, self.exhausted = False, True, False

    def _repeat(self, word: str, numbers: Sequence[float]) -> None:
        self.say(" **********")
        self.say(f" **{self.commands:5d} **{word}" + "".join(f"{n:12.4g}" for n in numbers[:SHOWN]))
        if len(numbers) > SHOWN:
            self.say(" ***********")
            for number in numbers[SHOWN : self.room]:
                self.say(f"{number:12.4g}")
        self.say(" **********")
        if len(numbers) > self.room:
            self.say("  ERROR: ABOVE CALL TO MNEXCM TRIED TO PASS MORE THAN "
                     f"{self.room} PARAMETERS.")  # fmt: skip

    def command(self, line: str) -> int:
        """``MNCOMD``: a command as a line of text, its numbers after it."""
        words, numbers = _split(line.upper())
        if not words and not numbers:
            self.say(" BLANK COMMAND IGNORED.")
            return 1
        return self.execute("".join(f"{word} " for word in words), numbers)


def _named(word: str) -> str:
    """The command a word is short for, by its first letters; MINOS takes four."""
    if word[:4] == "MINO":
        return "MINOs     "
    return next((name for name in NAMES if name[:3].upper() == word[:3]), "")


def _split(line: str) -> tuple[list[str], list[float]]:
    """The words before a line's first number, and the numbers; nothing between commas is 0."""
    pieces = line.replace(",", " , ").split()
    fields = []
    for at, piece in enumerate(pieces):
        if piece != ",":
            fields.append(piece)
        elif at == 0 or pieces[at - 1] == ",":
            fields.append("0")
    start = next((i for i, f in enumerate(fields) if f[0] in "0123456789-.+"), len(fields))
    return fields[:start], [_number(field) for field in fields[start:]]


def _number(field: str) -> float:
    """As much of a field as is a number, as C reads it."""
    for end in range(len(field), 0, -1):
        try:
            return float(field[:end])
        except ValueError:
            continue
    return 0.0


def _failed(m: Program) -> int:
    return 0 if m.converged >= 1 else 4


def _migrad(m: Program, word: str, numbers: list[float]) -> int:
    m.apsi = m.epsi
    migrad(m)
    errors(m)
    return _failed(m)


def _minimise(m: Program, word: str, numbers: list[float]) -> int:
    """MIGRAD, and where it fails SIMPLEX and MIGRAD again."""
    began = m.calls
    if not _migrad(m, word, numbers) or m.exhausted:
        return _failed(m)
    m.max_calls += began - m.calls
    began = m.calls
    simplex(m)
    if m.exhausted:
        return 4
    m.max_calls += began - m.calls
    migrad(m)
    errors(m)
    return _failed(m)


def _simplex(m: Program, word: str, numbers: list[float]) -> int:
    simplex(m)
    return _failed(m)


def _seek(m: Program, word: str, numbers: list[float]) -> int:
    seek(m, int(m.words[0]), m.words[1], m.draws)
    return 0


def _minos(m: Program, word: str, numbers: list[float]) -> int:
    """MINOS, gone back to a minimisation for each lower minimum it comes upon."""
    most = m.calls + (m.npar + 1) * 2 * m.max_calls
    m.epsi = m.up * 0.1
    while True:
        m.where = "MINOs     "
        ensure_matrix(m)
        minos(m, [int(n) for n in m.words[1:7]] if int(m.words[1]) else [])
        if not m.lower_found:
            return 0
        m.reset(0)
        migrad(m)
        errors(m)
        if m.calls >= most:
            m.say(" TOO MANY FUNCTION CALLS. MINOS GIVES UP")
            return 4


def _settings(m: Program, word: str, numbers: list[float]) -> int:
    if word[:7] == "SET RAN":
        m.draws.seed = int(m.words[0])
        if m.level > 0:
            m.say(f" MINUIT RANDOM NUMBER SEED SET TO {m.draws.seed}")
    elif not set_or_show(m, word):
        raise refusal(f"Minuit's command {word} is not available here.")
    return 0


def _why_not(m: Program, outer: int, fixing: bool) -> str:
    if not m.known(outer):
        return " IS UNDEFINED."
    if m.kind[outer] == 0:
        return " IS CONSTANT.  "
    if fixing != (outer in m.free):
        return " ALREADY FIXED." if fixing else " ALREADY VARIABLE."
    return ""


def _fixing(m: Program, word: str, numbers: list[float]) -> int:
    """FIX and RELEASE: parameters by their numbers from one."""
    fixing, done = word[:3] == "FIX", False
    if not numbers:
        m.say(f"{word}:  NO PARAMETERS REQUESTED ")
        return 0
    for number in (int(number) for number in numbers):
        why = _why_not(m, number - 1, fixing)
        if why:
            if m.level >= 0:
                m.say(f" PARAMETER {number:4d} {why} IGNORED.")
            continue
        done = True
        if fixing:
            fix(m, m.inside(number - 1))
        else:
            release(m, number - 1)
    if done:
        m.reset(0)
        if not fixing:
            _forget(m)
    errors(m)
    if m.level > 1:
        results(m, 5)
    return 0


def _forget(m: Program) -> None:
    """A parameter released: neither the minimum nor its matrix is one any longer."""
    m.doubt()
    m.edm, m.converged = BIG_EDM, 0


def _restore(m: Program, word: str, numbers: list[float]) -> int:
    """Release every fixed parameter, the last first, or only the last one."""
    which = int(m.words[0])
    if which not in (0, 1):
        m.say(f" IGNORED.  UNKNOWN ARGUMENT:{which:4d}")
        return 3
    any_fixed = bool(m.fixed)
    for _ in range(max(len(m.fixed), 1) if which == 0 else 1):
        release(m)
    if any_fixed:
        m.reset(0)
        _forget(m)
    return 0


def _scan(m: Program, word: str, numbers: list[float]) -> int:
    number = int(m.words[0])
    if number > 0 and number - 1 not in m.free:
        m.say(f" PARAMETER {number:4d} NOT VARIABLE.")
        return 3
    scan(m)
    return 0


def _hesse(m: Program, word: str, numbers: list[float]) -> int:
    second(m)
    errors(m)
    if m.level >= 0:
        results(m, 2)
    if m.level >= 1:
        correlations(m, True)
    return 0


def _call(m: Program, word: str, numbers: list[float]) -> int:
    """The function called with a flag of the user's own choosing."""
    flag = int(m.words[0])
    value = m.evaluate(flag)
    if m.amin == UNDEFINED or value < m.amin:
        m.amin = value
        if m.level >= 0 and flag <= 5:
            results(m, 5)
    if flag == 3:
        m.concluded = value
    if flag > 5:
        m.reset(1)
    return 0


def _end(m: Program, word: str, numbers: list[float]) -> int:
    """The work ends, the function having been told so once where it is lowest."""
    if m.concluded != m.amin and not int(m.words[0]):
        if m.level >= 0:
            m.say(" CALL TO USER FUNCTION WITH IFLAG = 3")
        m.evaluate(3)
    return {"END": 10, "RET": 12}.get(word[:3], 11)


def _clear(m: Program, word: str, numbers: list[float]) -> int:
    m.clear()
    if m.level >= 1:
        m.say(" MINUIT MEMORY CLEARED. NO PARAMETERS NOW DEFINED.")
    return 0


def _contour(m: Program, word: str, numbers: list[float]) -> int:
    m.epsi = m.up * 0.05
    pair = (int(m.words[0]), int(m.words[1]))
    if pair[0] == 0 and m.npar == 2:
        pair = (m.free[0] + 1, m.free[1] + 1)
    count = min(int(m.words[2]) if m.words[2] >= 1 else 20, 101)
    found = m.contour_of(pair[0] - 1, pair[1] - 1, count)
    if found is None:
        return 3
    return 4 if len(found) < count else 0


def _jump(m: Program, word: str, numbers: list[float]) -> int:
    """Somewhere else at random, so many errors away at most."""
    step = m.words[0] if m.words[0] > 0 else 2.0
    for at in range(m.npar):
        m.x[at] += (m.draws() * 2 - 1) * step * m.werr[at]
    m.leave(m.x)
    m.amin = UNDEFINED
    m.first_call()
    m.reset(0)
    return 0


def _nothing(m: Program, word: str, numbers: list[float]) -> int:
    return 0


HANDLERS: dict[str, Callable[[Program, str, list[float]], int]] = {
    "MINI": _minimise,
    "SEEK": _seek,
    "SIMP": _simplex,
    "MIGR": _migrad,
    "MINO": _minos,
    "SET ": _settings,
    "SHOW": _settings,
    "FIX ": _fixing,
    "REST": _restore,
    "RELE": _fixing,
    "SCAN": _scan,
    "HESS": _hesse,
    "CALL": _call,
    "STAN": _nothing,
    "END ": _end,
    "EXIT": _end,
    "RETU": _end,
    "CLEA": _clear,
    "MNCO": _contour,
    "STOP": _end,
    "JUMP": _jump,
}
