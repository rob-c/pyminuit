"""Functions and commands for Minuit, and ROOT's own answers to them.

Run by a PyROOT, this prints what ``tests/data/minuit.txt`` holds::

    python tests/minuit_battery.py > tests/data/minuit.txt
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def added(values: Iterable[float]) -> float:
    """What ``sum`` makes of floats from Python 3.12, which keeps what each addition loses.

    ROOT's answers were had with a later Python than this package's oldest, and a last digit
    of the function is a last digit of every step.
    """
    total = lost = 0.0
    for value in values:
        sums = total + value
        bigger, smaller = (total, value) if abs(total) >= abs(value) else (value, total)
        lost += (bigger - sums) + smaller
        total = sums
    return total + lost


#: What was counted, for the last function.
COUNTS = (103, 71, 50, 41, 29, 21, 20, 11, 13, 9)


def bounded(v):
    return (v[0] - 1) ** 2 + 3 * (v[1] - v[0] ** 2) ** 2 + math.cosh(v[2] - 0.3) + 0.2 * v[0] * v[2]


def two_minima(v):
    return (v[0] ** 2 - 1) ** 2 + 0.3 * v[0] + (v[1] - v[0]) ** 2


def decay(v):
    total = 0.0
    for at, count in enumerate(COUNTS):
        mean = v[0] * math.exp(-at * v[1]) + v[2]
        total += 2 * (mean - count * math.log(max(1e-9, mean)))
    return total


#: Each function, and its parameters as Minuit defines them.
PROBLEMS = {
    "bounded": (bounded, [("a", 0.5, 0.1, 0, 2), ("b", 0.5, 0.1, -1, 0.8), ("c", 1, 0.1, 0, 0)]),
    "two minima": (two_minima, [("p", 1.1, 0.1, 0, 0), ("q", 1, 0.1, -5, 5)]),
    "decay": (decay, [("n", 80, 5, 0, 0), ("k", 0.2, 0.05, 0, 0), ("bg", 3, 1, 0, 50)]),
}

RUNS = [
    [("MIGRAD", [500, 1.0]), ("MINOS", [500]), ("HESSE", []), ("SHOW COV", []), ("MIGRAD", [])],
    [("SET PRINT", [2]), ("MINIMIZE", []), ("MINOS", []), ("MNCONTOUR", [1, 2, 6])],
    [("SET PRINT", [3]), ("SET STRATEGY", [2]), ("MIGRAD", []), ("SHOW EIG", [])],
    [("SIMPLEX", []), ("MIGRAD", []), ("SCAN", [1]), ("SCAN", []), ("SEEK", [20]),
     ("SHOW PAR", []), ("SHOW LIM", [])],
    [("SET STR", [0]), ("MIGRAD", []), ("FIX", [1]), ("MIGRAD", []), ("RELEASE", [1]),
     ("FIX", [2, 1]), ("RESTORE", []), ("MIGRAD", []), ("SET LIM", [1, -3, 3]), ("MIGRAD", []),
     ("SET LIM", []), ("MIGRAD", []), ("SET ERR", [4]), ("MINOS", [500, 1])],
    [("SET PAR", [2, 0.4]), ("SET ERR", [2]), ("MIGRAD", [12]), ("MIGRAD", []),
     ("MNCONTOUR", [1, 2, 5]), ("JUMP", []), ("SHOW FCN", []), ("SHOW STR", []),
     ("SHOW PRI", []), ("SHOW ERR", []), ("SHOW EPS", []), ("SHOW GRA", []), ("SHOW MIN", []),
     ("SHOW WAR", []), ("NONSENSE", []),
     ("FIX", [9]), ("FIX", []), ("CLEAR", [])],
]  # fmt: skip


def bowl(v, gradient=None):
    """A quadratic whose minimum is at one, two, three and so on."""
    if gradient is not None:
        for at, value in enumerate(v):
            gradient[at] = 2 * (at + 1) * (value - at - 1) + (v[0] - 1 if at == 1 else 0)
        gradient[0] += v[1] - 2 if len(v) > 1 else 0
    total = added((at + 1) * (value - at - 1) ** 2 for at, value in enumerate(v))
    return total + ((v[0] - 1) * (v[1] - 2) if len(v) > 1 else 0)


def bent_bowl(v, gradient=None):
    """The bowl with sides that steepen, which no one step finds the bottom of."""
    return bowl(v) + 0.001 * added(value**4 for value in v)


def wrong_gradient(v, gradient=None):
    """The same, but for the gradient: one derivative is wrong, and the third is not given."""
    if gradient is not None:
        gradient[0], gradient[1] = 2 * (v[0] - 1) + v[1] - 2, 17.0
    return bowl(v)


def flat(v, gradient=None):
    return 5.0


def hill(v, gradient=None):
    """Nothing but a top at nothing, between slopes that rise again further out."""
    return -(v[0] ** 2) + 0.1 * v[0] ** 4 + (v[1] - v[0]) ** 2


def steps(v, gradient=None):
    """A function nothing with derivatives finds its way down."""
    return abs(math.floor(v[0] * 4)) + 0.01 * v[0] ** 2 + abs(v[1]) ** 0.5 + 1


def saddle(v, gradient=None):
    """Unbounded below, along one diagonal."""
    return v[0] * v[1]


def shallow(v, gradient=None):
    """A minimum that is nowhere ``up`` above its floor on one side."""
    return 3 - 2.5 * math.exp(-((v[0] - 1) ** 2)) + (v[1] - v[0]) ** 2


def high(v, gradient=None):
    """The bowl so far up that its last steps are lost in the rounding."""
    return bent_bowl(v) + 1e10


def two_floors(v, gradient=None):
    """Two minima with little between them, the one on the left the lower."""
    return 2 * (v[0] ** 2 - 1) ** 2 + 0.4 * v[0] + (v[1] - v[0]) ** 2


def slope_to_nothing(v, gradient=None):
    """Something that rises to the right and falls for ever to the left."""
    return math.atan(v[0]) + (v[1] - v[0]) ** 2


def rough(v, gradient=None):
    """A bowl with a ripple on it that a simplex is caught in."""
    return bowl(v) + 2 * math.sin(40 * v[0]) * math.sin(31 * v[1])


def flat_step(v, gradient=None):
    """Level on either side of a step."""
    return 1.0 if v[0] > 0.02 else 0.5


def many(count):
    return [(f"p{at}", at + 0.5, 0.1, 0, 0) for at in range(count)]


TWO = [("x", 0, 0.1, 0, 0), ("y", 0, 0.1, 0, 0)]
THREE = [*TWO, ("z", 0, 0.1, 0, 0)]

#: Each a name, a function, the parameters there is room for, and what is done in turn: a
#: parameter defined, a command with its numbers, or a command as a line of text.
CASES = [
    ("definitions", bowl, 4, [
        (0, "x", 0, 0.1, 0, 0), (1, "y", 0, 0.1, 5, -5), (2, "z", 0, 0.1, 1, 1),
        (2, "z", 0, 0.1, -1e8, 1e8), (2, "z", 9, 0.1, 0, 5), (2, "z", 5, 0.1, 0, 5),
        (99, "far", 0, 0.1, 0, 0), ("FIX", [1]), (0, "x", 0.5, 0.2, 0, 0), ("SHOW PAR", []),
        (1, "y", 0, 0, 0, 0), ("SHOW LIM", []), ("MIGRAD", []), (1, "y", 1, 0.3, 0, 0),
        ("SET PRI", [-1]), (1, "y", 1, 0.3, 0, 0), ("SET PRI", [0]), ("MIGRAD", []),
        ("FIX", [1]), (0, "x", 4, 0, 0, 0), ("SHOW LIM", []),
    ]),
    ("limits", bowl, 3, [
        *((at, *each) for at, each in enumerate(THREE)),
        ("MIGRAD", []), ("SET LIM", [1, 3, -3]), ("MIGRAD", []), ("SET LIM", [1, 0, 0]),
        ("SET LIM", [1, 0, 0]), ("SET LIM", [9, 1, 2]), ("FIX", [2]), ("SET LIM", [2, -5, 5]),
        ("SHOW LIM", []), ("SET LIM", [0, -8, 8]), ("SHOW LIM", []), ("MIGRAD", []),
        ("SET LIM", [2, 0, 0]), ("SET LIM", [0, 0, 0]), ("SET PRI", [0]), ("SET LIM", [1, -4, 4]),
        ("SET LIM", [1, 0, 0]), ("SET LIM", [3, -3, 2]), ("SET LIM", [0, 0, 0]),
        ("SET LIM", [0, 0, 0]), ("RESTORE", [1]), ("MIGRAD", []), ("SET LIM", [-1, 0, 1]),
        ("SET LIM", [3, -3, 2]), ("MIGRAD", []), ("MINOS", [500, 3]),
    ]),
    ("settings", bowl, 3, [
        *((at, *each) for at, each in enumerate(THREE)),
        ("SET PAR", [9, 1]), ("SHOW COV", []), ("SHOW EIG", []), ("SHOW COR", []),
        ("MIGRAD", []), ("SHOW COR", []), ("SHOW EIG", []), ("SHOW MIN", []), ("MINOS", []),
        ("SHOW MIN", []), ("SET ERR", [1]), ("SET ERR", [0]), ("SET ERR", [4]), ("SET ERR", [-1]),
        ("SET NOG", []), ("SHOW GRA", []), ("SET NOW", []), ("SET PAR", [1, 0]),
        ("SET LIM", [1, 0, 5]), ("SHOW WAR", []), ("SET WAR", []), ("SHOW WAR", []),
        ("SET EPS", [0.5]), ("SET EPS", [1e-12]), ("SET STR", [7]), ("SET RAN", [99]),
        ("SET FCN", []), ("SET PRI", [0]), ("SET STR", [1]), ("SET RAN", [98]), ("SHOW PRI", []),
        ("SHOW XYZ", []), ("SET XYZ", []), ("", []),
    ]),
    ("commands", bowl, 3, [
        *((at, *each) for at, each in enumerate(THREE)),
        ("FIX", [1]), ("FIX", [1]), ("RELEASE", [1]), ("RELEASE", [1]), ("RESTORE", [5]),
        ("RESTORE", []), ("SCAN", [9]), ("SCAN", [1, 5, -2, 3]), ("SCAN", [2, 5, 3, -2]),
        ("SET LIM", [1, -3, 3]), ("SCAN", [1, 4, -9, 2]), ("SCAN", [1, 4, 5, 6]),
        ("CALL", [3]), ("END", []), ("CALL", [6]), ("CALL", [2]), ("END", [1]), ("EXIT", []),
        ("RETURN", []), ("STOP", []), ("STANDARD", []), ("MNCONT", [1, 1]), ("MNCONT", [1, 2, 3]),
        ("MNCONT", [1, 2, 4]), ("SET PRI", [0]), ("RETURN", []), ("MIGRAD", []), ("FIX", [3]),
        ("MNCONT", [0, 0, 5]), ("FIX", [7]), ("SEEK", []), ("SET PRI", [-1]), ("CALL", [4]),
        ("END", []), ("FIX", [1]), ("FIX", [1]), ("SCAN", [2]), ("SIMPLEX", []), ("HESSE", []),
        ("MINOS", []), ("CLEAR", []),
    ]),
    ("text", bowl, 3, [
        *((at, *each) for at, each in enumerate(THREE)),
        "migrad 500 .1", "set print 0", "SET PRINT 1", "FIX 1,2", "release 1 , 2", "set lim 1 -2,5",
        "", "minos 500,,3", "show par", "set par 1 2e0x", "hesse",
    ]),
    ("gradient", bowl, 3, [
        *((at, *each) for at, each in enumerate(THREE)),
        ("SET GRA", []), ("SHOW GRA", []), ("SET LIM", [1, -4, 4]), ("MIGRAD", []),
        ("SET NOG", []), ("SET GRA", [1]), ("MIGRAD", []),
    ]),
    ("wrong gradient", wrong_gradient, 3, [
        *((at, *each) for at, each in enumerate(THREE)), ("SET GRA", []), ("MIGRAD", []),
    ]),
    ("flat", flat, 2, [
        *((at, *each) for at, each in enumerate(TWO)),
        ("SIMPLEX", []), ("SET PRI", [-1]), ("SIMPLEX", []), ("SET PRI", [1]), ("HESSE", []),
        ("SET LIM", [1, -2, 2]), ("HESSE", []), ("MIGRAD", []), ("MINOS", []),
    ]),
    ("hill", hill, 2, [
        (0, "x", 0.01, 0.1, 0, 0), (1, "y", 0.2, 0.1, 0, 0), ("HESSE", []), ("MIGRAD", []),
        ("SHOW EIG", []), ("MINOS", []), ("SET PAR", [1, 0]), ("SET PAR", [2, 0]),
        ("SET STR", [2]), ("MINIMIZE", []), ("SET PRI", [2]), ("SIMPLEX", []),
    ]),
    ("steps", steps, 2, [
        (0, "x", 3, 0.5, 0, 0), (1, "y", 2, 0.5, 0, 0), ("SET STR", [0]), ("MINIMIZE", []),
        ("MINIMIZE", [30]), ("SIMPLEX", [10]), ("SET PRI", [3]), ("SIMPLEX", []),
    ]),
    ("saddle", saddle, 2, [
        (0, "x", 1, 0.5, -3, 3), (1, "y", 1.2, 0.5, -2, 4), ("HESSE", []), ("MIGRAD", []),
        ("MINOS", []), ("SET PRI", [2]), ("MINOS", []), ("MNCONT", [1, 2, 8]),
    ]),
    ("shallow", shallow, 2, [
        (0, "x", 1.5, 0.1, 0, 0), (1, "y", 1, 0.1, 0, 0), ("MIGRAD", []), ("MINOS", []),
        ("MINOS", [3]), ("SET ERR", [3]), ("MINOS", []), ("MNCONT", [1, 2, 8]),
        ("SET LIM", [1, 0.5, 2]), ("SET ERR", [1]), ("MIGRAD", []), ("SET PRI", [2]),
        ("MINOS", []), ("MNCONT", [1, 2, 8]), ("MINOS", [500, 1, 7]),
    ]),
    ("fixed", bowl, 2, [
        *((at, *each) for at, each in enumerate(TWO)),
        ("MIGRAD", []), ("FIX", [1, 2]), ("SHOW COV", []), ("MIGRAD", []), ("MINOS", []),
        ("SIMPLEX", []), ("SHOW PAR", []),
    ]),
    ("crowded", bowl, 25, [
        *((at, *each) for at, each in enumerate(many(26))), ("SHOW FCN", []),
        ("MIGRAD", [500, 0.1, 3, 4, 5, 6]), ("FIX", [*range(1, 29)]), (3, "c", 1, 0, 0, 0),
        ("FIX", [4]), ("SEEK", [5]), ("RELEASE", [1, 2]), ("SET PRI", [2]), ("SEEK", [8, 1]),
        ("SET PRI", [0]), ("SEEK", [8, 1]), ("SET LIM", [1, -5, 5]), ("SEEK", [8, 900]),
        ("SET LIM", [0, 0, 0]),
    ]),
    ("no room", flat, 25, [*((at, *each) for at, each in enumerate(many(28)))]),
    ("four", bent_bowl, 4, [
        *((at, *each) for at, each in enumerate(many(4))), ("MNCONT", [1, 3, 6]),
        ("SET PRI", [0]), ("MNCONT", [2, 3, 6]), ("SET PRI", [-1]), ("MNCONT", [2, 4, 6]),
        ("SET PRI", [3]), ("SIMPLEX", []), ("SET LIM", [0, -9, 9]), ("SIMPLEX", []),
        ("MIGRAD", []), ("SIMPLEX", [40]), ("SEEK", [30, 1]), ("SET PRI", [0]),
        ("SIMPLEX", [0, 1e-5]), ("SET LIM", [0, 0, 0]), ("SHOW PAR", []),
    ]),
    ("quiet", flat, 2, [
        ("SHOW PAR", []), *((at, *each) for at, each in enumerate(TWO)), ("SET PRI", [-1]),
        ("HESSE", []), ("SET LIM", [1, 0, 5]), ("SET NOW", []), *[("SET PAR", [1, 0])] * 12,
        ("SET WAR", []), ("FIX", [1]), ("SET LIM", [0, 1, 2]), ("MINOS", [100, 1]),
        ("RELEASE", [1]), ("SEEK", [3]),
    ]),
    ("high", high, 3, [
        *((at, *each) for at, each in enumerate(THREE)), ("MIGRAD", []), ("MIGRAD", [500, 1e-9]),
        ("SET STR", [0]), ("MIGRAD", [500, 1e-9]), ("SET PRI", [-1]), ("SET STR", [0]),
        ("MIGRAD", [500, 1e-9]), ("SHOW PAR", []),
    ]),
    ("two floors", two_floors, 2, [
        (0, "x", 1.1, 0.1, 0, 0), (1, "y", 1, 0.1, 0, 0), ("MIGRAD", []), ("MINOS", []),
        (0, "x", 1.1, 0.1, 0, 0), (1, "y", 1, 0.1, 0, 0), ("SET ERR", [3]), ("MIGRAD", []),
        ("MINOS", []), (0, "x", 1.1, 0.1, 0, 0), ("SET PRI", [-1]), ("MIGRAD", []),
        ("MINOS", [20]), ("SHOW PAR", []), (0, "x", 1.1, 0.1, 0, 0), ("SET PRI", [0]),
        ("SET ERR", [1.5]), ("MINIMIZE", []), ("MINOS", []), ("MINOS", [200, 2]),
    ]),
    ("slope to nothing", slope_to_nothing, 2, [
        (0, "x", 1, 0.1, 0, 0), (1, "y", 1, 0.1, 0, 0), ("HESSE", []), ("MIGRAD", [20]),
        ("SET STR", [2]), ("MIGRAD", [25]), ("MINOS", [20]), ("SET PRI", [-1]),
        ("MIGRAD", [20]),
    ]),
    ("simplex", bent_bowl, 3, [
        ("SET PRI", [3]), *((at, *each) for at, each in enumerate(THREE)), ("SIMPLEX", []),
        ("SET PRI", [2]), (0, "x", 90, 0.1, 0, 0), ("SIMPLEX", [500, 1e-6]), ("FIX", [1]),
        (0, "x", 90, 0.1, 0, 0), ("SEEK", [20]), ("SET PRI", [0]), (1, "y", -50, 1, 0, 0),
        ("SIMPLEX", []), ("SET PRI", [1]), ("CALL", [7]), ("SET PRI", [-1]), ("CALL", [2]),
        ("SIMPLEX", [500, 1e-6]), ("SHOW PAR", []),
    ]),
    ("rough", rough, 2, [
        *((at, *each) for at, each in enumerate(TWO)), ("SIMPLEX", []), ("SIMPLEX", [500, 1e-7]),
        ("SET PAR", [1, 5]), ("SIMPLEX", [300, 1e-9]), ("MIGRAD", []), ("MINOS", []),
        ("MNCONT", [1, 2, 8]), ("SET STR", [0]), ("SET PAR", [1, -2]), ("MIGRAD", []),
        ("MINOS", []), ("SET STR", [2]), ("MINOS", []), ("MINIMIZE", [60]), ("MINIMIZE", [40]),
    ]),
    ("flat step", flat_step, 2, [
        *((at, *each) for at, each in enumerate(TWO)), ("SIMPLEX", []), ("MIGRAD", []),
        (0, "x", 0.07, 0.1, 0, 0), ("SET PRI", [0]), ("SIMPLEX", []), ("SEEK", [5]),
    ]),
    ("twelve", bent_bowl, 12, [
        *((at, *each) for at, each in enumerate(many(12))), ("MIGRAD", []),
    ]),
    ("eighteen", bent_bowl, 18, [
        *((at, *each) for at, each in enumerate(many(18))), ("MIGRAD", []),
    ]),
]  # fmt: skip


def _told(minuit, step, error) -> None:
    from array import array

    if isinstance(step, str):
        minuit.mncomd(step, error)
    elif isinstance(step[0], int):
        minuit.mnparm(*step, error)
    else:
        command, arguments = step
        given = array("d", [float(a) for a in arguments] + [0.0] * 9)
        minuit.mnexcm(command, given, len(arguments), error)


def _by_root() -> None:
    import ctypes

    import ROOT

    for name, function, room, todo in everything():
        print("###", name, flush=True)
        minuit = ROOT.TMinuit(room)
        numbers = {step[0] for step in todo if step and isinstance(step[0], int)}
        size = len([number for number in numbers if number < 2 * room])

        def fcn(npar, gin, value, par, flag, function=function, n=size):
            values = [par[i] for i in range(n)]
            value.value = function(values, gin) if flag == 2 else function(values)

        minuit.SetFCN(fcn)
        error = ctypes.c_int(0)
        for step in todo:
            _told(minuit, step, error)
            ROOT.gSystem.Exec("true")  # which empties C's buffer before Python's
            print("->", error.value, flush=True)


def everything():
    """Every problem with every run, and then the cases."""
    for name, (function, parameters) in PROBLEMS.items():
        for number, run in enumerate(RUNS):
            defined = [(at, *each) for at, each in enumerate(parameters)]
            yield f"{name} {number}", function, len(parameters), [*defined, *run]
    yield from CASES


if __name__ == "__main__":
    _by_root()
