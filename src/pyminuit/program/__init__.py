"""Minuit, the program: F. James's 95.03 algorithms, step for step, with their printout.

:mod:`pyminuit.core` minimises with Minuit2. This is the older program as its C++ translation
runs it - the same derivative steps, line searches and updates in the same order, so that the
number of calls, the estimated distance to the minimum and every printed digit are the same -
driven by the same commands::

    program = Program(lambda npar, gradient, values, flag: (values[0] - 1) ** 2)
    program.define(0, "x", 3.0, 0.1)
    program.execute("MIGRAD", [500, 1.0])
    program.value(0)

Each algorithm is a module of functions taking the program's :class:`State`.
"""

from __future__ import annotations

from .commands import Program
from .driver import Driver
from .state import BIG_EDM, UNDEFINED, State

__all__ = ["BIG_EDM", "UNDEFINED", "Driver", "Program", "State"]
