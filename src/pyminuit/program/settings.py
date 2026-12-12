"""The ``SET`` and ``SHOW`` commands."""

from __future__ import annotations

import math
from collections.abc import Callable

from .derivatives import check_gradient, errors, make_positive
from .parameters import set_limits
from .printing import correlations, results
from .state import COVARIANCE, State

__all__ = ["set_or_show"]

#: What may be set or shown, in the order a word is looked for among them.
SUBJECTS = (
    "FCN value ", "PARameters", "LIMits    ", "COVariance", "CORrelatio", "PRInt levl",
    "NOGradient", "GRAdient  ", "ERRor def ", "INPut file", "WIDth page", "LINes page",
    "NOWarnings", "WARnings  ", "RANdom gen", "TITle     ", "STRategy  ", "EIGenvalue",
    "PAGe throw", "MINos errs", "EPSmachine", "OUTputfile", "BATch     ", "INTeractiv",
    "VERsion   ",
)  # fmt: skip

#: The print levels, from -1.
LEVELS = (
    "-1: NO OUTPUT EXCEPT FROM SHOW    ",
    " 0: REDUCED OUTPUT                ",
    " 1: NORMAL OUTPUT                 ",
    " 2: EXTRA OUTPUT FOR PROBLEM CASES",
    " 3: MAXIMUM OUTPUT                ",
)
STRATEGIES = (
    " 0: MINIMIZE THE NUMBER OF CALLS TO FUNCTION",
    " 1: TRY TO BALANCE SPEED AGAINST RELIABILITY",
    " 2: MAKE SURE MINIMUM TRUE, ERRORS CORRECT  ",
)

#: What handles one subject.
Handler = Callable[[State], None]


def _set_parameter(m: State) -> None:
    number = int(m.words[0])
    if not m.known(number - 1):
        m.say(" UNDEFINED PARAMETER NUMBER.  IGNORED.")
        return
    m.u[number - 1] = m.words[1]
    m.enter()
    covariance = m.covariance
    m.reset(1)
    m.covariance = min(covariance, 1)
    m.begin("SET PARM", "NEW VALUES")


def _set_limits(m: State) -> None:
    set_limits(m, int(m.words[0]), m.words[1], m.words[2])


def _set_level(m: State) -> None:
    m.level = int(m.words[0])


def _set_no_gradient(m: State) -> None:
    m.gradient = False


def _set_gradient(m: State) -> None:
    check_gradient(m, m.words[0] == 1)


def _set_up(m: State) -> None:
    up = m.words[0] if m.words[0] > 0 else m.default_up
    if up == m.up:
        return
    m.up = up
    for at in range(m.npar):
        m.ern[at] = m.erp[at] = 0.0
    errors(m)


def _set_no_warnings(m: State) -> None:
    m.warnings = False


def _set_warnings(m: State) -> None:
    m.warnings = True
    m.confess()


def _set_strategy(m: State) -> None:
    m.strategy = min(max(int(m.words[0]), 0), 2)
    if m.level > 0:
        _now_using(m)


def _now_using(m: State) -> None:
    m.say(f" NOW USING STRATEGY {STRATEGIES[m.strategy]}")


def _set_precision(m: State) -> None:
    if 0 < m.words[0] < 0.1:
        m.epsmac = m.words[0]
    m.epsma2 = math.sqrt(m.epsmac)
    _show_precision(m)


def _show_precision(m: State) -> None:
    m.say(f" FLOATING-POINT NUMBERS ASSUMED ACCURATE TO {m.epsmac:g}")


def _table(kind: int) -> Handler:
    def show(m: State) -> None:
        m.first_call()
        results(m, kind)

    return show


def _show_covariance(m: State) -> None:
    correlations(m, True)


def _show_correlations(m: State) -> None:
    correlations(m, False)


def _show_level(m: State) -> None:
    m.level = min(max(m.level, -1), 3)
    m.say(" ALLOWED PRINT LEVELS ARE:")
    for level in LEVELS:
        m.say(" " * 27 + level)
    m.say(f" CURRENT PRINTOUT LEVEL IS {LEVELS[m.level + 1]}")


def _show_gradient(m: State) -> None:
    m.say("   GRAD IS SET.  USER COMPUTES DERIVATIVES IN FCN." if m.gradient
          else " NOGRAD IS SET.  DERIVATIVES NOT COMPUTED IN FCN.")  # fmt: skip


def _show_up(m: State) -> None:
    m.say(f" ERRORS CORRESPOND TO FUNCTION CHANGE OF {m.up:g}")


def _show_warnings(m: State) -> None:
    m.say("REPORTED  " if m.warnings else "SUPPRESSED")
    if not m.warnings:
        m.confess()


def _show_strategy(m: State) -> None:
    m.say(" ALLOWED STRATEGIES ARE:")
    for strategy in STRATEGIES:
        m.say(" " * 20 + strategy)
    _now_using(m)


def _show_eigenvalues(m: State) -> None:
    if m.covariance < 1:
        m.say(COVARIANCE[0])
        return
    level, m.level = m.level, 3
    make_positive(m)
    m.level = level


def _show_minos(m: State) -> None:
    if any(m.erp[at] > 0 or m.ern[at] < 0 for at in range(m.npar)):
        results(m, 4)
    else:
        m.say("       THERE ARE NO MINOS ERRORS CURRENTLY VALID.")


SETTERS: dict[str, Handler] = {
    "PAR": _set_parameter,
    "LIM": _set_limits,
    "PRI": _set_level,
    "NOG": _set_no_gradient,
    "GRA": _set_gradient,
    "ERR": _set_up,
    "NOW": _set_no_warnings,
    "WAR": _set_warnings,
    "STR": _set_strategy,
    "EPS": _set_precision,
}

SHOWERS: dict[str, Handler] = {
    "FCN": _table(0),
    "PAR": _table(5),
    "LIM": _table(1),
    "COV": _show_covariance,
    "COR": _show_correlations,
    "PRI": _show_level,
    "NOG": _show_gradient,
    "GRA": _show_gradient,
    "ERR": _show_up,
    "NOW": _show_warnings,
    "WAR": _show_warnings,
    "STR": _show_strategy,
    "EIG": _show_eigenvalues,
    "MIN": _show_minos,
    "EPS": _show_precision,
}


def set_or_show(m: State, command: str) -> bool:
    """``MNSET``: run the command; false for a subject that exists but is not kept here."""
    subject = next((s for s in SUBJECTS if s[:3] in command[4:10]), "")
    showing = command[:3] == "SHO"
    handler = (SHOWERS if showing else SETTERS).get(subject[:3])
    if handler is not None:
        handler(m)
    elif not subject:
        _formats(m, command, "SHOW" if showing else "SET ")
    elif not showing and subject[:3] in SHOWERS:
        m.say(" ABOVE COMMAND IS ILLEGAL.   IGNORED")
    else:
        return False
    return True


def _formats(m: State, command: str, kind: str) -> None:
    m.say(f" THE COMMAND:{command:>10s} IS UNKNOWN.")
    m.say(f" THE FORMAT OF THE {kind:>4s} COMMAND IS:")
    m.say(f" {kind} xxx    [numerical arguments if any]")
    m.say(" WHERE xxx MAY BE ONE OF THE FOLLOWING:")
    for subject in SUBJECTS:
        m.say(f" {subject}")
