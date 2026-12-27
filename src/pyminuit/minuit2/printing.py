"""``MnPrint``: the level Minuit2's own diagnostics are printed at, and the writer of them.

Minuit2's classes say what they think of a minimisation - that the covariance they built
was not positive definite, that the line search got nowhere - through ``MnPrint``, and
ROOT hands those to its message system, which writes ``Warning in <Minuit2>: <text>`` on
standard error, with the message's own first word naming the class that made it. This
package is the engine beneath a relay that looks for the same lines on standard output,
in iminuit's spelling: ``W <where> <text>``. So a warning is printed here, on standard
output, when the level is at least one - ``MnPrint::eWarn`` - and the relay turns each
line into ROOT's own. The level is ``MnPrint::GlobalLevel``, which the relay raises for
the length of a fit and puts back afterwards, so a fit nobody is listening to prints
nothing at all. Errors are not gated by the level: they are printed whenever they occur,
as ``E <where> <text>``, and the relay turns those into ROOT's own error lines too.
"""

from __future__ import annotations

from typing import ClassVar

__all__ = ["MnPrint", "error", "warn"]


class MnPrint:
    """``MnPrint``: the message level of Minuit2's own diagnostics.

    Nothing is printed below the warning level, and nothing a fit produces is printed at
    all until somebody raises the level to look - which is what the relay does, and why
    the class attribute is the whole of the state.
    """

    #: ``MnPrint::GlobalLevel`` - warnings are level one, the trace is level two.
    global_level: ClassVar[int] = 0


def _spelled(part: object) -> str:
    """One argument of a message, at the six digits C++'s stream gives a double."""
    if isinstance(part, float):
        return f"{part:g}"
    return str(part)


def warn(where: str, *parts: object) -> None:
    """``MnPrint::Warn``: one diagnostic, as the line the relay rewrites for ROOT.

    ``MnPrint`` streams a space before each argument, so the message is the class that
    made it followed by its parts, and ROOT's own tests match on that first word to tell
    the classes apart. A number is written at the six significant digits a C++ stream's
    default precision gives it, which is what ROOT's message would carry.
    """
    if MnPrint.global_level < 1:
        return
    print("W", where, *[_spelled(each) for each in parts])


def error(where: str, *parts: object) -> None:
    """``MnPrint::Error``: one error, printed whatever the global level is.

    ROOT's message system writes errors at every print level - an error is not a
    diagnostic the caller opted into - so the relay's level does not decide whether
    this line is printed. The spelling is the same as :func:`warn`'s, with an ``E``.
    """
    print("E", where, *[_spelled(each) for each in parts])
