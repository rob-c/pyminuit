"""The fused multiply-add, the arithmetic a compiler's contraction emits.

Minuit2's own libraries are compiled with floating-point contraction, so a
multiply-then-add in their sources is one instruction - and one rounding -
where Python's separate operators round twice.  The line search's probe points,
its parabola's coefficients and the state a search leaves the parameters in are
all built from ``x + slam * step`` shapes, and a fit whose minimum sits on a
kink notices the last place: rounding twice can leave the probe on the wrong
side of it.  This module is that one operation, correctly rounded, from the C
library where Python's ``math`` has no fused multiply-add of its own.

Whether the compiled library fuses at all is the machine's: clang fuses a multiply
and an add written together on arm64, where the instruction is always there, and not
on the x86-64 baseline ROOT is built for, which has none. :data:`CONTRACTS` is that
decision and :func:`fmuladd` follows it - the same rule, by the same names, as the C++
layer this port sits beside applies everywhere else.

The package keeps no dependency on xrdroot: a Minuit2 port is an engine in its
own right, and this is the whole of the platform arithmetic it needs.
"""

from __future__ import annotations

import math
import platform
from collections.abc import Callable

#: Whether this machine's compiled Minuit2 fuses its multiply-adds: on arm64, under
#: either of its names, and nowhere else.
CONTRACTS = platform.machine().lower() in ("arm64", "aarch64")


def _c_fma() -> Callable[[float, float, float], float]:
    """The C library's ``fma``, where Python's ``math`` has no fused multiply-add.

    Python grows one at 3.13; until then the C library's is the only correctly
    rounded one there is, and this finds it the way a ctypes lookup finds any
    other libm function.
    """
    import ctypes
    import ctypes.util

    try:
        found = ctypes.CDLL(ctypes.util.find_library("m") or None).fma
    except (OSError, AttributeError):
        # No C library to ask: the unfused product and sum is all there is.  Every
        # platform this package runs on has one, so this is the road not taken.
        return _separate_fma
    found.restype = ctypes.c_double
    found.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    return found


def _separate_fma(a: float, b: float, c: float) -> float:
    """The unfused product and sum, which is all a C library without ``fma`` can do."""
    return a * b + c


def _quiet(fused: Callable[[float, float, float], float]) -> Callable[[float, float, float], float]:
    """Python's own ``fma``, answering as C's does where it raises instead: not a number for an
    infinity times nothing, and an infinity, of the product's sign, for what is too large."""

    def quiet(a: float, b: float, c: float) -> float:
        try:
            return fused(a, b, c)
        except ValueError:
            return math.nan
        except OverflowError:
            return math.copysign(math.inf, a) * math.copysign(1.0, b)

    return quiet


#: Python's own ``fma``, which it has from 3.13.
_own: Callable[[float, float, float], float] | None = getattr(math, "fma", None)
#: The fused multiply-add: one rounding for ``a * b + c``, wherever it comes from.
_fused = _quiet(_own) if _own else _c_fma()


def fma(a: float, b: float, c: float) -> float:
    """``a * b + c`` in one rounding - the exact instruction the oracle's library emits."""
    return _fused(a, b, c)


def fmuladd(a: float, b: float, c: float) -> float:
    """``a * b + c`` as the compiled library computes it here: fused where it :data:`CONTRACTS`."""
    return _fused(a, b, c) if CONTRACTS else a * b + c
