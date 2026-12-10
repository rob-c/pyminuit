"""Minuit2's parameter transformations, in the ``long double`` the C++ computes them in.

``MnParameterTransformation.cxx`` declares every transformation ``long double``: a double on
macOS, x87's 80 bits on x86-64 Linux and a 128-bit quad on Linux arm64. The port follows
NumPy's ``longdouble``, which is the same type on each, so both of its arithmetics are run
here on whichever machine the suite is on.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyminuit.minuit2 import migrad


def test_the_transformations_compute_in_the_platform_s_own_long_double() -> None:
    assert migrad.WIDE == (np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant)


@pytest.mark.parametrize("wide", [True, False])
def test_a_value_comes_back_out_of_each_transformation_where_it_went_in(
    monkeypatch: pytest.MonkeyPatch, wide: bool
) -> None:
    """In either arithmetic the inverse undoes the transformation to the last place or so."""
    monkeypatch.setattr(migrad, "WIDE", wide)
    inside = migrad._sin_ext2int(1.2, 5.0, -5.0)
    assert migrad._sin_int2ext(inside, 5.0, -5.0) == pytest.approx(1.2, rel=1e-15)
    low = migrad._sqrt_low_ext2int(3.5, 0.5)
    assert migrad._sqrt_low_int2ext(low, 0.5) == pytest.approx(3.5, rel=1e-15)
    up = migrad._sqrt_up_ext2int(-2.0, 1.0)
    assert migrad._sqrt_up_int2ext(up, 1.0) == pytest.approx(-2.0, rel=1e-15)


@pytest.mark.parametrize("wide", [True, False])
def test_a_value_at_or_past_a_limit_is_kept_off_the_transformation_s_ends(
    monkeypatch: pytest.MonkeyPatch, wide: bool
) -> None:
    """``Ext2int`` answers the ends of the sine's range just inside ``pi/2`` for a value on or
    past either limit, and zero for a one-sided bound the value sits on."""
    monkeypatch.setattr(migrad, "WIDE", wide)
    top, bottom = migrad._sin_ext2int(5.0, 5.0, -5.0), migrad._sin_ext2int(-5.0, 5.0, -5.0)
    assert 0.0 < top < np.pi / 2 and top == -bottom
    assert migrad._sqrt_low_ext2int(0.5, 0.5) == 0.0
    assert migrad._sqrt_up_ext2int(1.0, 1.0) == 0.0
