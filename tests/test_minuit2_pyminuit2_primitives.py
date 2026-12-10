"""Minuit2's linear-algebra primitives, rounded as ROOT 6.40.04's arm64 library rounds them.

Each expected value was printed by ROOT's own ``inner_product`` and ``Invert``, called from
cling on the same doubles. The library's ``std::inner_product`` is vectorised eight elements
at a time - each product rounded, then added in order - and fuses only the tail past the
last whole block; ``Invert`` is ``mnvert``, not a LAPACK inverse.
"""

from __future__ import annotations

import math

import pytest

import pyminuit.minuit2.fma
from pyminuit.minuit2 import migrad

#: The step and gradient of fit2dHist's fifth line search, where the port first left ROOT.
STEP = [
    "0x1.b19a4bace6d16p+6", "-0x1.2671ee45e6681p-1", "-0x1.13ccd4e98b82cp-2",
    "0x1.c6bf85252a1aep+0", "-0x1.b5d7e83e43200p-3", "0x1.e10258203e5bep+5",
    "-0x1.93ca437e8b8d1p-3", "-0x1.70e32776aec4ap-2", "0x1.ef11e4f81f34ep+0",
    "0x1.6de34364c5471p-6",
]  # fmt: skip
GRADIENT = [
    "-0x1.00a7913532fd0p+8", "0x1.1bc0853c92e91p+13", "0x1.182c63e9a7509p+13",
    "-0x1.18f37a5b3871fp+13", "0x1.37f1841b823d9p+12", "-0x1.f9ce4e983a460p+7",
    "0x1.284a2c3c3d2cbp+12", "0x1.26408a5e10a5ap+11", "-0x1.1f8bfdd4e8b86p+13",
    "0x1.caff92ef97ff5p+8",
]  # fmt: skip
#: A symmetric matrix LAPACK's inverse and ``mnvert`` round differently, and ROOT's inverse.
MATRIX = [
    ["0x1.152c0259e0a54p+1", "-0x1.b0d0035575faap+4", "-0x1.30ecc64fcd380p+10"],
    ["-0x1.b0d0035575faap+4", "0x1.5db69e6ec0417p+10", "0x1.ec0109a409e66p+15"],
    ["-0x1.30ecc64fcd380p+10", "0x1.ec0109a409e66p+15", "0x1.5aabdf63baa16p+21"],
]
INVERSE = [
    "0x1.37e5f042f2c98p-1", "0x1.e1130b4676ee1p-11", "0x1.fa019ba65e06p-13",
    "0x1.b82f03142731p-2", "-0x1.3858b429aa687p-7", "0x1.bc3ec2f99b278p-13",
]  # fmt: skip


def _floats(texts):
    return [float.fromhex(text) for text in texts]


@pytest.fixture
def arm64(monkeypatch):
    monkeypatch.setattr(pyminuit.minuit2.fma, "CONTRACTS", True)


@pytest.mark.usefixtures("arm64")
def test_a_dot_product_rounds_its_whole_blocks_apart_and_fuses_its_tail():
    step, gradient = _floats(STEP), _floats(GRADIENT)
    assert migrad._dot(step, gradient) == float.fromhex("-0x1.54e467141dd03p+16")
    assert migrad._dot(step[:3], gradient[:3]) == pyminuit.minuit2.fma.fma(
        step[2], gradient[2], pyminuit.minuit2.fma.fma(step[1], gradient[1], step[0] * gradient[0])
    )


def test_where_nothing_fuses_a_dot_product_is_the_plain_running_sum(monkeypatch):
    monkeypatch.setattr(pyminuit.minuit2.fma, "CONTRACTS", False)
    step, gradient = _floats(STEP), _floats(GRADIENT)
    total = 0.0
    for one, other in zip(step, gradient, strict=True):
        total += one * other
    assert migrad._dot(step, gradient) == total


@pytest.mark.usefixtures("arm64")
def test_the_inverse_is_mnverts_to_the_last_place():
    found = migrad._inverse([_floats(row) for row in MATRIX])
    assert found is not None
    assert [found[i][j] for i in range(3) for j in range(i, 3)] == _floats(INVERSE)
    assert found[2][0] == found[0][2]


def test_mnvert_refuses_a_negative_diagonal_and_a_zero_pivot():
    """ROOT's ``Invert`` fails both, and inverts a zero diagonal into NaNs without failing."""
    assert migrad._inverse([[1.0, 0.0], [0.0, -1.0]]) is None
    assert migrad._inverse([[1.0, 1.0], [1.0, 1.0]]) is None
    zero = migrad._inverse([[0.0, 0.0], [0.0, 1.0]])
    assert zero is not None and all(math.isnan(value) for row in zero for value in row)
    assert migrad._inverse([[4.0]]) == [[0.25]]
    assert migrad._inverse([[0.0]]) is None


def test_the_spread_of_a_metric_sums_its_stored_triangle_in_order():
    assert migrad._abs_triangle([[1.0, -2.0], [-2.0, 3.0]]) == 6.0
