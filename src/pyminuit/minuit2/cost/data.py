"""Binned and point-wise fit data containers and error-adjustment rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "NO_ERROR",
    "VALUE_ERROR",
    "COORD_ERROR",
    "ASYM_ERROR",
    "DataOptions",
    "FitData",
    "_adjusted",
    "_sums",
]

#: Error modes for fit data: none, y-only, x+y effective variance, asymmetric y.
NO_ERROR, VALUE_ERROR, COORD_ERROR, ASYM_ERROR = 0, 1, 2, 3


@dataclass
class DataOptions:
    """How points are selected, integrated, and weighted in a binned or point fit."""

    integral: bool = False
    bin_volume: bool = False
    norm_bin_volume: bool = False
    use_empty: bool = False
    errors1: bool = False
    exp_errors: bool = False
    coord_errors: bool = True
    asym_errors: bool = True


@dataclass
class FitData:
    """Points to fit: coordinates ``(n, ndim)``, values, and whichever errors apply."""

    x: Any
    y: Any
    error: Any
    kind: int
    options: DataOptions
    upper: Any = None
    xerr: Any = None
    ylow: Any = None
    yhigh: Any = None
    sum_content: float = 0.0
    sum_error2: float = 0.0
    weighted: bool = False
    ref_volume: float = 1.0

    @property
    def size(self) -> int:
        """How many points are in the dataset."""
        return len(self.y)

    @property
    def ndim(self) -> int:
        """How many coordinates each point carries."""
        return int(self.x.shape[1])

    def coordinates(self) -> Any:
        """Coordinates shaped as ``(n,)`` in 1-D, or ``(n, ndim)`` in higher dimensions."""
        return self.x[:, 0] if self.ndim == 1 else self.x


def _adjusted(options: DataOptions, error: Any, value: Any) -> tuple[Any, Any]:
    """Which points are kept and the adjusted error each is fitted with."""
    empty = error <= 0
    keep = ~empty | options.use_empty | (options.errors1 & (np.abs(value) > 0))
    adjusted = np.where(empty | options.errors1, 1.0, error)
    return keep, adjusted


def _sums(data: FitData) -> None:
    """Sequential running totals of values and squared errors, and whether weighted."""
    if data.error is None:
        data.sum_content = float(np.add.accumulate(np.concatenate(([0.0], data.y)))[-1])
        return
    y, e = data.y, data.error
    squares = np.where((y != 0) | (e != 1.0), e * e, 0.0)
    data.sum_content = float(np.add.accumulate(np.concatenate(([0.0], y)))[-1])
    data.sum_error2 = float(np.add.accumulate(np.concatenate(([0.0], squares)))[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        data.weighted = bool(np.any((y != 0) & (np.abs(e * e / y - 1.0) > 1e-12)))
