"""Cost functions for ``pyminuit.minuit2``: chi-square, Poisson, unbinned NLL, linear, templates."""

from __future__ import annotations

from .binned import (
    GAUSS_NODES,
    GAUSS_WEIGHTS,
    KRONROD_NODES,
    KRONROD_WEIGHTS,
    PRECISION,
    STEP_FRACTION,
    TINY,
    Array,
    Cost,
    Predictor,
    chi2,
    effective_chi2,
    eval_log,
    poisson,
    running,
    use_quiet,
)
from .data import ASYM_ERROR, COORD_ERROR, NO_ERROR, VALUE_ERROR, DataOptions, FitData
from .fraction import ERRORDEF, FractionCost, use_fma, use_log
from .guesses import init_2d_gaus, init_expo, init_gaus, initial
from .linear import design, solve, trimmed
from .options import FitOptions, parse
from .unbinned import unbinned_nll

__all__ = [
    "ASYM_ERROR",
    "COORD_ERROR",
    "ERRORDEF",
    "GAUSS_NODES",
    "GAUSS_WEIGHTS",
    "KRONROD_NODES",
    "KRONROD_WEIGHTS",
    "NO_ERROR",
    "PRECISION",
    "STEP_FRACTION",
    "TINY",
    "VALUE_ERROR",
    "Array",
    "Cost",
    "DataOptions",
    "FitData",
    "FitOptions",
    "FractionCost",
    "Predictor",
    "chi2",
    "design",
    "effective_chi2",
    "eval_log",
    "init_2d_gaus",
    "init_expo",
    "init_gaus",
    "initial",
    "parse",
    "poisson",
    "running",
    "solve",
    "trimmed",
    "unbinned_nll",
    "use_fma",
    "use_log",
    "use_quiet",
]
