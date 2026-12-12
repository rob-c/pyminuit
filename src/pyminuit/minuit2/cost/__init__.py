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
    Gradient,
    Hessian,
    Predictor,
    chi2,
    chi2_gradient,
    chi2_hessian,
    effective_chi2,
    eval_log,
    poisson,
    poisson_gradient,
    poisson_hessian,
    running,
    use_quiet,
)
from .data import ASYM_ERROR, COORD_ERROR, NO_ERROR, VALUE_ERROR, DataOptions, FitData
from .fraction import ERRORDEF, FractionCost, use_fma, use_log
from .guesses import init_2d_gaus, init_expo, init_gaus, initial
from .linear import design, solve, trimmed
from .options import FitOptions, parse
from .products import chi2_products, forward, poisson_products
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
    "Gradient",
    "Hessian",
    "Predictor",
    "chi2",
    "chi2_gradient",
    "chi2_hessian",
    "chi2_products",
    "design",
    "effective_chi2",
    "eval_log",
    "forward",
    "init_2d_gaus",
    "init_expo",
    "init_gaus",
    "initial",
    "parse",
    "poisson",
    "poisson_gradient",
    "poisson_hessian",
    "poisson_products",
    "running",
    "solve",
    "trimmed",
    "unbinned_nll",
    "use_fma",
    "use_log",
    "use_quiet",
]
