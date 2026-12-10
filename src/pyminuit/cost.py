"""Cost functions re-exported from ``pyminuit.minuit2.cost``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("pyminuit.minuit2.cost")
