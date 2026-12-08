"""Refusals for :mod:`pyminuit`, with a seam for a host to install its own class."""

from __future__ import annotations

__all__ = ["UnsupportedFeatureError", "use_refusal"]


class UnsupportedFeatureError(NotImplementedError):
    """Raised when a caller asks for a Minuit 1 feature this implementation refuses."""


_REFUSAL: type[Exception] = UnsupportedFeatureError


def use_refusal(kind: type[Exception]) -> None:
    """Install a host's refusal class so catches on either side match."""
    global _REFUSAL
    _REFUSAL = kind


def refusal(message: str) -> Exception:
    """Construct the active refusal exception with ``message``."""
    return _REFUSAL(message)
