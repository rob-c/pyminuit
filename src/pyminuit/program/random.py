"""Minuit's own random numbers, ``MNRN15``: L'Ecuyer's multiplicative congruential generator."""

from __future__ import annotations

__all__ = ["DRAWS", "Draws"]


class Draws:
    """Numbers between nothing and one, the same ones after the same seed."""

    def __init__(self, seed: int = 12345) -> None:
        self.seed = seed

    def __call__(self) -> float:
        k = self.seed // 53668
        self.seed = (self.seed - k * 53668) * 40014 - k * 12211
        if self.seed < 0:
            self.seed += 2147483563
        return self.seed * 4.656613e-10


#: The one stream of numbers every program draws from, as in the original.
DRAWS = Draws()
