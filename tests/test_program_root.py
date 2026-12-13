"""Minuit's printout, command by command, against ROOT's own for the same functions."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from minuit_battery import everything
from pyminuit.minuit2 import fma
from pyminuit.program import Program
from pyminuit.program.random import DRAWS

NUMBER = re.compile(r"[-+]?\d+\.?\d*(?:e[-+]\d+)?")
#: How often the function has been called since the program began, as a status line ends.
CALLED = re.compile(r"(\d+) TOTAL$")
PRINTED = (Path(__file__).parent / "data" / "minuit.txt").read_text().splitlines()


def _told(program: Program, step: object) -> int:
    if isinstance(step, str):
        return program.command(step)
    if isinstance(step[0], int):
        return program.define(*step)
    return program.execute(*step)


def _ours() -> list[str]:
    """What this package prints, its products and sums rounded once as ROOT's were on arm64."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fma, "CONTRACTS", True)
        return _printed()


def _printed() -> list[str]:
    said: list[str] = []
    DRAWS.seed = 12345
    for name, function, room, todo in everything():
        said.append(f"### {name}")

        def fcn(npar, gradient, values, flag, function=function):
            return function(values, gradient) if flag == 2 else function(values)

        program = Program(fcn, room=room, say=said.append)
        for step in todo:
            answer = _told(program, step)
            said.append(f"-> {answer}")
    return [line.rstrip() for text in said for line in text.split("\n")]


def _alike(ours: str, root: str) -> bool:
    """The same line where this machine rounds as ROOT's did, and otherwise one near it.

    ROOT was run on a Mac. Where the C library's functions are others, the last digits of
    every step move: a derivative that is nothing but rounding is as good as any other such,
    and one that is something has three digits of it the same. A search for a contour's points
    takes a few steps more or fewer: the last bit of ``exp`` and ``log`` alone moves the calls
    made after one by as many as six in a hundred, and the points are the same.
    """
    if sys.platform == "darwin":
        return ours.split() == root.split()
    if NUMBER.sub("#", ours).split() != NUMBER.sub("#", root).split():
        return False
    calls = [float(one) for line in (ours, root) for one in CALLED.findall(line)]
    if calls and calls[0] != pytest.approx(calls[1], rel=0.07):
        return False
    ours, root = CALLED.sub("", ours), CALLED.sub("", root)
    pairs = zip(NUMBER.findall(ours), NUMBER.findall(root), strict=True)
    return all(float(a) == pytest.approx(float(b), rel=5e-3, abs=2e-5) for a, b in pairs)


def _sections(lines: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for line in lines:
        if line.startswith("### "):
            found[line[4:]] = []
        else:
            found[list(found)[-1]].append(line)
    return found


ROOTS, OURS = _sections(PRINTED), _sections(_ours())


@pytest.mark.parametrize("name", list(ROOTS))
def test_every_command_prints_what_roots_minuit_prints(name):
    ours, root = OURS[name], ROOTS[name]
    assert [(a, b) for a, b in zip(ours, root, strict=False) if not _alike(a, b)] == []
    assert len(ours) == len(root)
