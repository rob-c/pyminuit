"""Minuit's printout, command by command, against ROOT's own for the same functions."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from minuit_battery import everything
from pyminuit.program import Program
from pyminuit.program.random import DRAWS

NUMBER = re.compile(r"[-+]?\d+\.?\d*(?:e[-+]\d+)?")
PRINTED = (Path(__file__).parent / "data" / "minuit.txt").read_text().splitlines()


def _told(program: Program, step: object) -> int:
    if isinstance(step, str):
        return program.command(step)
    if isinstance(step[0], int):
        return program.define(*step)
    return program.execute(*step)


def _ours() -> list[str]:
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
    """The same words, and numbers the same but for the rounding of the steps to them.

    ROOT was run on arm64, whose compiler fuses multiplications into additions, which moves
    the last digits of every step: a derivative that is nothing but rounding is as good as any
    other such, and one that is something has three digits of it the same.
    """
    if NUMBER.sub("#", ours).split() != NUMBER.sub("#", root).split():
        return False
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
