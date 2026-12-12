"""MIGRAD, ``MNMIGR``: Davidon, Fletcher and Powell's variable metric, switching to Broyden's.

Each step goes where the error matrix says the minimum is and searches along the line; the
change in the gradient over the step then mends the matrix. The stages below are the
program's own, each naming the one after it: a minimisation goes back to take new derivatives
when its matrix turns out wrong, and gives up once it has done so too often.
"""

from __future__ import annotations

from collections.abc import Callable

from ..minuit2.fma import fmuladd
from .derivatives import errors, first, make_positive, second
from .line import minimise_along
from .printing import correlations, results
from .state import BIG_EDM, State

__all__ = ["migrad"]


class _Run:
    """One minimisation: where its last step began and how often it has begun again."""

    def __init__(self, m: State) -> None:
        self.m = m
        n = m.npar
        self.began = m.calls
        self.print = m.level - 2 * m.inner
        self.goal = m.apsi * 0.001
        self.starts = self.line_searches = self.steps = 0
        #: Whether the matrix has just been made positive, which is done once and no more.
        self.mended = False
        self.value = 0.0
        self.xs, self.gs = [0.0] * n, [0.0] * n
        self.step, self.vg = [0.0] * n, [0.0] * n

    def say(self, level: int, text: str) -> None:
        if self.print >= level:
            self.m.say(text)

    def follow(self) -> None:
        """The next step starts from here."""
        self.xs, self.gs, self.value = list(self.m.x), list(self.m.grd), self.m.amin


Stage = Callable[[_Run], "Stage | None"]


def _slopes(m: State) -> None:
    """The gradient here, the function's own where it gives one."""
    m.leave(m.x)
    if m.gradient:
        m.evaluate(2)
    first(m)


def _fallen(run: _Run) -> Stage | None:
    """Everything again from the second derivatives, unless that has been done enough."""
    m = run.m
    if run.starts > m.strategy:
        m.status = "FAILED    "
        return _failed
    second(m)
    errors(m)
    run.mended = False
    return _start if m.covariance >= 1 else _derive


def _derive(run: _Run) -> Stage | None:
    """Derivatives here, and a first matrix from them once the function curves upwards."""
    m = run.m
    _slopes(m)
    if m.covariance >= 1:
        return _start
    run.line_searches += 1
    if run.line_searches < (m.strategy + 1) * m.npar:
        at = next((i for i in range(m.npar) if m.g2[i] <= 0), None)
        if at is not None:
            _out_of_the_hollow(run, at)
            return _derive
    _from_the_diagonal(m)
    return _start


def _from_the_diagonal(m: State) -> None:
    """A first matrix: each parameter's own second derivative, and nothing between them."""
    m.g2 = [g2 if g2 > 0 else 1.0 for g2 in m.g2]
    m.v = [[0.0] * m.npar for _ in range(m.npar)]
    for i in range(m.npar):
        m.v[i][i] = 2 / m.g2[i]
    m.change = 1.0


def _out_of_the_hollow(run: _Run, at: int) -> None:
    """A search along one parameter, downhill, where the function curves the wrong way."""
    m = run.m
    step = [0.0] * m.npar
    step[at] = -abs(m.gstep[at]) if m.grd[at] > 0 else abs(m.gstep[at])
    minimise_along(m, list(m.x), m.amin, step, step[at] * m.grd[at])


def _start(run: _Run) -> Stage | None:
    """The distance to the minimum as it looks now, and the first step."""
    m = run.m
    run.starts += 1
    if run.starts > m.strategy + 1:
        m.status = "FAILED    "
        return _failed
    run.follow()
    edm, gs = 0.0, run.gs
    for i in range(m.npar):
        for j in range(i):
            edm = fmuladd(gs[i] * m.v[i][j], gs[j], edm)
        edm = fmuladd(gs[i] * gs[i] * 0.5, m.v[i][i], edm)
    m.edm = edm * 0.5 * fmuladd(m.change, 3.0, 1.0)
    if m.edm < 0:
        m.warn("MIGRAD", "STARTING MATRIX NOT POS-DEFINITE.")
        m.doubt()
        return _derive
    if m.covariance == 0:
        m.edm = BIG_EDM
    run.steps = 0
    m.leave(m.x)
    errors(m)
    if run.print >= 1:
        results(m, 3)
    if run.print >= 2:
        correlations(m, False)
    return _step


def _mend(run: _Run, after: Stage, otherwise: Stage) -> Stage:
    """Make the matrix positive and go on - once; the second time there is nothing in it."""
    if run.mended:
        return otherwise
    make_positive(run.m)
    run.mended = True
    return after


def _step(run: _Run) -> Stage | None:
    """One step: to where the matrix puts the minimum, and the best along that line."""
    m = run.m
    if m.calls - run.began >= m.max_calls:
        m.exhausted = True
        if m.level >= 0:
            m.say(" CALL LIMIT EXCEEDED IN MIGRAD.")
        m.status = "CALL LIMIT"
        return _failed
    slope = _aimed(run)
    if all(g == 0 for g in run.gs):
        return _converged
    if slope >= 0:
        return _mend(run, _step, _fallen)
    minimise_along(m, run.xs, run.value, run.step, slope)
    if m.amin == run.value:
        return _stuck
    m.where, m.status = "MIGRAD  ", "PROGRESS  "
    _slopes(m)
    run.mended = False
    return _update


def _aimed(run: _Run) -> float:
    """The step to where the matrix puts the minimum, and how steeply it goes down."""
    m, n, slope = run.m, run.m.npar, 0.0
    for i in range(n):
        row = 0.0
        for j in range(n):
            row = fmuladd(m.v[i][j], run.gs[j], row)
        run.step[i] = row * -0.5
        slope = fmuladd(run.step[i], run.gs[i], slope)
    return slope


def _update(run: _Run) -> Stage | None:
    """The matrix mended by how the gradient changed, and whether that was the last step."""
    m = run.m
    along, gvg = _turned(run)
    if m.edm < 0 or gvg <= 0:
        m.status = "NOT POSDEF"
        return _mend(run, _update, _failed)
    run.steps += 1
    if run.print >= 3 or (run.print == 2 and run.steps % 10 == 1):
        errors(m)
        results(m, 3)
    m.status = "IMPROVEMENT"
    _mended(run, along, gvg)
    if m.edm < run.goal * 0.1:
        return _converged
    run.follow()
    _judged(m)
    return _step


def _judged(m: State) -> None:
    """How good the matrix is, by how much it changed last."""
    if m.covariance == 0 and m.change < 0.5:
        m.covariance = 1
    if m.covariance == 3 and m.change > 0.1:
        m.covariance = 1
    if m.covariance == 1 and m.change < 0.05:
        m.covariance = 3


def _turned(run: _Run) -> tuple[float, float]:
    """What the change in the gradient says of the matrix, and the distance still to go."""
    m, n = run.m, run.m.npar
    changes = [m.grd[i] - run.gs[i] for i in range(n)]
    edm = gvg = along = 0.0
    for i in range(n):
        row = moved = 0.0
        for j in range(n):
            moved = fmuladd(m.v[i][j], changes[j], moved)
            row = fmuladd(m.v[i][j], m.grd[j], row)
        run.vg[i] = moved * 0.5
        gvg = fmuladd(changes[i], run.vg[i], gvg)
        along = fmuladd(m.dirin[i], changes[i], along)
        edm = fmuladd(m.grd[i] * row, 0.5, edm)
    m.edm = edm * 0.5 * fmuladd(m.change, 3.0, 1.0)
    return along, gvg


def _mended(run: _Run, along: float, gvg: float) -> None:
    """Davidon's correction to the matrix, and Broyden's on top where the step was long."""
    m, n, vg = run.m, run.m.npar, run.vg
    moved = total = 0.0
    for i in range(n):
        for j in range(i + 1):
            d = 0.0
            if along != 0:
                d = m.dirin[i] * m.dirin[j] / along - vg[i] * vg[j] / gvg
            moved += abs(d)
            m.v[i][j] += d * 2
            m.v[j][i] = m.v[i][j]
            total += abs(m.v[i][j])
    m.change = (m.change + moved / total) * 0.5
    run.say(3, f" RELATIVE CHANGE IN COV. MATRIX={m.change * 100:5.1f} per cent")
    if along <= gvg:
        return
    flat = [m.dirin[i] / along - vg[i] / gvg for i in range(n)]
    for i in range(n):
        for j in range(i + 1):
            m.v[i][j] = fmuladd(gvg * 2 * flat[i], flat[j], m.v[i][j])
            m.v[j][i] = m.v[i][j]


def _stuck(run: _Run) -> Stage | None:
    """No point along the line was better: perhaps there is none to be found."""
    m = run.m
    run.say(1, " MIGRAD FAILS TO FIND IMPROVEMENT")
    m.x = list(run.xs)
    if m.edm < run.goal:
        return _converged
    if m.edm < abs(m.epsma2 * m.amin):
        run.say(0, " MACHINE ACCURACY LIMITS FURTHER IMPROVEMENT.")
        return _converged
    if m.strategy < 1:
        if m.level >= 0:
            m.say(" MIGRAD FAILS WITH STRATEGY=0.   WILL TRY WITH STRATEGY=1.")
        m.strategy = 1
    return _fallen


def _failed(run: _Run) -> Stage | None:
    m = run.m
    run.say(0, " MIGRAD TERMINATED WITHOUT CONVERGENCE.")
    m.covariance = 1 if m.covariance == 3 else m.covariance
    m.converged = -1
    return None


def _converged(run: _Run) -> Stage | None:
    """A minimum - once its error matrix is a good one, which may show that it was not."""
    m = run.m
    run.say(0, " MIGRAD MINIMIZATION HAS CONVERGED.")
    doubtful = m.strategy >= 2 or (m.strategy == 1 and m.covariance < 3)
    if not m.inner and doubtful:
        if m.level >= 0:
            m.say(" MIGRAD WILL VERIFY CONVERGENCE AND ERROR MATRIX.")
        second(m)
        errors(m)
        run.mended = False
        if m.edm > run.goal:
            return _start
    m.status, m.converged = "CONVERGED ", 1
    return None


def migrad(m: State) -> None:
    """Minimise from where the parameters are, and print what was found."""
    if m.npar <= 0:
        return
    m.first_call()
    m.begin("MIGRAD  ", "INITIATE  ")
    began, m.converged = m.calls, -1
    run = _Run(m)
    run.say(1, f" START MIGRAD MINIMIZATION.  STRATEGY {m.strategy:2d}.  CONVERGENCE WHEN EDM .LT."
               f"{run.goal:9.2e}")  # fmt: skip
    stage: Stage | None = _derive if m.strategy < 2 or m.covariance >= 3 else _fallen
    while stage is not None:
        stage = stage(run)
    m.where, m.calls_before = "MIGRAD  ", began
    m.leave(m.x)
    errors(m)
    if run.print >= 0:
        results(m, 3)
    if run.print >= 1:
        correlations(m, True)
