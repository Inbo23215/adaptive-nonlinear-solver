from __future__ import annotations

from dataclasses import dataclass
from math import atan, cos, e, exp, log, pi, sin, sqrt, tan

from adaptive_solver import ScalarEquation, SolverContext


@dataclass(frozen=True)
class BenchmarkCase:
    problem_id: str
    label: str
    equation: ScalarEquation
    context: SolverContext
    reference_root: float
    reference_bracket: tuple[float, float]
    purpose: str


def real_cube_root(x: float) -> float:
    if x >= 0.0:
        return x ** (1.0 / 3.0)
    return -((-x) ** (1.0 / 3.0))


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        "f1",
        "x^4 - 2x^2 = 0",
        ScalarEquation(
            function=lambda x: x**4 - 2.0 * x**2,
            derivative=lambda x: 4.0 * x**3 - 4.0 * x,
        ),
        SolverContext(x0=1.5, x1=1.0, initial_bracket=(1.0, 2.0)),
        sqrt(2.0),
        (1.0, 2.0),
        "Smooth polynomial with several roots; targets the positive simple root.",
    ),
    BenchmarkCase(
        "f2",
        "cos(x) - x = 0",
        ScalarEquation(function=lambda x: cos(x) - x),
        SolverContext(x0=0.0, x1=1.0, initial_bracket=(0.0, 1.0)),
        0.7390851332151607,
        (0.0, 1.0),
        "Derivative-free smooth problem that exercises Secant selection.",
    ),
    BenchmarkCase(
        "f3",
        "tan(x) - x = 0",
        ScalarEquation(
            function=lambda x: tan(x) - x,
            derivative=lambda x: tan(x) ** 2,
        ),
        SolverContext(x0=4.5, x1=4.4, initial_bracket=(4.4, 4.6)),
        4.493409457909064,
        (4.4, 4.6),
        "Transcendental equation near a steep region.",
    ),
    BenchmarkCase(
        "f4",
        "x^(1/3) = 0",
        ScalarEquation(function=real_cube_root),
        SolverContext(initial_bracket=(-1.0, 1.0)),
        0.0,
        (-1.0, 1.0),
        "Bracket-only nonsmooth problem with a singular derivative at the root.",
    ),
    BenchmarkCase(
        "f5",
        "(x - 1)^3 = 0",
        ScalarEquation(
            function=lambda x: (x - 1.0) ** 3,
            derivative=lambda x: 3.0 * (x - 1.0) ** 2,
        ),
        SolverContext(x0=0.0, x1=2.0, initial_bracket=(0.0, 2.0)),
        1.0,
        (0.0, 2.0),
        "Triple root exposing slow Newton convergence and residual-based error limits.",
    ),
    BenchmarkCase(
        "f6",
        "x^3 - 2 = 0",
        ScalarEquation(
            function=lambda x: x**3 - 2.0,
            derivative=lambda x: 3.0 * x**2,
        ),
        SolverContext(x0=0.0, x1=2.0, initial_bracket=(0.0, 2.0)),
        1.2599210498948732,
        (0.0, 2.0),
        "Zero derivative at the initial Newton point.",
    ),
    BenchmarkCase(
        "f7",
        "x^3 - 2x + 2 = 0",
        ScalarEquation(
            function=lambda x: x**3 - 2.0 * x + 2.0,
            derivative=lambda x: 3.0 * x**2 - 2.0,
        ),
        SolverContext(x0=0.0, x1=-2.0, initial_bracket=(-2.0, 0.0)),
        -1.7692923542386314,
        (-2.0, 0.0),
        "Newton two-cycle from x0=0; tests failure recovery.",
    ),
    BenchmarkCase(
        "f8",
        "log(x) - 1 = 0",
        ScalarEquation(
            function=lambda x: log(x) - 1.0,
            derivative=lambda x: 1.0 / x,
        ),
        SolverContext(x0=10.0, x1=2.0),
        e,
        (1.0, 4.0),
        "Newton proposes a point outside the logarithm domain; no solver bracket is supplied.",
    ),
    BenchmarkCase(
        "f9",
        "exp(x) - 1000 = 0",
        ScalarEquation(
            function=lambda x: exp(x) - 1000.0,
            derivative=lambda x: exp(x),
        ),
        SolverContext(x0=0.0, x1=10.0, initial_bracket=(0.0, 10.0)),
        log(1000.0),
        (0.0, 10.0),
        "Large Newton step and exponential overflow exercise method-level fallback.",
    ),
    BenchmarkCase(
        "f10",
        "1/x - 3 = 0",
        ScalarEquation(
            function=lambda x: 1.0 / x - 3.0,
            derivative=lambda x: -1.0 / x**2,
        ),
        SolverContext(x0=1.0, x1=0.1, initial_bracket=(0.1, 1.0)),
        1.0 / 3.0,
        (0.1, 1.0),
        "Singularity near the search interval and unsafe open-method steps.",
    ),
    BenchmarkCase(
        "f11",
        "atan(x) = 0",
        ScalarEquation(
            function=lambda x: atan(x),
            derivative=lambda x: 1.0 / (1.0 + x**2),
        ),
        SolverContext(x0=10.0, x1=-1.0, initial_bracket=(-20.0, 20.0)),
        0.0,
        (-20.0, 20.0),
        "Large Newton excursions exercise recovery and bracket safeguards.",
    ),
    BenchmarkCase(
        "f12",
        "sin(x) - 0.1 = 0",
        ScalarEquation(
            function=lambda x: sin(x) - 0.1,
            derivative=lambda x: cos(x),
        ),
        SolverContext(x0=pi / 2.0, x1=0.0, initial_bracket=(0.0, 2.0)),
        0.1001674211615598,
        (0.0, 2.0),
        "Near-zero initial derivative forces Newton rejection.",
    ),
    BenchmarkCase(
        "f13",
        "x^5 - 5x + 3 = 0",
        ScalarEquation(
            function=lambda x: x**5 - 5.0 * x + 3.0,
            derivative=lambda x: 5.0 * x**4 - 5.0,
        ),
        SolverContext(x0=1.0, x1=0.0, initial_bracket=(0.0, 1.0)),
        0.6180339887498948,
        (0.0, 1.0),
        "Stationary initial Newton point in a higher-order polynomial.",
    ),
    BenchmarkCase(
        "f14",
        "x*exp(x) - 1 = 0",
        ScalarEquation(
            function=lambda x: x * exp(x) - 1.0,
            derivative=lambda x: exp(x) * (x + 1.0),
        ),
        SolverContext(x0=-1.0, x1=1.0, initial_bracket=(-1.0, 1.0)),
        0.5671432904097838,
        (-1.0, 1.0),
        "Zero initial derivative followed by a nonlinear exponential phase.",
    ),
    BenchmarkCase(
        "f15",
        "sin(5x) - 0.2x = 0",
        ScalarEquation(
            function=lambda x: sin(5.0 * x) - 0.2 * x,
            derivative=lambda x: 5.0 * cos(5.0 * x) - 0.2,
        ),
        SolverContext(x0=0.32, x1=0.1, initial_bracket=(0.1, 0.7)),
        0.6040955322925761,
        (0.1, 0.7),
        "Oscillatory multiple-root problem testing target-root safeguards.",
    ),
)
