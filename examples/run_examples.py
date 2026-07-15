from __future__ import annotations

from math import atan, cos, exp, log, pi, sin, tan

from scipy.optimize import root_scalar

from adaptive_solver import AdaptiveHybridSolver, ScalarEquation, SolverConfig, SolverContext


def real_cube_root(x: float) -> float:
    if x >= 0.0:
        return x ** (1.0 / 3.0)
    return -((-x) ** (1.0 / 3.0))


def scipy_reference_root(
    equation: ScalarEquation,
    context: SolverContext,
    reference_bracket: tuple[float, float] | None = None,
) -> float | None:
    bracket = reference_bracket or context.initial_bracket
    if bracket is None:
        return None

    scipy_result = root_scalar(equation.function, bracket=bracket)
    if not scipy_result.converged:
        return None
    return float(scipy_result.root)


def print_result(name: str, result, scipy_root: float | None) -> None:
    print(f"\n{name}")
    print("-" * len(name))
    print(f"converged          : {result.converged}")
    print(f"root estimate      : {result.root}")
    print(f"scipy root         : {scipy_root}")
    print(f"final residual     : {result.final_residual}")
    print(f"iterations         : {result.total_iterations}")
    print(f"function evals     : {result.function_evaluations}")
    print(f"derivative evals   : {result.derivative_evaluations}")
    print(f"termination reason : {result.termination_reason.value}")
    if result.history:
        methods = " -> ".join(record.method_used.value for record in result.history)
        print(f"methods used       : {methods}")


def main() -> None:
    solver = AdaptiveHybridSolver()
    config = SolverConfig()

    examples = (
        (
            "f1: x^4 - 2x^2 = 0",
            ScalarEquation(
                function=lambda x: x**4 - 2.0 * x**2,
                derivative=lambda x: 4.0 * x**3 - 4.0 * x,
            ),
            SolverContext(x0=1.5, x1=1.0, initial_bracket=(1.0, 2.0)),
            None,
        ),
        (
            "f2: cos(x) - x = 0",
            ScalarEquation(function=lambda x: cos(x) - x),
            SolverContext(x0=0.0, x1=1.0, initial_bracket=(0.0, 1.0)),
            None,
        ),
        (
            "f3: tan(x) - x = 0",
            ScalarEquation(
                function=lambda x: tan(x) - x,
                derivative=lambda x: tan(x) ** 2,
            ),
            SolverContext(x0=4.5, x1=4.4, initial_bracket=(4.4, 4.6)),
            None,
        ),
        (
            "f4: x^(1/3) = 0",
            ScalarEquation(function=real_cube_root),
            SolverContext(initial_bracket=(-1.0, 1.0)),
            None,
        ),
        (
            "f5: (x - 1)^3 = 0",
            ScalarEquation(
                function=lambda x: (x - 1.0) ** 3,
                derivative=lambda x: 3.0 * (x - 1.0) ** 2,
            ),
            SolverContext(x0=0.0, x1=2.0, initial_bracket=(0.0, 2.0)),
            None,
        ),
        (
            "f6: x^3 - 2 = 0",
            ScalarEquation(
                function=lambda x: x**3 - 2.0,
                derivative=lambda x: 3.0 * x**2,
            ),
            SolverContext(x0=0.0, x1=2.0, initial_bracket=(0.0, 2.0)),
            None,
        ),
        (
            "f7: x^3 - 2x + 2 = 0",
            ScalarEquation(
                function=lambda x: x**3 - 2.0 * x + 2.0,
                derivative=lambda x: 3.0 * x**2 - 2.0,
            ),
            SolverContext(x0=0.0, x1=-2.0, initial_bracket=(-2.0, 0.0)),
            None,
        ),
        (
            "f8: log(x) - 1 = 0",
            ScalarEquation(
                function=lambda x: log(x) - 1.0,
                derivative=lambda x: 1.0 / x,
            ),
            SolverContext(x0=10.0, x1=2.0),
            (1.0, 4.0),
        ),
        (
            "f9: e^x - 1000 = 0",
            ScalarEquation(
                function=lambda x: exp(x) - 1000.0,
                derivative=lambda x: exp(x),
            ),
            SolverContext(x0=0.0, x1=10.0, initial_bracket=(0.0, 10.0)),
            None,
        ),
        (
            "f10: 1/x - 3 = 0",
            ScalarEquation(
                function=lambda x: 1.0 / x - 3.0,
                derivative=lambda x: -1.0 / x**2,
            ),
            SolverContext(x0=1.0, x1=0.1, initial_bracket=(0.1, 1.0)),
            None,
        ),
        (
            "f11: atan(x) = 0",
            ScalarEquation(
                function=lambda x: atan(x),
                derivative=lambda x: 1.0 / (1.0 + x**2),
            ),
            SolverContext(x0=10.0, x1=-1.0, initial_bracket=(-20.0, 20.0)),
            None,
        ),
        (
            "f12: sin(x) - 0.1 = 0",
            ScalarEquation(
                function=lambda x: sin(x) - 0.1,
                derivative=lambda x: cos(x),
            ),
            SolverContext(x0=pi / 2.0, x1=0.0, initial_bracket=(0.0, 2.0)),
            None,
        ),
        (
            "f13: x^5 - 5x + 3 = 0",
            ScalarEquation(
                function=lambda x: x**5 - 5.0 * x + 3.0,
                derivative=lambda x: 5.0 * x**4 - 5.0,
            ),
            SolverContext(x0=1.0, x1=0.0, initial_bracket=(0.0, 1.0)),
            None,
        ),
        (
            "f14: x*e^x - 1 = 0",
            ScalarEquation(
                function=lambda x: x * exp(x) - 1.0,
                derivative=lambda x: exp(x) * (x + 1.0),
            ),
            SolverContext(x0=-1.0, x1=1.0, initial_bracket=(-1.0, 1.0)),
            None,
        ),
        (
            "f15: sin(5x) - 0.2x = 0",
            ScalarEquation(
                function=lambda x: sin(5.0 * x) - 0.2 * x,
                derivative=lambda x: 5.0 * cos(5.0 * x) - 0.2,
            ),
            SolverContext(x0=0.32, x1=0.1, initial_bracket=(0.1, 0.7)),
            None,
        ),
    )

    for name, equation, context, reference_bracket in examples:
        result = solver.solve(equation, context, config)
        scipy_root = scipy_reference_root(equation, context, reference_bracket)
        print_result(name, result, scipy_root)


if __name__ == "__main__":
    main()
