from __future__ import annotations

from scipy.optimize import root_scalar

from adaptive_solver import AdaptiveHybridSolver, ScalarEquation, SolverConfig, SolverContext
from benchmarks import BENCHMARK_CASES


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

    for case in BENCHMARK_CASES:
        result = solver.solve(case.equation, case.context, config)
        scipy_root = scipy_reference_root(
            case.equation,
            case.context,
            case.reference_bracket,
        )
        print_result(f"{case.problem_id}: {case.label}", result, scipy_root)


if __name__ == "__main__":
    main()
