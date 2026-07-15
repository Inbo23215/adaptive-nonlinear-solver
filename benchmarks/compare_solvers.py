from __future__ import annotations

from dataclasses import dataclass

from adaptive_solver import (
    AdaptiveHybridSolver,
    ScalarEquation,
    SolverConfig,
    SolverMethod,
    SolverResult,
)
from conventional_solver import ConventionalHybridSolver

from .cases import BENCHMARK_CASES, BenchmarkCase


@dataclass
class ExternalEvaluationCounter:
    function_evaluations: int = 0
    derivative_evaluations: int = 0

    def wrap(self, equation: ScalarEquation) -> ScalarEquation:
        def function(x: float) -> float:
            self.function_evaluations += 1
            return equation.evaluate(x)

        derivative = None
        if equation.has_derivative():
            def derivative(x: float) -> float:
                self.derivative_evaluations += 1
                return equation.evaluate_derivative(x)

        return ScalarEquation(function=function, derivative=derivative)


@dataclass(frozen=True)
class BenchmarkRun:
    case: BenchmarkCase
    framework: str
    result: SolverResult
    root_error: float | None
    method_trace: str


def standard_config() -> SolverConfig:
    return SolverConfig(
        x_tolerance=1e-10,
        f_tolerance=1e-10,
        derivative_tolerance=1e-12,
        denominator_tolerance=1e-12,
        max_iterations=100,
        stagnation_limit=5,
        max_step_factor=100.0,
    )


def compress_methods(result: SolverResult) -> str:
    if not result.history:
        return "None"

    groups: list[tuple[SolverMethod, int]] = []
    for record in result.history:
        if groups and groups[-1][0] == record.method_used:
            method, count = groups[-1]
            groups[-1] = (method, count + 1)
        else:
            groups.append((record.method_used, 1))

    return " -> ".join(
        method.value if count == 1 else f"{method.value}x{count}"
        for method, count in groups
    )


def run_one(
    case: BenchmarkCase,
    framework: str,
    solver: AdaptiveHybridSolver | ConventionalHybridSolver,
    config: SolverConfig,
) -> BenchmarkRun:
    counter = ExternalEvaluationCounter()
    counted_equation = counter.wrap(case.equation)
    result = solver.solve(counted_equation, case.context, config)

    if result.function_evaluations != counter.function_evaluations:
        raise AssertionError(
            f"{case.problem_id} {framework}: internal/external function counts disagree"
        )
    if result.derivative_evaluations != counter.derivative_evaluations:
        raise AssertionError(
            f"{case.problem_id} {framework}: internal/external derivative counts disagree"
        )

    root_error = None if result.root is None else abs(result.root - case.reference_root)
    return BenchmarkRun(
        case=case,
        framework=framework,
        result=result,
        root_error=root_error,
        method_trace=compress_methods(result),
    )


def run_all(config: SolverConfig | None = None) -> tuple[BenchmarkRun, ...]:
    cfg = config or standard_config()
    adaptive = AdaptiveHybridSolver()
    conventional = ConventionalHybridSolver()
    runs: list[BenchmarkRun] = []
    for case in BENCHMARK_CASES:
        runs.append(run_one(case, "Conventional", conventional, cfg))
        runs.append(run_one(case, "Adaptive", adaptive, cfg))
    return tuple(runs)


def _scientific(value: float | None) -> str:
    if value is None:
        return "---"
    if value == 0.0:
        return "0"
    return f"{value:.3e}"


def main() -> None:
    print(
        "problem,framework,converged,root,iterations,function_evaluations,"
        "derivative_evaluations,residual,root_error,termination,methods"
    )
    for run in run_all():
        result = run.result
        print(
            ",".join(
                (
                    run.case.problem_id,
                    run.framework,
                    str(result.converged),
                    "---" if result.root is None else f"{result.root:.16g}",
                    str(result.total_iterations),
                    str(result.function_evaluations),
                    str(result.derivative_evaluations),
                    _scientific(result.final_residual),
                    _scientific(run.root_error),
                    result.termination_reason.value,
                    run.method_trace,
                )
            )
        )


if __name__ == "__main__":
    main()
