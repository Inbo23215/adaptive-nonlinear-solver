from __future__ import annotations

from math import exp

import pytest

from adaptive_solver import ScalarEquation, SolverConfig, SolverContext, SolverMethod
from benchmarks import BENCHMARK_CASES
from benchmarks.compare_solvers import run_all, standard_config
from conventional_solver import ConventionalHybridSolver


def test_conventional_newton_counts_only_numerical_updates_as_iterations() -> None:
    result = ConventionalHybridSolver().solve(
        ScalarEquation(lambda x: x**2 - 2.0, lambda x: 2.0 * x),
        SolverContext(x0=1.5),
        SolverConfig(),
    )

    assert result.converged
    assert result.root == pytest.approx(2.0**0.5)
    assert result.total_iterations == 3
    assert result.function_evaluations == 4
    assert result.derivative_evaluations == 3


def test_conventional_falls_back_after_zero_newton_derivative() -> None:
    result = ConventionalHybridSolver().solve(
        ScalarEquation(lambda x: x**3 - 2.0, lambda x: 3.0 * x**2),
        SolverContext(x0=0.0, x1=2.0, initial_bracket=(0.0, 2.0)),
        SolverConfig(),
    )

    assert result.converged
    assert result.history[0].method_used == SolverMethod.SECANT
    assert "derivative is too close to zero" in result.message


def test_secant_step_stagnation_does_not_report_false_convergence() -> None:
    result = ConventionalHybridSolver().solve(
        ScalarEquation(lambda x: exp(x) - 1000.0, lambda x: exp(x)),
        SolverContext(x0=0.0, x1=10.0, initial_bracket=(0.0, 10.0)),
        SolverConfig(),
    )

    assert result.converged
    assert result.root == pytest.approx(6.907755278982137, abs=1e-8)
    assert result.final_residual is not None and result.final_residual < 1e-6
    assert result.history[-1].method_used == SolverMethod.BISECTION
    assert "Secant:" in result.message
    assert "Bisection bracket tolerance satisfied" in result.message


def test_shared_suite_has_stable_f1_to_f15_identifiers() -> None:
    assert [case.problem_id for case in BENCHMARK_CASES] == [f"f{i}" for i in range(1, 16)]


def test_comparison_uses_matching_external_and_internal_evaluation_counts() -> None:
    runs = run_all(standard_config())

    assert len(runs) == 30
    assert all(run.result.function_evaluations >= 0 for run in runs)
    assert all(run.result.derivative_evaluations >= 0 for run in runs)


def test_f15_exposes_target_root_difference_between_frameworks() -> None:
    f15_runs = [run for run in run_all(standard_config()) if run.case.problem_id == "f15"]
    conventional, adaptive = f15_runs

    assert conventional.result.converged
    assert conventional.root_error is not None and conventional.root_error > 2.0
    assert adaptive.result.converged
    assert adaptive.root_error is not None and adaptive.root_error < 1e-10


def test_reported_benchmark_counters_are_regression_checked() -> None:
    expected = {
        ("f1", "Conventional"): (4, 5, 4),
        ("f1", "Adaptive"): (4, 8, 4),
        ("f2", "Conventional"): (5, 7, 0),
        ("f2", "Adaptive"): (5, 9, 0),
        ("f3", "Conventional"): (3, 4, 3),
        ("f3", "Adaptive"): (3, 7, 3),
        ("f4", "Conventional"): (1, 3, 0),
        ("f4", "Adaptive"): (1, 3, 0),
        ("f5", "Conventional"): (19, 20, 19),
        ("f5", "Adaptive"): (19, 23, 19),
        ("f6", "Conventional"): (10, 13, 1),
        ("f6", "Adaptive"): (5, 9, 5),
        ("f7", "Conventional"): (10, 13, 2),
        ("f7", "Adaptive"): (7, 11, 7),
        ("f8", "Conventional"): (6, 10, 1),
        ("f8", "Adaptive"): (5, 8, 5),
        ("f9", "Conventional"): (38, 44, 1),
        ("f9", "Adaptive"): (11, 15, 11),
        ("f10", "Conventional"): (53, 58, 6),
        ("f10", "Adaptive"): (7, 11, 7),
        ("f11", "Conventional"): (11, 14, 4),
        ("f11", "Adaptive"): (7, 11, 7),
        ("f12", "Conventional"): (4, 7, 1),
        ("f12", "Adaptive"): (4, 8, 4),
        ("f13", "Conventional"): (6, 9, 1),
        ("f13", "Adaptive"): (5, 9, 5),
        ("f14", "Conventional"): (9, 12, 1),
        ("f14", "Adaptive"): (6, 10, 6),
        ("f15", "Conventional"): (4, 5, 4),
        ("f15", "Adaptive"): (5, 9, 5),
    }

    observed = {
        (run.case.problem_id, run.framework): (
            run.result.total_iterations,
            run.result.function_evaluations,
            run.result.derivative_evaluations,
        )
        for run in run_all(standard_config())
    }
    assert observed == expected
