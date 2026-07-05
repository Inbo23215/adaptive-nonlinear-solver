from __future__ import annotations

from math import cos, sqrt

import pytest

from adaptive_solver import (
    AdaptiveHybridSolver,
    ScalarEquation,
    SolverConfig,
    SolverContext,
    SolverMethod,
    TerminationReason,
)


def test_solver_converges_on_square_root_with_newton_priority() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x**2 - 2.0, lambda x: 2.0 * x),
        SolverContext(x0=1.5, x1=1.0, initial_bracket=(0.0, 2.0)),
        SolverConfig(),
    )

    assert result.converged
    assert result.root == pytest.approx(sqrt(2.0), rel=0.0, abs=1e-8)
    assert result.final_residual is not None and result.final_residual <= 1e-8
    assert result.termination_reason == TerminationReason.FUNCTION_TOLERANCE
    assert result.history[0].method_used == SolverMethod.NEWTON


def test_solver_converges_on_cos_minus_x_without_derivative() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: cos(x) - x),
        SolverContext(x0=0.0, x1=1.0, initial_bracket=(0.0, 1.0)),
        SolverConfig(),
    )

    assert result.converged
    assert result.root == pytest.approx(0.7390851332, abs=1e-8)
    assert result.history[0].method_used == SolverMethod.SECANT


def test_solver_runs_with_bracket_only_input() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x**3 - x - 2.0),
        SolverContext(initial_bracket=(1.0, 2.0)),
        SolverConfig(),
    )

    assert result.converged
    assert result.root == pytest.approx(1.5213797068, abs=1e-8)
    assert result.history[0].method_used == SolverMethod.BISECTION


def test_bracket_only_input_forces_bisection_even_when_newton_is_available() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x - 1.0, lambda x: 1.0),
        SolverContext(initial_bracket=(0.0, 2.0)),
        SolverConfig(),
    )

    assert result.converged
    assert result.root == pytest.approx(1.0)
    assert result.history[0].method_used == SolverMethod.BISECTION


def test_solver_does_not_reevaluate_accepted_candidate_in_main_loop() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x**2 - 2.0, lambda x: 2.0 * x),
        SolverContext(x0=1.5),
        SolverConfig(),
    )

    assert result.converged
    assert result.total_iterations == 3
    assert result.function_evaluations == 4
    assert result.derivative_evaluations == 3


def test_exact_root_found_after_iteration_is_reported() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x - 1.0),
        SolverContext(x0=0.0, x1=2.0),
        SolverConfig(),
    )

    assert result.converged
    assert result.root == pytest.approx(1.0)
    assert result.total_iterations == 1
    assert result.termination_reason == TerminationReason.EXACT_ROOT
    assert result.function_evaluations == 3
    assert result.derivative_evaluations == 0
