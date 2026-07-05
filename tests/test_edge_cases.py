from __future__ import annotations

from math import log

import pytest

from adaptive_solver import (
    AdaptiveHybridSolver,
    BisectionStrategy,
    EvaluationStats,
    HybridSelectionPolicy,
    RootBracket,
    ScalarEquation,
    SolverConfig,
    SolverContext,
    SolverMethod,
    SolverState,
    StepStrategy,
    TerminationReason,
    ValidationResult,
)


class SamePointStrategy(StepStrategy):
    def get_method_type(self) -> SolverMethod:
        return SolverMethod.SECANT

    def can_apply(self, equation, state, config) -> ValidationResult:
        return ValidationResult.accept("test strategy is always applicable")

    def compute_step(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
        stats: EvaluationStats,
    ) -> float:
        return state.current_x


class InvalidBracketUpdater:
    def update(
        self,
        bracket: RootBracket,
        next_x: float,
        next_fx: float,
    ) -> RootBracket:
        return RootBracket(bracket.lower, bracket.upper, 1.0, 1.0)


def test_invalid_config_returns_invalid_config_result() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x),
        SolverContext(x0=1.0),
        SolverConfig(x_tolerance=0.0),
    )

    assert not result.converged
    assert result.root is None
    assert result.termination_reason == TerminationReason.INVALID_CONFIG


def test_missing_x0_and_bracket_returns_insufficient_input() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x),
        SolverContext(),
        SolverConfig(),
    )

    assert not result.converged
    assert result.termination_reason == TerminationReason.INSUFFICIENT_INPUT


def test_x1_without_x0_returns_insufficient_input() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x),
        SolverContext(x1=1.0, initial_bracket=(-1.0, 1.0)),
        SolverConfig(),
    )

    assert not result.converged
    assert result.termination_reason == TerminationReason.INSUFFICIENT_INPUT


def test_initial_guess_outside_supplied_bracket_is_rejected() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x),
        SolverContext(x0=2.0, initial_bracket=(-1.0, 1.0)),
        SolverConfig(),
    )

    assert not result.converged
    assert result.termination_reason == TerminationReason.INVALID_BRACKET
    assert "outside" in result.message


def test_invalid_bracket_same_sign_is_rejected() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x**2 + 1.0),
        SolverContext(initial_bracket=(-1.0, 1.0)),
        SolverConfig(),
    )

    assert not result.converged
    assert result.root is None
    assert result.termination_reason == TerminationReason.INVALID_BRACKET


def test_exact_root_at_bracket_endpoint_returns_immediately() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x - 1.0),
        SolverContext(initial_bracket=(1.0, 2.0)),
        SolverConfig(),
    )

    assert result.converged
    assert result.root == pytest.approx(1.0)
    assert result.total_iterations == 0
    assert result.termination_reason == TerminationReason.EXACT_ROOT_AT_LOWER_BOUND


def test_derivative_zero_falls_back_to_bisection() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x**3 - 1.0, lambda x: 3.0 * x**2),
        SolverContext(x0=0.0, initial_bracket=(0.0, 2.0)),
        SolverConfig(),
    )

    assert result.converged
    assert result.total_iterations == 1
    assert result.termination_reason == TerminationReason.EXACT_ROOT
    assert result.function_evaluations == 4
    assert result.derivative_evaluations == 1
    assert result.history[0].method_used == SolverMethod.BISECTION
    assert any("derivative is too close" in reason for reason in result.history[0].rejection_reasons)


def test_domain_error_at_bracket_endpoint_is_evaluation_error() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: log(x) - 1.0),
        SolverContext(initial_bracket=(-1.0, 4.0)),
        SolverConfig(),
    )

    assert not result.converged
    assert result.termination_reason == TerminationReason.EVALUATION_ERROR


def test_candidate_domain_error_falls_back_to_next_strategy() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: log(x) - 1.0, lambda x: 1.0 / x),
        SolverContext(x0=10.0, x1=2.0),
        SolverConfig(),
    )

    assert result.converged
    assert result.history[0].method_used == SolverMethod.SECANT
    assert any("NEWTON: evaluation failed" in reason for reason in result.history[0].rejection_reasons)


def test_no_valid_step_without_derivative_second_guess_or_bracket() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x**2 + 1.0),
        SolverContext(x0=0.0),
        SolverConfig(),
    )

    assert not result.converged
    assert result.root == pytest.approx(0.0)
    assert result.termination_reason == TerminationReason.NO_VALID_STEP


def test_stagnation_without_bracket_returns_stagnation() -> None:
    policy = HybridSelectionPolicy((SamePointStrategy(),))
    solver = AdaptiveHybridSolver(policy=policy)

    result = solver.solve(
        ScalarEquation(lambda x: 1.0),
        SolverContext(x0=1.0),
        SolverConfig(stagnation_limit=2, max_iterations=10),
    )

    assert not result.converged
    assert result.total_iterations == 2
    assert result.termination_reason == TerminationReason.STAGNATION


def test_stagnation_with_bracket_forces_next_bisection_step() -> None:
    policy = HybridSelectionPolicy((SamePointStrategy(), BisectionStrategy()))
    solver = AdaptiveHybridSolver(policy=policy)

    result = solver.solve(
        ScalarEquation(lambda x: x - 2.0),
        SolverContext(x0=1.0, initial_bracket=(1.0, 3.0)),
        SolverConfig(stagnation_limit=1, max_iterations=5),
    )

    assert result.converged
    assert [record.method_used for record in result.history] == [
        SolverMethod.SECANT,
        SolverMethod.BISECTION,
    ]
    assert result.root == pytest.approx(2.0)


def test_forced_bisection_resets_after_bisection_step() -> None:
    policy = HybridSelectionPolicy((SamePointStrategy(), BisectionStrategy()))
    solver = AdaptiveHybridSolver(policy=policy)

    result = solver.solve(
        ScalarEquation(lambda x: x - 2.6),
        SolverContext(x0=1.0, initial_bracket=(1.0, 4.0)),
        SolverConfig(stagnation_limit=1, max_iterations=3),
    )

    assert not result.converged
    assert result.termination_reason == TerminationReason.MAX_ITERATIONS
    assert [record.method_used for record in result.history] == [
        SolverMethod.SECANT,
        SolverMethod.BISECTION,
        SolverMethod.SECANT,
    ]


def test_invalid_updated_bracket_does_not_force_bisection() -> None:
    policy = HybridSelectionPolicy((SamePointStrategy(), BisectionStrategy()))
    solver = AdaptiveHybridSolver(policy=policy, bracket_updater=InvalidBracketUpdater())

    result = solver.solve(
        ScalarEquation(lambda x: x - 0.5),
        SolverContext(x0=1.0, initial_bracket=(0.0, 2.0)),
        SolverConfig(stagnation_limit=1, max_iterations=2),
    )

    assert not result.converged
    assert result.termination_reason == TerminationReason.MAX_ITERATIONS
    assert [record.method_used for record in result.history] == [
        SolverMethod.SECANT,
        SolverMethod.SECANT,
    ]
    assert not any("BISECTION" in reason for reason in result.history[1].rejection_reasons)


def test_max_iterations_returns_max_iterations_result() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x - 0.3),
        SolverContext(initial_bracket=(0.0, 1.0)),
        SolverConfig(max_iterations=1),
    )

    assert not result.converged
    assert result.total_iterations == 1
    assert result.termination_reason == TerminationReason.MAX_ITERATIONS


def test_bracket_tolerance_is_reported_separately() -> None:
    result = AdaptiveHybridSolver().solve(
        ScalarEquation(lambda x: x - 0.3),
        SolverContext(initial_bracket=(0.0, 1.0)),
        SolverConfig(x_tolerance=0.5, f_tolerance=1e-12),
    )

    assert result.converged
    assert result.termination_reason == TerminationReason.BRACKET_TOLERANCE
