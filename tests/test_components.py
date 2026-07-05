from __future__ import annotations

import pytest

from adaptive_solver import (
    BisectionStrategy,
    BracketUpdater,
    EvaluationStats,
    HybridSelectionPolicy,
    NewtonStrategy,
    RootBracket,
    ScalarEquation,
    SecantStrategy,
    SolverConfig,
    SolverMethod,
    SolverState,
)


def test_newton_strategy_computes_one_step() -> None:
    equation = ScalarEquation(lambda x: x**2 - 2.0, lambda x: 2.0 * x)
    state = SolverState(current_x=1.5, current_fx=0.25)
    stats = EvaluationStats()

    strategy = NewtonStrategy()
    assert strategy.can_apply(equation, state, SolverConfig()).accepted

    candidate = strategy.compute_step(equation, state, SolverConfig(), stats)

    assert candidate == pytest.approx(1.4166666666666667)
    assert stats.derivative_evaluations == 1


def test_secant_strategy_computes_one_step() -> None:
    equation = ScalarEquation(lambda x: x**2 - 2.0)
    state = SolverState(
        current_x=2.0,
        current_fx=2.0,
        previous_x=1.0,
        previous_fx=-1.0,
    )

    candidate = SecantStrategy().compute_step(equation, state, SolverConfig(), EvaluationStats())

    assert candidate == pytest.approx(1.3333333333333333)


def test_bisection_strategy_computes_midpoint() -> None:
    bracket = RootBracket(lower=1.0, upper=2.0, f_lower=-1.0, f_upper=2.0)
    state = SolverState(current_x=1.0, current_fx=-1.0, bracket=bracket)

    candidate = BisectionStrategy().compute_step(
        ScalarEquation(lambda x: x**2 - 2.0),
        state,
        SolverConfig(),
        EvaluationStats(),
    )

    assert candidate == pytest.approx(1.5)


def test_policy_falls_back_from_newton_to_secant() -> None:
    equation = ScalarEquation(lambda x: x**3 - 1.0, lambda x: 3.0 * x**2)
    state = SolverState(
        current_x=0.0,
        current_fx=-1.0,
        previous_x=2.0,
        previous_fx=7.0,
        bracket=RootBracket(0.0, 2.0, -1.0, 7.0),
    )
    policy = HybridSelectionPolicy((NewtonStrategy(), SecantStrategy(), BisectionStrategy()))

    selection = policy.select_valid_step(equation, state, SolverConfig(), EvaluationStats())

    assert selection.succeeded()
    assert selection.candidate is not None
    assert selection.candidate.method == SolverMethod.SECANT
    assert any("derivative is too close" in reason for reason in selection.rejection_reasons)


def test_policy_falls_back_to_bisection_when_secant_leaves_bracket() -> None:
    equation = ScalarEquation(lambda x: x - 1.5)
    state = SolverState(
        current_x=1.2,
        current_fx=0.10,
        previous_x=1.3,
        previous_fx=0.11,
        bracket=RootBracket(1.0, 2.0, -0.5, 0.5),
    )
    policy = HybridSelectionPolicy((NewtonStrategy(), SecantStrategy(), BisectionStrategy()))

    selection = policy.select_valid_step(equation, state, SolverConfig(), EvaluationStats())

    assert selection.succeeded()
    assert selection.candidate is not None
    assert selection.candidate.method == SolverMethod.BISECTION
    assert selection.candidate.value == pytest.approx(1.5)


def test_policy_selects_first_valid_candidate_by_priority_not_best_residual() -> None:
    equation = ScalarEquation(lambda x: x - 1.0, lambda x: 10.0)
    state = SolverState(
        current_x=0.0,
        current_fx=-1.0,
        previous_x=2.0,
        previous_fx=1.0,
    )
    policy = HybridSelectionPolicy((NewtonStrategy(), SecantStrategy(), BisectionStrategy()))

    selection = policy.select_valid_step(equation, state, SolverConfig(), EvaluationStats())

    assert selection.succeeded()
    assert selection.candidate is not None
    assert selection.candidate.method == SolverMethod.NEWTON
    assert selection.candidate.value == pytest.approx(0.1)
    assert selection.candidate.fx == pytest.approx(-0.9)


def test_policy_reads_forced_bisection_from_state() -> None:
    equation = ScalarEquation(lambda x: x - 1.0, lambda x: 10.0)
    state = SolverState(
        current_x=0.0,
        current_fx=-1.0,
        previous_x=2.0,
        previous_fx=1.0,
        bracket=RootBracket(0.0, 2.0, -1.0, 1.0),
        force_bisection_next=True,
    )
    policy = HybridSelectionPolicy((NewtonStrategy(), SecantStrategy(), BisectionStrategy()))

    selection = policy.select_valid_step(equation, state, SolverConfig(), EvaluationStats())

    assert selection.succeeded()
    assert selection.candidate is not None
    assert selection.candidate.method == SolverMethod.BISECTION
    assert selection.candidate.value == pytest.approx(1.0)


def test_bracket_updater_keeps_sign_change_interval() -> None:
    bracket = RootBracket(lower=1.0, upper=2.0, f_lower=-1.0, f_upper=2.0)

    updated = BracketUpdater().update(bracket, next_x=1.5, next_fx=0.25)

    assert updated.lower == pytest.approx(1.0)
    assert updated.upper == pytest.approx(1.5)
    assert updated.f_lower == pytest.approx(-1.0)
    assert updated.f_upper == pytest.approx(0.25)
