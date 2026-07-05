from __future__ import annotations

from collections.abc import Sequence

from .models import (
    EvaluationStats,
    RootBracket,
    ScalarEquation,
    SolverConfig,
    SolverMethod,
    SolverState,
    StepCandidate,
    StepSelectionResult,
    ValidationResult,
    is_finite_number,
)
from .strategies import NumericalStepError, StepStrategy


NUMERICAL_ERRORS = (
    ArithmeticError,
    OverflowError,
    ValueError,
    ZeroDivisionError,
    TypeError,
)
STEP_ERRORS = (NumericalStepError,) + NUMERICAL_ERRORS


class StepValidator:
    def validate_x(
        self,
        candidate_x: float,
        state: SolverState,
        config: SolverConfig,
    ) -> ValidationResult:
        if not is_finite_number(candidate_x):
            return ValidationResult.reject("candidate rejected: x is not finite")

        if state.bracket is not None:
            lower = min(state.bracket.lower, state.bracket.upper)
            upper = max(state.bracket.lower, state.bracket.upper)
            if candidate_x < lower or candidate_x > upper:
                return ValidationResult.reject("candidate rejected: x is outside bracket")
        else:
            step_size = abs(candidate_x - state.current_x)
            allowed_step = config.max_step_factor * (1.0 + abs(state.current_x))
            if step_size > allowed_step:
                return ValidationResult.reject("candidate rejected: step is too large without bracket")

        return ValidationResult.accept("candidate x passed pre-validation")

    def validate_fx(self, candidate_fx: float) -> ValidationResult:
        if not is_finite_number(candidate_fx):
            return ValidationResult.reject("candidate rejected: f(x) is not finite")
        return ValidationResult.accept("candidate f(x) passed post-validation")


class BracketUpdater:
    def update(
        self,
        bracket: RootBracket,
        next_x: float,
        next_fx: float,
    ) -> RootBracket:
        if next_fx == 0.0:
            return RootBracket(next_x, next_x, next_fx, next_fx)

        if bracket.f_lower == 0.0:
            return RootBracket(bracket.lower, bracket.lower, bracket.f_lower, bracket.f_lower)

        if bracket.f_upper == 0.0:
            return RootBracket(bracket.upper, bracket.upper, bracket.f_upper, bracket.f_upper)

        if bracket.f_lower * next_fx < 0.0:
            return RootBracket(bracket.lower, next_x, bracket.f_lower, next_fx)

        return RootBracket(next_x, bracket.upper, next_fx, bracket.f_upper)


class HybridSelectionPolicy:
    def __init__(
        self,
        strategies: Sequence[StepStrategy],
        validator: StepValidator | None = None,
    ) -> None:
        if not strategies:
            raise ValueError("at least one strategy is required")
        self._strategies = tuple(strategies)
        self._validator = validator or StepValidator()

    def select_valid_step(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
        stats: EvaluationStats,
    ) -> StepSelectionResult:
        attempted_methods: list[SolverMethod] = []
        rejection_reasons: list[str] = []

        for strategy in self._ordered_strategies(state):
            method = strategy.get_method_type()
            attempted_methods.append(method)

            applicability = strategy.can_apply(equation, state, config)
            if not applicability.accepted:
                rejection_reasons.append(f"{method.value}: {applicability.reason}")
                continue

            try:
                candidate_x = strategy.compute_step(equation, state, config, stats)
            except STEP_ERRORS as error:
                rejection_reasons.append(f"{method.value}: {error}")
                continue

            pre_validation = self._validator.validate_x(candidate_x, state, config)
            if not pre_validation.accepted:
                rejection_reasons.append(f"{method.value}: {pre_validation.reason}")
                continue

            try:
                stats.record_function()
                candidate_fx = equation.evaluate(candidate_x)
            except NUMERICAL_ERRORS as error:
                rejection_reasons.append(f"{method.value}: evaluation failed: {error}")
                continue

            post_validation = self._validator.validate_fx(candidate_fx)
            if not post_validation.accepted:
                rejection_reasons.append(f"{method.value}: {post_validation.reason}")
                continue

            reason = f"{method.value} accepted: first valid strategy in priority order"
            return StepSelectionResult(
                candidate=StepCandidate(
                    value=candidate_x,
                    fx=candidate_fx,
                    method=method,
                    selection_reason=reason,
                ),
                attempted_methods=tuple(attempted_methods),
                rejection_reasons=tuple(rejection_reasons),
            )

        return StepSelectionResult(
            candidate=None,
            attempted_methods=tuple(attempted_methods),
            rejection_reasons=tuple(rejection_reasons),
        )

    def _ordered_strategies(self, state: SolverState) -> tuple[StepStrategy, ...]:
        if not state.force_bisection_next:
            return self._strategies

        bisection = [
            strategy
            for strategy in self._strategies
            if strategy.get_method_type() == SolverMethod.BISECTION
        ]
        others = [
            strategy
            for strategy in self._strategies
            if strategy.get_method_type() != SolverMethod.BISECTION
        ]
        return tuple(bisection + others)
