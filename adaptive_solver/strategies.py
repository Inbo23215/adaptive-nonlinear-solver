from __future__ import annotations

from abc import ABC, abstractmethod

from .models import (
    EvaluationStats,
    ScalarEquation,
    SolverConfig,
    SolverMethod,
    SolverState,
    ValidationResult,
    is_finite_number,
)


class NumericalStepError(ValueError):
    """Raised when a strategy cannot produce a numerically safe raw step."""


class StepStrategy(ABC):
    @abstractmethod
    def get_method_type(self) -> SolverMethod:
        raise NotImplementedError

    @abstractmethod
    def can_apply(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
    ) -> ValidationResult:
        """Check structural availability without performing numerical evaluations."""
        raise NotImplementedError

    @abstractmethod
    def compute_step(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
        stats: EvaluationStats,
    ) -> float:
        """Compute a raw candidate and record any evaluations performed here."""
        raise NotImplementedError


class NewtonStrategy(StepStrategy):
    def get_method_type(self) -> SolverMethod:
        return SolverMethod.NEWTON

    def can_apply(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
    ) -> ValidationResult:
        if not equation.has_derivative():
            return ValidationResult.reject("Newton unavailable: derivative is not provided")
        if not is_finite_number(state.current_x) or not is_finite_number(state.current_fx):
            return ValidationResult.reject("Newton unavailable: current state is not finite")
        return ValidationResult.accept("Newton is applicable")

    def compute_step(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
        stats: EvaluationStats,
    ) -> float:
        stats.record_derivative()
        derivative_value = equation.evaluate_derivative(state.current_x)

        if not is_finite_number(derivative_value):
            raise NumericalStepError("Newton rejected: derivative is not finite")
        if abs(derivative_value) <= config.derivative_tolerance:
            raise NumericalStepError("Newton rejected: derivative is too close to zero")

        return state.current_x - state.current_fx / derivative_value


class SecantStrategy(StepStrategy):
    def get_method_type(self) -> SolverMethod:
        return SolverMethod.SECANT

    def can_apply(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
    ) -> ValidationResult:
        if state.previous_x is None or state.previous_fx is None:
            return ValidationResult.reject("Secant unavailable: previous point is missing")
        if not all(
            is_finite_number(value)
            for value in (
                state.current_x,
                state.previous_x,
                state.current_fx,
                state.previous_fx,
            )
        ):
            return ValidationResult.reject("Secant unavailable: state values are not finite")
        if state.current_x == state.previous_x:
            return ValidationResult.reject("Secant unavailable: current and previous x are equal")
        return ValidationResult.accept("Secant is applicable")

    def compute_step(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
        stats: EvaluationStats,
    ) -> float:
        denominator = state.current_fx - state.previous_fx
        if not is_finite_number(denominator):
            raise NumericalStepError("Secant rejected: denominator is not finite")
        if abs(denominator) <= config.denominator_tolerance:
            raise NumericalStepError("Secant rejected: denominator is too close to zero")

        x_delta = state.current_x - state.previous_x
        return state.current_x - state.current_fx * x_delta / denominator


class BisectionStrategy(StepStrategy):
    def get_method_type(self) -> SolverMethod:
        return SolverMethod.BISECTION

    def can_apply(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
    ) -> ValidationResult:
        if state.bracket is None:
            return ValidationResult.reject("Bisection unavailable: bracket is missing")
        if not state.bracket.is_valid():
            return ValidationResult.reject("Bisection unavailable: bracket is invalid")
        return ValidationResult.accept("Bisection is applicable")

    def compute_step(
        self,
        equation: ScalarEquation,
        state: SolverState,
        config: SolverConfig,
        stats: EvaluationStats,
    ) -> float:
        if state.bracket is None:
            raise NumericalStepError("Bisection rejected: bracket is missing")
        return (state.bracket.lower + state.bracket.upper) / 2.0
