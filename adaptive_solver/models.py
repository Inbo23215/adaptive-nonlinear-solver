from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Callable


ScalarFunction = Callable[[float], float]


class SolverMethod(str, Enum):
    NEWTON = "NEWTON"
    SECANT = "SECANT"
    BISECTION = "BISECTION"


class TerminationReason(str, Enum):
    EXACT_ROOT = "EXACT_ROOT"
    EXACT_ROOT_AT_LOWER_BOUND = "EXACT_ROOT_AT_LOWER_BOUND"
    EXACT_ROOT_AT_UPPER_BOUND = "EXACT_ROOT_AT_UPPER_BOUND"
    FUNCTION_TOLERANCE = "FUNCTION_TOLERANCE"
    BRACKET_TOLERANCE = "BRACKET_TOLERANCE"
    INVALID_CONFIG = "INVALID_CONFIG"
    INSUFFICIENT_INPUT = "INSUFFICIENT_INPUT"
    INVALID_BRACKET = "INVALID_BRACKET"
    EVALUATION_ERROR = "EVALUATION_ERROR"
    NO_VALID_STEP = "NO_VALID_STEP"
    STAGNATION = "STAGNATION"
    MAX_ITERATIONS = "MAX_ITERATIONS"


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    reason: str = ""

    @staticmethod
    def accept(reason: str = "accepted") -> "ValidationResult":
        return ValidationResult(True, reason)

    @staticmethod
    def reject(reason: str) -> "ValidationResult":
        return ValidationResult(False, reason)


@dataclass
class EvaluationStats:
    function_evaluations: int = 0
    derivative_evaluations: int = 0

    def record_function(self) -> None:
        self.function_evaluations += 1

    def record_derivative(self) -> None:
        self.derivative_evaluations += 1


@dataclass(frozen=True)
class ScalarEquation:
    function: ScalarFunction
    derivative: ScalarFunction | None = None

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise TypeError("function must be callable")
        if self.derivative is not None and not callable(self.derivative):
            raise TypeError("derivative must be callable when provided")

    def evaluate(self, x: float) -> float:
        return float(self.function(x))

    def evaluate_derivative(self, x: float) -> float:
        if self.derivative is None:
            raise ValueError("derivative is not provided")
        return float(self.derivative(x))

    def has_derivative(self) -> bool:
        return self.derivative is not None


@dataclass(frozen=True)
class SolverContext:
    x0: float | None = None
    x1: float | None = None
    initial_bracket: tuple[float, float] | None = None


@dataclass(frozen=True)
class SolverConfig:
    x_tolerance: float = 1e-10
    f_tolerance: float = 1e-10
    derivative_tolerance: float = 1e-12
    denominator_tolerance: float = 1e-12
    max_iterations: int = 100
    stagnation_limit: int = 5
    max_step_factor: float = 100.0

    def validate(self) -> ValidationResult:
        positive_float_fields = {
            "x_tolerance": self.x_tolerance,
            "f_tolerance": self.f_tolerance,
            "derivative_tolerance": self.derivative_tolerance,
            "denominator_tolerance": self.denominator_tolerance,
            "max_step_factor": self.max_step_factor,
        }
        for name, value in positive_float_fields.items():
            if not is_finite_number(value) or value <= 0.0:
                return ValidationResult.reject(f"{name} must be a positive finite number")

        if not isinstance(self.max_iterations, int) or self.max_iterations <= 0:
            return ValidationResult.reject("max_iterations must be a positive integer")

        if not isinstance(self.stagnation_limit, int) or self.stagnation_limit <= 0:
            return ValidationResult.reject("stagnation_limit must be a positive integer")

        return ValidationResult.accept("configuration is valid")


@dataclass(frozen=True)
class RootBracket:
    lower: float
    upper: float
    f_lower: float
    f_upper: float

    def width(self) -> float:
        return abs(self.upper - self.lower)

    def is_valid(self) -> bool:
        if self.lower > self.upper:
            return False
        if not all(
            is_finite_number(value)
            for value in (self.lower, self.upper, self.f_lower, self.f_upper)
        ):
            return False
        return self.f_lower == 0.0 or self.f_upper == 0.0 or self.f_lower * self.f_upper <= 0.0


@dataclass(frozen=True)
class SolverState:
    current_x: float
    current_fx: float
    previous_x: float | None = None
    previous_fx: float | None = None
    bracket: RootBracket | None = None
    iteration: int = 0
    stagnation_count: int = 0
    force_bisection_next: bool = False

    def next_state(
        self,
        next_x: float,
        next_fx: float,
        new_bracket: RootBracket | None,
        new_stagnation_count: int,
        force_bisection_next: bool = False,
    ) -> "SolverState":
        return SolverState(
            current_x=next_x,
            current_fx=next_fx,
            previous_x=self.current_x,
            previous_fx=self.current_fx,
            bracket=new_bracket,
            iteration=self.iteration + 1,
            stagnation_count=new_stagnation_count,
            force_bisection_next=force_bisection_next,
        )


@dataclass(frozen=True)
class StepCandidate:
    value: float
    fx: float
    method: SolverMethod
    selection_reason: str


@dataclass(frozen=True)
class StepSelectionResult:
    candidate: StepCandidate | None
    attempted_methods: tuple[SolverMethod, ...]
    rejection_reasons: tuple[str, ...]

    def succeeded(self) -> bool:
        return self.candidate is not None


@dataclass(frozen=True)
class IterationRecord:
    iteration: int
    x_before: float
    fx_before: float
    x_after: float
    fx_after: float
    method_used: SolverMethod
    bracket_after: RootBracket | None
    selection_reason: str
    rejection_reasons: tuple[str, ...]


@dataclass(frozen=True)
class SolverResult:
    root: float | None
    converged: bool
    total_iterations: int
    final_residual: float | None
    function_evaluations: int
    derivative_evaluations: int
    termination_reason: TerminationReason
    history: tuple[IterationRecord, ...]
    message: str = ""


def is_finite_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False
