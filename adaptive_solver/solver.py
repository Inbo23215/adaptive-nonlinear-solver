from __future__ import annotations

from .hybrid import BracketUpdater, HybridSelectionPolicy, NUMERICAL_ERRORS
from .models import (
    EvaluationStats,
    IterationRecord,
    RootBracket,
    ScalarEquation,
    SolverConfig,
    SolverContext,
    SolverMethod,
    SolverResult,
    SolverState,
    TerminationReason,
    is_finite_number,
)
from .strategies import BisectionStrategy, NewtonStrategy, SecantStrategy


class AdaptiveHybridSolver:
    def __init__(
        self,
        policy: HybridSelectionPolicy | None = None,
        bracket_updater: BracketUpdater | None = None,
    ) -> None:
        self._policy = policy or HybridSelectionPolicy(
            strategies=(NewtonStrategy(), SecantStrategy(), BisectionStrategy())
        )
        self._bracket_updater = bracket_updater or BracketUpdater()

    def solve(
        self,
        equation: ScalarEquation,
        context: SolverContext,
        config: SolverConfig | None = None,
    ) -> SolverResult:
        cfg = config or SolverConfig()
        stats = EvaluationStats()
        history: list[IterationRecord] = []

        config_validation = cfg.validate()
        if not config_validation.accepted:
            return self._early_failure(
                TerminationReason.INVALID_CONFIG,
                config_validation.reason,
                stats,
            )

        context_validation = self._validate_context(context)
        if context_validation is not None:
            return self._early_failure(context_validation[0], context_validation[1], stats)

        try:
            bracket = self._initialize_bracket(equation, context, stats)
        except NUMERICAL_ERRORS as error:
            return self._early_failure(
                TerminationReason.EVALUATION_ERROR,
                f"failed to evaluate bracket endpoints: {error}",
                stats,
            )

        if bracket is not None:
            bracket_failure = self._validate_initialized_bracket(bracket, stats)
            if bracket_failure is not None:
                return bracket_failure

            endpoint_result = self._result_for_endpoint_root(bracket, stats)
            if endpoint_result is not None:
                return endpoint_result

        try:
            state = self._initialize_state(equation, context, bracket, stats)
        except NUMERICAL_ERRORS as error:
            return self._early_failure(
                TerminationReason.EVALUATION_ERROR,
                f"failed to evaluate initial state: {error}",
                stats,
            )

        state_failure = self._validate_initialized_state(state, stats)
        if state_failure is not None:
            return state_failure

        initial_reason = self._convergence_reason(state, cfg)
        if initial_reason is not None:
            return self._result_from_state(
                state=state,
                stats=stats,
                history=history,
                converged=True,
                reason=initial_reason,
                message="initial state already satisfies convergence criteria",
            )

        while state.iteration < cfg.max_iterations:
            selection = self._policy.select_valid_step(
                equation=equation,
                state=state,
                config=cfg,
                stats=stats,
            )

            if not selection.succeeded() or selection.candidate is None:
                return self._result_from_state(
                    state=state,
                    stats=stats,
                    history=history,
                    converged=False,
                    reason=TerminationReason.NO_VALID_STEP,
                    message="; ".join(selection.rejection_reasons),
                )

            candidate = selection.candidate
            new_bracket = (
                self._bracket_updater.update(state.bracket, candidate.value, candidate.fx)
                if state.bracket is not None
                else None
            )

            stagnation_count = self._calculate_stagnation_count(
                old_state=state,
                new_x=candidate.value,
                new_fx=candidate.fx,
                config=cfg,
            )

            forced_bisection_completed = (
                state.force_bisection_next and candidate.method == SolverMethod.BISECTION
            )
            if forced_bisection_completed:
                force_bisection_next = False
            else:
                force_bisection_next = (
                    stagnation_count >= cfg.stagnation_limit
                    and new_bracket is not None
                    and new_bracket.is_valid()
                )

            new_state = state.next_state(
                next_x=candidate.value,
                next_fx=candidate.fx,
                new_bracket=new_bracket,
                new_stagnation_count=stagnation_count,
                force_bisection_next=force_bisection_next,
            )

            history.append(
                IterationRecord(
                    iteration=new_state.iteration,
                    x_before=state.current_x,
                    fx_before=state.current_fx,
                    x_after=new_state.current_x,
                    fx_after=new_state.current_fx,
                    method_used=candidate.method,
                    bracket_after=new_state.bracket,
                    selection_reason=candidate.selection_reason,
                    rejection_reasons=selection.rejection_reasons,
                )
            )

            convergence_reason = self._convergence_reason(new_state, cfg)
            if convergence_reason is not None:
                return self._result_from_state(
                    state=new_state,
                    stats=stats,
                    history=history,
                    converged=True,
                    reason=convergence_reason,
                    message="solver converged",
                )

            if new_state.stagnation_count >= cfg.stagnation_limit and new_state.bracket is None:
                return self._result_from_state(
                    state=new_state,
                    stats=stats,
                    history=history,
                    converged=False,
                    reason=TerminationReason.STAGNATION,
                    message="step size stagnated while residual remained above tolerance",
                )

            state = new_state

        return self._result_from_state(
            state=state,
            stats=stats,
            history=history,
            converged=False,
            reason=TerminationReason.MAX_ITERATIONS,
            message="maximum number of iterations reached",
        )

    def _validate_context(
        self,
        context: SolverContext,
    ) -> tuple[TerminationReason, str] | None:
        if context.x0 is None and context.initial_bracket is None:
            return (
                TerminationReason.INSUFFICIENT_INPUT,
                "provide x0 or an initial bracket",
            )

        if context.x0 is None and context.x1 is not None:
            return (
                TerminationReason.INSUFFICIENT_INPUT,
                "x1 is only a secondary secant guess and requires x0",
            )

        for name, value in (("x0", context.x0), ("x1", context.x1)):
            if value is not None and not is_finite_number(value):
                return (TerminationReason.INSUFFICIENT_INPUT, f"{name} must be finite")

        if context.initial_bracket is not None:
            if not hasattr(context.initial_bracket, "__len__") or len(context.initial_bracket) != 2:
                return (TerminationReason.INVALID_BRACKET, "bracket must contain two endpoints")
            lower, upper = context.initial_bracket
            if not is_finite_number(lower) or not is_finite_number(upper):
                return (TerminationReason.INVALID_BRACKET, "bracket endpoints must be finite")
            if lower >= upper:
                return (TerminationReason.INVALID_BRACKET, "bracket must satisfy lower < upper")
            if context.x0 is not None and not (lower <= context.x0 <= upper):
                return (
                    TerminationReason.INVALID_BRACKET,
                    "initial guess is outside the supplied bracket",
                )

        return None

    def _initialize_bracket(
        self,
        equation: ScalarEquation,
        context: SolverContext,
        stats: EvaluationStats,
    ) -> RootBracket | None:
        if context.initial_bracket is None:
            return None

        lower, upper = context.initial_bracket
        f_lower = self._evaluate(equation, lower, stats)
        f_upper = self._evaluate(equation, upper, stats)

        return RootBracket(lower=lower, upper=upper, f_lower=f_lower, f_upper=f_upper)

    def _initialize_state(
        self,
        equation: ScalarEquation,
        context: SolverContext,
        bracket: RootBracket | None,
        stats: EvaluationStats,
    ) -> SolverState:
        if context.x0 is not None:
            current_fx = self._evaluate(equation, context.x0, stats)

            previous_x = context.x1
            previous_fx = None
            if previous_x is not None:
                previous_fx = self._evaluate(equation, previous_x, stats)

            return SolverState(
                current_x=context.x0,
                current_fx=current_fx,
                previous_x=previous_x,
                previous_fx=previous_fx,
                bracket=bracket,
            )

        if bracket is None:
            raise ValueError("cannot initialize state without x0 or bracket")

        return SolverState(
            current_x=bracket.lower,
            current_fx=bracket.f_lower,
            previous_x=None,
            previous_fx=None,
            bracket=bracket,
            force_bisection_next=True,
        )

    def _validate_initialized_bracket(
        self,
        bracket: RootBracket,
        stats: EvaluationStats,
    ) -> SolverResult | None:
        if not is_finite_number(bracket.f_lower) or not is_finite_number(bracket.f_upper):
            return self._early_failure(
                TerminationReason.INVALID_BRACKET,
                "function values at bracket endpoints must be finite",
                stats,
            )

        if bracket.f_lower * bracket.f_upper > 0.0:
            return self._early_failure(
                TerminationReason.INVALID_BRACKET,
                "bracket endpoints must have opposite signs or contain an endpoint root",
                stats,
            )

        return None

    def _result_for_endpoint_root(
        self,
        bracket: RootBracket,
        stats: EvaluationStats,
    ) -> SolverResult | None:
        if bracket.f_lower == 0.0:
            return SolverResult(
                root=bracket.lower,
                converged=True,
                total_iterations=0,
                final_residual=0.0,
                function_evaluations=stats.function_evaluations,
                derivative_evaluations=stats.derivative_evaluations,
                termination_reason=TerminationReason.EXACT_ROOT_AT_LOWER_BOUND,
                history=(),
                message="exact root found at lower bracket endpoint",
            )

        if bracket.f_upper == 0.0:
            return SolverResult(
                root=bracket.upper,
                converged=True,
                total_iterations=0,
                final_residual=0.0,
                function_evaluations=stats.function_evaluations,
                derivative_evaluations=stats.derivative_evaluations,
                termination_reason=TerminationReason.EXACT_ROOT_AT_UPPER_BOUND,
                history=(),
                message="exact root found at upper bracket endpoint",
            )

        return None

    def _validate_initialized_state(
        self,
        state: SolverState,
        stats: EvaluationStats,
    ) -> SolverResult | None:
        if not is_finite_number(state.current_fx):
            return self._early_failure(
                TerminationReason.EVALUATION_ERROR,
                "initial f(x) is not finite",
                stats,
            )

        if state.previous_fx is not None and not is_finite_number(state.previous_fx):
            return self._early_failure(
                TerminationReason.EVALUATION_ERROR,
                "secondary guess f(x1) is not finite",
                stats,
            )

        return None

    def _convergence_reason(
        self,
        state: SolverState,
        config: SolverConfig,
    ) -> TerminationReason | None:
        if state.current_fx == 0.0:
            return TerminationReason.EXACT_ROOT

        if abs(state.current_fx) <= config.f_tolerance:
            return TerminationReason.FUNCTION_TOLERANCE

        if state.bracket is not None and state.iteration > 0:
            scaled_tolerance = config.x_tolerance * (1.0 + abs(state.current_x))
            if state.bracket.width() <= scaled_tolerance:
                return TerminationReason.BRACKET_TOLERANCE

        return None

    def _calculate_stagnation_count(
        self,
        old_state: SolverState,
        new_x: float,
        new_fx: float,
        config: SolverConfig,
    ) -> int:
        scaled_tolerance = config.x_tolerance * (1.0 + abs(new_x))
        step_is_tiny = abs(new_x - old_state.current_x) <= scaled_tolerance
        residual_is_large = abs(new_fx) > config.f_tolerance

        if step_is_tiny and residual_is_large:
            return old_state.stagnation_count + 1

        return 0

    def _evaluate(
        self,
        equation: ScalarEquation,
        x: float,
        stats: EvaluationStats,
    ) -> float:
        stats.record_function()
        return equation.evaluate(x)

    def _early_failure(
        self,
        reason: TerminationReason,
        message: str,
        stats: EvaluationStats,
    ) -> SolverResult:
        return SolverResult(
            root=None,
            converged=False,
            total_iterations=0,
            final_residual=None,
            function_evaluations=stats.function_evaluations,
            derivative_evaluations=stats.derivative_evaluations,
            termination_reason=reason,
            history=(),
            message=message,
        )

    def _result_from_state(
        self,
        state: SolverState,
        stats: EvaluationStats,
        history: list[IterationRecord],
        converged: bool,
        reason: TerminationReason,
        message: str,
    ) -> SolverResult:
        return SolverResult(
            root=state.current_x,
            converged=converged,
            total_iterations=state.iteration,
            final_residual=abs(state.current_fx),
            function_evaluations=stats.function_evaluations,
            derivative_evaluations=stats.derivative_evaluations,
            termination_reason=reason,
            history=tuple(history),
            message=message,
        )
