from __future__ import annotations

from dataclasses import dataclass

from adaptive_solver.models import (
    EvaluationStats,
    IterationRecord,
    RootBracket,
    ScalarEquation,
    SolverConfig,
    SolverContext,
    SolverMethod,
    SolverResult,
    TerminationReason,
    is_finite_number,
)


NUMERICAL_ERRORS = (
    ArithmeticError,
    OverflowError,
    ValueError,
    ZeroDivisionError,
    TypeError,
)


@dataclass(frozen=True)
class _PhaseOutcome:
    converged: bool
    root: float | None
    fx: float | None
    termination_reason: TerminationReason | None
    message: str


class ConventionalHybridSolver:
    """Static Newton -> Secant -> Bisection method-level cascade.

    Unlike :class:`adaptive_solver.AdaptiveHybridSolver`, this baseline commits
    to one classical method until that method converges or fails.  A later
    method starts again from the original user inputs.  The three phases share
    one global iteration budget, and all evaluations from failed phases are
    retained in the reported totals.
    """

    def solve(
        self,
        equation: ScalarEquation,
        context: SolverContext,
        config: SolverConfig | None = None,
    ) -> SolverResult:
        cfg = config or SolverConfig()
        stats = EvaluationStats()
        history: list[IterationRecord] = []
        phase_messages: list[str] = []

        config_validation = cfg.validate()
        if not config_validation.accepted:
            return self._result(
                root=None,
                fx=None,
                converged=False,
                reason=TerminationReason.INVALID_CONFIG,
                message=config_validation.reason,
                stats=stats,
                history=history,
            )

        context_error = self._validate_context(context)
        if context_error is not None:
            return self._result(
                root=None,
                fx=None,
                converged=False,
                reason=context_error[0],
                message=context_error[1],
                stats=stats,
                history=history,
            )

        last_outcome = _PhaseOutcome(
            converged=False,
            root=None,
            fx=None,
            termination_reason=None,
            message="no conventional phase was applicable",
        )

        if equation.has_derivative() and context.x0 is not None:
            last_outcome = self._run_newton(equation, context.x0, cfg, stats, history)
            phase_messages.append(f"Newton: {last_outcome.message}")
            if last_outcome.converged:
                return self._from_outcome(last_outcome, phase_messages, stats, history)

        if self._budget_remaining(cfg, history) and context.x0 is not None and context.x1 is not None:
            last_outcome = self._run_secant(
                equation,
                context.x0,
                context.x1,
                cfg,
                stats,
                history,
            )
            phase_messages.append(f"Secant: {last_outcome.message}")
            if last_outcome.converged:
                return self._from_outcome(last_outcome, phase_messages, stats, history)

        if self._budget_remaining(cfg, history) and context.initial_bracket is not None:
            last_outcome = self._run_bisection(
                equation,
                context.initial_bracket,
                cfg,
                stats,
                history,
            )
            phase_messages.append(f"Bisection: {last_outcome.message}")
            if last_outcome.converged:
                return self._from_outcome(last_outcome, phase_messages, stats, history)

        reason = (
            TerminationReason.MAX_ITERATIONS
            if not self._budget_remaining(cfg, history)
            else TerminationReason.NO_VALID_STEP
        )
        return self._result(
            root=last_outcome.root,
            fx=last_outcome.fx,
            converged=False,
            reason=reason,
            message="; ".join(phase_messages) or last_outcome.message,
            stats=stats,
            history=history,
        )

    def _run_newton(
        self,
        equation: ScalarEquation,
        x0: float,
        config: SolverConfig,
        stats: EvaluationStats,
        history: list[IterationRecord],
    ) -> _PhaseOutcome:
        try:
            current_x = x0
            current_fx = self._evaluate(equation, current_x, stats)
        except NUMERICAL_ERRORS as error:
            return self._failed_phase(None, None, f"initial evaluation failed: {error}")

        initial_reason = self._residual_reason(current_fx, config)
        if initial_reason is not None:
            return self._converged_phase(current_x, current_fx, initial_reason, "initial guess converged")

        two_steps_back: float | None = None
        while self._budget_remaining(config, history):
            try:
                stats.record_derivative()
                derivative = equation.evaluate_derivative(current_x)
            except NUMERICAL_ERRORS as error:
                return self._failed_phase(current_x, current_fx, f"derivative evaluation failed: {error}")

            if not is_finite_number(derivative):
                return self._failed_phase(current_x, current_fx, "derivative is not finite")
            if abs(derivative) <= config.derivative_tolerance:
                return self._failed_phase(current_x, current_fx, "derivative is too close to zero")

            next_x = current_x - current_fx / derivative
            if not is_finite_number(next_x):
                return self._failed_phase(current_x, current_fx, "candidate is not finite")

            try:
                next_fx = self._evaluate(equation, next_x, stats)
            except NUMERICAL_ERRORS as error:
                return self._failed_phase(current_x, current_fx, f"candidate evaluation failed: {error}")

            self._record_update(
                history,
                current_x,
                current_fx,
                next_x,
                next_fx,
                SolverMethod.NEWTON,
            )
            convergence_reason = self._residual_reason(next_fx, config)
            if convergence_reason is not None:
                return self._converged_phase(next_x, next_fx, convergence_reason, "Newton converged")

            if self._tiny_step(current_x, next_x, next_fx, config):
                return self._failed_phase(next_x, next_fx, "step stagnated before residual convergence")
            if two_steps_back is not None and self._same_point(next_x, two_steps_back, config):
                return self._failed_phase(next_x, next_fx, "two-cycle detected")

            two_steps_back, current_x, current_fx = current_x, next_x, next_fx

        return self._failed_phase(current_x, current_fx, "global iteration budget exhausted")

    def _run_secant(
        self,
        equation: ScalarEquation,
        x0: float,
        x1: float,
        config: SolverConfig,
        stats: EvaluationStats,
        history: list[IterationRecord],
    ) -> _PhaseOutcome:
        try:
            previous_x = x0
            current_x = x1
            previous_fx = self._evaluate(equation, previous_x, stats)
            current_fx = self._evaluate(equation, current_x, stats)
        except NUMERICAL_ERRORS as error:
            return self._failed_phase(None, None, f"initial evaluation failed: {error}")

        initial_reason = self._residual_reason(current_fx, config)
        if initial_reason is not None:
            return self._converged_phase(current_x, current_fx, initial_reason, "second guess converged")

        while self._budget_remaining(config, history):
            denominator = current_fx - previous_fx
            if not is_finite_number(denominator):
                return self._failed_phase(current_x, current_fx, "denominator is not finite")
            if abs(denominator) <= config.denominator_tolerance:
                return self._failed_phase(current_x, current_fx, "denominator is too close to zero")

            next_x = current_x - current_fx * (current_x - previous_x) / denominator
            if not is_finite_number(next_x):
                return self._failed_phase(current_x, current_fx, "candidate is not finite")

            try:
                next_fx = self._evaluate(equation, next_x, stats)
            except NUMERICAL_ERRORS as error:
                return self._failed_phase(current_x, current_fx, f"candidate evaluation failed: {error}")

            self._record_update(
                history,
                current_x,
                current_fx,
                next_x,
                next_fx,
                SolverMethod.SECANT,
            )
            convergence_reason = self._residual_reason(next_fx, config)
            if convergence_reason is not None:
                return self._converged_phase(next_x, next_fx, convergence_reason, "Secant converged")

            if self._tiny_step(current_x, next_x, next_fx, config):
                return self._failed_phase(next_x, next_fx, "step stagnated before residual convergence")
            if self._same_point(next_x, previous_x, config):
                return self._failed_phase(next_x, next_fx, "two-cycle detected")

            previous_x, previous_fx = current_x, current_fx
            current_x, current_fx = next_x, next_fx

        return self._failed_phase(current_x, current_fx, "global iteration budget exhausted")

    def _run_bisection(
        self,
        equation: ScalarEquation,
        bounds: tuple[float, float],
        config: SolverConfig,
        stats: EvaluationStats,
        history: list[IterationRecord],
    ) -> _PhaseOutcome:
        lower, upper = bounds
        try:
            f_lower = self._evaluate(equation, lower, stats)
            f_upper = self._evaluate(equation, upper, stats)
        except NUMERICAL_ERRORS as error:
            return self._failed_phase(None, None, f"bracket evaluation failed: {error}")

        lower_reason = self._residual_reason(f_lower, config)
        if lower_reason is not None:
            return self._converged_phase(lower, f_lower, lower_reason, "lower endpoint converged")
        upper_reason = self._residual_reason(f_upper, config)
        if upper_reason is not None:
            return self._converged_phase(upper, f_upper, upper_reason, "upper endpoint converged")
        if not all(is_finite_number(value) for value in (f_lower, f_upper)):
            return self._failed_phase(None, None, "bracket values are not finite")
        if f_lower * f_upper > 0.0:
            return self._failed_phase(None, None, "bracket does not contain a sign change")

        bracket = RootBracket(lower, upper, f_lower, f_upper)
        current_x = lower
        current_fx = f_lower
        while self._budget_remaining(config, history):
            next_x = (bracket.lower + bracket.upper) / 2.0
            try:
                next_fx = self._evaluate(equation, next_x, stats)
            except NUMERICAL_ERRORS as error:
                return self._failed_phase(current_x, current_fx, f"midpoint evaluation failed: {error}")

            if next_fx == 0.0:
                updated = RootBracket(next_x, next_x, next_fx, next_fx)
            elif bracket.f_lower * next_fx < 0.0:
                updated = RootBracket(bracket.lower, next_x, bracket.f_lower, next_fx)
            else:
                updated = RootBracket(next_x, bracket.upper, next_fx, bracket.f_upper)

            self._record_update(
                history,
                current_x,
                current_fx,
                next_x,
                next_fx,
                SolverMethod.BISECTION,
                bracket_after=updated,
            )
            convergence_reason = self._residual_reason(next_fx, config)
            if convergence_reason is not None:
                return self._converged_phase(next_x, next_fx, convergence_reason, "Bisection converged")

            scaled_tolerance = config.x_tolerance * (1.0 + abs(next_x))
            if updated.width() <= scaled_tolerance:
                return self._converged_phase(
                    next_x,
                    next_fx,
                    TerminationReason.BRACKET_TOLERANCE,
                    "Bisection bracket tolerance satisfied",
                )

            bracket = updated
            current_x, current_fx = next_x, next_fx

        return self._failed_phase(current_x, current_fx, "global iteration budget exhausted")

    def _validate_context(
        self,
        context: SolverContext,
    ) -> tuple[TerminationReason, str] | None:
        if context.x0 is None and context.initial_bracket is None:
            return TerminationReason.INSUFFICIENT_INPUT, "provide x0 or an initial bracket"
        if context.x0 is None and context.x1 is not None:
            return TerminationReason.INSUFFICIENT_INPUT, "x1 requires x0"
        for name, value in (("x0", context.x0), ("x1", context.x1)):
            if value is not None and not is_finite_number(value):
                return TerminationReason.INSUFFICIENT_INPUT, f"{name} must be finite"
        if context.initial_bracket is not None:
            if len(context.initial_bracket) != 2:
                return TerminationReason.INVALID_BRACKET, "bracket must have two endpoints"
            lower, upper = context.initial_bracket
            if not is_finite_number(lower) or not is_finite_number(upper) or lower >= upper:
                return TerminationReason.INVALID_BRACKET, "bracket must contain finite lower < upper"
            if context.x0 is not None and not (lower <= context.x0 <= upper):
                return TerminationReason.INVALID_BRACKET, "x0 is outside the supplied bracket"
        return None

    def _evaluate(
        self,
        equation: ScalarEquation,
        x: float,
        stats: EvaluationStats,
    ) -> float:
        stats.record_function()
        value = equation.evaluate(x)
        if not is_finite_number(value):
            raise ValueError("function value is not finite")
        return value

    def _record_update(
        self,
        history: list[IterationRecord],
        current_x: float,
        current_fx: float,
        next_x: float,
        next_fx: float,
        method: SolverMethod,
        bracket_after: RootBracket | None = None,
    ) -> None:
        history.append(
            IterationRecord(
                iteration=len(history) + 1,
                x_before=current_x,
                fx_before=current_fx,
                x_after=next_x,
                fx_after=next_fx,
                method_used=method,
                bracket_after=bracket_after,
                selection_reason=f"conventional {method.value} phase",
                rejection_reasons=(),
            )
        )

    def _residual_reason(
        self,
        fx: float,
        config: SolverConfig,
    ) -> TerminationReason | None:
        if fx == 0.0:
            return TerminationReason.EXACT_ROOT
        if abs(fx) <= config.f_tolerance:
            return TerminationReason.FUNCTION_TOLERANCE
        return None

    def _tiny_step(
        self,
        current_x: float,
        next_x: float,
        next_fx: float,
        config: SolverConfig,
    ) -> bool:
        scaled_tolerance = config.x_tolerance * (1.0 + abs(next_x))
        return abs(next_x - current_x) <= scaled_tolerance and abs(next_fx) > config.f_tolerance

    def _same_point(self, left: float, right: float, config: SolverConfig) -> bool:
        scaled_tolerance = config.x_tolerance * (1.0 + max(abs(left), abs(right)))
        return abs(left - right) <= scaled_tolerance

    def _budget_remaining(
        self,
        config: SolverConfig,
        history: list[IterationRecord],
    ) -> bool:
        return len(history) < config.max_iterations

    def _converged_phase(
        self,
        root: float,
        fx: float,
        reason: TerminationReason,
        message: str,
    ) -> _PhaseOutcome:
        return _PhaseOutcome(True, root, fx, reason, message)

    def _failed_phase(
        self,
        root: float | None,
        fx: float | None,
        message: str,
    ) -> _PhaseOutcome:
        return _PhaseOutcome(False, root, fx, None, message)

    def _from_outcome(
        self,
        outcome: _PhaseOutcome,
        phase_messages: list[str],
        stats: EvaluationStats,
        history: list[IterationRecord],
    ) -> SolverResult:
        if outcome.termination_reason is None:
            raise ValueError("converged outcome requires a termination reason")
        return self._result(
            root=outcome.root,
            fx=outcome.fx,
            converged=True,
            reason=outcome.termination_reason,
            message="; ".join(phase_messages),
            stats=stats,
            history=history,
        )

    def _result(
        self,
        root: float | None,
        fx: float | None,
        converged: bool,
        reason: TerminationReason,
        message: str,
        stats: EvaluationStats,
        history: list[IterationRecord],
    ) -> SolverResult:
        return SolverResult(
            root=root,
            converged=converged,
            total_iterations=len(history),
            final_residual=None if fx is None else abs(fx),
            function_evaluations=stats.function_evaluations,
            derivative_evaluations=stats.derivative_evaluations,
            termination_reason=reason,
            history=tuple(history),
            message=message,
        )
