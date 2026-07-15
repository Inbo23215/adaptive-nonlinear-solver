# Adaptive Hybrid Nonlinear Solver

Python 3.10+ implementation of a safeguarded adaptive hybrid solver for scalar
nonlinear equations

```text
f(x) = 0
```

The adaptive framework combines Newton, Secant, and Bisection updates. At each
iteration it visits the available methods in priority order and immediately
accepts the first candidate that is applicable and numerically safe. It does
not compute all three candidates and compare them.

The repository also includes a corrected conventional baseline, a shared
15-problem benchmark suite, external evaluation counters, regression tests,
and report-ready PlantUML diagrams.

## Method Idea

The default priority is

```text
Newton -> Secant -> Bisection
```

The three methods have complementary roles:

```text
Newton     fast local method when derivative information is usable
Secant     derivative-free fallback when two points are available
Bisection  bracket-preserving fallback when a valid interval is available
```

`HybridSelectionPolicy` owns candidate selection and validation. For each
strategy, it checks applicability, computes one candidate, validates its
location, evaluates the function safely, and validates the resulting function
value. The first valid `StepCandidate` is returned to the main solver.

If consecutive tiny steps occur while the residual remains above tolerance and
a valid bracket exists, Bisection is forced to first priority for the next
iteration. The normal priority is restored after that Bisection update. With
bracket-only input (`x0=None`), the first step is also forced to Bisection.

## Solver Pipeline

The main adaptive flow is:

```text
1. Validate SolverConfig and SolverContext.
2. Evaluate and validate the supplied bracket, if present.
3. Initialize SolverState.
4. Check whether the initial state already satisfies a stopping criterion.
5. Ask HybridSelectionPolicy for the first valid candidate.
6. Let the policy perform pre-validation, safe f(x) evaluation, and
   post-validation.
7. Update the accepted point, sign-changing bracket, and stagnation state.
8. Append an IterationRecord to the result history.
9. Check exact-root, residual, bracket-width, stagnation, and budget outcomes.
10. Repeat with the normal order or a scheduled Bisection-first order.
```

`StepCandidate` stores both the candidate value and its evaluated `fx`, so the
main loop does not evaluate an accepted candidate again. `SolverState` stores
only transient numerical state; iteration history is accumulated separately
and returned as `SolverResult.history`.

## Project Structure

```text
adaptive_solver/
    models.py          data models, configuration, state, result, and enums
    strategies.py      Newton, Secant, and Bisection step strategies
    hybrid.py          selection policy, validator, and bracket updater
    solver.py          main AdaptiveHybridSolver pipeline

conventional_solver/
    solver.py          corrected static Newton -> Secant -> Bisection baseline

benchmarks/
    README.md          comparison protocol and interpretation notes
    cases.py           shared f1--f15 equations and initial data
    compare_solvers.py reproducible comparison and external call counters

examples/
    run_examples.py    adaptive-solver demo with independent SciPy checks

tests/
    test_components.py           strategy, policy, validator, and bracket tests
    test_solver.py               end-to-end adaptive solver tests
    test_edge_cases.py           invalid input, fallback, and termination tests
    test_conventional_solver.py  baseline and benchmark regression tests

diagrams/
    UML.puml                 adaptive solver class diagram source
    conventional_flow.puml   conventional method-level flow source
    adaptive_flow.puml       adaptive iteration-level flow source

out/diagrams/
    UML/UML.png
    conventional_flow/conventional_flow.png
    adaptive_flow/adaptive_flow.png

requirements.txt    test and independent-reference dependencies
.gitignore          generated and local Python files excluded from Git
```

## Requirements and Setup

Run all commands from the repository root. The solver core uses only the Python
standard library. `pytest` is required for the tests and SciPy is used only for
the independent reference demonstration.

Create a virtual environment from WSL:

```bash
python3 -m venv venv_topic1
source venv_topic1/bin/activate
python -m pip install -r requirements.txt
```

## Minimal API Example

```python
from adaptive_solver import (
    AdaptiveHybridSolver,
    ScalarEquation,
    SolverContext,
)

equation = ScalarEquation(
    function=lambda x: x**3 - 2.0,
    derivative=lambda x: 3.0 * x**2,
)
context = SolverContext(
    x0=0.0,
    x1=2.0,
    initial_bracket=(0.0, 2.0),
)

result = AdaptiveHybridSolver().solve(equation, context)

print(result.converged)
print(result.root)
print(result.final_residual)
print([record.method_used.value for record in result.history])
```

In this example, the zero derivative at `x0` makes Newton inapplicable. The
policy falls back to another valid strategy without terminating the complete
adaptive solve.

## Running the Examples and Comparison

Run the adaptive solver on all 15 cases and print an independent SciPy root for
each reference interval:

```bash
python -m examples.run_examples
```

Run the conventional and adaptive frameworks on the same shared cases:

```bash
python -m benchmarks.compare_solvers
```

The comparison output is CSV-formatted and includes:

```text
problem and framework
convergence status and root estimate
accepted numerical updates
function and derivative evaluation counts
final residual and absolute target-root error
termination reason and compressed method trace
```

## Reproducible Benchmark Protocol

`benchmarks/cases.py` is the single source of truth for `f1` through `f15`.
The identifiers are stable: in particular, `f4` is the real cube-root problem
and `f8` is `log(x) - 1 = 0`.

Both frameworks receive the same underlying equation, derivative availability,
initial guesses, solver bracket, tolerances, and global iteration budget. The
standard comparison uses

```text
x tolerance             1e-10
residual tolerance      1e-10
derivative tolerance    1e-12
Secant denominator tol  1e-12
maximum updates         100
stagnation limit        5
unbracketed step factor 100
```

Iterations mean accepted numerical updates in both frameworks. The runner
wraps every call to `f` and `f'` and asserts that the external counts match each
solver's internal counters. Rejected adaptive candidates and failed
conventional phases are included rather than treated as free work.

Absolute root error is computed as

```text
abs(result.root - case.reference_root)
```

This is distinct from the residual `abs(f(result.root))`. The distinction is
important for the multiple-root case `f5` and the multiple-solution case `f15`,
where a small residual alone does not establish accuracy relative to the
specified target root.

## SciPy Reference Check

The solver implementations and the framework comparison do not call SciPy to
produce their roots. Newton, Secant, Bisection, the adaptive policy, and the
conventional cascade are implemented in this repository.

`examples/run_examples.py` independently calls
`scipy.optimize.root_scalar` on each case's reference bracket. This verifies
the stored target roots used by the comparison. The comparison runner then
computes root error against `case.reference_root`; SciPy does not directly
compute the reported error column.

## Conventional Baseline

The baseline is a corrected version of an independently developed conventional
method-level cascade. It runs Newton until convergence or defined failure,
restarts Secant from the original guesses, and finally runs Bisection when a
valid sign-changing bracket is available.

It does not perform adaptive iteration-level selection, revisit an earlier
method, or constrain Newton and Secant candidates to the supplied bracket. The
corrections retained for a fair comparison include:

```text
one shared global iteration budget
all work from failed phases included in the totals
finite-value and small derivative/denominator checks
small step with a large residual treated as failure, not convergence
two-cycle detection in the Newton phase
the same definition of an iteration as one accepted update
```

## Tests

Run all tests with:

```bash
python -m pytest -q
```

The suite covers the three step formulas, first-valid priority behavior,
candidate safeguarding, bracket-only initialization, exact endpoint roots,
domain errors, stagnation-triggered Bisection, counter consistency, stable
`f1`--`f15` identifiers, target-root behavior, and regression checks for the
reported benchmark totals.

## Scope and Convergence Claim

The numerical results are empirical for the documented 15-case suite. The
complete adaptive priority policy is not claimed to have a global convergence
guarantee. The classical Bisection guarantee applies only under its usual
continuity and valid sign-changing bracket assumptions.

The safeguards can add function evaluations on simple problems where the
first conventional method already succeeds. The benchmark therefore reports
both favorable and unfavorable cases rather than claiming that the adaptive
framework dominates every equation.

## Optional UML Rendering

Install PlantUML and Graphviz, then render each source into its versioned output
directory:

```bash
mkdir -p out/diagrams/UML
mkdir -p out/diagrams/conventional_flow
mkdir -p out/diagrams/adaptive_flow

plantuml -o ../out/diagrams/UML diagrams/UML.puml
plantuml -o ../out/diagrams/conventional_flow diagrams/conventional_flow.puml
plantuml -o ../out/diagrams/adaptive_flow diagrams/adaptive_flow.puml
```

PlantUML resolves each `-o` path relative to the directory containing the input
`.puml` file. These commands therefore update the PNG files under
`out/diagrams/` without placing generated images beside the sources.
