# Adaptive Hybrid Nonlinear Solver

Python implementation of a safeguarded adaptive hybrid solver for scalar nonlinear equations:

```text
f(x) = 0
```

This project is not just one ordinary adaptive method. It is a hybrid solver that can use three classical scalar root-finding methods:

```text
Newton -> Secant -> Bisection
```

At each iteration, the solver tries methods in priority order and accepts the first candidate that is applicable and numerically safe. It does not compute all candidates and choose the best one.

## Method Idea

The solver combines the strengths of three methods:

```text
Newton    fast when derivative information is available and safe
Secant    derivative-free fallback when two points are available
Bisection robust fallback when a valid bracket is available
```

Default priority:

```text
Newton -> Secant -> Bisection
```

If stagnation is detected and a valid bracket exists, the next step is forced to Bisection. For bracket-only input, where `x0=None`, the first step is also forced to Bisection so the solver does not start Newton or Secant from an arbitrary bracket endpoint.

## Solver Pipeline

The main solving flow is:

```text
1. Validate SolverConfig and SolverContext.
2. Evaluate and validate the user-supplied bracket, if provided.
3. Initialize SolverState.
4. Check whether the initial state already satisfies convergence.
5. Ask HybridSelectionPolicy for the first valid step.
6. Pre-validate candidate x.
7. Safely evaluate f(candidate).
8. Store both candidate value and f(candidate) in StepCandidate.
9. Update bracket and stagnation state.
10. Check termination criteria.
```

Important design rule:

```text
StepCandidate stores both value and fx.
```

Therefore the main solver loop does not evaluate the accepted candidate again.

## Project Structure

```text
adaptive_solver/
    models.py        immutable data models, config, state, result, enums
    strategies.py    Newton, Secant, and Bisection step strategies
    hybrid.py        hybrid selection policy, validation, bracket update
    solver.py        main AdaptiveHybridSolver pipeline

conventional_solver/
    solver.py        corrected static Newton -> Secant -> Bisection baseline

benchmarks/
    cases.py         shared f1--f15 equations, derivatives, and initial data
    compare_solvers.py reproducible comparison with external call counters

examples/
    run_examples.py  runnable demo with 15 nonlinear test functions

tests/
    test_components.py   unit tests for individual components
    test_solver.py       end-to-end solver tests
    test_edge_cases.py   invalid input, fallback, stagnation, termination tests

UML.puml             PlantUML class diagram
requirements.txt    dependencies for the venv workflow
.gitignore          ignored generated/local files
```

## Quick Start

Create and use the virtual environment from WSL:

```bash
python3 -m venv venv_topic1
source venv_topic1/bin/activate
pip install -r requirements.txt
```

Run the examples:

```bash
python -m examples.run_examples
```

Run the fair comparison between the conventional and adaptive frameworks:

```bash
python -m benchmarks.compare_solvers
```

Run the tests:

```bash
python -m pytest
```

## Examples

The shared suite in `benchmarks/cases.py` contains 15 benchmark cases that
exercise zero derivatives, unsafe steps, domain errors, oscillation, multiple
roots, and bracket safeguards. Both frameworks receive the same function,
derivative availability, initial guesses, bracket, tolerances, and iteration
budget.

Each example prints:

```text
convergence status
root estimate
SciPy reference root
final residual
iteration count
function evaluation count
derivative evaluation count
termination reason
methods used
```

## Tests

The `tests/` folder is part of the project and should be submitted.

The test suite is needed because this solver has several important behaviors that are easy to break accidentally:

```text
Newton, Secant, and Bisection formulas
method priority and fallback behavior
valid and invalid bracket handling
bracket-only input
safe candidate evaluation
evaluation counters
stagnation handling
forced Bisection behavior
termination reasons
edge cases such as domain errors
```

Run all tests with:

```bash
python -m pytest
```

Passing tests show that the solver is not only working on the demo examples, but also follows the required design rules.

## SciPy Reference Check

The solver core does not use SciPy to solve the problem. Newton, Secant, Bisection, and the hybrid policy are implemented in `adaptive_solver/`.

SciPy is used only in `examples/run_examples.py` as an independent reference check:

```text
root estimate      : result from this project's hybrid solver
scipy root         : reference root from scipy.optimize.root_scalar
```

This helps confirm that the solver's root estimate is consistent with a trusted numerical library.

## Conventional Baseline

The comparison baseline is a corrected version of an independently developed
static method-level cascade. It commits to Newton until convergence or failure,
then restarts Secant from the original inputs, and finally uses Bisection when a
valid bracket is available. It does not perform iteration-level candidate
selection or bracket validation for open-method steps.

For a fair comparison, both frameworks use one global iteration budget and the
benchmark runner checks the internal counters against external wrappers around
every call to `f` and `f'`. Costs from failed conventional phases are included.
Iterations mean accepted numerical updates in both frameworks. A small-step
condition with a large residual is treated as method failure rather than false
convergence.

## Optional UML Rendering

To render `UML.puml`, install PlantUML and Graphviz on your system, then run:

```bash
plantuml diagrams/UML.puml diagrams/conventional_flow.puml diagrams/adaptive_flow.puml
```

The two files in `diagrams/` are the report-ready logical sources for the
conventional method-level flow and the adaptive first-valid selection flow.
