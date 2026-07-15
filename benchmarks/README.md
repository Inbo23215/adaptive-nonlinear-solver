# Reproducible Framework Comparison

`cases.py` is the single source of truth for `f1` through `f15`.  Both the
conventional and adaptive solvers receive the same equation, derivative
availability, `x0`, `x1`, bracket, tolerances, and global iteration budget.

Run:

```bash
python -m benchmarks.compare_solvers
```

The runner wraps every function and derivative call and asserts that the
external counts agree with each solver's internal counts.  Iterations mean
accepted numerical updates.  Work performed in a failed conventional phase or
for a rejected adaptive candidate is included.

The conventional implementation is a corrected version of an independently
developed classroom prototype.  The numerical method order is unchanged:
Newton is run until convergence or failure, followed by a fresh Secant phase
and then Bisection.  The corrections make the comparison measurable rather
than artificially favorable to either framework:

- both frameworks use `1e-10` position and residual tolerances;
- a small step with a large residual is method failure, not convergence;
- function and derivative calls from failed phases are retained;
- the three phases share one global budget of 100 accepted updates;
- non-finite values, small derivatives/denominators, stagnation, and two-cycles
  have explicit failure behavior.

The `f15` equation has multiple roots.  A small residual is therefore not enough
to establish success for the target-root task; the comparison also reports
absolute error relative to the root inside the supplied bracket.
