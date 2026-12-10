# Findings

**No results yet.** `lir evaluate` has not run. This page holds only the decision rule, which is fixed before the eval run. Every number that later appears here is written by `lir analyze` from `runs/<run_id>/results/tokens.parquet`.

## Decision rule

Written on December 10, 2026, before any eval document was read by a model.

The loss ledger splits each class's excess loss into coverage, curvature, shape and residual, in that order. Curvature is `excess_pooled - excess_local`: the loss recovered only by a rotation of the class's own. The rule below is applied to each direction, A to B and B to A, separately.

- **One key**: curvature is under 10% of `excess_global` in at least seven of the nine classes.
- **Keyring**: curvature is over 25% of `excess_global`, with an interval that excludes zero, in at least three classes.
- **Mixed**: anything else, reported class by class.

Intervals are 95% bootstrap intervals over documents, with 1,000 resamples.

## Sections to come (milestones M6 and M8)

1. The question in two sentences, then the headline numbers.
2. The decision rule as written above, and the reading the data supports.
3. Recovery and fidelity by class and map, with intervals and both floors.
4. The ledger, with its order stated.
5. The anatomy: the three largest effects.
6. Limits.
7. Reproduction: commands, hardware and run time.
