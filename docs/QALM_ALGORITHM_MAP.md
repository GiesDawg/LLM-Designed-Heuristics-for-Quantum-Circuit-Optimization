# QALM search and evaluation map

This guide describes the engine used for the 60-second tournament and 300-second
comparisons. See [the running guide](RUNNING.md) for commands and
[the optimizer reference](SEARCH_OPTIMIZERS.md) for supported controls.

## Native entry point

The [driver](../qalm-course-artifact/src/test/test_greedy_k_ablation.cpp) uses
[job argument definitions](../qalm-course-artifact/repro/harness/jobs.py) and the
[graph/search engine](../qalm-course-artifact/src/quartz/tasograph/tasograph.cpp).
Input parsing, ECC loading, and transformation setup precede the shared
optimization clock. Default execution then performs greedy k=1 and k=2 passes,
followed by stochastic search beginning at k=3. All optimization phases share
the same deadline. Setup, shutdown, and numerical verification are measured
separately and do not extend the scoring budget.

## Search cycle

1. Select a candidate circuit from the bounded pool and reject duplicates.
2. Apply eligible Quartz transformations to explore candidate branches.
3. Run ROQC's deterministic local simplification on explored candidates.
4. Update the incumbent when the selected internal cost improves.
5. Queue candidates allowed by the growth bound and policy, then repeat until
   the deadline or search exhaustion.

The parameter k bounds successful rewrite steps in a branch before exploitation;
it is not quantum-circuit depth or a direct exploration-time fraction. Pool size,
branch count, rewrite applicability, greedy preprocessing, and local/global
rewrite choices all affect time allocation. Fixed-k mode holds k constant;
advancing mode can restart search at larger k. Total-gate and two-qubit internal
costs are selectable, while the external primary ranking remains total-gate gain.

The [policy interpreter](../qalm-course-artifact/src/quartz/tasograph/qalm_policy.cpp)
and [Python policy contract](../scripts/qalm_policy.py) implement validated
scheduling, priority, and bounded adaptation. Alternative search strategies are
QALM, discounted-UCB bandit, MCTS, VNS, and simulated annealing. Their supported
parameters are defined in [optimizer_config.py](../scripts/optimizer_config.py).

## Checkpoints and verification

The native engine commits improved incumbent snapshots only after checking the
optimization deadline. The [runner](../scripts/run_heuristic.py) and
[worker](../scripts/heuristic_worker.py) select and audit the exact scored
checkpoint, rather than substituting a later final-output circuit.

[QASM metrics](../scripts/qasm_metrics.py) preserve declared qubit counts and
compute gate, CX, and dependency-depth metrics. The
[numerical verifier](../scripts/benchmark_verify.py) compares circuits through
20 declared qubits: full-basis checking for small circuits and seeded random-state
probes for larger circuits. Strict and rounding-tolerant passes remain distinct;
skipped, failed, and unverifiable outputs cannot count as verified improvements.
The checks supplement trusted transformations, rather than constituting a formal
proof of the complete implementation.

## Paired evaluation and reporting

The [paired evaluator](../scripts/evaluate_heuristic.py) owns frozen family
partitions, seeds, budgets, concurrency, and baseline identity. The
[proposal driver](../scripts/run_proposal_batch.py) validates and freezes the
collected batch before any optimizer job runs. Proposals select bounded search
settings; they cannot change the evaluator's cohort, budget, verification,
resources, or ranking objective.

For each circuit/seed pair, normalized gain is `(QALM - heuristic) / max(QALM, 1)`.
Reporting averages retained seeds within each circuit before weighting circuits
equally. The [60-second report](../scripts/report_phase7.py) and 300-second
comparison drivers use the shared verified cohort, excluding a failed case for
all methods without penalties. The saved original evaluations retain their
original failure accounting separately. Confidence intervals resample whole
circuit-family clusters; training selection and retrospective exclusions limit
generalization claims.
