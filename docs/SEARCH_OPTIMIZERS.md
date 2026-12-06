# Selectable search optimizers

The normal `test_greedy_k_ablation` executable and `quartz_runtime` now support
`qalm`, `bandit`, `mcts`, `vns`, and `annealing`. All graph/search implementations
are consolidated in [tasograph.cpp](../qalm-course-artifact/src/quartz/tasograph/tasograph.cpp).
The original QALM API overload and positional command remain available; omitting
optimizer selection preserves the original search. `QALM_SEARCH` is no longer
used to select an algorithm.

Outside models can now select these methods through the
[portable proposal instructions](./LLM_HEURISTIC_PROPOSAL_CONTEXT.md) and
[running guide](./RUNNING.md). The instructions embed every
hyperparameter's type, default, bounds and dependencies. Shared flags
`exp_increase`, `strictly_reducing`, `two_way` and `cost_mode` accept 0/1;
internal cost mode is selectable while external total-gate ranking is fixed.
Build the current source to include the QALM k-cap and checkpoint fixes.

## Build on Linux (including WSL)

```bash
python scripts/build_optimizer.py
```

The existing build helper compiles a single runtime and preserves a fresh bundle
under `local_results/build/optimizer`. Existing frozen bundles and earlier
diagnostic results remain intact. A modified runtime requires a fresh bundle
name and an explicit `--binary` when using another name.

## Native command

Append `--optimizer NAME` and repeat `--optimizer-param NAME=VALUE` after the
existing positional arguments. Flags can also precede the positional arguments.
For example, a search-only, fixed-k run on the earlier Toffoli example is:

```bash
local_results/build/optimizer/test_greedy_k_ablation \
  qalm-course-artifact/circuit/nam_circs/barenco_tof_3.qasm barenco 60 \
  0 1 3 1.5 0 0 1 0 eccset/Nam_5_3_complete_ECC_set.json 3 0 0 7 \
  --optimizer bandit --optimizer-param discount=0.9 \
  --optimizer-param ucb_exploration=1.5
```

The driver prints the selected optimizer and every effective hyperparameter.
Unknown methods, unknown/irrelevant parameter names, duplicate flags/parameters,
nonfinite values, out-of-range values and invalid integer-valued settings fail
with a nonzero exit code. `--optimizer-capabilities` returns `QALM_OPTIMIZERS_V1`.
The original `--capabilities` marker still reports the checkpoint protocol.

## Experiment configurations

Schema 1 and 2 configurations accept optional top-level `optimizer` and
`optimizer_params` fields:

```json
{
  "optimizer": "bandit",
  "optimizer_params": {
    "discount": 0.9,
    "ucb_exploration": 1.5,
    "max_depth": 6
  }
}
```

These fields supplement the existing required experiment fields. Shared search
controls remain in `params`: greedy preprocessing, pool/branch sizes, fixed or
advancing k, local/global rewriting, intermediate enqueueing and cost objective.
The [bandit](../tests/fixtures/configs/search_bandit_v1.json),
[MCTS](../tests/fixtures/configs/search_mcts_v1.json),
[VNS](../tests/fixtures/configs/search_vns_v1.json), and
[annealing](../tests/fixtures/configs/search_annealing_v1.json) examples use the
frozen seven-family training screen, a 30-second budget and seed 7. They retain
the paper's shared parameters, including greedy k=2; override those explicitly
for a search-only comparison like the native example above.

```bash
python scripts/run_heuristic.py \
  --config tests/fixtures/configs/search_bandit_v1.json \
  --manifest benchmarks/manifests/phase4_screen_v1.json \
  --circuit barenco_tof_3 --budget-s 60 --optimizer-param discount=0.9 \
  --campaign local_results/heuristic_search/bandit_trial
```

Omit `--circuit` for all seven representatives. The runner also accepts
`--optimizer NAME`. Overrides are validated and recorded in the effective config.
An empty `optimizer_params` object selects defaults; all effective values enter
job identities and resume checks. Selecting a method requires the new capability
marker, preventing an older executable from silently running QALM instead.
Configurations without either new field retain their existing positional argv.

## Hyperparameters

Only settings belonging to the selected optimizer are accepted. JSON integer
settings require integers (booleans are rejected); every real value must be finite.
The [Python contract](../scripts/optimizer_config.py) and native implementation
validate the same defaults and bounds, checked by integration tests.

| Optimizer | Parameter | Default | Range / meaning |
|---|---|---:|---|
| Bandit | `ucb_exploration` | 2 | 0..100; coefficient inside the UCB square root |
| Bandit | `discount` | 0.95 | 0.000001..1; decay applied to arm reward/weight |
| Bandit, VNS | `min_depth` | 1 | Integer 1..64; first rewrite neighborhood |
| All four | `max_depth` | 0 | Integer 0..64; 0 derives the limit from shared k |
| Bandit, MCTS | `queue_limit` | 2000 | Integer 2..100000; queued-state cap |
| Bandit, MCTS | `queue_keep` | 0 | Integer 0..99999; 0 keeps half the cap after pruning |
| MCTS | `uct_exploration` | 2 | 0..100; coefficient inside the UCT square root |
| MCTS | `widening_exponent` | 0.5 | 0.01..1; progressive-widening exponent |
| MCTS | `widening_coefficient` | 1 | 0.01..100; progressive-widening multiplier |
| MCTS | `tree_limit` | 2000 | Integer 2..100000; maximum tree nodes |
| MCTS | `restart_interval` | 0 | Integer 0..1000000; 0 uses max(32, pool Ã— branches) |
| VNS | `depth_step` | 1 | Integer 1..64; increase after an unsuccessful neighborhood |
| VNS | `trials_per_neighborhood` | 0 | Integer 0..1000000; 0 uses pool Ã— branches |
| VNS | `global_neighborhood` | 1 | Integer 0/1; global fallback when shared `local_only=0` |
| Annealing | `initial_temperature` | 0 | 0..1e9; 0 derives it from scale and floor |
| Annealing | `temperature_scale` | 0.05 | 1e-9..100; initial objective multiplier |
| Annealing | `minimum_temperature` | 1 | 1e-9..1e9; floor for the derived initial temperature |
| Annealing | `cooling_ratio` | 0.001 | 1e-9..1; final/initial temperature over remaining run time |
| Annealing | `proposal_depth` | 0 | Integer 0..64; 0 uses shared k |
| Annealing | `proposals_per_pass` | 0 | Integer 0..1000000; 0 uses pool Ã— branches |

`queue_keep` must be smaller than `queue_limit`. Explicit maximum depth must be
at least the configured minimum/proposal depth. An automatic maximum depth must
also accommodate the initial minimum depth. Annealing's automatic depth cap
accommodates an explicit proposal depth. Zero exploration depth in the C++ API
retains the existing ROQC-only behavior. QALM uses the established shared `params`
and accepts no optimizer-specific overrides.

That last restriction describes the native driver API. In outside-model
**batch schema 2**, QALM uses `optimizer_params` for its nineteen declarative
settings, just as each other optimizer uses that field for its hyperparameters.
The collection checker translates QALM's object to the runner's existing
policy interpreter. New proposals contain no separate `policy` object;
native QALM flags and existing experiment configurations remain compatible.

Advancing-k passes end on an empty bandit queue, an unsuccessful VNS sweep, or a
finite MCTS simulation/annealing proposal budget. Fixed-k runs continue until the
shared deadline; annealing's pass proposal budget applies to advancing mode.
MCTS restarts apply to fixed-k runs. Intermediate enqueueing applies to bandit
and MCTS queues; VNS and annealing retain the best raw state without a queue.

## Checkpoints, evaluation, and API

All searches use the existing trusted rewrite and ROQC operations, including
their before/after deadline checks, telemetry and within-budget incumbent
checkpoints. Schema 2 experiments use the same independent checkpoint audit and
numerical verifier as QALM. The new algorithms require `policy.kind="default"`;
legacy random/stall policies only control QALM and are rejected with another
algorithm, rather than silently ignoring their scheduling settings.

The [paired evaluator](./RUNNING.md) accepts the new configurations with
the consolidated frozen binary passed through `--binary`. Its first configuration
must still be the original QALM baseline; stage, manifest, budget and seed rules
remain enforced. This integration does not relabel earlier diagnostic outputs as
within-budget scores.

Direct callers can append a `SearchOptimizerConfig` to the full existing API:

```cpp
quartz::SearchOptimizerConfig search{"bandit", {{"discount", 0.9}}};
auto result = graph->optimize_qalm(
    xfers, graph->total_cost() * 1.05, "example", "", false, nullptr,
    30, "", false, std::chrono::steady_clock::now(), 1, 3, 3, 1.5,
    false, true, false, false, 7, false, search);
```

## Tests and prototype cleanup

```bash
QALM_SEARCH_BINARY="$PWD/local_results/build/optimizer/test_greedy_k_ablation" \
  python -m unittest discover -s tests -p 'test_search_optimizers.py' -v
ctest --test-dir local_results/build/cmake -R search_optimizers --output-on-failure
```

The [tests](../tests/test_search_optimizers.py) cover native/Python validation,
parameter propagation, checkpoint equivalence for all methods, custom settings,
MCTS restart cadence, advancing-pass limits and empty circuits. The duplicated
graph source, alternate runtime, two comparison probes, prototype comparison
scripts and their superseded tests are not included. Use fresh campaigns with
the consolidated engine; the repository retains only the tournament and
300-second result snapshots.
