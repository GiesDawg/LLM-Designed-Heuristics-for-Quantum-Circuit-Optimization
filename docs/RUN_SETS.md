# Experiment run sets: 60-second tournament and 300-second follow-ups

This restores the run-set documentation from the original campaign execution,
reporting, showdown, and extension notes. It describes the circuits and methods
actually scheduled and the shared verified cases used in the saved comparisons.
For runnable build, launch, resume, and chart commands, use the
[running guide](./RUNNING.md).

## Run-set overview

A **case** is one input circuit and one optimizer seed. Each method has a run on
each scheduled case. A 300-second run is a fresh optimization with a 300-second
budget, not an extension or rescore of its 60-second output.

| Campaign | Scheduled circuits | Methods including QALM | Seeds | Optimizer jobs | Shared verified cases per method |
|---|---:|---:|---|---:|---:|
| [60-second tournament](../results/collected_round1_train_v2/) | 151 | 16 | 0, 1 | 4,832 | 297 across 150 circuits |
| [300-second QALM / Sol showdown](../results/final_showdown_train_300s_v1/) | 150 | 2 | 0, 1 | 600 fresh | 300 across 150 circuits |
| [300-second five-heuristic extension](../results/top4_extension_train_300s_v1/) | 150 | 6 | 0, 1 | 1,200 fresh + 600 reused | 299 across 150 circuits |

All three are **training-set comparisons**. The separate 60-circuit sealed test
partition was not the run set for these experiments. The full training partition
contains 151 distinct byte-hashed circuits from seven families, with 4?20
declared qubits. The 300-second circuit set is the 60-second report's retained
150-circuit cohort, not a new data split.

## Circuit families and exact input sets

The original run set is the
[frozen training manifest](../benchmarks/manifests/phase4_train_v1.json).
Family assignments are explicit in the [family map](../benchmarks/family_groups_v1.json);
related variants remain together, and exact byte duplicates are scored once.
Input selection is not inferred from file names during execution.

| Circuit family | Original 60-second run set | Retained 60-second / scheduled 300-second set |
|---|---:|---:|
| `finite_field_multiplier` | 6 | 6 |
| `modular_arithmetic` | 25 | 24 |
| `multi_control_toffoli` | 16 | 16 |
| `qaoa` | 10 | 10 |
| `reversible_comparators` | 19 | 19 |
| `reversible_misc_conservative` | 47 | 47 |
| `spin_simulation` | 28 | 28 |
| **Total** | **151** | **150** |

The only circuit removed completely is `plus63mod8192_164` from the modular
arithmetic family. Its numerical verification timed out for every method at
both seeds in the 60-second batch. The original training manifest and benchmark
freeze remain unchanged; the follow-up selection is recorded separately.

| Evidence | What it identifies |
|---|---|
| [Training manifest](../benchmarks/manifests/phase4_train_v1.json) | All 151 original circuit names, input paths, hashes, qubit/gate counts, source suites, and families |
| [60-second per-circuit table](../results/collected_round1_train_v2/phase7/tables/per_circuit.csv) | Retained circuit/heuristic observations and seed-averaged metrics |
| [300-second selection](../results/final_showdown_train_300s_v1/selection.json) | Exact 150 selected input hashes, excluded circuit, paired seeds, and selected methods |
| [300-second original job plan](../results/final_showdown_train_300s_v1/evaluation/evaluation_plan.json.gz) | The exact 600 scheduled circuit/seed/method jobs |
| [300-second extension job plan](../results/top4_extension_train_300s_v1/evaluation/evaluation_plan.json.gz) | The exact new and reused job lists |

## Retained LLM proposals and method configurations

The [collected batch](../proposals/collected_round1.json) contains 15 accepted,
distinct proposals: five from each of Neon, Opus, and Sol, spanning QALM,
bandit, MCTS, VNS, and annealing. The
[original model submissions](../configs/heuristics/) remain available.
Each method is compared against the immutable QALM default; proposals do not
control circuit selection, seeds, budget, resource limits, or the external
ranking objective.

All [expanded 60-second configurations](../results/collected_round1_train_v2/configs/)
are retained, including proposals not selected for the longer run. The table
links each proposal to its exact expanded configuration. The 300-second column
identifies the five proposals included in the combined longer-budget comparison.

| Proposal | Optimizer | Evaluated at 300 seconds |
|---|---|---|
| [Neon_qalm_static_twoway](../results/collected_round1_train_v2/configs/proposal_317c9cea82bde0237c56d4894400e07c87891198600d8ac42c7e82ef2530d018.json) | qalm | Yes |
| [Neon_qalm_stall_guided](../results/collected_round1_train_v2/configs/proposal_7869f9d67921be77604eae20d3271d70343e9caea4e944114ba6f6991e23a13e.json) | qalm | No |
| [Neon_bandit_ducb_adaptive](../results/collected_round1_train_v2/configs/proposal_582d015a8d76211efa0df61b3ad43b706bb92cd1a4b531d2eccbd68e23f81acb.json) | bandit | Yes |
| [Neon_vns_hybrid_escape](../results/collected_round1_train_v2/configs/proposal_cb811f1047fd70ffcd80550a73d05b036989fe857483d9c50bc4601e25f68702.json) | vns | No |
| [Neon_annealing_multiscale_hop](../results/collected_round1_train_v2/configs/proposal_47f2863ed99092a69be7f0c88937debc17f757aac779b8ef9e5ef24d4e96e734.json) | annealing | Yes |
| [Sol_qalm_narrow_static](../results/collected_round1_train_v2/configs/proposal_bf78b771676913db91e94a50dfded35c34cc7916d0bc7be88368f3b35c419f1d.json) | qalm | No |
| [Sol_bandit_selective_global](../results/collected_round1_train_v2/configs/proposal_3c5c172648f54938568c71fde2e7ee36c02920782750dc48f88bf7a73a3690c5.json) | bandit | No |
| [Sol_mcts_delayed_widening](../results/collected_round1_train_v2/configs/proposal_d0b5108433e725656a3a069a1e8dbff253d4f95c08822ee7a0edc060a9bd0d54.json) | mcts | No |
| [Sol_vns_short_global_sweep](../results/collected_round1_train_v2/configs/proposal_9432d89ef7f8c0cc52600c9fe801b27ab8cb5f045e6e28483789094c5e40a18d.json) | vns | No |
| [Sol_annealing_cool_local_basins](../results/collected_round1_train_v2/configs/proposal_8fd95b5d6dee2505cc4475f552ef6a7636473b7983f1c3268fc5d2aeb902c0d4.json) | annealing | Yes |
| [Opus_mcts_fixedk_restart_enqueue](../results/collected_round1_train_v2/configs/proposal_b4f4cf6d8e4c501d03c37ffe41cb82c570ffbd0d987ee48ff170ccbb18f2a204.json) | mcts | No |
| [Opus_qalm_stall_reducing](../results/collected_round1_train_v2/configs/proposal_e5b73da092a149dbc251a320023918e695904f86b393f9784d2bc6db5f138750.json) | qalm | No |
| [Opus_bandit_local_global_depth](../results/collected_round1_train_v2/configs/proposal_191a133d20f269076a34c973ea54741664a90e3e072b5592b631f60670ab60eb.json) | bandit | No |
| [Opus_vns_global_fallback](../results/collected_round1_train_v2/configs/proposal_98ec74dad6daac74569af30f15aa4122d31dea50fc8fd56b0ec36b01f7369550.json) | vns | No |
| [Opus_annealing_fixedk_lowtemp](../results/collected_round1_train_v2/configs/proposal_f871afa90bdfc5bcd606980d924c7b923f787faff998a3dc9d6d61df42741b49.json) | annealing | Yes |

The exact [QALM / Sol 300-second configurations](../results/final_showdown_train_300s_v1/configs/)
and [combined extension configurations](../results/top4_extension_train_300s_v1/configs/)
are retained separately. Search settings are carried forward from the original
proposals; the evaluator changes the budget to 300 seconds under the common
paired protocol.

## 60-second tournament: scheduled versus reported cases

The full schedule is `151 circuits ? 2 seeds ? 16 methods = 4,832 runs`.
The shared-case report excludes each failed circuit/seed block from **every**
method, including QALM, without failure penalties:

| Circuit | Excluded seeds | Recorded reason |
|---|---|---|
| `plus63mod8192_164` | 0 and 1 | All methods timed out in numerical verification |
| `clip_206` | 0 | `Neon_vns_hybrid_escape` optimizer failure |
| `co14_215` | 0 | QALM default optimizer failure |
| `misex1_241` | 0 | `Sol_bandit_selective_global` optimizer failure |

Thus `302 - 5 = 297` shared cases remain per method, or 4,752 retained runs
across all methods. The three individual-failure circuits keep seed 1; the
other 147 retained circuits keep both seeds. A separate sensitivity comparison
uses only the 147 complete two-seed circuits. These reporting exclusions were
chosen retrospectively and are not a claim of held-out generalization.

The [analysis](../results/collected_round1_train_v2/phase7/analysis.json) and
[excluded-failure table](../results/collected_round1_train_v2/phase7/tables/excluded_failures.csv)
record the reporting cohort. The
[compressed original evaluation](../results/collected_round1_train_v2/evaluation/evaluation.json.gz)
retains all scheduled outcomes and the original failure accounting.

## Original 300-second showdown

The longer run compares QALM against `Sol_annealing_cool_local_basins`, the
highest observed mean total-gate gain in the 60-second report. It schedules
**600 fresh jobs**: `150 circuits ? 2 seeds ? 2 methods`. Both seeds are run
again on `clip_206`, `co14_215`, and `misex1_241`; their 60-second seed omissions
are not inherited. No 60-second result is reused as a 300-second result.

All 300 circuit/seed cases were retained in the
[saved verified comparison](../results/final_showdown_train_300s_v1/comparison.json).
The optimizer budget totals 50 hours, or 12.5 ideal elapsed hours with four
workers, excluding setup, verification, and scheduling overhead.

## 300-second extension and result reuse

The extension adds four proposals to the completed QALM / Sol showdown:

- `Neon_qalm_static_twoway`
- `Neon_annealing_multiscale_hop`
- `Neon_bandit_ducb_adaptive`
- `Opus_annealing_fixedk_lowtemp`

The four methods each receive both seeds on the same 150 circuits: **1,200
new jobs**. The original 600 verified QALM / Sol jobs are audited and reused,
not relaunched, yielding 1,800 represented jobs across six methods. New
optimization work totals 100 hours, or 25 ideal elapsed hours at four workers,
excluding overhead.

The [combined comparison](../results/top4_extension_train_300s_v1/comparison.json)
excludes `sqn_258`, seed 1, across all six methods. The other seed remains,
leaving **299 shared verified cases** on 150 circuits, or 1,794 retained runs.
QALM and Sol were measured in the earlier batch, so cross-batch load effects
remain a limitation of the combined comparison.

## Common execution, verification, and ranking rules

- Four paired-block workers were used for the saved campaigns, with one
  optimizer/numerical-library thread per job. Methods within a circuit/seed
  block run sequentially in a frozen shuffled order.
- Greedy preprocessing, exploration, ROQC, policy work, and checkpoint writes
  share the 60- or 300-second optimization clock. Setup and verification do
  not increase the scored optimization budget.
- The exact committed within-budget checkpoint is independently checked.
  Strict and rounding-tolerant numerical passes remain distinguishable.
  Invalid, failed, and unverifiable outputs do not count as improvements.
- For each metric, paired gain is `(QALM - heuristic) / max(QALM, 1)`.
  Average retained seeds inside each circuit, then weight circuits equally.
  Mean total-gate gain is the primary ranking metric; CX and depth are
  reported separately. Shared verified reports apply the same exclusions
  to every method without penalties.
- The report's confidence intervals resample whole family clusters, not
  independent seeds or related circuit variants. Training selection and
  retrospective exclusions limit generalization claims.

[Portable result snapshots](../results/README.md) preserve the run-set evidence,
metrics, configurations, and numerical verdicts with sanitized metadata. They
are not resumable execution caches. Use a fresh campaign and the current
[running instructions](./RUNNING.md) to reproduce optimization; no personal
checkout paths, named environments, or old phase-specific helpers are required.
