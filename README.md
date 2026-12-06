# QALM heuristic tournament

Compare 15 proposed search heuristics against QALM with paired 60-second runs,
then evaluate the leading methods at 300 seconds. The optimizer supports QALM,
bandit, MCTS, VNS, and annealing search.

## Results

| Experiment | Evidence | Showcase |
|---|---|---|
| 60-second tournament | [Offline report](results/collected_round1_train_v2/phase7/report.html), [tables](results/collected_round1_train_v2/phase7/tables/) | [Presentation charts](results/collected_round1_train_v2/phase7_exports/presentation/) |
| 300-second QALM / Sol comparison | [Verified comparison](results/final_showdown_train_300s_v1/comparison.json) | [Charts and leaderboard](results/final_showdown_train_300s_v1/exports/presentation/) |
| 300-second five-heuristic comparison | [Verified comparison](results/top4_extension_train_300s_v1/comparison.json) | [Combined leaderboard](results/top4_extension_train_300s_v1/exports/presentation/all_heuristics_vs_qalm_300s_leaderboard.png) |

The 60-second report retains 297 shared verified cases on 150 circuits. The
original 300-second comparison retains all 300 cases; the five-heuristic
comparison retains 299 shared cases. Scores average seeds within each circuit,
then weight circuits equally. Shared-case reporting excludes a case for every
method when any method fails; the archived original evaluation also retains its
original failure accounting. These are training results, not held-out claims.

## Run and evaluate

See [Running and showcasing the experiments](docs/RUNNING.md) for environment-neutral
build, execution, resume, evaluation, and chart commands. Native execution requires
Linux; WSL is also supported. Reporting works separately from the native optimizer.

- [Collected proposals](proposals/collected_round1.json), [original LLM submissions](configs/heuristics/), and [proposal schemas](schemas/)
- [Frozen benchmark partitions](benchmarks/) and [QALM baseline configuration](configs/heuristics/qalm_default_v1.json)
- [Experiment run sets and campaign protocol](docs/RUN_SETS.md)
- [Optimizer parameter reference](docs/SEARCH_OPTIMIZERS.md)
- [Search algorithm map](docs/QALM_ALGORITHM_MAP.md)
- [Heuristic proposal contract](docs/LLM_HEURISTIC_PROPOSAL_CONTEXT.md)
- [Result archive format and scope](results/README.md)

Earlier development gates, exploratory campaigns, paper-reproduction results,
personal setup notes, and redundant preview exports are not part of this repository.
Historical configurations needed by regression tests live under [test fixtures](tests/fixtures/).

## Source and license

The native optimizer and ROQC were imported from
[liupengy19/qalm-course](https://github.com/liupengy19/qalm-course), branch `artifact`,
commit `69d70625dd943415a832ff8ac9afdf4e3bfa58d3`, under the
[Apache 2.0 license](qalm-course-artifact/LICENSE). The bundled source includes the
policy, checkpoint, telemetry, and search extensions used by these experiments.
