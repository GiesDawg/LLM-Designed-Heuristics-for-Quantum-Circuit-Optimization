# Running and showcasing the experiments

Run commands from the repository root. Use Python 3.10 or newer for the Python
tools. Native optimization requires Linux (including WSL), CMake, Ninja, a C++17
compiler with OpenMP, Rust stable/Cargo, and Python development headers. No specific
username, checkout location, Conda environment, or cached build is assumed.

See [the run-set guide](./RUN_SETS.md) for the circuits, methods, paired seeds,
job counts, exclusions, and result reuse in the saved 60-second and 300-second
campaigns.

## Install and build

Use an activated Python environment of your choice:

```bash
python -m pip install -r requirements.txt
bash qalm-course-artifact/repro/inputs/fetch_guoq_benchmarks.sh
python scripts/build_optimizer.py
```

The download script checks the pinned benchmark hashes. The build uses CMake's
normal dependency discovery and produces a frozen optimizer/runtime/source bundle
under `local_results/build/optimizer/`. Use a new `--bundle` when the executable
changes; do not overwrite a bundle used by an existing campaign. Build and run
with the same Python environment.

## Run the 60-second tournament

```bash
python scripts/run_proposal_batch.py proposals/collected_round1.json --suite train --workers 4 --out local_results/heuristic_search/tournament_60s --dry-run
python scripts/run_proposal_batch.py --out local_results/heuristic_search/tournament_60s --resume
```

The dry run freezes all proposals, inputs, configurations, seeds, resources, and
jobs without optimization. The second command executes the frozen plan. Reuse
that exact resume command after interruption. The batch driver evaluates paired
seeds 0/1, verifies the committed within-budget checkpoint, and saves execution
and scoring evidence. Resource/concurrency/build changes require a new campaign.

Generate the shared-verified-case report after completion:

```bash
python scripts/report_phase7.py local_results/heuristic_search/tournament_60s
```

## Run the 300-second comparisons

The saved 60-second snapshot supplies the selected 150-circuit cohort and exact
winning proposal. Preparation is the default; `--run` starts optimization:

```bash
python scripts/run_final_showdown.py --out local_results/heuristic_search/showdown_300s
python scripts/run_final_showdown.py --out local_results/heuristic_search/showdown_300s --run
python scripts/run_showdown_extension.py --prior local_results/heuristic_search/showdown_300s --out local_results/heuristic_search/extension_300s
python scripts/run_showdown_extension.py --prior local_results/heuristic_search/showdown_300s --out local_results/heuristic_search/extension_300s --run
```

The first comparison schedules 600 fresh jobs: QALM and Sol on 150 circuits with
two seeds. The extension schedules 1,200 new jobs for four additional heuristics
and reuses the 600 verified QALM/Sol jobs. Repeat the same `--run` invocation to
resume an unchanged live campaign. For a newly generated 60-second report, supply
`--source local_results/heuristic_search/tournament_60s` to both 300-second drivers.

Live execution caches freeze source/build identities and absolute runtime paths
for integrity checking. They remain ignored. The portable result snapshots are
read-only, sanitized evidence; they are not resumable execution caches. Changes
to the runner intentionally invalidate older live execution freezes; reproduce
with a fresh campaign rather than bypassing the integrity checks.

## Showcase the saved results

The saved HTML report opens offline. Regenerate its report or figures without
running any optimizer; write generated output outside the checked-in snapshots:

```bash
python scripts/report_phase7.py results/collected_round1_train_v2 --out local_results/showcase/tournament_60s
python scripts/export_phase7_presentation_charts.py --output-dir local_results/showcase/tournament_charts
python scripts/export_phase7_wins_losses_chart.py --output-dir local_results/showcase/tournament_charts
python scripts/export_showdown_presentation_chart.py --output-dir local_results/showcase/showdown_300s
python scripts/export_showdown_wins_losses_chart.py --output-dir local_results/showcase/showdown_300s
python scripts/export_showdown_circuit_metrics.py --output-dir local_results/showcase/showdown_300s
python scripts/export_showdown_leaderboard_table.py --campaign results/top4_extension_train_300s_v1 --output-dir local_results/showcase/extension_300s
```

Every chart exporter accepts `--campaign` to select newly completed results.
Compressed JSON is read transparently. Result snapshots have a checksum manifest;
reporting verifies source evidence and recomputes plotted scores from paired
metrics. To rescore fresh native execution, use the batch/showdown driver so its
frozen evaluation and comparison files stay consistent.

## Regression checks

```bash
python -m unittest discover -s tests
```

Linux/native integration tests require a frozen optimizer bundle. They skip when
the relevant platform or build is unavailable. Set `QALM_SEARCH_BINARY` to a built
optimizer to enable its search integration tests.
