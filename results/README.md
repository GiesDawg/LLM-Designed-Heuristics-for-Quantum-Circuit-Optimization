# Portable experiment results

Only the completed 60-second tournament and 300-second comparisons are retained.

| Snapshot | Main evidence | Saved figures |
|---|---|---|
| [60-second tournament](collected_round1_train_v2/) | [Offline report](collected_round1_train_v2/phase7/report.html), [CSV tables](collected_round1_train_v2/phase7/tables/), [compressed evaluation](collected_round1_train_v2/evaluation/evaluation.json.gz) | [Report figures](collected_round1_train_v2/phase7/charts/), [presentation figures](collected_round1_train_v2/phase7_exports/presentation/) |
| [Original 300-second comparison](final_showdown_train_300s_v1/) | [Comparison](final_showdown_train_300s_v1/comparison.json), [compressed evaluation](final_showdown_train_300s_v1/evaluation/evaluation.json.gz) | [Presentation figures](final_showdown_train_300s_v1/exports/presentation/) |
| [Five-heuristic 300-second comparison](top4_extension_train_300s_v1/) | [Comparison](top4_extension_train_300s_v1/comparison.json), [compressed evaluation](top4_extension_train_300s_v1/evaluation/evaluation.json.gz) | [Combined leaderboard](top4_extension_train_300s_v1/exports/presentation/all_heuristics_vs_qalm_300s_leaderboard.png) |

Each snapshot contains `ARCHIVE.json`, with SHA-256 checksums of the actual
sanitized files. Machine identities, personal checkout paths, local Python/build
environment records, and execution commands have been removed. Numerical output
metrics, verifier verdicts, paired gains, cohorts, method attribution, and exact
heuristic settings are retained. Compressed evaluations preserve the original
failure accounting; shared-verified comparisons are separately identified.

These files are **portable analysis snapshots**, not byte-identical copies of
private execution caches. Metadata hashes have been rebound to the sanitized
logical JSON bytes. Historical job IDs remain opaque references and are not
recomputed from sanitized identities. They must not be used to resume execution.
Raw logs, executables, and original machine-bound freezes are not shipped.

See [the running guide](../docs/RUNNING.md) for fresh execution, resume, and report
or chart regeneration. Duplicate bundles, thumbnails, and exploratory chart
variants have been removed. The fixed ten-circuit selection is retained only
because the 300-second circuit-metrics showcase consumes it.
