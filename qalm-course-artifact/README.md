# QALM tournament engine

Native QALM/ROQC source and benchmark inputs used by the 60-second and 300-second
experiments. Build and execution commands are in the [running guide](../docs/RUNNING.md).
Python/reporting dependencies are declared in the repository [requirements](../requirements.txt).

The retained `repro/harness/` modules supply shared job argument definitions,
QASM counts, and numerical simulation. The input manifests and pinned benchmark
fetcher support auditing the frozen circuit partitions. Earlier paper campaigns,
external baseline drivers, paper figures, and machine environment snapshots are
not included.

Imported from [liupengy19/qalm-course](https://github.com/liupengy19/qalm-course),
branch `artifact`, commit `69d70625dd943415a832ff8ac9afdf4e3bfa58d3`, with experiment
extensions. Original source remains under the [Apache 2.0 license](LICENSE).
