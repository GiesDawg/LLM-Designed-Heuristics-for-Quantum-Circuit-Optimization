"""Validated, resumable QALM parameter/policy experiments on Linux/WSL.

Schema 1 verifies final-output diagnostics; schema 2 audits timed checkpoints.
Use --dry-run to validate and print the exact commands without creating a campaign.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid

PROJECT = Path(__file__).resolve().parents[1]
ARTIFACT = PROJECT / "qalm-course-artifact"
RESULTS = PROJECT / "local_results/heuristic_search"
sys.path.insert(0, str(ARTIFACT / "repro/harness"))
from jobs import DEFAULTS, argv_for
from qasm_count import count_text
from verify_qasm import read_qasm
from experiment_support import THREAD_VARS, sha, write_json
from optimizer_config import CAPABILITY as OPTIMIZER_CAPABILITY, native_arguments, validate_optimizer

VERSION = "phase4_runner_v1"
# MemTotal can vary by a few kernel-accounting pages across WSL sessions.
# Freeze capacity at MiB precision; retain exact totals in observations.
CAPACITY_MEMORY_QUANTUM_BYTES = 1024**2
TIMING = "artifact_shared_clock_after_input_ecc_including_greedy_v1"
VERIFY = {
    "scope": "final_only_not_within_budget",
    "full_basis_max_qubits": 8,
    "full_basis_tolerance": 1e-8,
    "random_state_probes": 4,
    "random_state_seed_offset": 1701,
    "strict_overlap_error": 1e-9,
    "rounding_overlap_error": 1e-6,
}
RESOURCE_DEFAULTS = {
    "workers": 1,
    "optimizer_threads": 1,
    "memory_limit_gib": 8,
    "watchdog_allowance_s": 60,
    "verification_timeout_s": 120,
}
ECC = "eccset/Nam_5_3_complete_ECC_set.json"
ACTIVE = {}
ACTIVE_LOCK = threading.RLock()
STOP = threading.Event()


def digest(obj):
    """Hash canonical JSON so dictionary insertion order cannot change job IDs."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def unique_pairs(pairs):
    """Reject duplicate document keys instead of silently keeping the last value."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate field: {key}")
        obj[key] = value
    return obj


def load_document(path):
    """Read JSON/YAML with the same duplicate-key checks for both formats."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        from archive_io import read_bytes
        return json.loads(
            read_bytes(path).decode("utf-8-sig"), object_pairs_hook=unique_pairs
        )
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("configuration/manifest must be JSON or YAML")
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        return unique_pairs(
            [
                (loader.construct_object(k), loader.construct_object(v))
                for k, v in node.value
            ]
        )

    UniqueLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping
    )
    try:
        return yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML: {exc}") from exc


def fields(obj, allowed, required, label):
    if not isinstance(obj, dict) or any(not isinstance(k, str) for k in obj):
        raise ValueError(f"{label}: expected an object with string keys")
    unknown, missing = set(obj) - set(allowed), set(required) - set(obj)
    if unknown or missing:
        raise ValueError(
            f"{label}: unknown fields {sorted(unknown)}, missing fields {sorted(missing)}"
        )


def integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label}: expected integer in {low}..{high}")


def validate_config(config):
    """Validate the schema and return a copy with explicit resource/policy defaults."""
    required = {
        "schema_version",
        "policy_id",
        "split_id",
        "max_qubits",
        "budget_s",
        "seeds",
        "params",
    }
    if isinstance(config, dict) and config.get("schema_version") == 2:
        required = required | {"policy"}
    fields(config, required | {"resources", "optimizer", "optimizer_params"}, required, "config")
    integer(config["schema_version"], 1, 2, "schema_version")
    for key in ("policy_id", "split_id"):
        if not isinstance(config[key], str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", config[key]
        ):
            raise ValueError(f"{key}: expected a short identifier")
    integer(config["max_qubits"], 1, 20, "max_qubits")
    integer(config["budget_s"], 1, 3600, "budget_s")
    seeds = config["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds: expected a nonempty list")
    for seed in seeds:
        integer(seed, 0, 2**32 - 1, "seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seeds")
    params = config["params"]
    fields(params, DEFAULTS["qalm"], DEFAULTS["qalm"], "params")
    for key, low, high in (
        ("greedy_k", 0, 3),
        ("n_pool", 1, 5),
        ("n_branch", 1, 5),
        ("fixed_k", 0, 5),
        ("local_only", 0, 1),
        ("enqueue", 0, 1),
        ("cost_mode", 0, 1),
        ("exp_increase", 0, 1),
        ("strictly_reducing", 0, 1),
        ("two_way", 0, 1),
    ):
        integer(params[key], low, high, key)
    repeat = params["repeat_tol"]
    if (
        type(repeat) not in (int, float)
        or not math.isfinite(repeat)
        or not 0.5 <= repeat <= 3
    ):
        raise ValueError("repeat_tol: expected a finite number in 0.5..3")
    # A reserved name cannot be used to disguise an altered baseline.
    if config["policy_id"] == "qalm_default_v1" and params != DEFAULTS["qalm"]:
        raise ValueError(
            "qalm_default_v1 parameters are immutable; use a new policy_id"
        )
    resources = config.get("resources", {})
    fields(resources, RESOURCE_DEFAULTS, (), "resources")
    resources = {**RESOURCE_DEFAULTS, **resources}
    for key, low, high in (
        ("workers", 1, 4),
        ("optimizer_threads", 1, 1),
        ("memory_limit_gib", 1, 16),
        ("watchdog_allowance_s", 1, 300),
        ("verification_timeout_s", 1, 3600),
    ):
        integer(resources[key], low, high, key)
    effective = {
        **config,
        "params": {**params, "repeat_tol": float(repeat)},
        "resources": resources,
    }
    if 'optimizer' in config or 'optimizer_params' in config:
        optimizer = config.get('optimizer', 'qalm')
        overrides = config.get('optimizer_params', {})
        if not isinstance(overrides, dict):
            raise ValueError('optimizer_params must be an object')
        effective['optimizer'] = optimizer
        effective['optimizer_params'] = validate_optimizer(optimizer, overrides)
        if config['policy_id'] == 'qalm_default_v1' and optimizer != 'qalm':
            raise ValueError('qalm_default_v1 optimizer is immutable; use a new policy_id')
        selected = effective['optimizer_params']
        initial_k = params['fixed_k'] or params['greedy_k'] + 1
        automatic_depth = initial_k * (2 if params['exp_increase'] else 1)
        if selected.get('min_depth', 0) > (selected.get('max_depth', 0) or automatic_depth):
            raise ValueError('min_depth exceeds the initial effective max_depth')
    if config["schema_version"] == 2:
        from qalm_policy import validate_policy

        effective["policy"] = validate_policy(config["policy"], params)
        if (effective.get('optimizer', 'qalm') != 'qalm'
                and effective['policy']['kind'] != 'default'):
            raise ValueError('non-QALM optimizers require the default QALM policy')
        if config["policy_id"] == "qalm_default_v1":
            raise ValueError("use a new policy_id for the phase 3 timing protocol")
    return effective


def audit_qasm(path, max_qubits=20):
    from qasm_metrics import counts_file

    return counts_file(path, max_qubits)


def select_inputs(manifest, config, artifact, selectors):
    """Resolve selected manifest entries and recheck their paths, hashes and counts."""
    fields(
        manifest,
        {"schema_version", "suite_id", "purpose", "selection", "circuits"},
        {"schema_version", "suite_id", "circuits"},
        "manifest",
    )
    integer(manifest["schema_version"], 1, 1, "manifest.schema_version")
    if manifest["suite_id"] != config["split_id"]:
        raise ValueError("split_id must match the manifest suite_id")
    if not isinstance(manifest["circuits"], list) or not manifest["circuits"]:
        raise ValueError("manifest must contain circuits")
    rows, names, matched = [], set(), set()
    for row in manifest["circuits"]:
        fields(
            row,
            {
                "name",
                "path",
                "sha256",
                "n_qubits",
                "total",
                "cx",
                "suite",
                "family_group",
            },
            {"name", "path", "sha256", "n_qubits", "total", "cx"},
            "circuit",
        )
        if not isinstance(row["name"], str) or not re.fullmatch(
            r"[A-Za-z0-9_.^+-]+", row["name"]
        ):
            raise ValueError("invalid circuit name")
        if row["name"] in names:
            raise ValueError("duplicate circuit name")
        names.add(row["name"])
        aliases = {row["name"], f"{row.get('suite', '')}:{row['name']}"}
        if selectors and not aliases.intersection(selectors):
            continue
        matched.update(aliases.intersection(selectors))
        path = (artifact / row["path"]).resolve()
        if not path.is_relative_to(artifact.resolve()) or not path.is_file():
            raise ValueError(f"input must be an existing file under artifact: {path}")
        if sha(path) != row["sha256"]:
            raise ValueError(f"input hash mismatch: {path}")
        counts = audit_qasm(path, config["max_qubits"])
        if counts != {k: int(row[k]) for k in counts}:
            raise ValueError(f"input count mismatch: {path}")
        rows.append({**row, "input_path": str(path), "counts": counts})
    if set(selectors) - matched:
        raise ValueError(
            f"unknown circuit selectors: {sorted(set(selectors) - matched)}"
        )
    if not rows:
        raise ValueError("no selected inputs")
    return rows


def runtime_environment(binary):
    """Use one thread per library and resolve the preserved sibling runtime first."""
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("QALM_"):
            env.pop(key)
    env.update({key: "1" for key in THREAD_VARS})
    # Inherited library overrides could silently select a different implementation.
    env.pop("LD_PRELOAD", None)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(binary.parent), str(Path(sys.executable).parent.parent / "lib")]
    )
    return env


def resource_capacity():
    """Stable execution capacity; changing free memory must not break resume."""
    memory = {}
    path = Path('/proc/meminfo')
    if path.is_file():
        for line in path.read_text().splitlines():
            name, value = line.split(':', 1)
            if name in {'MemTotal', 'SwapTotal'}:
                raw = int(value.split()[0]) * 1024
                quantum = CAPACITY_MEMORY_QUANTUM_BYTES
                memory[name] = ((raw + quantum // 2) // quantum) * quantum
    return {
        'logical_cpus': os.cpu_count(),
        'allowed_cpus': sorted(os.sched_getaffinity(0))
        if hasattr(os, 'sched_getaffinity') else None,
        'memory_total_bytes': memory.get('MemTotal'),
        'swap_total_bytes': memory.get('SwapTotal'),
        'memory_accounting_quantum_bytes': CAPACITY_MEMORY_QUANTUM_BYTES,
    }


def resource_observation():
    """Transient headroom is recorded separately from immutable job identities."""
    values = {}
    path = Path('/proc/meminfo')
    if path.is_file():
        for line in path.read_text().splitlines():
            name, value = line.split(':', 1)
            if name in {'MemAvailable', 'SwapFree', 'MemTotal', 'SwapTotal'}:
                values[name] = int(value.split()[0]) * 1024
    return {'observed_unix_ns': time.time_ns(),
            'memory_total_bytes_raw': values.get('MemTotal'),
            'swap_total_bytes_raw': values.get('SwapTotal'),
            'memory_available_bytes': values.get('MemAvailable'),
            'swap_free_bytes': values.get('SwapFree')}


def optimizer_capability(binary):
    """Probe only archives declaring search support; older drivers may lack argc guards."""
    import tarfile

    with tarfile.open(binary.parent / 'source.tar.gz') as archive:
        header = archive.extractfile('src/quartz/tasograph/tasograph.h')
        if header is None or b'struct SearchOptimizerConfig' not in header.read():
            return None
    capability = subprocess.run(
        [str(binary), '--optimizer-capabilities'], env=runtime_environment(binary),
        capture_output=True, text=True, timeout=30,
    )
    if capability.returncode == 0 and capability.stdout.strip() == OPTIMIZER_CAPABILITY:
        return OPTIMIZER_CAPABILITY
    return None


def build_identity(binary, artifact):
    """Audit the frozen executable, runtime, ECC and resolved Linux dependencies."""
    library, provenance = (
        binary.parent / "libquartz_runtime.so",
        binary.parent / "provenance.json",
    )
    for path in (
        binary,
        library,
        provenance,
        binary.parent / "source.tar.gz",
        artifact / ECC,
    ):
        if not path.is_file():
            raise ValueError(f"required frozen build/ECC file missing: {path}")
    frozen = load_document(provenance)
    for path in (binary, library):
        if sha(path) != frozen["binary_hashes"].get(path.name):
            raise ValueError(f"frozen build hash mismatch: {path}")
    # kQuartzRootPath is compiled from __FILE__, not the process working directory.
    if Path(frozen["source"]).resolve() != artifact.resolve():
        raise ValueError(
            "frozen compiled source root must equal --artifact-root (ECC resolution)"
        )
    ecc_hash = sha(artifact / ECC)
    if frozen["source_hashes"].get(ECC) != ecc_hash:
        raise ValueError("ECC differs from the frozen build")
    if sys.platform != "linux" or not os.access(binary, os.X_OK):
        raise ValueError(
            "use the documented Linux/WSL Python environment and executable"
        )
    resolved = subprocess.run(
        ["ldd", str(binary)],
        env=runtime_environment(binary),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout
    match = re.search(r"libquartz_runtime\.so => (\S+)", resolved)
    if "not found" in resolved or match is None or Path(match[1]).resolve() != library:
        raise ValueError(
            "runtime must resolve to the frozen sibling libquartz_runtime.so"
        )
    dependencies = {}
    for line in resolved.splitlines():
        match = re.search(r"(?:=>\s+)?(/\S+)\s+\(", line)
        if match:
            path = Path(match[1]).resolve()
            dependencies[str(path)] = sha(path)
    import numpy
    import yaml

    # ASLR addresses vary on every ldd invocation and must not invalidate resume.
    resolved = re.sub(r"\s+\(0x[0-9a-fA-F]+\)", "", resolved)
    identity = {
        "binary_sha256": sha(binary),
        "library_sha256": sha(library),
        "provenance_sha256": sha(provenance),
        "source_archive_sha256": sha(binary.parent / "source.tar.gz"),
        "ecc_sha256": ecc_hash,
        "resolved_libraries": resolved,
        "dependencies": dependencies,
        "machine": {
            "resource_capacity": resource_capacity(),
            "platform": platform.platform(),
            "cpu": Path("/proc/cpuinfo")
            .read_text()
            .split("model name", 1)[-1]
            .splitlines()[0],
            "python": sys.version,
            "numpy": numpy.__version__,
            "pyyaml": yaml.__version__,
        },
    }
    capability = optimizer_capability(binary)
    if capability is not None:
        identity['optimizer_capability'] = capability
    return identity


def evaluator_identity(config=None):
    """Fingerprint execution/verifier source bytes as part of resume compatibility."""
    paths = [
        Path(__file__),
        PROJECT / "scripts/heuristic_worker.py",
        PROJECT / "scripts/experiment_support.py",
        PROJECT / "scripts/verify_qasm.py",
        ARTIFACT / "repro/harness/verify.py",
        ARTIFACT / "repro/harness/qasm_count.py",
        ARTIFACT / "repro/harness/jobs.py",
        PROJECT / "scripts/qalm_policy.py",
        PROJECT / "scripts/qasm_metrics.py",
        PROJECT / "scripts/benchmark_verify.py",
        PROJECT / "scripts/optimizer_config.py",
    ]
    verification = dict(VERIFY)
    if config is not None and config["schema_version"] == 2:
        from benchmark_verify import PROTOCOL

        verification = dict(PROTOCOL)
    return {
        "version": VERSION,
        "files": {str(p.relative_to(PROJECT)): sha(p) for p in paths},
        "verification": verification,
    }


def make_jobs(config, rows, build, evaluator, manifest_hash, binary, artifact):
    """Expand circuit/seed pairs into commands with complete content-based identities."""
    selected_arguments = native_arguments(config)
    if selected_arguments and build.get('optimizer_capability') != OPTIMIZER_CAPABILITY:
        raise ValueError('binary does not support optimizer selection; build/freeze the search engine')
    jobs = []
    for row in rows:
        for seed in config["seeds"]:
            identity = {
                "config": config,
                "manifest_sha256": manifest_hash,
                "input": row,
                "build": build,
                "evaluator": evaluator,
                "timing_protocol": timing_protocol(config),
                "budget_s": config["budget_s"],
                "seed": seed,
                "ecc": ECC,
            }
            job_id = digest(identity)
            native = {
                "optimizer": "qalm",
                "params": config["params"],
                "circuit": row["name"],
                "input_path": row["input_path"],
                "budget_s": config["budget_s"],
                "seed": seed,
            }
            argv = argv_for(native, {"binaries": {"qalm": str(binary)}, "ecc": ECC})
            argv.extend(selected_arguments)
            jobs.append(
                {
                    "job_id": job_id,
                    "identity": identity,
                    "argv": argv,
                    "cwd": str(artifact),
                    "binary": str(binary),
                    "input_path": row["input_path"],
                }
            )
    return jobs


def timing_protocol(config):
    if config["schema_version"] == 2:
        from qalm_policy import TIMING as checkpoint_timing

        return checkpoint_timing
    return TIMING


@contextmanager
def campaign_lock(path):
    import fcntl

    with (path / ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("campaign is already running") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def completed_result(jobdir, job):
    """Reuse a completion marker only after every recorded file passes its hash check."""
    path = jobdir / "done.json"
    if not path.exists():
        return None
    done = load_document(path)
    if done["job_id"] != job["job_id"] or not done.get("files"):
        raise ValueError(f"invalid completion record: {path}")
    attempt = (jobdir / done["attempt"]).resolve()
    if (
        not attempt.is_relative_to(jobdir.resolve())
        or (Path(done["attempt"]) / "result.json").as_posix() not in done["files"]
    ):
        raise ValueError(f"invalid completion attempt: {path}")
    for relative, expected in done["files"].items():
        file = (jobdir / relative).resolve()
        if (
            not file.is_relative_to(jobdir.resolve())
            or not file.is_file()
            or sha(file) != expected
        ):
            raise ValueError(
                f"completed artifact changed or missing: {file}; use a new campaign"
            )
    return done


def launch_job(campaign, job):
    """Resume a verified completion or preserve a new isolated worker attempt."""
    jobdir = campaign / "jobs" / job["job_id"]
    jobdir.mkdir(parents=True, exist_ok=True)
    done = completed_result(jobdir, job)
    if done:
        return {
            "job_id": job["job_id"],
            "status": done["status"],
            "resumed": True,
            "scoring_eligible": done.get("scoring_eligible", False),
        }
    attempts = jobdir / "attempts"
    attempts.mkdir(exist_ok=True)
    attempt = (
        attempts / f"{len(list(attempts.iterdir())) + 1:04d}_{uuid.uuid4().hex[:8]}"
    )
    attempt.mkdir()
    request = {**job, "attempt_dir": str(attempt), "parent_pid": os.getpid()}
    write_json(attempt / "request.json", request)
    if STOP.is_set():
        return {"job_id": job["job_id"], "status": "interrupted", "resumed": False}
    with (attempt / "worker.log").open("w") as log:
        with ACTIVE_LOCK:
            if STOP.is_set():
                return {
                    "job_id": job["job_id"],
                    "status": "interrupted",
                    "resumed": False,
                }
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(PROJECT / "scripts/heuristic_worker.py"),
                    str(attempt / "request.json"),
                ],
                stdout=log,
                stderr=log,
                env=runtime_environment(Path(job["binary"])),
                start_new_session=True,
            )
            ACTIVE[proc.pid] = proc
        try:
            proc.wait()
        finally:
            with ACTIVE_LOCK:
                ACTIVE.pop(proc.pid, None)
    result_path = attempt / "result.json"
    if STOP.is_set() or not result_path.exists():
        if not STOP.is_set():
            raise RuntimeError(
                f"worker exited {proc.returncode} without result: {attempt}"
            )
        return {"job_id": job["job_id"], "status": "interrupted", "resumed": False}
    result = load_document(result_path)
    # The commit marker is written only after the worker has exited and artifacts are complete.
    files = {
        str(p.relative_to(jobdir)): sha(p) for p in attempt.rglob("*") if p.is_file()
    }
    done = {
        "job_id": job["job_id"],
        "status": result["status"],
        "attempt": str(attempt.relative_to(jobdir)),
        "files": files,
        "scoring_eligible": result.get("scoring_eligible", False),
    }
    write_json(jobdir / "done.json", done)
    print(
        f"{job['identity']['input']['name']} seed={job['identity']['seed']} "
        f"status={result['status']} verify={result['verification']['verdict']} "
        f"wall={result['process'].get('wall_s', 0):.3f}s",
        flush=True,
    )
    return {
        "job_id": job["job_id"],
        "status": result["status"],
        "resumed": False,
        "scoring_eligible": result.get("scoring_eligible", False),
    }


def stop_workers():
    """Stop admission before signaling every active isolated supervisor."""
    with ACTIVE_LOCK:
        # Several slots can observe interruption together. A second signal
        # must not interrupt a supervisor while it is reaping its child.
        if STOP.is_set():
            return
        STOP.set()
        for proc in ACTIVE.values():
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


@contextmanager
def supervise_workers():
    """Install main-thread cancellation for either trusted coordinator."""
    STOP.clear()

    def interrupt(signum, frame):
        stop_workers()

    previous = {
        sig: signal.signal(sig, interrupt)
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield
    except BaseException:
        stop_workers()
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def execute_campaign(campaign, config, jobs, resume, config_path, manifest_path):
    """Lock one campaign, enforce its saved identity and supervise bounded workers."""
    campaign = campaign.resolve()
    if campaign == RESULTS.resolve() or not campaign.is_relative_to(RESULTS.resolve()):
        raise ValueError(f"campaign must be a new child directory of {RESULTS}")
    fingerprint = digest({"config": config, "jobs": jobs})
    if resume:
        if not campaign.is_dir():
            raise ValueError("--resume requires an existing campaign")
    else:
        campaign.mkdir(parents=True, exist_ok=False)
    with campaign_lock(campaign):
        if resume:
            old = load_document(campaign / "campaign.json")
            if old["fingerprint"] != fingerprint:
                raise ValueError(
                    "resume identity changed (configuration, selection, build, evaluator or environment)"
                )
            for relative, expected in old["snapshot_hashes"].items():
                if sha(campaign / relative) != expected:
                    raise ValueError(f"campaign snapshot changed: {relative}")
            # Audit every completion before launching any pending work.
            for job in jobs:
                completed_result(campaign / "jobs" / job["job_id"], job)
        else:
            write_json(campaign / "config.json", config)
            (campaign / ("submitted_config" + config_path.suffix)).write_bytes(
                config_path.read_bytes()
            )
            (campaign / ("manifest" + manifest_path.suffix)).write_bytes(
                manifest_path.read_bytes()
            )
            write_json(campaign / "plan.json", jobs)
            snapshots = [
                "config.json",
                "submitted_config" + config_path.suffix,
                "manifest" + manifest_path.suffix,
                "plan.json",
            ]
            write_json(
                campaign / "campaign.json",
                {
                    "schema_version": 1,
                    "fingerprint": fingerprint,
                    "config": config,
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "job_ids": [j["job_id"] for j in jobs],
                    "timing_protocol": timing_protocol(config),
                    "verification_scope": "committed_within_budget_checkpoint"
                    if config["schema_version"] == 2
                    else VERIFY["scope"],
                    "scoring_eligible": False,
                    "snapshot_hashes": {
                        name: sha(campaign / name) for name in snapshots
                    },
                },
            )
        outcomes = []
        with supervise_workers():
            with ThreadPoolExecutor(max_workers=config["resources"]["workers"]) as pool:
                futures = {pool.submit(launch_job, campaign, job): job for job in jobs}
                for future in as_completed(futures):
                    try:
                        outcomes.append(future.result())
                    except Exception as exc:
                        outcomes.append(
                            {
                                "job_id": futures[future]["job_id"],
                                "status": "infrastructure_error",
                                "error": repr(exc),
                                "resumed": False,
                            }
                        )
        summary = {
            "total": len(jobs),
            "executed": sum(not r["resumed"] for r in outcomes),
            "resumed": sum(r["resumed"] for r in outcomes),
            "outcomes": outcomes,
            "interrupted": STOP.is_set(),
            "scoring_eligible": bool(outcomes)
            and all(r.get("scoring_eligible", False) for r in outcomes),
            "scoring_eligible_count": sum(
                r.get("scoring_eligible", False) for r in outcomes
            ),
        }
        history = campaign / "invocations"
        history.mkdir(exist_ok=True)
        write_json(history / f"{time.time_ns()}.json", summary)
        write_json(campaign / "summary.json", summary)
        print(
            json.dumps({k: v for k, v in summary.items() if k != "outcomes"}),
            flush=True,
        )
        return 130 if STOP.is_set() else int(any(r["status"] != "ok" for r in outcomes))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT / "benchmarks/manifests/phase4_train_v1.json",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        help="preserved executable (defaults to the build matching the config schema)",
    )
    parser.add_argument("--artifact-root", type=Path, default=ARTIFACT)
    parser.add_argument(
        "--circuit",
        action="append",
        default=[],
        help="name or suite:name; repeat to select a subset",
    )
    parser.add_argument(
        "--seeds", help="explicit comma-separated seeds, overriding config"
    )
    parser.add_argument(
        "--budget-s",
        type=int,
        help="override budget; included in effective config and identity",
    )
    parser.add_argument(
        "--campaign",
        type=Path,
        help="fresh child of local_results/heuristic_search (automatic if omitted)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument('--optimizer', choices=['qalm', 'bandit', 'mcts', 'vns', 'annealing'])
    parser.add_argument('--optimizer-param', action='append', default=[], metavar='NAME=VALUE')
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_document(args.config)
        # Validate the submitted document before applying explicit CLI overrides.
        validate_config(config)
        if args.optimizer is not None:
            config['optimizer'] = args.optimizer
        if args.optimizer_param:
            overrides = dict(config.get('optimizer_params', {}))
            supplied = set()
            for argument in args.optimizer_param:
                name, separator, value = argument.partition('=')
                if not separator or not name or name in supplied:
                    raise ValueError('--optimizer-param requires unique NAME=VALUE pairs')
                overrides[name] = json.loads(value)
                supplied.add(name)
            config['optimizer_params'] = overrides
        if args.seeds is not None:
            config["seeds"] = [int(s) for s in args.seeds.split(",")]
        if args.budget_s is not None:
            config["budget_s"] = args.budget_s
        config = validate_config(config)
        manifest = load_document(args.manifest)
        default_bundle = "build/optimizer"
        artifact = args.artifact_root.resolve()
        binary = (
            args.binary
            or PROJECT / "local_results" / default_bundle / "test_greedy_k_ablation"
        ).resolve()
        rows = select_inputs(manifest, config, artifact, args.circuit)
        build = build_identity(binary, artifact)
        if config["schema_version"] == 2:
            from qalm_policy import CAPABILITY

            frozen = load_document(binary.parent / "provenance.json")
            if "src/quartz/tasograph/qalm_policy.h" not in frozen["source_hashes"]:
                raise ValueError(
                    "binary predates policy support; build/freeze the phase 3 engine"
                )
            capabilities = subprocess.run(
                [str(binary), "--capabilities"],
                env=runtime_environment(binary),
                text=True,
                capture_output=True,
                timeout=30,
                check=True,
            )
            if capabilities.stdout.strip() != CAPABILITY:
                raise ValueError(
                    "binary does not support the phase 3 policy/checkpoint protocol"
                )
            build["policy_capability"] = CAPABILITY
        evaluator = evaluator_identity(config)
        jobs = make_jobs(
            config, rows, build, evaluator, sha(args.manifest), binary, artifact
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "config": config,
                        "jobs": [
                            {
                                "job_id": j["job_id"],
                                "argv": j["argv"],
                                "shell_display": shlex.join(j["argv"]),
                                "cwd": j["cwd"],
                                "verification_scope": "committed_within_budget_checkpoint"
                                if config["schema_version"] == 2
                                else VERIFY["scope"],
                            }
                            for j in jobs
                        ],
                    },
                    indent=2,
                )
            )
            return 0
        if args.resume and args.campaign is None:
            raise ValueError("--resume requires --campaign")
        campaign = args.campaign or RESULTS / (
            time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
        )
        return execute_campaign(
            campaign, config, jobs, args.resume, args.config, args.manifest
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        SyntaxError,
        subprocess.SubprocessError,
        ImportError,
    ) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
