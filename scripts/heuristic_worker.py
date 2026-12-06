"""Internal single-job supervisor for run_heuristic.py; not a public CLI.

Separate worker processes make RLIMIT_AS and wait4 peak RSS/CPU attribution
safe when the coordinator runs concurrent jobs. No threaded preexec_fn is used.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time

from run_heuristic import (
    PROJECT,
    VERIFY,
    audit_qasm,
    load_document,
    runtime_environment,
    sha,
    write_json,
)


def run_process(argv, cwd, env, dest, label, timeout):
    """Bound a process group and collect this child's wait4 CPU/RSS measurements."""
    start = time.monotonic()
    started_unix_ns = time.time_ns()
    with (dest / f"{label}.stdout.log").open("w") as out, (
        dest / f"{label}.stderr.log"
    ).open("w") as err:
        proc = None
        timed_out = False
        try:
            # A cancellation may arrive after fork but before Popen returns.
            # Defer it until we own the handle so the child is always reaped.
            # Unlike blocking the signal mask, this does not change the mask
            # inherited by the optimizer/verifier child.
            interrupted = []
            previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
            try:
                for sig in previous:
                    signal.signal(sig, lambda signum, frame: interrupted.append(signum))
                proc = subprocess.Popen(
                    argv, cwd=cwd, env=env, stdout=out, stderr=err, start_new_session=True
                )
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
            if interrupted:
                raise KeyboardInterrupt
            while True:
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    break
                if time.monotonic() - start >= timeout:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    _, status, usage = os.wait4(proc.pid, 0)
                    break
                time.sleep(0.05)
        except BaseException:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
            raise
        finally:
            # Also clean up descendants if a wrapper exits before its children.
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        proc.returncode = os.waitstatus_to_exitcode(status)
    return {
        "started_unix_ns": started_unix_ns,
        "finished_unix_ns": time.time_ns(),
        "pid": proc.pid,
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "wall_s": time.monotonic() - start,
        "cpu_user_s": usage.ru_utime,
        "cpu_sys_s": usage.ru_stime,
        "peak_rss_kib": usage.ru_maxrss,
        "peak_rss_method": "Linux wait4 per child; not campaign cumulative",
    }


def verify_cli(original, final, seed, protocol="legacy"):
    if protocol == "phase4":
        from benchmark_verify import verify_pair

        verdict = verify_pair(Path(original), Path(final), int(seed))
    else:
        from experiment_support import verify_final

        verdict = verify_final(Path(original), Path(final), int(seed))
    print(json.dumps(verdict, allow_nan=False))


def work(request):
    """Run one audited job, select its saved circuit and verify it before scoring."""
    dest = Path(request["attempt_dir"])
    identity = request["identity"]
    config, seed = identity["config"], identity["seed"]
    resources = config["resources"]
    memory = resources["memory_limit_gib"] * 1024**3
    # Set limits in this single-job worker; optimizer and verifier children
    # inherit them without changing limits in the threaded coordinator.
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    env = runtime_environment(Path(request["binary"]))
    env["QALM_TELEMETRY"] = str(dest / "telemetry.jsonl")
    policy_run = config["schema_version"] == 2
    if policy_run:
        from qalm_policy import compile_policy

        checkpoint_dir = dest / "checkpoints"
        checkpoint_dir.mkdir()
        (dest / "policy.txt").write_text(compile_policy(config["policy"]))
        write_json(dest / "policy.json", config["policy"])
        env["QALM_POLICY"] = str(dest / "policy.txt")
        env["QALM_CHECKPOINT_DIR"] = str(checkpoint_dir)
    original = Path(request["input_path"])
    # Recheck launch inputs; a campaign's audit is not permission to use changed files.
    for path, expected in (
        (original, identity["input"]["sha256"]),
        (Path(request["binary"]), identity["build"]["binary_sha256"]),
        (
            Path(request["binary"]).parent / "libquartz_runtime.so",
            identity["build"]["library_sha256"],
        ),
        (Path(request["cwd"]) / identity["ecc"], identity["build"]["ecc_sha256"]),
    ):
        if sha(path) != expected:
            raise ValueError(f"file changed before launch: {path}")
    shutil.copyfile(original, dest / "input.qasm")
    write_json(
        dest / "environment.json",
        {
            k: env[k]
            for k in (
                "OMP_NUM_THREADS",
                "RAYON_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "LD_LIBRARY_PATH",
                "QALM_TELEMETRY",
                "QALM_POLICY",
                "QALM_CHECKPOINT_DIR",
            )
            if k in env
        },
    )
    process = run_process(
        request["argv"],
        request["cwd"],
        env,
        dest,
        "optimizer",
        config["budget_s"] + resources["watchdog_allowance_s"],
    )
    output = (dest / "optimizer.stdout.log").read_text(errors="replace")
    result = {
        "job_id": request["job_id"],
        "status": "ok",
        "process": process,
        "verification": {"verdict": "unverifiable"},
        "scoring_eligible": False,
        "verification_scope": "committed_within_budget_checkpoint"
        if policy_run
        else VERIFY["scope"],
        "watchdog_s": config["budget_s"] + resources["watchdog_allowance_s"],
    }
    if process["timed_out"]:
        result["status"] = "timeout"
    elif process["exit_code"] != 0:
        result["status"] = "optimizer_failed"
    seed_matches = re.findall(r"(?m)^Seed: (\d+)\s*$", output)
    if seed_matches != [str(seed)] and result["status"] == "ok":
        result["status"] = "invalid_output"
        result["reason"] = "missing or mismatched optimizer seed"
    progress = []
    for line in output.splitlines():
        if "Best cost:" in line or "[QALM_K_START]" in line:
            progress.append(line)
    write_json(
        dest / "progress.json",
        {
            "lines": progress,
            "telemetry": "telemetry.jsonl",
            "scope": result["verification_scope"],
        },
    )
    headers = list(re.finditer(r"(?m)^\s*OPENQASM\s+2\.0\s*;", output))
    selected_output = None
    if policy_run:
        try:
            from qalm_policy import audit_checkpoints

            records, selected_output = audit_checkpoints(
                checkpoint_dir,
                config,
                identity["input"]["counts"],
                audit_qasm,
                recover_partial=process["timed_out"],
            )
            result["checkpoint"] = records[-1]
            result["checkpoint_count"] = len(records)
            if not process["timed_out"]:
                events = [
                    json.loads(line)
                    for line in (checkpoint_dir / "policy_events.jsonl")
                    .read_text()
                    .splitlines()
                ]
                if (
                    not events
                    or events[0]["event"] != "init"
                    or events[-1]["event"] != "finish"
                ):
                    raise ValueError("incomplete policy execution records")
                result["policy_stats"] = events[-1]
                result["setup_s"] = next(
                    (event["setup_s"] for event in events if event["event"] == "setup"),
                    None,
                )
                if (
                    len(headers) != 1
                    or output[headers[0].start() :].strip()
                    != selected_output.read_text().strip()
                ):
                    raise ValueError("printed result differs from committed incumbent")
        except (ValueError, OSError, KeyError) as exc:
            result["status"] = (
                "invalid_checkpoint" if result["status"] == "ok" else result["status"]
            )
            result["checkpoint_error"] = str(exc)
            selected_output = None
        if process["timed_out"] and selected_output is None:
            # The evaluator-owned input remains safe even if setup never produced
            # a checkpoint. Malformed committed records are failures, not fallback.
            checkpoint_manifest = checkpoint_dir / "checkpoints.jsonl"
            no_complete_records = (
                not checkpoint_manifest.exists()
                or not checkpoint_manifest.read_text().strip()
            )
            if (
                checkpoint_manifest.exists()
                and "\n" not in checkpoint_manifest.read_text()
            ):
                try:
                    json.loads(checkpoint_manifest.read_text())
                except json.JSONDecodeError:
                    no_complete_records = True
            if no_complete_records:
                selected_output = dest / "input.qasm"
                result["fallback"] = "original_input"
    if (policy_run and selected_output is not None) or (
        not policy_run and len(headers) == 1
    ):
        final = dest / "final.qasm"
        if policy_run:
            shutil.copyfile(selected_output, final)
        else:
            final.write_text(output[headers[0].start() :])
        try:
            counts = audit_qasm(final, config["max_qubits"])
            if counts["n_qubits"] != identity["input"]["counts"]["n_qubits"]:
                raise ValueError("output declared qubit count differs from input")
            result.update(output_counts=counts, output_sha256=sha(final))
            verify_env = dict(env)
            verify_env.pop("QALM_TELEMETRY", None)
            verification = run_process(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--verify",
                    str(dest / "input.qasm"),
                    str(final),
                    str(1701 + seed),
                    "phase4" if policy_run else "legacy",
                ],
                str(PROJECT),
                verify_env,
                dest,
                "verification",
                resources["verification_timeout_s"],
            )
            result["verification_process"] = verification
            if verification["exit_code"] == 0 and not verification["timed_out"]:
                verdict = json.loads((dest / "verification.stdout.log").read_text())
                # Keep the historical verifier's explicit strict/rounding distinction.
                if verdict["verdict"] == "FAIL":
                    verdict["verdict"] = "fail"
                elif verdict["verdict"] == "ERROR":
                    verdict["verdict"] = "unverifiable"
                result["verification"] = verdict
            else:
                result["verification"] = {
                    "verdict": "unverifiable",
                    "reason": "verifier timeout or process failure",
                }
        except (ValueError, OSError, KeyError) as exc:
            result["verification"] = {"verdict": "unverifiable", "reason": str(exc)}
    if result["status"] == "ok" and result["verification"]["verdict"] not in {
        "pass",
        "pass_rounding",
    }:
        result["status"] = "verification_failed"
    # A watchdog timeout can still provide a verified within-budget checkpoint.
    # Crashes and schema-1 final-only diagnostics never qualify for timed scores.
    result["scoring_eligible"] = (
        policy_run
        and result["status"] in {"ok", "timeout"}
        and selected_output is not None
        and result["verification"]["verdict"] in {"pass", "pass_rounding"}
    )
    if policy_run:
        from qasm_metrics import analyze_file

        result["input_metrics"] = {
            k: v
            for k, v in analyze_file(dest / "input.qasm").items()
            if k != "operations"
        }
        if (dest / "final.qasm").exists() and result.get("output_counts"):
            result["output_metrics"] = {
                k: v
                for k, v in analyze_file(dest / "final.qasm").items()
                if k != "operations"
            }
        if result.get("policy_stats"):
            result["optimizer_elapsed_s"] = result["policy_stats"].get("elapsed_s")
            if result["optimizer_elapsed_s"] is not None:
                result["setup_shutdown_s"] = max(
                    0, process["wall_s"] - result["optimizer_elapsed_s"]
                )
    if not (dest / "telemetry.jsonl").exists():
        (dest / "telemetry.jsonl").write_text("")
        result["telemetry_present"] = False
    else:
        result["telemetry_present"] = True
    if policy_run and result["telemetry_present"]:
        phases = []
        for line in (dest / "telemetry.jsonl").read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # A kill can interrupt the last telemetry append.
            if event.get("event") == "phase_end":
                phases.append(event)
        result["phase_statistics"] = phases
    write_json(dest / "result.json", result)


def main():
    if sys.argv[1] == "--verify":
        verify_cli(*sys.argv[2:])
        return
    request = load_document(sys.argv[1])

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    # If the coordinator is killed, terminate this supervisor and its active child.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    if os.getppid() != request["parent_pid"]:
        return
    try:
        work(request)
    except KeyboardInterrupt:
        # No completion marker: resume keeps this attempt and starts a new one.
        sys.exit(130)
    except Exception as exc:
        write_json(
            Path(request["attempt_dir"]) / "result.json",
            {
                "job_id": request["job_id"],
                "status": "infrastructure_error",
                "error": repr(exc),
                "process": {},
                "verification": {"verdict": "unverifiable"},
                "scoring_eligible": False,
            },
        )


if __name__ == "__main__":
    main()
