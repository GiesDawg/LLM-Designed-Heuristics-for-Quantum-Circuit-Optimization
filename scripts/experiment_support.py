"""Shared hashing, build freezing and numerical verification for experiment runners."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
ARTIFACT = PROJECT / "qalm-course-artifact"
sys.path.insert(0, str(ARTIFACT / "repro/harness"))
THREAD_VARS = ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    """Replace JSON atomically so readers cannot observe a partially written record."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def command_info(argv, cwd=None):
    try:
        p = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=60, check=False
        )
        return {
            "argv": list(map(str, argv)),
            "exit_code": p.returncode,
            "stdout": p.stdout,
            "stderr": p.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"argv": list(map(str, argv)), "error": str(exc)}


def freeze(build, source, out):
    """Preserve the executable/runtime pair, its source archive and build provenance."""
    out.mkdir(parents=True, exist_ok=False)
    files = ["test_greedy_k_ablation", "libquartz_runtime.so"]
    for name in files:
        shutil.copy2(build / name, out / name)
    sources = {}
    for rel in ("src", "roqc"):
        for p in sorted((source / rel).rglob("*")):
            if p.is_file() and not {"target", ".git", "build"}.intersection(p.parts):
                sources[str(p.relative_to(source))] = sha(p)
    for rel in ("CMakeLists.txt", "eccset/Nam_5_3_complete_ECC_set.json"):
        sources[rel] = sha(source / rel)
    # Preserve the actual source independently of later workspace edits.
    import tarfile

    with tarfile.open(out / "source.tar.gz", "w:gz") as archive:
        for rel in sources:
            archive.add(source / rel, arcname=rel, recursive=False)
    record = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": str(source),
        "python": sys.version,
        "source_hashes": sources,
        "binary_hashes": {n: sha(out / n) for n in files},
    }
    write_json(out / "provenance.json", record)
    print(f"Frozen build: {out}", flush=True)


def verify_final(original, final, seed):
    """Check final-output equivalence; timing eligibility is audited separately."""
    import numpy as np
    from verify import FIXED, parse, simulate
    from verify_qasm import load_circuit, read_qasm

    n, a = load_circuit(read_qasm(original), parse, FIXED, np)
    m, b = load_circuit(read_qasm(final), parse, FIXED, np)
    if n != m or not 1 <= n <= 20:
        return {"verdict": "FAIL", "reason": "qubit mismatch or outside 1..20"}
    if n <= 8:
        result = command_info(
            [
                sys.executable,
                str(PROJECT / "scripts/verify_qasm.py"),
                str(original),
                str(final),
            ]
        )
        # Full-matrix strict check first. Allow a separately labeled random-state
        # rounding check for arbitrary-angle serializations, never hide strict failure.
        if result.get("exit_code") == 0:
            return {
                "verdict": "pass",
                "method": "full_basis",
                "tolerance": 1e-8,
                "details": result,
            }
        if result.get("exit_code") != 1:
            return {"verdict": "ERROR", "details": result}
    else:
        result = None
    rng = np.random.default_rng(seed)
    overlaps = []
    for _ in range(4):
        state = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        state /= np.linalg.norm(state)
        left = simulate(n, a, state.copy())
        right = simulate(n, b, state.copy())
        overlaps.append(float(abs(np.vdot(left, right))))
    worst = min(overlaps)
    # A strict full-basis failure cannot become a strict pass merely because
    # random-state overlap is less sensitive to a small angle discrepancy.
    verdict = (
        "pass"
        if result is None and worst >= 1 - 1e-9
        else "pass_rounding"
        if worst >= 1 - 1e-6
        else "FAIL"
    )
    return {
        "verdict": verdict,
        "method": "random_states",
        "seed": seed,
        "probes": 4,
        "overlaps": overlaps,
        "strict_threshold": 1 - 1e-9,
        "rounding_threshold": 1 - 1e-6,
        "full_basis_check": result,
    }
