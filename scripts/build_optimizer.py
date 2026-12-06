"""Build and freeze the tournament optimizer on Linux (including WSL)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from experiment_support import freeze, sha

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "local_results/build/cmake")
    parser.add_argument("--bundle", type=Path, default=ROOT / "local_results/build/optimizer")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("build with a Linux Python interpreter, including inside WSL")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    build, bundle = args.build_dir.resolve(), args.bundle.resolve()
    env = os.environ.copy()
    env.setdefault("RUSTUP_TOOLCHAIN", "stable")
    subprocess.run([
        "cmake", "-S", str(ROOT / "qalm-course-artifact"), "-B", str(build),
        "-G", "Ninja", "-DRust_TOOLCHAIN=" + env["RUSTUP_TOOLCHAIN"],
        "-DPython_EXECUTABLE=" + sys.executable,
    ], env=env, check=True)
    subprocess.run(["cmake", "--build", str(build), "--parallel", str(args.jobs),
                    "--target", "test_greedy_k_ablation"], env=env, check=True)
    if bundle.exists():
        if any(sha(bundle / name) != sha(build / name)
               for name in ("test_greedy_k_ablation", "libquartz_runtime.so")):
            raise ValueError("bundle differs; select a new --bundle to preserve existing runs")
        print(f"Reusing identical optimizer bundle: {bundle}")
    else:
        freeze(build, ROOT / "qalm-course-artifact", bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
