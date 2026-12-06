"""Read and audit portable result snapshots without touching live run caches."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path


def read_bytes(path):
    """Read logical bytes from a file or its gzip-compressed counterpart."""
    path = Path(path)
    if path.is_file():
        return path.read_bytes()
    with gzip.open(path.with_name(path.name + ".gz"), "rb") as stream:
        return stream.read()


def read_json(path):
    return json.loads(read_bytes(path))


def audit_archive(campaign):
    """Validate the sanitized snapshot, not historical machine-bound job IDs."""
    campaign = Path(campaign).resolve()
    manifest = read_json(campaign / "ARCHIVE.json")
    if manifest.get("format") != "portable_results_v1":
        raise ValueError("unsupported result archive")
    for name, expected in manifest["files_sha256"].items():
        path = (campaign / name).resolve()
        if not path.is_relative_to(campaign) or not path.is_file():
            raise ValueError(f"missing or unsafe archive member: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"archive member changed: {name}")
    return manifest
