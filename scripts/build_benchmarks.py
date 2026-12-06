"""Audit S248/S26/S26PP and reproduce the immutable Phase 4 family splits.

The committed map is an explicit, reviewed conservative grouping, not a name
classifier at evaluation time. S26PP is inventoried to constrain leakage but
is not an additional optimization suite in this first comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from qasm_metrics import analyze_file
from run_heuristic import ARTIFACT, PROJECT, digest, load_document, sha, write_json

BENCH = PROJECT / "benchmarks"
MAP = BENCH / "family_groups_v1.json"
VERSION = "phase4_family_split_v1"


def inventory(mapping, artifact=ARTIFACT):
    """Audit source manifests and attach reviewed families and normalized signatures."""
    assignments = {}
    for group in mapping["groups"]:
        for member in group["members"]:
            if member in assignments:
                raise ValueError("family member assigned twice")
            assignments[member] = group["id"]
    rows, seen = [], set()
    for suite in ("S248", "S26", "S26PP"):
        with (artifact / f"repro/inputs/{suite}.csv").open() as stream:
            for source in csv.DictReader(stream):
                member = suite + ":" + source["name"]
                seen.add(member)
                if member not in assignments:
                    raise ValueError(f"unreviewed family: {member}")
                path = (artifact / source["path"]).resolve()
                if (
                    not path.is_relative_to(artifact.resolve())
                    or sha(path) != source["sha256"]
                ):
                    raise ValueError(f"source path/hash mismatch: {member}")
                m = analyze_file(path, 1000)
                if any(m[k] != int(source[k]) for k in ("total", "cx", "n_qubits")):
                    raise ValueError(f"source counts mismatch: {member}")
                # A semantic-format signature detects equal operation lists
                # across whitespace/expression/register spelling differences.
                # Rounded-angle matches constrain groups; they are not proofs.
                ops = [
                    (op, [round(v, 12) for v in p], q)
                    for op, p, q in m.pop("operations")
                ]
                normalized = digest({"qubits": m["n_qubits"], "operations": ops})
                rows.append(
                    {
                        **source,
                        **m,
                        "suite": suite,
                        "member_id": member,
                        "family_group": assignments[member],
                        "normalized_sha256": normalized,
                        "eligible": m["n_qubits"] <= 20 and suite != "S26PP",
                        "exclusion": "grouping_reference_only"
                        if suite == "S26PP"
                        else "over_20_declared_qubits"
                        if m["n_qubits"] > 20
                        else None,
                        "original_source": mapping["sources"][suite],
                        "preprocessing_history": mapping["preprocessing"][suite],
                    }
                )
    if seen != assignments.keys():
        raise ValueError("family map has unknown members")
    validate_groups(rows)
    return rows


def validate_groups(rows):
    """Keep exact duplicates, normalized duplicates and named variants in one family."""
    for key in ("sha256", "normalized_sha256"):
        groups = defaultdict(set)
        for row in rows:
            groups[row[key]].add(row["family_group"])
        if any(len(g) != 1 for g in groups.values()):
            raise ValueError(f"cross-family duplicate detected by {key}")
    # Raw and rotation-merged copies must always remain in the same group.
    by_name = defaultdict(set)
    for row in rows:
        by_name[row["name"]].add(row["family_group"])
    if any(len(g) != 1 for g in by_name.values()):
        raise ValueError("cross-suite related variant leak")


def make_outputs(mapping, rows):
    """Reproduce frozen partitions and training subsets using input metadata only."""
    assignments = {g["id"]: g["split"] for g in mapping["groups"]}
    if any(s not in {"train", "validation", "test"} for s in assignments.values()):
        raise ValueError("unknown split")
    # Exact byte duplicates are scored once; retain every alias in inventory.
    canonical = {}
    for row in sorted(rows, key=lambda r: (r["suite"] != "S26", r["member_id"])):
        if row["eligible"]:
            canonical.setdefault(row["sha256"], row)
    manifests = {}
    for split in ("train", "validation", "test"):
        selected = [
            r for r in canonical.values() if assignments[r["family_group"]] == split
        ]
        manifests[split] = manifest(split, selected)
    smoke_source = load_document(BENCH / "manifests/phase1_development_v1.json")
    smoke = [
        next(r for r in rows if r["suite"] == old["suite"] and r["name"] == old["name"])
        for old in smoke_source["circuits"]
    ]
    if any(assignments[r["family_group"]] != "train" for r in smoke):
        raise ValueError("previous development exposure outside training")
    manifests["smoke"] = manifest("smoke", smoke)
    # One circuit per training family, chosen from metadata only. Prefer the
    # established smoke representative; otherwise choose the smallest input.
    training = [
        r for r in canonical.values() if assignments[r["family_group"]] == "train"
    ]
    screen = []
    for group in sorted({r["family_group"] for r in training}):
        choices = [r for r in smoke if r["family_group"] == group] or [
            r for r in training if r["family_group"] == group
        ]
        screen.append(min(choices, key=lambda r: (r["total"], r["member_id"])))
    manifests["screen"] = manifest("screen", screen)
    summary = {
        "version": VERSION,
        "map_sha256": sha(MAP),
        "source_manifests": {
            s: sha(ARTIFACT / f"repro/inputs/{s}.csv") for s in ("S248", "S26", "S26PP")
        },
        "inventory_rows": len(rows),
        "eligible_entries": sum(r["eligible"] for r in rows),
        "unique_byte_hashes": len(canonical),
        "suite_counts": {
            s: {
                "entries": sum(r["suite"] == s for r in rows),
                "within_20": sum(r["suite"] == s and r["n_qubits"] <= 20 for r in rows),
            }
            for s in ("S248", "S26", "S26PP")
        },
        "splits": {
            s: {
                "circuits": len(m["circuits"]),
                "families": len({r["family_group"] for r in m["circuits"]}),
            }
            for s, m in manifests.items()
        },
        "exposure": mapping["exposure"],
        "assignment": assignments,
    }
    return {
        "inventory_v1.json": {"version": VERSION, "circuits": rows},
        "split_summary_v1.json": summary,
        **{f"manifests/phase4_{s}_v1.json": m for s, m in manifests.items()},
    }


def manifest(split, rows):
    names = Counter(r["name"] for r in rows)
    return {
        "schema_version": 1,
        "suite_id": f"phase4_{split}_v1",
        "purpose": "sealed until final evaluation"
        if split == "test"
        else f"{split}; family-group partition",
        "selection": VERSION
        + "; explicit family map; exact hash deduplication; no outcome-based selection",
        "circuits": [
            {
                **{
                    k: r[k]
                    for k in (
                        "name",
                        "path",
                        "sha256",
                        "n_qubits",
                        "total",
                        "cx",
                        "suite",
                        "family_group",
                    )
                },
                "name": r["suite"] + "__" + r["name"]
                if names[r["name"]] > 1
                else r["name"],
            }
            for r in sorted(rows, key=lambda r: (r["family_group"], r["name"]))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="reproduce and compare every frozen output"
    )
    args = parser.parse_args()
    outputs = make_outputs(load_document(MAP), inventory(load_document(MAP)))
    if args.check:
        for name, value in outputs.items():
            if load_document(BENCH / name) != value:
                raise ValueError(f"frozen benchmark changed: {name}")
    else:
        if any((BENCH / name).exists() for name in outputs):
            raise ValueError(
                "frozen outputs exist; use --check or create a new version"
            )
        for name, value in outputs.items():
            write_json(BENCH / name, value)
        paths = [MAP, *[BENCH / name for name in outputs]]
        write_json(
            BENCH / "freeze_v1.json",
            {
                "version": VERSION,
                "files": {str(p.relative_to(PROJECT)): sha(p) for p in paths},
            },
        )
    print(json.dumps(outputs["split_summary_v1.json"]["splits"]))


if __name__ == "__main__":
    main()
