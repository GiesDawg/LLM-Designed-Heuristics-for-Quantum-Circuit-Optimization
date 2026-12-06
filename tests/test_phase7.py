"""Shared exclusions, statistical weighting, ties and evidence export regressions."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_heuristic as evaluator
import report_phase7 as report


def fixture():
    jobs, runs = [], {}
    for circuit, gates in [("a", 100), ("b", 200)]:
        for seed in (0, 1):
            for policy in ("base", "candidate"):
                job_id = f"{circuit}_{seed}_{policy}"
                jobs.append({"job_id": job_id, "identity": {"seed": seed,
                             "input": {"name": circuit, "sha256": circuit},
                             "config": {"policy_id": policy}}})
                runs[job_id] = {"status": "ok", "scoring_eligible": True,
                                "verification": {"verdict": "pass"},
                                "output_metrics": {"total": gates, "cx": 10, "depth": 20}}
    return jobs, runs


class CohortTests(unittest.TestCase):
    def test_candidate_failure_excludes_every_method_on_same_block(self):
        jobs, runs = fixture()
        runs["a_0_candidate"].update(status="optimizer_failed", scoring_eligible=False)
        kept, excluded = report.shared_cohort(jobs, runs, ["base", "candidate"])
        self.assertEqual(set(kept), {("a", 1), ("b", 0), ("b", 1)})
        self.assertEqual(len(excluded), 1)
        self.assertEqual(excluded[0]["failures"][0]["policy_id"], "candidate")
        self.assertFalse(excluded[0]["all_methods_failed"])

    def test_default_failure_uses_same_exclusion(self):
        jobs, runs = fixture()
        runs["b_1_base"].update(status="optimizer_failed", scoring_eligible=False)
        kept, _ = report.shared_cohort(jobs, runs, ["base", "candidate"])
        self.assertNotIn(("b", 1), kept)
        self.assertIn(("b", 0), kept)

    def test_all_failed_circuit_disappears_without_penalty(self):
        jobs, runs = fixture()
        for key in runs:
            if key.startswith("a_"):
                runs[key].update(status="verification_failed", scoring_eligible=False)
        original = copy.deepcopy(runs)
        kept, excluded = report.shared_cohort(jobs, runs, ["base", "candidate"])
        self.assertEqual(set(kept), {("b", 0), ("b", 1)})
        self.assertTrue(all(b["all_methods_failed"] for b in excluded))
        self.assertEqual(runs, original)

    def test_unverifiable_is_excluded_even_with_inconsistent_eligibility(self):
        jobs, runs = fixture()
        runs["a_0_candidate"]["verification"]["verdict"] = "unverifiable"
        kept, _ = report.shared_cohort(jobs, runs, ["base", "candidate"])
        self.assertNotIn(("a", 0), kept)

    def test_rounding_passes_remain_valid(self):
        jobs, runs = fixture()
        runs["a_0_candidate"]["verification"]["verdict"] = "pass_rounding"
        kept, excluded = report.shared_cohort(jobs, runs, ["base", "candidate"])
        self.assertEqual(len(kept), 4)
        self.assertEqual(excluded, [])

    def test_missing_duplicate_and_incomplete_coverage_rejected(self):
        jobs, runs = fixture()
        with self.assertRaisesRegex(ValueError, "incomplete batch"):
            report.shared_cohort(jobs, {k: v for k, v in runs.items() if k != "a_0_base"}, ["base", "candidate"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report.shared_cohort(jobs + [jobs[0]], runs, ["base", "candidate"])
        with self.assertRaisesRegex(ValueError, "coverage"):
            report.shared_cohort(jobs[1:], runs, ["base", "candidate"])


class StatisticalTests(unittest.TestCase):
    def test_bootstrap_matches_existing_family_resampling(self):
        rows = []
        pairs = []
        # Unequal family sizes and seed counts distinguish circuit weighting
        # from either per-run weighting or equal-family weighting.
        for circuit, family, gains in [("a", "large", [.1, .3]), ("b", "large", [-.1]), ("c", "small", [.4, .6])]:
            mean = sum(gains) / len(gains)
            rows.append({"family_group": family, "gains": {m: mean for m in report.METRICS}})
            for seed, value in enumerate(gains):
                pairs.append({"policy_id": "candidate", "circuit": circuit, "family_group": family,
                              "seed": seed, "gains": {m: value for m in report.METRICS},
                              "candidate_eligible": True, "default_eligible": True, "candidate_verdict": "pass"})
        actual = report.bootstrap_summary(rows)
        expected = evaluator.summarize_pairs(pairs, ["candidate"])["candidate"]["metrics"]
        for metric in report.METRICS:
            for key in ["mean_gain", "median_gain", "win_rate", "tie_rate", "loss_rate", "family_mean_gain"]:
                self.assertAlmostEqual(actual[metric][key], expected[metric][key], places=14)
            for a, e in zip(actual[metric]["family_bootstrap_95"], expected[metric]["family_bootstrap_95"]):
                self.assertAlmostEqual(a, e, places=14)
        self.assertAlmostEqual(actual["total"]["mean_gain"], .2)
        self.assertNotAlmostEqual(actual["total"]["mean_gain"], sum([.1, .3, -.1, .4, .6]) / 5)

    def test_exact_ties_share_competition_rank(self):
        rows = [{"method": m, "mean_gate_gain_pct": score} for m, score in [("z", 2), ("a", 2), ("b", 1)]]
        ranked = report.assign_ranks(rows)
        self.assertEqual([r["rank"] for r in ranked], [1, 1, 3])
        self.assertEqual([r["mean_gate_gain_pct"] for r in ranked], [2, 2, 1])

    def test_pareto_uses_three_metrics_and_keeps_exact_ties(self):
        rows = []
        for policy, values in [("a", [1, 2, 0]), ("b", [0, 1, 0]), ("c", [0, 0, 2]), ("d", [1, 2, 0])]:
            rows.append(dict(zip(["policy_id", "mean_gate_gain_pct", "mean_cx_gain_pct", "mean_depth_gain_pct"], [policy] + values)))
        self.assertEqual(set(report.pareto_ids(rows)), {"a", "c", "d"})

    def test_zero_reference_and_canonical_hash(self):
        self.assertEqual(report.gain(0, 0), 0)
        self.assertEqual(report.gain(0, 2), -2)
        self.assertEqual(report.canonical_sha({"a": 1, "b": 2}), report.canonical_sha({"b": 2, "a": 1}))


class ActualCampaignTests(unittest.TestCase):
    """Independent checks of deliverables when the local campaign is present."""
    directory = ROOT / "results/collected_round1_train_v2/phase7"

    @unittest.skipUnless(directory.is_dir(), "local result artifact is not checked in")
    def test_export_counts_hashes_and_direct_score_reconstruction(self):
        import csv
        path = self.directory
        analysis = json.loads((path / "analysis.json").read_text())
        self.assertEqual(analysis["counts"]["retained_cases_per_method"], 297)
        self.assertEqual(analysis["counts"]["retained_circuits"], 150)
        self.assertEqual(analysis["counts"]["complete_two_seed_circuits"], 147)
        with (path / "tables/per_run.csv").open(encoding="utf-8-sig", newline="") as stream:
            runs = list(csv.DictReader(stream))
        self.assertEqual(len(runs), 4752)
        groups = {}
        for row in runs:
            self.assertNotEqual(row["circuit"], "plus63mod8192_164")
            self.assertIn(row["verification"], {"pass", "pass_rounding"})
            direct = (float(row["base_total"]) - float(row["total"])) / max(float(row["base_total"]), 1)
            groups.setdefault((row["policy_id"], row["circuit"]), []).append(direct)
        for leader in analysis["leaderboard"]:
            values = [sum(v) / len(v) for (p, _), v in groups.items() if p == leader["policy_id"]]
            self.assertAlmostEqual(100 * sum(values) / len(values), leader["mean_gate_gain_pct"], places=12)
        for name in ["average_gate_reduction_pct", "best_gate_count"]:
            with (path / "tables" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames[0], "starting_gates")
                self.assertEqual(len(list(reader)), 150)
        provenance = json.loads((path / "provenance.json").read_text())
        for name, expected in provenance["outputs_sha256"].items():
            self.assertEqual(report.sha(path / name), expected, name)
        for name, expected in provenance["source_sha256"].items():
            self.assertEqual(report.sha(path.parent / name), expected, name)


if __name__ == "__main__":
    unittest.main()
