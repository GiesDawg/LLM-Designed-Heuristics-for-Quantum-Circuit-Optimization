"""Portable evidence remains complete, private and independently rescorable."""
import json
from pathlib import Path, PureWindowsPath
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from archive_io import audit_archive, read_json
import validate_proposal_batch as contract


class PortableResultsTests(unittest.TestCase):
    def test_original_llm_submissions_and_all_expanded_configs_are_retained(self):
        collected = contract.load_batch(ROOT / "proposals/collected_round1.json")
        originals = []
        for model in ("Neon", "Opus", "Sol"):
            submission = contract.load_batch(ROOT / f"configs/heuristics/{model}_round1.json")
            originals.extend(submission["proposals"])
        self.assertEqual(sorted(originals, key=lambda p: p["proposal_id"]),
                         sorted(collected["proposals"], key=lambda p: p["proposal_id"]))
        expanded = contract.validate_batch(collected)
        self.assertEqual(expanded["summary"]["accepted"], 15)
        campaign = ROOT / "results/collected_round1_train_v2"
        for group in expanded["heuristics"]:
            expected = group["effective_config"]
            saved = read_json(campaign / "configs" / (expected["policy_id"] + ".json"))
            for field in ("params", "optimizer", "optimizer_params", "policy"):
                self.assertEqual(saved.get(field), expected.get(field), field)

    def test_archives_are_integral_and_json_has_no_personal_absolute_paths(self):
        def check(value):
            if isinstance(value, dict):
                self.assertNotIn("machine", value)
                for k, v in value.items():
                    check(k)
                    check(v)
            elif isinstance(value, list):
                for v in value:
                    check(v)
            elif isinstance(value, str):
                self.assertFalse(PureWindowsPath(value).is_absolute(), value[:120])
                self.assertFalse(value.startswith("/"), value[:120])
        for campaign in (ROOT / "results").iterdir():
            if not campaign.is_dir():
                continue
            manifest = audit_archive(campaign)
            for name in manifest["files_sha256"]:
                if name.endswith((".json", ".json.gz")):
                    path = campaign / name.removesuffix(".gz")
                    check(read_json(path))

    def test_all_300_second_scores_reconstruct_from_verified_runs(self):
        from export_showdown_leaderboard_table import table_results
        for name, methods, cases in (("final_showdown_train_300s_v1", 1, 300),
                                     ("top4_extension_train_300s_v1", 5, 299)):
            rows, provenance = table_results(ROOT / "results" / name)
            self.assertEqual(len(rows), methods + 1)
            self.assertEqual(provenance["paired_cases"], cases)


if __name__ == "__main__":
    unittest.main()
