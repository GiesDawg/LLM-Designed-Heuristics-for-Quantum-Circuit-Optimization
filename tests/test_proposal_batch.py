"""Collection contract, source attribution, expansion and portable handoff checks."""
import contextlib
import copy
import io
import json
from pathlib import Path
import re
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = ROOT / "docs/LLM_HEURISTIC_PROPOSAL_CONTEXT.md"
sys.path.insert(0, str(ROOT / "scripts"))
import qalm_policy
import optimizer_config
import evaluate_heuristic as evaluator
import run_heuristic as runner
import validate_proposal_batch as contract


def proposal(proposal_id="probe", **changes):
    return {
        "proposal_id": proposal_id,
        "rationale": "Test a supported combination.",
        "expected_effects": {
            "total_gates": "Uncertain", "cx_gates": "Uncertain", "depth": "Uncertain"
        },
        "risks": "Uncertain runtime and quality.", "params": {}, **changes,
    }


def batch(*entries):
    return {"schema_version": 2, "batch_id": "test_v2", "proposals": list(entries)}


class ProposalContractTests(unittest.TestCase):
    def test_legacy_and_uniform_batches_have_identical_effective_settings(self):
        legacy = contract.load_batch(ROOT / 'tests/fixtures/proposals/heuristic_batch_v1.json')
        uniform = contract.load_batch(ROOT / 'tests/fixtures/proposals/heuristic_batch_v2.json')
        old_report = contract.validate_batch(legacy)
        new_report = contract.validate_batch(uniform)
        self.assertEqual(old_report['summary'], new_report['summary'])
        self.assertEqual(old_report['heuristics'], new_report['heuristics'])
        self.assertEqual(new_report['batch_schema_version'], 2)
        self.assertEqual(old_report['batch_schema_version'], 1)
        self.assertEqual(
            [r['submission'] for r in old_report['submissions']], legacy['proposals']
        )
        for heuristic in new_report['heuristics']:
            self.assertNotIn('policy', heuristic['heuristic'])

    def test_uniform_qalm_fields_lower_to_policy_without_native_hyperparameter_flags(self):
        for kind in ('random', 'stall'):
            hyper = {
                'kind': kind, 'max_k': 6, 'max_pool': 3, 'max_branch': 4,
                'stall_s': 0.1, 'cx_weight': 0.2, 'reducing_weight': 2,
                'exploit_every': 2, 'restart_on_empty': 1,
            }
            entry = proposal(optimizer='qalm', optimizer_params=hyper)
            report = contract.validate_batch(batch(entry))
            self.assertEqual(report['summary']['rejected'], 0)
            group, = report['heuristics']
            config = group['effective_config']
            self.assertEqual(config['policy'], group['heuristic']['optimizer_params'])
            self.assertEqual(config['optimizer_params'], {})
            for key, value in hyper.items():
                self.assertEqual(config['policy'][key], value)
            self.assertEqual(optimizer_config.native_arguments(config), ['--optimizer', 'qalm'])

    def test_schema_two_rejects_legacy_policy_and_conflicting_qalm_surfaces(self):
        for entry in (
            proposal(policy={'kind': 'stall'}),
            proposal(optimizer_params={'kind': 'random'}, policy={'kind': 'stall'}),
            proposal(optimizer='mcts', policy={'kind': 'default'}),
        ):
            report = contract.validate_batch(batch(entry))
            self.assertEqual(report['summary']['rejected'], 1)
            self.assertIn('policy', ' '.join(report['submissions'][0]['reasons']))
        omitted = proposal(optimizer='qalm', optimizer_params={})
        explicit = proposal('explicit', optimizer_params=dict(qalm_policy.DEFAULT))
        report = contract.validate_batch(batch(omitted, explicit))
        self.assertEqual(report['summary']['distinct_heuristics'], 1)
        with self.assertRaisesRegex(ValueError, 'schema_version'):
            contract.validate_batch({**batch(omitted), 'schema_version': 3})

    def test_examples_and_embedded_portable_json_are_valid(self):
        report = contract.validate_batch(
            contract.load_batch(ROOT / "tests/fixtures/proposals/heuristic_batch_v2.json")
        )
        self.assertEqual(report["summary"], {
            "submitted": 8, "accepted": 8, "rejected": 0,
            "distinct_heuristics": 8, "equivalent_submissions": 0,
            "distinct_candidates": 7,
        })
        context = CONTEXT.read_text(encoding="utf-8")
        examples = [
            json.loads(block)
            for block in re.findall(r"```json\n(.*?)\n```", context, re.S)
        ]
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0], contract.default_params())
        self.assertEqual(contract.validate_batch(examples[1])["summary"]["rejected"], 0)
        self.assertEqual(
            {p['optimizer'] for p in examples[1]['proposals']},
            set(optimizer_config.PARAMETERS),
        )

    def test_full_timed_default_and_static_expansion(self):
        original = batch(
            proposal(), proposal("static", params={"fixed_k": 3, "n_pool": 2})
        )
        before = copy.deepcopy(original)
        report = contract.validate_batch(original)
        self.assertEqual(original, before)
        self.assertFalse(report["execution_plan_frozen"])
        baseline, static = report["heuristics"]
        self.assertTrue(baseline["matches_baseline"])
        self.assertEqual(baseline["effective_config"]["policy_id"], "phase3_default_v1")
        self.assertEqual(baseline["heuristic"]["optimizer_params"], qalm_policy.DEFAULT)
        for group in (baseline, static):
            config = group["effective_config"]
            self.assertEqual(config, runner.validate_config(config))
            self.assertEqual(
                (config["schema_version"], config["budget_s"], config["seeds"]),
                (2, 60, [0, 1]),
            )
            self.assertEqual(config["params"]["cost_mode"], 0)
            self.assertEqual(config["resources"], runner.RESOURCE_DEFAULTS)
            self.assertEqual(config["split_id"], "phase4_train_v1")
            self.assertEqual(group["config_sha256"], runner.digest(config))
        self.assertEqual(static["effective_config"]["params"]["n_pool"], 2)
        self.assertFalse(static["matches_baseline"])

    def test_equivalent_defaults_numeric_aliases_and_attribution(self):
        first = proposal(
            "a", source={"model": "model_a"}, raw_response="Original response A"
        )
        second = proposal(
            "b", source={"model": "model_b", "offline_cost_usd": 0.02},
            params=contract.default_params(), optimizer_params=copy.deepcopy(qalm_policy.DEFAULT),
        )
        third = proposal(
            "c", optimizer_params={"kind": "default", "gate_weight": 1, "age_weight": -0.0}
        )
        report = contract.validate_batch(batch(first, second, third))
        self.assertEqual(report["summary"]["equivalent_submissions"], 2)
        group, = report["heuristics"]
        self.assertEqual(group["proposal_ids"], ["a", "b", "c"])
        self.assertEqual(group["proposal_indices"], [0, 1, 2])
        self.assertEqual(
            [r["submission"] for r in report["submissions"]], [first, second, third]
        )
        self.assertEqual(len({r["heuristic_sha256"] for r in report["submissions"]}), 1)
        reordered = json.loads(json.dumps(batch(first, second, third), sort_keys=True))
        self.assertEqual(report, contract.validate_batch(reordered))

    def test_duplicates_reject_all_occurrences_without_losing_valid_peers(self):
        entries = [
            proposal("collision"), proposal("good"),
            proposal("collision", params={"n_pool": 2}),
        ]
        report = contract.validate_batch(batch(*entries))
        self.assertEqual(
            [r["status"] for r in report["submissions"]],
            ["rejected", "accepted", "rejected"],
        )
        self.assertEqual(report["summary"]["accepted"], 1)
        for index in (0, 2):
            record = report["submissions"][index]
            self.assertEqual(record["submission"], entries[index])
            self.assertIn("duplicate proposal_id", " ".join(record["reasons"]))
            self.assertNotIn("heuristic_sha256", record)

    def test_reject_unsupported_fields_types_bounds_and_executable_controls(self):
        bad = [
            proposal(params={"n_pool": True}), proposal(params={"greedy_k": 2.0}),
            proposal(params={"n_pool": 0}), proposal(params={"n_branch": 6}),
            proposal(params={"fixed_k": 6}), proposal(params={"repeat_tol": 0.49}),
            proposal(params={"local_only": None}), proposal(params={"cost_mode": 2}),
            proposal(params={"exp_increase": 2}),
            proposal(params={"strictly_reducing": 2}),
            proposal(params={"two_way": 2}), proposal(params={"unknown": 1}),
            proposal(policy={}), proposal(optimizer_params=None),
            proposal(optimizer_params={"kind": "code"}),
            proposal(optimizer_params={"kind": "random", "random_weight": True}),
            proposal(optimizer_params={"kind": "random", "max_k": 8.0}),
            proposal(optimizer_params={"kind": "random", "growth": 0.051}),
            proposal(optimizer_params={"kind": "random", "reducing_weight": 0}),
            proposal(optimizer_params={"kind": "random", "exploit_every": 9}),
            proposal(optimizer_params={"kind": "random", "expression": "system()"}),
            proposal(source={"model": " "}), proposal(source={"offline_cost_usd": -1}),
            proposal(source={"path": "secret.txt"}), proposal(rationale=" "),
            proposal(expected_effects={"total_gates": "less"}),
            proposal("../path"), proposal("id\n"), proposal("a" * 97),
        ]
        for key, value in {
            "budget_s": 300, "seeds": [0], "resources": {}, "split_id": "test",
            "optimizer": "unknown", "command": "echo", "qasm": "edit", "path": "file",
        }.items():
            bad.append(proposal(**{key: value}))
        for index, entry in enumerate(bad):
            with self.subTest(index=index):
                report = contract.validate_batch(batch(entry, proposal("valid_peer")))
                self.assertEqual(report["summary"]["rejected"], 1)
                self.assertEqual(report["submissions"][0]["submission"], entry)
                self.assertTrue(report["submissions"][0]["reasons"])

    def test_runner_policy_dependencies_and_default_immutability(self):
        for changes, reason in [
            ({"optimizer_params": {"kind": "default", "max_k": 9}}, "immutable"),
            (
                {"params": {"n_pool": 3}, "optimizer_params": {"kind": "random", "max_pool": 2}},
                "caps below",
            ),
            ({"optimizer_params": {"kind": "stall", "max_branch": 2}}, "caps below"),
            (
                {"params": {"greedy_k": 3}, "optimizer_params": {"kind": "random", "max_k": 3}},
                "initial k",
            ),
            (
                {"params": {"fixed_k": 5}, "optimizer_params": {"kind": "stall", "max_k": 4}},
                "initial k",
            ),
        ]:
            with self.subTest(changes=changes):
                report = contract.validate_batch(batch(proposal(**changes)))
                self.assertEqual(report["summary"]["accepted"], 0)
                self.assertIn(reason, " ".join(report["submissions"][0]["reasons"]))

    def test_distinct_effective_configs_remain_distinct(self):
        report = contract.validate_batch(batch(
            proposal("base"), proposal("static", params={"fixed_k": 3}),
            proposal("random", optimizer_params={"kind": "random"}),
            proposal("stall", optimizer_params={"kind": "stall"}),
            proposal("weight", optimizer_params={"kind": "random", "gate_weight": 2}),
        ))
        self.assertEqual(report["summary"]["distinct_heuristics"], 5)

    def test_schema_and_portable_reference_cover_live_defaults_and_policy_bounds(self):
        schema = contract.load_batch(contract.SCHEMA)
        params = schema["$defs"]["params"]["properties"]
        self.assertEqual(
            {k: v["default"] for k, v in params.items()}, contract.default_params()
        )
        policy = schema["$defs"]["qalm_optimizer_params"]["properties"]
        self.assertEqual(
            {k: v["default"] for k, v in policy.items()}, qalm_policy.DEFAULT
        )
        for key, (low, high) in qalm_policy.BOUNDS.items():
            self.assertEqual(
                (policy[key]["minimum"], policy[key]["maximum"]), (low, high)
            )
        context = CONTEXT.read_text(encoding="utf-8")
        # Optimizer hyperparameters are documented in separate per-method tables.
        shared = context.split('## Optimizer selection')[0]
        policy_text = context.split('## QALM optimizer_params reference')[1]
        policy_text = policy_text.split('## Circuit family reference')[0]
        rows = re.findall(
            r"^\| `([^`]+)` \| ([^|]+) \| ([^|]+) \|",
            shared + policy_text, re.M,
        )
        documented = {
            key: (kind.strip(), default.strip()) for key, kind, default in rows
        }
        self.assertEqual(set(documented), set(params) | set(policy))
        for key, value in {**contract.default_params(), **qalm_policy.DEFAULT}.items():
            if key != "kind":
                self.assertEqual(float(documented[key][1]), value)
                integral = (
                    key in params and key != "repeat_tol" or key in qalm_policy.INTEGER
                )
                expected = "integer" if integral else "number"
                self.assertEqual(documented[key][0], expected)

    def test_each_optimizer_and_every_hyperparameter_bound_can_be_proposed(self):
        entries = []
        for name, fields in optimizer_config.PARAMETERS.items():
            entries.append(proposal(name + '_defaults', optimizer=name))
            for key, (_, low, high, _) in fields.items():
                for side, value in (('low', low), ('high', high)):
                    hyper = {key: value}
                    if key == 'queue_keep':
                        hyper['queue_limit'] = 100000
                    if key == 'min_depth':
                        hyper['max_depth'] = 64
                    entries.append(proposal(
                        name + '_' + key + '_' + side,
                        optimizer=name, optimizer_params=hyper,
                    ))
        report = contract.validate_batch(batch(*entries))
        rejected = [r for r in report['submissions'] if r['status'] == 'rejected']
        self.assertEqual(rejected, [])
        for row in report['heuristics']:
            config = row['effective_config']
            wire = optimizer_config.native_arguments(config)
            self.assertEqual(wire[1], config['optimizer'])
            for key, value in config['optimizer_params'].items():
                self.assertIn(f'{key}={value:.17g}', wire)

    def test_all_shared_controls_can_change_and_budget_stays_fixed(self):
        changes = dict(
            greedy_k=3, n_pool=5, n_branch=5, repeat_tol=3, fixed_k=5,
            local_only=0, enqueue=1, exp_increase=1, strictly_reducing=1,
            two_way=1, cost_mode=1,
        )
        entries = [proposal(name, optimizer=name, params=changes)
                   for name in optimizer_config.PARAMETERS]
        report = contract.validate_batch(batch(*entries))
        self.assertEqual(report['summary']['rejected'], 0)
        for row in report['heuristics']:
            config = row['effective_config']
            self.assertEqual(config['params'], changes)
            self.assertEqual(config['budget_s'], 60)
            job, = runner.make_jobs(
                {**config, 'seeds': [0]},
                [{'name': 'probe', 'input_path': 'input.qasm'}],
                {'optimizer_capability': optimizer_config.CAPABILITY}, {}, 'manifest',
                Path('binary'), runner.ARTIFACT,
            )
            self.assertEqual(job['argv'][3:12],
                             ['60', '3', '5', '5', '3.0', '1', '1', '0', '1'])
            self.assertEqual(job['argv'][13:17], ['5', '1', '1', '0'])

    def test_optimizer_identity_aliases_and_changes_are_preserved(self):
        entries = [
            proposal('implicit'), proposal('explicit', optimizer='qalm', optimizer_params={}),
            proposal('bandit_a', optimizer='bandit', optimizer_params={'ucb_exploration': 2}),
            proposal('bandit_b', optimizer='bandit', optimizer_params={
                'ucb_exploration': 2.0, 'discount': 0.95, 'min_depth': 1,
                'max_depth': 0, 'queue_limit': 2000, 'queue_keep': 0,
            }),
            proposal('bandit_c', optimizer='bandit', optimizer_params={'discount': 0.9}),
            proposal('mcts', optimizer='mcts'),
            proposal('cost', params={'cost_mode': 1}),
        ]
        report = contract.validate_batch(batch(*entries))
        hashes = [r['heuristic_sha256'] for r in report['submissions']]
        self.assertEqual(hashes[0], hashes[1])
        self.assertEqual(hashes[2], hashes[3])
        self.assertEqual(len(set(hashes)), 5)

    def test_incompatible_optimizers_hyperparameters_and_caps_are_rejected(self):
        entries = [
            proposal(optimizer='qalm', optimizer_params={'discount': 0.9}),
            proposal(optimizer='bandit', optimizer_params={'temperature_scale': 0.1}),
            proposal(optimizer='mcts', optimizer_params={'kind': 'stall'}),
            proposal(optimizer='vns', optimizer_params={'kind': 'random'}),
            proposal(optimizer='annealing', optimizer_params={'kind': 'default', 'growth': 0.01}),
            proposal(optimizer='bandit', optimizer_params={'discount': True}),
            proposal(optimizer='mcts', optimizer_params={'tree_limit': 2.0}),
            proposal(optimizer='bandit', optimizer_params={'discount': 0}),
            proposal(optimizer='mcts', optimizer_params={'queue_keep': 2000}),
            proposal(optimizer='vns', optimizer_params={'min_depth': 4, 'max_depth': 3}),
            proposal(optimizer='vns', optimizer_params={'min_depth': 7}, params={'exp_increase': 1}),
            proposal(optimizer='annealing', optimizer_params={'proposal_depth': 5, 'max_depth': 4}),
        ]
        for entry in entries:
            with self.subTest(entry=entry):
                self.assertEqual(contract.validate_batch(batch(entry))['summary']['rejected'], 1)
        valid = proposal(optimizer='vns', optimizer_params={'min_depth': 6},
                         params={'exp_increase': 1})
        self.assertEqual(contract.validate_batch(batch(valid))['summary']['rejected'], 0)

    def test_schema_and_portable_optimizer_tables_match_live_contract(self):
        schema = contract.load_batch(contract.SCHEMA)
        context = CONTEXT.read_text(encoding='utf-8')
        for name, fields in optimizer_config.PARAMETERS.items():
            actual = schema['$defs'][name + '_optimizer_params']['properties']
            if name == 'qalm':
                self.assertEqual(set(actual), set(qalm_policy.DEFAULT))
                continue
            self.assertEqual(set(actual), set(fields))
            if not fields:
                continue
            section = context.split('### ' + name + '\n')[1].split('\n### ')[0]
            rows = re.findall(
                r'^\| `([^`]+)` \| (integer|number) \| ([^|]+) \| ([^|]+) \|',
                section, re.M,
            )
            self.assertEqual({r[0] for r in rows}, set(fields))
            for key, kind, default, bounds in rows:
                expected, low, high, integral = fields[key]
                self.assertEqual((actual[key]['default'], actual[key]['minimum'],
                                  actual[key]['maximum']), (expected, low, high))
                self.assertEqual(float(default), expected)
                self.assertEqual(tuple(map(float, bounds.strip().split('..'))), (low, high))
                self.assertEqual(kind, 'integer' if integral else 'number')

    def test_every_family_has_description_example_and_no_heldout_input_identity(self):
        groups = runner.load_document(ROOT / 'benchmarks/family_groups_v1.json')['groups']
        data = runner.load_document(ROOT / 'docs/data/proposal_family_context_v1.json')
        context = CONTEXT.read_text(encoding='utf-8')
        self.assertEqual({r['family_group'] for r in data['families']}, {g['id'] for g in groups})
        inventory = runner.load_document(ROOT / 'benchmarks/inventory_v1.json')['circuits']
        train = runner.load_document(ROOT / 'benchmarks/manifests/phase4_train_v1.json')['circuits']
        for family in data['families']:
            self.assertIn('| `' + family['family_group'] + '` | ' + family['description'], context)
            example = family['example']
            if example['kind'] == 'training_input':
                self.assertIn(example['sha256'], {r['sha256'] for r in train})
                row = next(r for r in inventory if r['sha256'] == example['sha256'])
                self.assertEqual({k: example[k] for k in ('n_qubits', 'total', 'cx', 'depth')},
                                 {k: row[k] for k in ('n_qubits', 'total', 'cx', 'depth')})
            else:
                self.assertTrue(example['description'].strip())
                self.assertIn(example['description'], context)
        for split in ('validation', 'test'):
            for row in runner.load_document(ROOT / f'benchmarks/manifests/phase4_{split}_v1.json')['circuits']:
                self.assertNotIn('`' + row['name'] + '`', context)

    def test_paired_evaluator_accepts_selectable_internal_cost_with_fixed_baseline(self):
        candidate = contract.validate_batch(batch(proposal(
            optimizer='annealing', params={'cost_mode': 1},
        )))['heuristics'][0]['effective_config']
        baseline = contract.validate_batch(batch(proposal()))['heuristics'][0]['effective_config']
        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / 'baseline.json', Path(directory) / 'candidate.json']
            for path, config in zip(files, (baseline, candidate)):
                path.write_text(json.dumps(config))
            fixture = {'name': 'probe', 'input_path': 'input.qasm', 'sha256': 'input'}
            with patch.object(runner, 'build_identity', return_value={
                'optimizer_capability': optimizer_config.CAPABILITY,
            }), patch.object(runner, 'select_inputs', return_value=[fixture]), patch(
                'subprocess.run', return_value=subprocess.CompletedProcess(
                    [], 0, qalm_policy.CAPABILITY, ''
                ),
            ):
                jobs, _ = evaluator.prepare(
                    files, ROOT / 'benchmarks/manifests/phase4_train_v1.json',
                    Path('binary'), 'promotion', 60, [0, 1],
                )
                self.assertEqual(len(jobs), 4)
                self.assertEqual({j['identity']['seed'] for j in jobs}, {0, 1})
                self.assertEqual({j['identity']['config']['params']['cost_mode'] for j in jobs}, {0, 1})
                parallel, _ = evaluator.prepare(
                    files, ROOT / 'benchmarks/manifests/phase4_train_v1.json',
                    Path('binary'), 'promotion', 60, [0, 1], workers=4,
                )
                self.assertEqual({j['identity']['config']['resources']['workers']
                                  for j in parallel}, {4})
                self.assertEqual({j['identity']['evaluator']['scheduling']['version']
                                  for j in parallel}, {evaluator.SCHEDULER})
                self.assertTrue({j['job_id'] for j in jobs}.isdisjoint(
                    {j['job_id'] for j in parallel}))
                with self.assertRaisesRegex(ValueError, 'immutable paper default'):
                    evaluator.prepare(
                        list(reversed(files)), ROOT / 'benchmarks/manifests/phase4_train_v1.json',
                        Path('binary'), 'promotion', 60, [0, 1],
                    )

    def test_invalid_envelopes_and_malformed_entries(self):
        for invalid in [[], {}, batch(), {**batch(proposal()), "schema_version": True},
                        {**batch(proposal()), "batch_id": "bad\n"},
                        {**batch(proposal()), "extra": 1},
                        {**batch(proposal()), "proposals": {}}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                contract.validate_batch(invalid)
        report = contract.validate_batch(batch(None, 7, {}, proposal("valid")))
        self.assertEqual(
            (report["summary"]["accepted"], report["summary"]["rejected"]), (1, 3)
        )

    def test_strict_json_keys_constants_and_numeric_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.json"
            for content in ['{"a": 1, "a": 2}', '{"x": NaN}', '{"x": Infinity}',
                            '{"x": 1e999}', '{"source": {"model": "a", "model": "b"}}']:
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    contract.load_batch(path)

    def test_cli_retains_rejections_hashes_input_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.json"
            output = Path(directory) / "audit.json"
            path.write_text(
                json.dumps(batch(
                    proposal(), proposal("bad", optimizer_params={"kind": "default", "growth": 0})
                )), encoding="utf-8",
            )
            original = path.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()), patch(
                "subprocess.run", side_effect=AssertionError("no subprocess allowed")
            ):
                self.assertEqual(contract.main([str(path), "--out", str(output)]), 1)
            saved = output.read_bytes()
            report = json.loads(saved)
            self.assertEqual(report["batch_file_sha256"], runner.sha(path))
            self.assertEqual(report["submissions"][1]["status"], "rejected")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(contract.main([str(path), "--out", str(output)]), 2)
            self.assertEqual(
                (path.read_bytes(), output.read_bytes()), (original, saved)
            )
            path.write_text("{", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(contract.main([str(path)]), 2)


if __name__ == "__main__":
    unittest.main()
