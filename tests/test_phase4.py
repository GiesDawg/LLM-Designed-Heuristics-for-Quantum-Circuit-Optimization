"""Leakage, metrics, exact-checkpoint recovery, verifier and paired-score regressions."""
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_verify as verifier
import build_benchmarks as bench
import evaluate_heuristic as evaluator
import qalm_policy
import run_heuristic as runner
from qasm_metrics import analyze_text

HEADER = 'OPENQASM 2.0; include "qelib1.inc"; '


class MetricAndVerifierTests(unittest.TestCase):
    def test_parallel_layers_idle_wires_and_multiple_registers(self):
        result = analyze_text(
            HEADER
            + 'qreg a[2]; qreg b[3]; h a[0]; x b[0]; cx a[0],a[1]; rz(pi/4) b[0]; cx a[1],b[0];'
        )
        self.assertEqual(
            [
                result[k]
                for k in (
                    'total',
                    'cx',
                    'n_qubits',
                    'active_qubits',
                    'depth',
                    'cx_depth',
                )
            ],
            [5, 2, 5, 3, 3, 2],
        )
        self.assertEqual(analyze_text(HEADER + 'qreg q[20];')['depth'], 0)

    def test_unsupported_constructs_do_not_get_metrics(self):
        for source in (
            'qreg q[2]; measure q[0] -> c[0];',
            'qreg q[2]; barrier q[0];',
            'qreg q[2]; reset q[0];',
            'qreg q[2]; swap q[0],q[1];',
            'qreg q[2]; h q;',
            'qreg q[2]; cx q[0],q[00];',
            'qreg q[2]; h q[2];',
            'qreg q[2]; h q[0] garbage;',
            'qreg q[2]; rz(1e999) q[0];',
            'qreg q[21];',
            'qreg q[2]; h q[0]; qreg r[1];',
            'qreg q[2]; qreg q[1];',
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                analyze_text(HEADER + source)

    def test_full_basis_and_rounding_verdicts_and_register_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / 'a.qasm', Path(directory) / 'b.qasm'
            a.write_text(HEADER + 'qreg q[1];')
            b.write_text(HEADER + 'qreg q[1]; h q[0]; h q[0];')
            record = verifier.verify_pair(a, b, 1701)
            self.assertEqual(record['verdict'], 'pass')
            self.assertIn('full_basis_error', record)
            b.write_text(HEADER + 'qreg q[1]; rz(pi) q[0];')
            self.assertEqual(verifier.verify_pair(a, b, 1701)['verdict'], 'fail')
            b.write_text(HEADER + 'qreg q[1]; rx(0.000002) q[0];')
            record = verifier.verify_pair(a, b, 1701)
            self.assertEqual(record['verdict'], 'pass_rounding')
            self.assertEqual((record['seed'], record['probes']), (1701, 4))

    def test_large_circuit_uses_seeded_states_and_never_full_unitaries(self):
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / 'a.qasm'
            a.write_text(HEADER + 'qreg q[9]; h q[0]; cx q[0],q[8];')
            with patch(
                'verify_qasm.full_basis_error',
                side_effect=AssertionError('large matrix'),
            ):
                first = verifier.verify_pair(a, a, 1742)
                second = verifier.verify_pair(a, a, 1742)
            self.assertEqual(first, second)
            self.assertEqual(first['verdict'], 'pass')
            self.assertEqual(first['probes'], 4)


class SplitAndScoreTests(unittest.TestCase):
    def test_frozen_family_hash_variant_and_smoke_separation(self):
        evaluator.audit_frozen_benchmarks()
        inventory = runner.load_document(ROOT / 'benchmarks/inventory_v1.json')[
            'circuits'
        ]
        bench.validate_groups(inventory)
        splits = {
            s: runner.load_document(ROOT / f'benchmarks/manifests/phase4_{s}_v1.json')[
                'circuits'
            ]
            for s in ('train', 'validation', 'test', 'smoke')
        }
        for key in ('family_group', 'sha256'):
            sets = [
                {r[key] for r in splits[s]} for s in ('train', 'validation', 'test')
            ]
            self.assertFalse(
                sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]
            )
        self.assertLessEqual(
            {r['sha256'] for r in splits['smoke']},
            {r['sha256'] for r in splits['train']},
        )
        self.assertTrue(
            all(r['n_qubits'] <= 20 for rows in splits.values() for r in rows)
        )
        for split, rows in splits.items():
            self.assertEqual(len({r['name'] for r in rows}), len(rows))
            config = runner.load_document(
                ROOT / 'configs/experiments/phase3_default_v1.json'
            )
            config['split_id'] = f'phase4_{split}_v1'
            # Metadata/signatures were audited at freeze; selected launch inputs
            # are independently hashed/counted by the runner as well.
            if split == 'smoke':
                self.assertEqual(
                    len(
                        runner.select_inputs(
                            runner.load_document(
                                ROOT / f'benchmarks/manifests/phase4_{split}_v1.json'
                            ),
                            config,
                            runner.ARTIFACT,
                            [],
                        )
                    ),
                    7,
                )

    def test_cross_family_duplicate_and_raw_variant_leaks_rejected(self):
        a = {'name': 'x', 'family_group': 'a', 'sha256': '1', 'normalized_sha256': '2'}
        for b in (
            {**a, 'name': 'y', 'family_group': 'b'},
            {**a, 'family_group': 'b', 'sha256': '3', 'normalized_sha256': '4'},
        ):
            with self.assertRaises(ValueError):
                bench.validate_groups([a, b])

    def test_seed_average_precedes_circuit_average_and_family_bootstrap_repeats(self):
        rows = [
            {
                'policy_id': 'p',
                'circuit': c,
                'family_group': f,
                'seed': s,
                'gains': dict.fromkeys(evaluator.METRICS, g),
                'candidate_eligible': True,
                'default_eligible': True,
                'candidate_verdict': 'pass',
            }
            for c, f, s, g in [
                ('a', 'f', 0, 0.2),
                ('a', 'f', 1, 0.4),
                ('b', 'g', 0, -0.3),
            ]
        ]
        a = evaluator.summarize_pairs(rows, ['p'])
        self.assertAlmostEqual(a['p']['metrics']['total']['mean_gain'], 0)
        self.assertEqual(a, evaluator.summarize_pairs(rows, ['p']))
        self.assertEqual(evaluator.normalized_gain(0, 0), 0)
        self.assertEqual(evaluator.normalized_gain(0, 3), -3)

    def test_failed_candidate_and_failed_default_cannot_create_wins(self):
        def job(policy):
            return {
                'job_id': policy,
                'identity': {
                    'input': {'name': 'x', 'sha256': 'a', 'family_group': 'f'},
                    'seed': 0,
                    'budget_s': 10,
                    'config': {'policy_id': policy},
                },
            }

        jobs = [job('d'), job('p')]
        good = {
            'status': 'ok',
            'scoring_eligible': True,
            'verification': {'verdict': 'pass'},
            'output_metrics': {'total': 10, 'cx': 5, 'depth': 8},
        }
        for failing in ('p', 'd'):
            results = {'p': copy.deepcopy(good), 'd': copy.deepcopy(good)}
            results[failing].update(status='optimizer_failed', scoring_eligible=False)
            pair = evaluator.pair_results(jobs, results, 'd')[0]
            self.assertEqual(pair['gains']['total'], -1)
            summary = evaluator.summarize_pairs([pair], ['p'])['p']
            self.assertFalse(summary['promotion_eligible'])
            self.assertEqual(summary['metrics']['total']['win_rate'], 0)

    def test_evolution_cannot_open_test_or_change_screen_budget(self):
        configs = [ROOT / 'configs/experiments/phase3_default_v1.json']
        test_manifest = ROOT / 'benchmarks/manifests/phase4_test_v1.json'
        with self.assertRaisesRegex(ValueError, 'sealed'):
            evaluator.prepare(configs, test_manifest, Path('unused'), 'screen', 10, [0])
        train = ROOT / 'benchmarks/manifests/phase4_screen_v1.json'
        with self.assertRaisesRegex(ValueError, '10 seconds'):
            evaluator.prepare(configs, train, Path('unused'), 'screen', 60, [0])

    def test_comparison_stages_reject_old_or_unpaired_seed_sets_before_launch(self):
        configs = [ROOT / 'configs/experiments/phase3_default_v1.json']
        for stage, split in (('promotion', 'train'), ('final', 'test')):
            manifest = ROOT / f'benchmarks/manifests/phase4_{split}_v1.json'
            for seeds in ([0], [0, 1, 2], [1, 0], [0, 0]):
                with self.subTest(stage=stage, seeds=seeds), patch.object(
                    runner, 'build_identity'
                ) as build, self.assertRaisesRegex(ValueError, 'seeds 0,1'):
                    evaluator.prepare(configs, manifest, Path('unused'), stage, 60, seeds)
                build.assert_not_called()

    def test_cli_defaults_seeds_by_stage(self):
        expected = {
            'smoke': [0, 1, 2], 'screen': [0],
            'promotion': [0, 1], 'batch': [0, 1], 'final': [0, 1],
        }
        for stage, seeds in expected.items():
            with self.subTest(stage=stage), patch.object(
                evaluator, 'prepare', side_effect=ValueError('stop before planning')
            ) as prepare, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    evaluator.main([
                        '--configs', 'unused', '--out', 'unused', '--stage', stage,
                    ])
                self.assertEqual(stopped.exception.code, 2)
                self.assertEqual(prepare.call_args.args[5], seeds)

    def test_infrastructure_retry_is_bounded_and_optimizer_failure_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for status, calls in [('infrastructure_error', 2), ('optimizer_failed', 1)]:
                done = {'attempt': 'attempt'}
                with patch.object(
                    runner, 'launch_job', return_value={'resumed': False}
                ) as launch, patch.object(
                    runner, 'completed_result', return_value=done
                ), patch.object(
                    runner, 'load_document', return_value={'status': status}
                ):
                    result = evaluator.run_case(out, {'job_id': 'x'})
                    self.assertEqual(launch.call_count, calls)
                    self.assertEqual(len(result['retry_history']), calls)

    def test_rescore_changes_only_comparison_source_and_preserves_execution_ids(self):
        old_identity = {
            'budget_s': 10,
            'evaluator': {'scoring_source_sha256': 'old', 'worker': 'fixed'},
        }
        current_identity = copy.deepcopy(old_identity)
        current_identity['evaluator']['scoring_source_sha256'] = 'new'
        old = {
            'jobs': [{'identity': old_identity, 'job_id': runner.digest(old_identity)}]
        }
        current = {
            'jobs': [
                {
                    'identity': current_identity,
                    'job_id': runner.digest(current_identity),
                }
            ]
        }
        self.assertEqual(evaluator.rescore_plan(old, current), old)
        current['jobs'][0]['identity']['budget_s'] = 60
        with self.assertRaisesRegex(ValueError, 'execution plan changed'):
            evaluator.rescore_plan(old, current)

    def test_supervisor_errors_are_persisted_and_not_retried_again_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                runner, 'launch_job', side_effect=RuntimeError('worker disappeared')
            ) as launch:
                first = evaluator.run_case(Path(directory), {'job_id': 'x'})
                second = evaluator.run_case(Path(directory), {'job_id': 'x'})
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(first['status'], 'infrastructure_error')
            self.assertTrue(all(h['resumed'] for h in second['retry_history']))
            with patch.object(runner, 'launch_job') as launch:
                with self.assertRaisesRegex(ValueError, 'every needed attempt'):
                    evaluator.run_case(
                        Path(directory), {'job_id': 'missing'}, cached_only=True
                    )
                launch.assert_not_called()

    @unittest.skipUnless(sys.platform == 'linux', 'Linux campaign lock')
    def test_fresh_report_export_creates_history_and_resume_reuses_plan(self):
        identity = {
            'input': {'name': 'x', 'sha256': 'a', 'family_group': 'f'},
            'seed': 0,
            'budget_s': 10,
            'config': {'policy_id': 'd', 'split_id': 'phase4_smoke_v1'},
            'evaluator': {
                'scoring_source_sha256': runner.sha(Path(evaluator.__file__))
            },
        }
        jobs = []
        for policy in ('d', 'p'):
            ident = copy.deepcopy(identity)
            ident['config']['policy_id'] = policy
            jobs.append({'identity': ident, 'job_id': runner.digest(ident)})
        result = {
            'status': 'ok',
            'scoring_eligible': True,
            'verification': {'verdict': 'pass'},
            'output_metrics': {'total': 10, 'cx': 5, 'depth': 8},
            'retry_history': [{'resumed': True}],
        }
        with tempfile.TemporaryDirectory() as directory, patch.object(
            runner, 'RESULTS', Path(directory)
        ), patch.object(
            evaluator, 'prepare', return_value=(jobs, ['d', 'p'])
        ), patch.object(
            evaluator, 'run_case', return_value=result
        ), patch.object(
            runner, 'completed_result', return_value={'attempt': 'unused'}
        ):
            out = Path(directory) / 'fresh'
            argv = ['--configs', 'unused', '--out', str(out)]
            self.assertEqual(evaluator.main(argv), 0)
            first = runner.load_document(out / 'evaluation.json')['policies']
            self.assertEqual(evaluator.main(argv + ['--resume']), 0)
            self.assertEqual(evaluator.main(argv + ['--rescore']), 0)
            self.assertEqual(
                runner.load_document(out / 'evaluation.json')['policies'], first
            )
            self.assertEqual(len(list((out / 'invocations').iterdir())), 3)


@unittest.skipUnless(sys.platform == 'linux', 'Linux bounded supervisor')
class TimedFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'local_results')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / 'input.qasm'
        self.input.write_text(HEADER + 'qreg q[1]; h q[0]; h q[0];')
        self.binary = self.root / 'optimizer'
        self.binary.write_text(
            '''#!/usr/bin/env python3
import json,os,pathlib,sys,time
mode=sys.argv[1]
source=pathlib.Path(sys.argv[2]).read_text()
d=pathlib.Path(os.environ['QALM_CHECKPOINT_DIR'])
print('Seed: 0',flush=True)
if mode=='missing': time.sleep(10)
(d/'checkpoint_0.qasm').write_text(source)
records=[dict(version=1,sequence=0,path='checkpoint_0.qasm',elapsed_s=0,budget_s=1,objective=2,total=2,cx=0,depth=2,phase='input')]
final='OPENQASM 2.0; include "qelib1.inc"; qreg q[1];'+('x q[0];' if mode=='wrong' else '')
count=1 if mode=='wrong' else 0
(d/'checkpoint_1.qasm').write_text(final)
records.append(dict(version=1,sequence=1,path='checkpoint_1.qasm',elapsed_s=2 if mode=='late' else .1,budget_s=1,objective=count,total=count,cx=0,depth=count,phase='search'))
(d/'checkpoints.jsonl').write_text(''.join(json.dumps(r)+'\\n' for r in records))
if mode=='partial':
 with (d/'checkpoints.jsonl').open('a') as stream: stream.write('{"version":')
if mode in ('timeout','partial'): time.sleep(10)
if mode=='crash': sys.exit(3)
(d/'policy_events.jsonl').write_text('{"event":"init"}\\n{"event":"finish","elapsed_s":0.2}\\n')
print(final,flush=True)
'''
        )
        self.binary.chmod(0o755)
        (self.root / 'libquartz_runtime.so').write_text('fake')
        (self.root / runner.ECC).parent.mkdir()
        (self.root / runner.ECC).write_text('{}')
        self.config = runner.validate_config(
            runner.load_document(ROOT / 'configs/experiments/phase3_default_v1.json')
        )
        self.config.update(budget_s=1, seeds=[0])
        self.config['resources']['watchdog_allowance_s'] = 1

    def run_mode(self, mode):
        job = {
            'job_id': runner.digest(mode),
            'binary': str(self.binary),
            'input_path': str(self.input),
            'cwd': str(self.root),
            'argv': [str(self.binary), mode, str(self.input)],
            'identity': {
                'config': self.config,
                'seed': 0,
                'ecc': runner.ECC,
                'input': {
                    'name': mode,
                    'sha256': runner.sha(self.input),
                    'counts': runner.audit_qasm(self.input),
                },
                'build': {
                    'binary_sha256': runner.sha(self.binary),
                    'library_sha256': runner.sha(self.root / 'libquartz_runtime.so'),
                    'ecc_sha256': runner.sha(self.root / runner.ECC),
                },
            },
        }
        runner.STOP.clear()
        runner.launch_job(self.root / 'campaign', job)
        d = self.root / 'campaign/jobs' / job['job_id']
        done = runner.completed_result(d, job)
        return runner.load_document(d / done['attempt'] / 'result.json')

    def test_timeouts_use_exact_verified_checkpoint_or_original_fallback(self):
        for mode in ('timeout', 'partial', 'missing'):
            result = self.run_mode(mode)
            self.assertEqual(result['status'], 'timeout')
            self.assertTrue(result['scoring_eligible'])
            self.assertEqual(
                result['output_metrics']['total'], 2 if mode == 'missing' else 0
            )
            self.assertEqual(result['verification']['verdict'], 'pass')

    def test_crash_late_and_inequivalent_results_cannot_score(self):
        for mode, status in [
            ('crash', 'optimizer_failed'),
            ('late', 'invalid_checkpoint'),
            ('wrong', 'verification_failed'),
        ]:
            result = self.run_mode(mode)
            self.assertEqual(result['status'], status)
            self.assertFalse(result['scoring_eligible'])
        self.assertEqual(result['verification']['verdict'], 'fail')


if __name__ == '__main__':
    unittest.main()
