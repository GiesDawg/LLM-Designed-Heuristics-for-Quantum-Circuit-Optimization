"""Optimizer contracts and integration through the production driver/runtime."""
import copy
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tarfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import optimizer_config as options
import run_heuristic as runner
import evaluate_heuristic as evaluator
from benchmark_verify import verify_pair
from qalm_policy import CAPABILITY as POLICY_CAPABILITY, audit_checkpoints, compile_policy

BINARY = Path(os.environ.get(
    'QALM_SEARCH_BINARY', ROOT / 'local_results/build/optimizer/test_greedy_k_ablation'
)).resolve()
TUNED = {
    'bandit': {'discount': 0.8, 'ucb_exploration': 1.2, 'min_depth': 2,
               'max_depth': 4, 'queue_limit': 40, 'queue_keep': 20},
    'mcts': {'uct_exploration': 1.4, 'widening_exponent': 0.7,
             'widening_coefficient': 2.0, 'tree_limit': 20,
             'restart_interval': 1, 'max_depth': 4,
             'queue_limit': 40, 'queue_keep': 20},
    'vns': {'min_depth': 2, 'max_depth': 4, 'depth_step': 2,
            'trials_per_neighborhood': 2, 'global_neighborhood': 0},
    'annealing': {'initial_temperature': 2.0, 'temperature_scale': 0.1,
                  'minimum_temperature': 0.5, 'cooling_ratio': 0.01,
                  'proposal_depth': 2, 'max_depth': 4, 'proposals_per_pass': 2},
}
QASM = '''OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
h q[0]; h q[0];
cx q[0],q[1]; cx q[0],q[1];
x q[2]; x q[2];
h q[1]; cx q[1],q[2];
rz(pi/4) q[2]; rz(-pi/4) q[2];
cx q[1],q[2]; h q[1];
h q[0]; cx q[0],q[2]; x q[1];
'''


def config_for(optimizer, parameters=None):
    config = runner.load_document(ROOT / 'configs/experiments/phase3_default_v1.json')
    config.update(policy_id='search_test', budget_s=1, seeds=[7],
                  optimizer=optimizer, optimizer_params=parameters or {})
    config['params'].update(greedy_k=0, fixed_k=3)
    return runner.validate_config(config)


class SearchConfigurationTests(unittest.TestCase):
    def test_paired_baseline_cannot_select_another_optimizer(self):
        with patch.object(runner, 'build_identity', return_value={}), \
                patch('subprocess.run', return_value=subprocess.CompletedProcess(
                    [], 0, POLICY_CAPABILITY, ''
                )):
            with self.assertRaisesRegex(ValueError, 'immutable paper default'):
                evaluator.prepare(
                    [ROOT / 'tests/fixtures/configs/search_bandit_v1.json'],
                    ROOT / 'benchmarks/manifests/phase4_screen_v1.json',
                    Path('binary'), 'screen', 10, [0],
                )

    def test_capability_discovery_does_not_launch_older_drivers(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'binary'
            for supported in (False, True):
                header = b'struct SearchOptimizerConfig {};' if supported else b'class Graph {};'
                with tarfile.open(binary.parent / 'source.tar.gz', 'w:gz') as archive:
                    member = tarfile.TarInfo('src/quartz/tasograph/tasograph.h')
                    member.size = len(header)
                    archive.addfile(member, io.BytesIO(header))
                with patch.object(runner.subprocess, 'run') as run:
                    run.return_value = subprocess.CompletedProcess([], 0, options.CAPABILITY, '')
                    self.assertEqual(runner.optimizer_capability(binary),
                                     options.CAPABILITY if supported else None)
                    self.assertEqual(run.call_count, int(supported))

    def test_every_optimizer_defaults_and_overrides_reach_native_argv(self):
        for name in options.PARAMETERS:
            with self.subTest(optimizer=name):
                config = config_for(name, TUNED.get(name))
                build = {'optimizer_capability': options.CAPABILITY}
                rows = [{'name': 'fixture', 'input_path': 'input.qasm'}]
                job = runner.make_jobs(config, rows, build, {}, 'manifest',
                                       Path('binary'), Path('source'))[0]
                self.assertIn('--optimizer', job['argv'])
                self.assertEqual(job['argv'][job['argv'].index('--optimizer') + 1], name)
                wire = options.native_arguments(config)
                self.assertEqual(job['argv'][-len(wire):], wire)
                with self.assertRaisesRegex(ValueError, 'does not support optimizer'):
                    runner.make_jobs(config, rows, {}, {}, 'manifest',
                                     Path('binary'), Path('source'))

    def test_invalid_parameters_and_incompatible_policy_are_rejected(self):
        invalid = [
            ('unknown', {}), ('bandit', {'temperature_scale': 0.1}),
            ('bandit', {'discount': 0}), ('bandit', {'discount': float('nan')}),
            ('bandit', {'discount': float('inf')}),
            ('bandit', {'ucb_exploration': 10**1000}),
            ('mcts', {'tree_limit': 4.5}), ('mcts', {'tree_limit': True}),
            ('mcts', {'queue_limit': 10, 'queue_keep': 10}),
            ('vns', {'min_depth': 4, 'max_depth': 2}),
            ('annealing', {'cooling_ratio': 0}),
            ('annealing', {'proposal_depth': 5, 'max_depth': 4}),
            ('qalm', {'discount': 0.9}),
        ]
        for name, parameters in invalid:
            with self.subTest(optimizer=name, parameters=parameters):
                with self.assertRaises(ValueError):
                    options.validate_optimizer(name, parameters)
        config = config_for('bandit')
        config['policy']['kind'] = 'random'
        with self.assertRaisesRegex(ValueError, 'default QALM policy'):
            runner.validate_config(config)

    def test_parameters_change_identity_and_reserved_baseline_stays_qalm(self):
        base = config_for('bandit')
        changed = copy.deepcopy(base)
        changed['optimizer_params']['discount'] = 0.8
        args = ([{'name': 'fixture', 'input_path': 'input.qasm'}],
                {'optimizer_capability': options.CAPABILITY}, {}, 'manifest',
                Path('binary'), Path('source'))
        self.assertNotEqual(runner.make_jobs(base, *args)[0]['job_id'],
                            runner.make_jobs(changed, *args)[0]['job_id'])
        config = runner.load_document(ROOT / 'tests/fixtures/configs/phase2_default_v1.json')
        config.update(policy_id='qalm_default_v1', optimizer='bandit')
        with self.assertRaisesRegex(ValueError, 'immutable'):
            runner.validate_config(config)


@unittest.skipUnless(
    sys.platform == 'linux' and (BINARY.is_file() or os.environ.get('QALM_SEARCH_BINARY')),
    'requires the consolidated Linux driver (QALM_SEARCH_BINARY)',
)
class SearchEngineTests(unittest.TestCase):
    def run_search(self, name, parameters=None, advancing=False, empty=False, shared=None,
                   proposal_hyper=None):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            source = out / 'input.qasm'
            source.write_text(QASM if not empty else QASM.split('h q[0];')[0])
            config = config_for(name, parameters)
            config['params'].update(shared or {})
            config = runner.validate_config(config)
            if proposal_hyper is not None:
                from validate_proposal_batch import expand_heuristic, effective_config

                heuristic = expand_heuristic({
                    'optimizer': name, 'optimizer_params': proposal_hyper,
                    'params': config['params'],
                })
                config = effective_config(heuristic, runner.digest(heuristic), False)
                # This is a short integration diagnostic, not the scored batch.
                config.update(budget_s=1, seeds=[7])
            if advancing:
                config['params']['fixed_k'] = 0
            job = runner.make_jobs(
                config, [{'name': 'fixture', 'input_path': str(source)}],
                {'optimizer_capability': options.CAPABILITY}, {}, 'manifest',
                BINARY, runner.ARTIFACT,
            )[0]
            checkpoint_dir = out / 'checkpoints'
            checkpoint_dir.mkdir()
            policy = out / 'policy.txt'
            policy.write_text(compile_policy(config['policy']))
            env = runner.runtime_environment(BINARY)
            env.update(QALM_POLICY=str(policy), QALM_CHECKPOINT_DIR=str(checkpoint_dir),
                       QALM_TELEMETRY=str(out / 'telemetry.jsonl'), QALM_SEARCH='unknown')
            result = subprocess.run(job['argv'], cwd=runner.ARTIFACT, env=env,
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Optimizer: ' + name, result.stdout)
            match = re.search(r'^Optimizer parameters:(.*)$', result.stdout, re.MULTILINE)
            self.assertIsNotNone(match)
            actual = {key: float(value) for key, value in
                      (pair.split('=') for pair in match[1].split())}
            self.assertEqual(actual, config['optimizer_params'])
            records, selected = audit_checkpoints(
                checkpoint_dir, config, runner.audit_qasm(source), runner.audit_qasm,
            )
            self.assertGreaterEqual(len(records), 1 if empty else 2)
            emitted = result.stdout[result.stdout.index('OPENQASM 2.0;'):]
            final = out / 'final.qasm'
            final.write_text(emitted)
            self.assertEqual(final.read_text(), selected.read_text())
            self.assertEqual(verify_pair(source, final, 1708)['verdict'], 'pass')
            if proposal_hyper is not None:
                policy_events = [json.loads(line) for line in
                    (checkpoint_dir / 'policy_events.jsonl').read_text().splitlines()]
                init = next(e for e in policy_events if e['event'] == 'init')
                self.assertEqual(init['policy_kind'],
                                 {'default': 0, 'random': 1, 'stall': 2}[proposal_hyper['kind']])
            events = [json.loads(line) for line in
                      (out / 'telemetry.jsonl').read_text().splitlines()]
            if not empty:
                self.assertTrue(any(e['event'] == 'phase_end' for e in events))
            if name != 'qalm' and not empty:
                self.assertIn('policy=' + name, result.stdout)
            return result.stdout

    def test_all_optimizers_share_the_production_checkpoint_and_verifier_path(self):
        for name in options.PARAMETERS:
            with self.subTest(optimizer=name):
                self.run_search(name)

    def test_optional_search_flags_and_weighted_cost_produce_verified_checkpoints(self):
        for name in options.PARAMETERS:
            with self.subTest(optimizer=name):
                self.run_search(name, shared={
                    'exp_increase': 1, 'strictly_reducing': 1,
                    'two_way': 1, 'cost_mode': 1,
                })

    def test_uniform_qalm_optimizer_params_reach_the_native_interpreter(self):
        for kind in ('random', 'stall'):
            with self.subTest(kind=kind):
                self.run_search('qalm', proposal_hyper={
                    'kind': kind, 'stall_s': 0.01, 'max_k': 6,
                    'max_pool': 3, 'max_branch': 4, 'cx_weight': 0.1,
                    'reducing_weight': 2, 'exploit_every': 2,
                })

    def test_custom_hyperparameters_and_mcts_restart_cadence(self):
        for name, parameters in TUNED.items():
            with self.subTest(optimizer=name):
                output = self.run_search(name, parameters)
                if name == 'mcts':
                    counts = re.search(r'rounds=(\d+).*reseeds=(\d+)', output)
                    self.assertIsNotNone(counts)
                    self.assertEqual(counts[1], counts[2])

    def test_advancing_pass_budget_is_honored_and_empty_circuits_are_valid(self):
        output = self.run_search('annealing', TUNED['annealing'], advancing=True)
        rounds = [int(n) for n in re.findall(r'\[QALM_STATS\] rounds=(\d+)', output)]
        self.assertTrue(rounds)
        self.assertTrue(all(n <= 2 for n in rounds))
        for name in options.PARAMETERS:
            with self.subTest(empty_optimizer=name):
                self.run_search(name, empty=True)

    def test_native_validation_rejects_unknown_duplicate_and_nonfinite_options(self):
        invalid = [
            ['--optimizer', 'unknown'],
            ['--optimizer', 'bandit', '--optimizer-param', 'discount=nan'],
            ['--optimizer', 'mcts', '--optimizer-param', 'tree_limit=2.5'],
            ['--optimizer', 'vns', '--optimizer-param', 'discount=0.9'],
            ['--optimizer', 'annealing', '--optimizer-param', 'cooling_ratio=0'],
            ['--optimizer', 'bandit', '--optimizer-param', 'discount=0.8',
             '--optimizer-param', 'discount=0.9'],
            ['--optimizer', 'qalm', '--optimizer', 'mcts'],
        ]
        for arguments in invalid:
            with self.subTest(arguments=arguments):
                result = subprocess.run([str(BINARY), *arguments],
                                        env=runner.runtime_environment(BINARY),
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn('OPENQASM', result.stdout)


if __name__ == '__main__':
    unittest.main()
