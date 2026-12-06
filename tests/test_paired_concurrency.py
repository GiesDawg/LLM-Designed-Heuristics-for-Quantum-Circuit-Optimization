"""Paired scheduling, cancellation and resource-identity regression checks."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import evaluate_heuristic as evaluator
import run_heuristic as runner


def planned_jobs(blocks=6):
    jobs = []
    for block in range(blocks):
        for method in ('default', 'candidate'):
            identity = {
                'input': {'sha256': str(block), 'name': str(block), 'family_group': 'f'},
                'seed': 0, 'budget_s': 10,
                'config': {'policy_id': method, 'split_id': 'phase4_smoke_v1'},
                'evaluator': {'scoring_source_sha256': runner.sha(Path(evaluator.__file__))},
            }
            jobs.append({'job_id': runner.digest(identity), 'identity': identity})
    return jobs


def good_result():
    return {'status': 'ok', 'scoring_eligible': True,
            'verification': {'verdict': 'pass'},
            'output_metrics': {'total': 10, 'cx': 5, 'depth': 8},
            'retry_history': [{'resumed': True}]}


class SchedulingTests(unittest.TestCase):
    def tearDown(self):
        runner.STOP.clear()

    def test_capacity_ignores_kernel_accounting_pages_but_detects_real_changes(self):
        def capacity(memory):
            meminfo = SimpleNamespace(is_file=lambda: True, read_text=lambda:
                f'MemTotal: {memory // 1024} kB\nSwapTotal: 11534336 kB\n')
            with patch.object(runner, 'Path', return_value=meminfo):
                return runner.resource_capacity()
        initial = 45194784768
        a = capacity(initial)
        self.assertEqual(a, capacity(initial - 8192))
        self.assertEqual(a, capacity(initial + 8192))
        self.assertNotEqual(a, capacity(initial + 1024**3))
        self.assertEqual(a['memory_total_bytes'] % 1024**2, 0)
        self.assertEqual(a['memory_accounting_quantum_bytes'], 1024**2)

    def test_raw_memory_readings_remain_available_outside_execution_identity(self):
        meminfo = SimpleNamespace(is_file=lambda: True, read_text=lambda:
            'MemTotal: 44135524 kB\nSwapTotal: 11534336 kB\nMemAvailable: 1234567 kB\nSwapFree: 7654321 kB\n')
        with patch.object(runner, 'Path', return_value=meminfo):
            observation = runner.resource_observation()
        self.assertEqual(observation['memory_total_bytes_raw'], 44135524 * 1024)
        self.assertEqual(observation['swap_total_bytes_raw'], 11534336 * 1024)
        self.assertEqual(observation['memory_available_bytes'], 1234567 * 1024)
        self.assertEqual(observation['swap_free_bytes'], 7654321 * 1024)

    def test_four_slots_keep_methods_serial_and_results_in_plan_order(self):
        jobs = planned_jobs()
        lock = threading.Lock()
        barrier = threading.Barrier(4)
        active, peak, first = set(), [0], set()
        calls = []

        def run(out, job, **kwargs):
            key = job['identity']['input']['sha256']
            with lock:
                self.assertNotIn(key, active)
                active.add(key)
                peak[0] = max(peak[0], len(active))
                calls.append(job['job_id'])
                initial = len(first) < 4 and key not in first
                first.add(key)
            if initial:
                barrier.wait(timeout=5)
            time.sleep(.01)
            with lock:
                active.remove(key)
            return good_result()

        with patch.object(evaluator, 'run_case', side_effect=run):
            results = evaluator.execute_cases(Path('unused'), jobs, 4)
        self.assertEqual(peak[0], 4)
        self.assertEqual(list(results), [j['job_id'] for j in jobs])
        for block in range(6):
            pair = jobs[2 * block:2 * block + 2]
            self.assertLess(calls.index(pair[0]['job_id']), calls.index(pair[1]['job_id']))

    def test_duplicate_jobs_and_invalid_worker_counts_fail_before_launch(self):
        job = planned_jobs(1)[0]
        with patch.object(evaluator, 'run_case') as run:
            with self.assertRaisesRegex(ValueError, 'duplicate execution'):
                evaluator.execute_cases(Path('unused'), [job, job], 4)
            for workers in (0, 5, True):
                with self.assertRaises(ValueError):
                    evaluator.execute_cases(Path('unused'), [job], workers)
            run.assert_not_called()

    def test_fatal_error_stops_other_slots_before_admitting_more_blocks(self):
        barrier = threading.Barrier(4)
        calls = []

        def run(out, job, **kwargs):
            calls.append(job['job_id'])
            barrier.wait(timeout=5)
            if job['identity']['input']['sha256'] == '0':
                raise ValueError('corrupt completed artifact')
            self.assertTrue(runner.STOP.wait(timeout=5))
            return {'status': 'interrupted', 'retry_history': []}

        with patch.object(evaluator, 'run_case', side_effect=run):
            with self.assertRaisesRegex(ValueError, 'corrupt completed artifact'):
                evaluator.execute_cases(Path('unused'), planned_jobs(), 4)
        self.assertEqual(len(calls), 4)

    def test_interrupted_case_is_pending_without_retry_or_error_record(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            runner, 'launch_job', return_value={'status': 'interrupted'}
        ) as launch, patch.object(runner, 'completed_result') as completion:
            result = evaluator.run_case(Path(directory), {'job_id': 'x'})
            self.assertEqual(result['status'], 'interrupted')
            self.assertEqual(result['retry_history'], [])
            self.assertEqual(launch.call_count, 1)
            completion.assert_not_called()
            self.assertFalse((Path(directory) / 'infrastructure_errors').exists())

    def test_cached_only_never_calls_launcher(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            runner, 'completed_result', return_value={'attempt': 'attempt'}
        ), patch.object(runner, 'load_document', return_value=good_result()), patch.object(
            runner, 'launch_job'
        ) as launch:
            result = evaluator.run_case(Path(directory), {'job_id': 'x'}, cached_only=True)
            self.assertTrue(result['retry_history'][0]['resumed'])
            launch.assert_not_called()

    def test_cancellation_signals_each_supervisor_only_once(self):
        with patch.dict(runner.ACTIVE, {123: SimpleNamespace(pid=123)}, clear=True), patch.object(
            runner.os, 'killpg', create=True
        ) as kill:
            runner.stop_workers()
            runner.stop_workers()
            kill.assert_called_once_with(123, signal.SIGTERM)

    def test_scheduling_and_capacity_changes_cannot_be_rescored(self):
        old = {'jobs': planned_jobs(1), 'scheduling': evaluator.scheduling(1),
               'resource_capacity': {'memory_total_bytes': 100}}
        for field, value in (
            ('scheduling', evaluator.scheduling(4)),
            ('resource_capacity', {'memory_total_bytes': 200}),
        ):
            current = copy.deepcopy(old)
            current[field] = value
            with self.assertRaisesRegex(ValueError, 'execution plan changed'):
                evaluator.rescore_plan(old, current)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux campaign lock')
    def test_partial_campaign_has_no_scores_and_resumes_to_complete_report(self):
        jobs = planned_jobs(1)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            runner, 'RESULTS', Path(directory)
        ), patch.object(evaluator, 'prepare', return_value=(jobs, ['default', 'candidate'])):
            out = Path(directory) / 'campaign'
            argv = ['--configs', 'unused', '--out', str(out)]
            with patch.object(evaluator, 'run_case', return_value={
                'status': 'interrupted', 'retry_history': [], 'scoring_eligible': False,
            }), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluator.main(argv), 130)
            partial = runner.load_document(out / 'evaluation.json')
            self.assertFalse(partial['complete'])
            self.assertEqual(partial['policies'], {})
            self.assertEqual(len(partial['pending_job_ids']), 2)
            with patch.object(evaluator, 'run_case', return_value=good_result()), patch.object(
                runner, 'completed_result', return_value=None
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluator.main(argv + ['--resume']), 0)
            complete = runner.load_document(out / 'evaluation.json')
            self.assertTrue(complete['complete'])
            self.assertEqual(complete['pending_job_ids'], [])
            self.assertIn('candidate', complete['policies'])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluator.main(argv + ['--resume', '--workers', '4'])


@unittest.skipUnless(sys.platform == 'linux', 'Linux isolated supervisors')
class ProcessTests(unittest.TestCase):
    def setUp(self):
        from test_run_heuristic import SupervisorTests
        SupervisorTests.setUp(self)
        self.config['resources']['workers'] = 4
        self.job = lambda mode='ok': SupervisorTests.job(self, mode)

    def make_jobs(self, mode='delay', blocks=4):
        jobs = []
        for block in range(blocks):
            source = self.root / f'input_{block}.qasm'
            source.write_text(self.input.read_text() + f'// block {block}\n')
            for method in ('default', 'candidate'):
                job = self.job(mode)
                job['input_path'] = str(source)
                ident = job['identity']
                ident['input'].update(sha256=runner.sha(source), family_group='f')
                ident['config'] = copy.deepcopy(ident['config'])
                ident['config']['policy_id'] = method
                ident['evaluator'] = {'scoring_source_sha256': runner.sha(Path(evaluator.__file__))}
                ident['budget_s'] = 1
                job['job_id'] = runner.digest(ident)
                if mode == 'delay':
                    job['argv'].append(str(self.root / (job['job_id'] + '.events')))
                jobs.append(job)
        return jobs

    def test_real_supervisors_bound_four_jobs_and_rescore_launches_nothing(self):
        jobs = self.make_jobs()
        out = self.root / 'campaign'
        with contextlib.redirect_stdout(io.StringIO()):
            results = evaluator.execute_cases(out, jobs, 4)
        self.assertEqual(len(results), 8)
        events = []
        for block in range(4):
            intervals = []
            for job in jobs[block * 2:block * 2 + 2]:
                lines = [json.loads(line) for line in
                         (self.root / (job['job_id'] + '.events')).read_text().splitlines()]
                intervals.append(lines)
                events.extend(lines)
                self.assertIn('started_unix_ns', results[job['job_id']]['process'])
            self.assertLessEqual(intervals[0][1][0], intervals[1][0][0])
        active = peak = 0
        for _, delta in sorted(events):
            active += delta
            peak = max(peak, active)
        self.assertEqual((active, peak), (0, 4))
        with patch.object(runner, 'launch_job') as launch:
            reused = evaluator.execute_cases(out, jobs, 4, cached_only=True)
            launch.assert_not_called()
        self.assertTrue(all(r['retry_history'][0]['resumed'] for r in reused.values()))

    def test_sigint_and_sigterm_stop_active_workers_and_do_not_start_new_blocks(self):
        code = '''
import json, pathlib, sys, threading, time
sys.path.insert(0, sys.argv[1])
import evaluate_heuristic as e
import run_heuristic as r
out = pathlib.Path(sys.argv[2])
jobs = json.loads(pathlib.Path(sys.argv[3]).read_text())
def ready():
    while True:
        with r.ACTIVE_LOCK:
            pids = list(r.ACTIVE)
        if len(pids) == 4:
            children = []
            for pid in pids:
                path = pathlib.Path(f'/proc/{pid}/task/{pid}/children')
                children.extend(path.read_text().split() if path.exists() else [])
            if len(children) == 4:
                print(json.dumps(pids + list(map(int, children))), flush=True)
                return
        time.sleep(.02)
threading.Thread(target=ready, daemon=True).start()
results = e.execute_cases(out, jobs, 4)
out.joinpath('stopped.json').write_text(json.dumps(results))
sys.exit(130 if r.STOP.is_set() else 0)
'''
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=sig):
                jobs = self.make_jobs('sleep', blocks=8)
                out = self.root / sig.name
                path = self.root / (sig.name + '.json')
                runner.write_json(path, jobs)
                proc = subprocess.Popen([sys.executable, '-c', code, str(ROOT / 'scripts'),
                                         str(out), str(path)], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                self.addCleanup(lambda p=proc: p.poll() is None and p.kill())
                # A bounded readiness wait prevents a stalled probe from hanging tests.
                import select
                self.assertTrue(select.select([proc.stdout], [], [], 10)[0])
                pids = json.loads(proc.stdout.readline())
                proc.send_signal(sig)
                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 130, stderr + stdout)
                self.assertFalse(any(Path(f'/proc/{pid}').exists() for pid in pids))
                self.assertEqual(len(list(out.glob('jobs/*/attempts/*/request.json'))), 4)
                self.assertFalse(list(out.glob('jobs/*/done.json')))
                self.assertFalse((out / 'infrastructure_errors').exists())
        runner.STOP.clear()

    def test_cancellation_during_popen_reaps_the_new_child(self):
        code = '''
import json, os, pathlib, signal, subprocess, sys
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from heuristic_worker import run_process
out = pathlib.Path(sys.argv[2])
sig = int(sys.argv[3])
def interrupted(signum, frame):
    raise KeyboardInterrupt
signal.signal(signal.SIGINT, interrupted)
signal.signal(signal.SIGTERM, interrupted)
create = subprocess.Popen
def cancel_during_creation(*args, **kwargs):
    child = create(*args, **kwargs)
    out.joinpath('child.json').write_text(json.dumps(child.pid))
    os.kill(os.getpid(), sig)
    return child
try:
    with patch('subprocess.Popen', side_effect=cancel_during_creation):
        run_process([sys.executable, '-c', 'import time; time.sleep(30)'],
                    str(out), os.environ.copy(), out, 'cancel', 60)
except KeyboardInterrupt:
    sys.exit(130)
sys.exit(1)
'''
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=sig):
                out = self.root / ('creation_' + sig.name)
                out.mkdir()
                result = subprocess.run(
                    [sys.executable, '-c', code, str(ROOT / 'scripts'), str(out), str(int(sig))],
                    capture_output=True, text=True, timeout=10,
                )
                child = json.loads((out / 'child.json').read_text())
                # Keep a regression failure from leaving the deliberately
                # long-lived probe behind while retaining the failure signal.
                alive = Path(f'/proc/{child}').exists()
                if alive:
                    try:
                        os.killpg(child, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                self.assertEqual(result.returncode, 130, result.stderr)
                self.assertFalse(alive, 'cancellation leaked the child created inside Popen')


if __name__ == '__main__':
    unittest.main()
