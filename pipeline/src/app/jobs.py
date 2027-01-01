"""Runs one plan at a time in a separate process and keeps its progress for the page."""
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading

from src.orchestration.runner import EVENT_PREFIX

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANSI = re.compile(r'\x1b\[[0-9;]*m')
MAX_LOG_LINES = 20000


class JobRunning(Exception):
    pass


class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._job = None
        self._process = None
        self._stop_file = None
        self._next_id = 1
        atexit.register(self.kill)

    def start(self, steps, title):
        with self._lock:
            if self._job and self._job['running']:
                raise JobRunning('Another run is still in progress')
            self._stop_file = os.path.join(tempfile.mkdtemp(prefix='lifelog_'), 'stop')
            env = {**os.environ, 'PYTHONPATH': CODE_ROOT, 'PYTHONUNBUFFERED': '1'}
            self._process = subprocess.Popen(
                [sys.executable, '-m', 'src.orchestration.runner'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', env=env, start_new_session=True)
            self._job = {
                'id': self._next_id, 'title': title, 'running': True, 'stopping': False,
                'killed': False, 'log': [], 'summary': None, 'cancelled': False, 'error': None,
                'steps': [{'id': s['id'], 'name': s['name'], 'status': 'waiting',
                           'message': None, 'seconds': None} for s in steps],
            }
            self._next_id += 1
            self._process.stdin.write(json.dumps({'steps': steps, 'stop_file': self._stop_file}))
            self._process.stdin.close()
            threading.Thread(target=self._follow, args=(self._process, self._job), daemon=True).start()
            return self._job['id']

    def _follow(self, process, job):
        for line in process.stdout:
            line = line.rstrip('\n')
            if line.startswith(EVENT_PREFIX):
                event = json.loads(line[len(EVENT_PREFIX):])
                with self._lock:
                    self._apply(job, event)
            elif line.strip() and len(job['log']) < MAX_LOG_LINES:
                # Progress bars overwrite their line: keep the final state only
                job['log'].append(ANSI.sub('', line.split('\r')[-1]))
        code = process.wait()
        with self._lock:
            job['running'] = False
            for step in job['steps']:
                if step['status'] == 'running':
                    step.update(status='stopped' if job['killed'] else 'failed', message='Stopped before it finished')
                elif step['status'] == 'waiting':
                    step['status'] = 'not_run'
            if job['summary'] is None and not job['killed']:
                job['error'] = f'The run stopped unexpectedly (code {code}). See the log.'

    @staticmethod
    def _apply(job, event):
        if event['type'] == 'done':
            job.update(summary=event['summary'], cancelled=event['cancelled'])
            return
        for step in job['steps']:
            if step['id'] == event['id']:
                step.update(status=event['status'], message=event.get('message'), seconds=event.get('seconds'))
                if event['status'] == 'running':
                    job['log'].append(f"=== {step['name']} ===")

    def snapshot(self, since=0):
        """Current job, with only the log lines after `since`."""
        with self._lock:
            if not self._job:
                return None
            log = self._job['log']
            return {**self._job, 'log': log[since:], 'log_length': len(log)}

    def running(self):
        with self._lock:
            return bool(self._job and self._job['running'])

    def stop_after_step(self):
        with self._lock:
            if self._job and self._job['running']:
                self._job['stopping'] = True
                with open(self._stop_file, 'w'):
                    pass

    def kill(self):
        with self._lock:
            if not (self._job and self._job['running']):
                return
            self._job['killed'] = True
            try:
                os.killpg(self._process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
