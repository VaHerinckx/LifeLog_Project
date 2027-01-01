"""
What the control panel remembers: last import, processing, upload and request dates.

Separate from last_successful_runs.csv, whose format the website depends on.
"""
import csv
import fcntl
import json
import os
from datetime import datetime

STATE_FILE = 'files/tracking/control_panel.json'
TRACKING_FILE = 'files/tracking/last_successful_runs.csv'


def now():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def load():
    try:
        with open(STATE_FILE, encoding='utf-8') as f:
            state = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        state = {}
    for section in ('sources', 'topics'):
        state.setdefault(section, {})
    return state


def write_json(path, content):
    """Write via a temporary file, so an interruption cannot leave half a file behind."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f'{path}.{os.getpid()}.tmp'
    with open(temporary, 'w', encoding='utf-8') as f:
        json.dump(content, f, indent=2, ensure_ascii=False, default=str)
    os.replace(temporary, path)


def update(section, key, **values):
    """Set values on one source or topic. None removes a value."""
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    # The control panel and a running job can both update the file
    with open(f'{STATE_FILE}.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load()
        entry = state[section].setdefault(key, {})
        for name, value in values.items():
            if value is None:
                entry.pop(name, None)
            else:
                entry[name] = value
        write_json(STATE_FILE, state)


def last_runs():
    """{tracking name: last successful run}, including runs made before the control panel existed."""
    try:
        with open(TRACKING_FILE, encoding='utf-8') as f:
            return {row['source_name']: row['last_successful_run'] for row in csv.DictReader(f)}
    except FileNotFoundError:
        return {}
