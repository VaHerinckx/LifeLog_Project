"""Everything the control panel shows about sources and topics."""
import json
import os
from datetime import datetime, timedelta

import pandas as pd

from src.orchestration import importer, state
from src.orchestration.planner import topics_using
from src.orchestration.registry import API, LOCAL, SOURCES, TOPICS

DATE_CACHE = 'files/tracking/control_panel_dates.json'


def data_dates():
    """{topic: latest date in its website file}, re-read only when the file changed."""
    try:
        with open(DATE_CACHE, encoding='utf-8') as f:
            cache = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}

    changed = False
    for key, topic in TOPICS.items():
        path, column = topic['date']
        if not os.path.exists(path):
            cache.pop(key, None)
            continue
        info = os.stat(path)
        version = [info.st_mtime, info.st_size]
        if cache.get(key, {}).get('version') == version:
            continue
        try:
            values = pd.read_csv(path, sep='|', usecols=[column], encoding='utf-8')[column]
            latest = pd.to_datetime(values.astype(str).str[:10], errors='coerce').max()
            latest = None if pd.isna(latest) else latest.strftime('%Y-%m-%d')
        except (ValueError, OSError):
            latest = None  # unreadable, or being rewritten by a running job
        cache[key] = {'version': version, 'latest': latest}
        changed = True
    if changed:
        state.write_json(DATE_CACHE, cache)
    return {key: entry['latest'] for key, entry in cache.items()}


def _source_status(key, saved, runs):
    source, entry = SOURCES[key], saved.get(key, {})
    imported = None
    if source['type'] not in (API, LOCAL):
        imported = importer.last_import(key)[1]
    elif source['type'] == API:
        imported = entry.get('imported_at')
    return {
        'key': key, 'name': source['name'], 'type': source['type'],
        'has_url': 'url' in source, 'instructions': source.get('instructions', []),
        'note': source.get('note'), 'email': source.get('email'), 'uses_location': bool(source.get('uses_location')), 'occasional': bool(source.get('occasional')),
        'topics': topics_using(key),
        'imported_at': imported,
        'processed_at': entry.get('processed_at') or runs.get(source['tracking']),
        'requested_at': entry.get('requested_at'),
        'needs_reprocessing': bool(entry.get('needs_reprocessing')),
    }


def overview():
    saved, runs, dates = state.load(), state.last_runs(), data_dates()
    topics = []
    for key, topic in TOPICS.items():
        entry = saved['topics'].get(key, {})
        uploaded = entry.get('uploaded_at') or runs.get(f'topic_{key}')
        processed = entry.get('processed_at') or uploaded
        topics.append({
            'key': key, 'name': topic['name'], 'sources': topic['sources'],
            'data_date': dates.get(key), 'processed_at': processed, 'uploaded_at': uploaded,
            'not_uploaded': bool(processed and processed > (uploaded or '')),
        })
    grouped = {s for t in TOPICS.values() for s in t['sources']}
    location_date = dates.get('location')
    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    return {
        'topics': topics,
        'sources': {key: _source_status(key, saved['sources'], runs) for key in SOURCES},
        'other_sources': [key for key in SOURCES if key not in grouped],
        'location_date': location_date,
        'location_outdated': not location_date or location_date < yesterday,
    }
