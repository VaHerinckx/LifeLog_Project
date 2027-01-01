import json
import os
import plistlib
import sys
import time
from datetime import datetime, timezone

import pytest

from src.app import fixit, jobs, phone, server
from src.orchestration import importer

HOST = {'base_url': 'http://127.0.0.1:8765'}


@pytest.fixture
def opened():
    return []


@pytest.fixture
def client(workspace, opened):
    return server.create_app(open_url=opened.append).test_client()


def post(client, path, **data):
    return client.post(path, json=data, **HOST)


def test_status_without_any_data(client):
    data = client.get('/api/status', **HOST).get_json()
    assert [t['key'] for t in data['topics']][0] == 'reading'
    assert data['sources']['garmin']['topics'] == ['fitness', 'health']
    assert data['other_sources'] == ['meteostat']


def test_other_websites_are_refused(client):
    assert client.get('/api/status', base_url='http://evil.example').status_code == 403
    assert client.post('/api/run', json={}, headers={'Origin': 'http://evil.example'}, **HOST).status_code == 403
    assert client.post('/api/run', data='{}', content_type='text/plain', **HOST).status_code == 403


def test_open_uses_the_known_link_only(client, opened):
    assert post(client, '/api/open', source='trakt').status_code == 200
    assert opened == ['https://trakt.tv/settings/data']
    assert post(client, '/api/open', source='apple').status_code == 400
    assert post(client, '/api/open', source='http://evil').status_code == 400


def test_downloads_is_only_read_by_scan(client, monkeypatch):
    scanned = []
    monkeypatch.setattr(importer, 'scan', lambda key: scanned.append(key) or {'files': []})
    client.get('/api/status', **HOST)
    post(client, '/api/open', source='trakt')
    post(client, '/api/requested', source='garmin')
    assert scanned == []
    post(client, '/api/scan', source='trakt')
    assert scanned == ['trakt']


def test_requested_export_is_remembered(client):
    post(client, '/api/requested', source='garmin')
    assert client.get('/api/status', **HOST).get_json()['sources']['garmin']['requested_at']


def test_invalid_run_is_refused(client):
    assert post(client, '/api/run', sources=['nope']).status_code == 400
    assert post(client, '/api/run', sources=[], topics=[], upload=False).status_code == 400


def wait(manager, seconds=20):
    end = time.time() + seconds
    while manager.running() and time.time() < end:
        time.sleep(0.05)
    return manager.snapshot()


def test_job_runs_in_its_own_process_and_reports_failure(workspace):
    manager = jobs.JobManager()
    steps = [{'id': 'import:goodreads', 'kind': 'import', 'target': 'goodreads', 'name': 'Import',
              'needs': [], 'files': ['goodreads_library_export.csv']}]
    manager.start(steps, 'Test')
    with pytest.raises(jobs.JobRunning):
        manager.start(steps, 'Second')
    job = wait(manager)
    assert job['steps'][0]['status'] == 'failed'
    assert 'no longer in Downloads' in job['steps'][0]['message']
    assert job['summary'] is not None and job['error'] is None


def test_stop_now(workspace, monkeypatch):
    manager = jobs.JobManager()
    real = jobs.subprocess.Popen
    monkeypatch.setattr(jobs.subprocess, 'Popen',
                        lambda command, **kw: real([sys.executable, '-c', 'import time; time.sleep(60)'], **kw))
    manager.start([], 'Slow')
    manager.kill()
    job = wait(manager, 5)
    assert not job['running'] and job['killed'] and job['error'] is None


def test_cover_is_saved_with_a_backup(client, workspace):
    path = workspace / 'files/work_files/gr_work_files/reading_dates.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'1': {'title': 'Été', 'cover_url': 'http://old'}}))
    assert client.get('/api/fix/books?search=été', **HOST).get_json()['total'] == 1
    assert post(client, '/api/fix/books', book_id='1', cover_url='javascript:x').status_code == 400
    assert post(client, '/api/fix/books', book_id='1', cover_url='https://new').status_code == 200
    assert json.loads(path.read_text())['1']['cover_url'] == 'https://new'
    backup = list((workspace / fixit.BACKUP_DIR).iterdir())
    assert len(backup) == 1 and 'http://old' in backup[0].read_text()
    assert client.get('/api/status', **HOST).get_json()['sources']['goodreads']['needs_reprocessing']


def test_podcast_is_named(client, workspace):
    import pandas as pd
    from src.sources_processing.pocket_casts import pocket_casts_processing as module
    folder = workspace / module.WORK_DIR
    folder.mkdir(parents=True)
    pd.DataFrame([{'podcast_id': 'a', 'podcast_name': 'A', 'genre': 'News'}]).to_excel(module.PODCAST_MAPPING_FILE, index=False)
    module.save_pending_podcasts([{'podcast_id': 'b', 'episodes': ['One']}])
    assert post(client, '/api/fix/podcasts', podcast_id='b', name='', genre='News').status_code == 400
    assert post(client, '/api/fix/podcasts', podcast_id='b', name='B', genre='News').status_code == 200
    assert module.load_pending_podcasts() == []
    assert list(pd.read_excel(module.PODCAST_MAPPING_FILE)['podcast_name']) == ['A', 'B']


def test_phone_actions_open_fixed_paths_only(workspace):
    opened = []
    client = server.create_app(open_path=opened.append).test_client()
    assert post(client, '/api/phone/install', target='/evil').status_code == 200
    assert post(client, '/api/phone/space', target='/evil').status_code == 200
    assert opened == [phone.INSTALL_SCRIPT, phone.OLD_IOS_FILES]
    assert os.access(phone.INSTALL_SCRIPT, os.X_OK)


def test_phone_expiry_comes_from_the_newest_build(workspace, monkeypatch):
    monkeypatch.setattr(phone, 'XCODE', str(workspace))
    assert phone.expires_at() is None
    for number, (kind, end) in enumerate([('Debug', datetime(2027, 1, 20)), ('Release', datetime(2027, 1, 6, 19, 42))]):
        path = workspace / f'DerivedData/LifeLog-x/Build/Products/{kind}-iphoneos/LifeLog.app/embedded.mobileprovision'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'\x30\x82binary' + plistlib.dumps({'ExpirationDate': end}) + b'\x00more')
        os.utime(path, (number, number))
    assert phone.expires_at() == datetime(2027, 1, 6, 19, 42, tzinfo=timezone.utc)


@pytest.mark.parametrize('link, found', [
    ({'transportType': 'wired', 'tunnelState': 'disconnected'}, True),
    ({'transportType': 'wired', 'tunnelState': 'unavailable'}, False),
    ({'transportType': 'localNetwork', 'tunnelState': 'connected'}, False),
])
def test_only_an_iphone_on_a_cable_counts(monkeypatch, link, found):
    def devicectl(command, **kwargs):
        with open(command[-1], 'w') as f:
            json.dump({'result': {'devices': [{
                'connectionProperties': link, 'hardwareProperties': {'deviceType': 'iPhone'},
                'deviceProperties': {'developerModeStatus': 'enabled'}}]}}, f)
    monkeypatch.setattr(phone.subprocess, 'run', devicectl)
    assert phone.connected_iphone() == ({'developer_mode': True} if found else None)


def test_pocket_casts_request_is_ready_to_send(client):
    sources = client.get('/api/status', **HOST).get_json()['sources']
    assert sources['pocket_casts']['email']['to'] == 'support@pocketcasts.com'
    assert sources['pocket_casts']['email']['subject'] and sources['pocket_casts']['email']['body']
    assert sources['garmin']['email'] is None
