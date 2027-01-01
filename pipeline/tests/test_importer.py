import json
import os
import time
import zipfile

import pytest
from openpyxl import Workbook

from src.orchestration import importer, state
from src.orchestration.importer import ImportFailed, import_export, scan

GOODREADS = 'Book Id,Title,Exclusive Shelf\n1,A,read\n'
NUTRILIO = '"Full Date","Date","Daily Summary"\n'


@pytest.fixture(autouse=True)
def arrival_is_modification_time(monkeypatch):
    # Test files are all created now; let their age be set through the modification time
    monkeypatch.setattr(importer, '_arrived', os.path.getmtime)


def put(workspace, name, content='', age_days=0):
    path = workspace / 'Downloads' / name
    path.write_text(content)
    return aged(path, age_days)


def put_zip(workspace, name, members, age_days=0):
    path = workspace / 'Downloads' / name
    with zipfile.ZipFile(path, 'w') as archive:
        for member, content in members.items():
            archive.writestr(member, content)
    return aged(path, age_days)


def aged(path, days):
    moment = time.time() - days * 86400
    os.utime(path, (moment, moment))
    return path


def existing(workspace, folder, name, content='old', age_days=10):
    path = workspace / 'files/exports' / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return aged(path, age_days)


def test_any_date_and_copy_suffix_is_accepted_and_newest_wins(workspace):
    put(workspace, 'Nutrilio-export-2026-12-01.csv', NUTRILIO, 5)
    put(workspace, 'Nutrilio-export-2026-12-28 2.csv', NUTRILIO, 1)
    assert scan('nutrilio')['files'] == ['Nutrilio-export-2026-12-28 2.csv']
    put(workspace, 'Timeline 2.json', '[{"a": 1}]')
    assert scan('google_maps')['files'] == ['Timeline 2.json']
    put(workspace, 'goodreads_library_export (1).csv', GOODREADS)
    assert scan('goodreads')['files'] == ['goodreads_library_export (1).csv']


def test_file_older_than_last_import_is_not_new(workspace):
    existing(workspace, 'nutrilio_exports', 'nutrilio_export.csv', age_days=3)
    put(workspace, 'Nutrilio-export-2024-02-01.csv', NUTRILIO, 300)
    found = scan('nutrilio')
    assert found['files'] and not found['is_new']


def test_nothing_found_says_what_it_looked_for(workspace):
    found = scan('moneymgr')
    assert found['files'] == [] and '2026-12-30.xlsx' in found['looking_for']


def test_money_manager_is_recognised_by_its_columns(workspace):
    def workbook(name, header):
        book = Workbook()
        book.active.append(header)
        book.save(workspace / 'Downloads' / name)
    workbook('2026-12-30.xlsx', ['Something', 'Else'])
    assert scan('moneymgr')['files'] == [] and 'not a Money Manager export' in scan('moneymgr')['problem']
    workbook('2026-12-30.xlsx', ['Period', 'Accounts', 'Income/Expense'])
    assert scan('moneymgr')['is_new']


def test_zips_are_recognised_by_content(workspace):
    put_zip(workspace, 'whatever.zip', {'DI_CONNECT/DI-Connect-Fitness/a.json': '{}'})
    put_zip(workspace, 'holiday.zip', {'photo.jpg': 'x'})
    put_zip(workspace, 'export (3).zip', {'apple_health_export/export.xml': '<x/>'})
    assert scan('garmin')['files'] == ['whatever.zip']
    assert scan('apple')['files'] == ['export (3).zip']
    assert scan('kindle')['files'] == []


def test_import_replaces_the_export_and_empties_downloads(workspace):
    existing(workspace, 'letterboxd_exports', 'obsolete.csv')
    path = put_zip(workspace, 'letterboxd-me-2026.zip', {
        'watched.csv': 'new', 'ratings.csv': 'r', 'diary.csv': 'd', 'deleted/diary.csv': 'x'})
    import_export('letterboxd', [path.name])
    folder = workspace / 'files/exports/letterboxd_exports'
    assert (folder / 'watched.csv').read_text() == 'new'
    assert (folder / 'deleted/diary.csv').exists()
    assert not (folder / 'obsolete.csv').exists()
    assert not path.exists()
    assert sorted(os.listdir(workspace / 'files/exports')) == ['letterboxd_exports']
    assert state.load()['sources']['letterboxd']['imported_files'] == [path.name]


def test_wrapping_folder_in_zip_is_ignored(workspace):
    put_zip(workspace, 'Kindle.zip', {
        'Kindle/Kindle.Devices.ReadingSession/Kindle.Devices.ReadingSession.csv': 'sessions', 'Kindle/other.csv': 'o'})
    import_export('kindle', ['Kindle.zip'])
    folder = workspace / 'files/exports/kindle_exports'
    assert (folder / 'Kindle.Devices.ReadingSession/Kindle.Devices.ReadingSession.csv').read_text() == 'sessions'
    assert (folder / 'other.csv').exists()


def test_damaged_zip_leaves_everything_as_it_was(workspace):
    old = existing(workspace, 'letterboxd_exports', 'watched.csv')
    path = put_zip(workspace, 'letterboxd-me.zip', {'watched.csv': 'n' * 5000, 'ratings.csv': 'r', 'diary.csv': 'd'})
    data = bytearray(path.read_bytes())
    data[100:130] = b'#' * 30
    path.write_bytes(bytes(data))
    with pytest.raises(ImportFailed):
        import_export('letterboxd', [path.name])
    assert old.read_text() == 'old'
    assert path.exists()
    assert os.listdir(workspace / 'files/exports') == ['letterboxd_exports']
    path.write_bytes(b'not a zip')
    assert 'damaged' in scan('letterboxd')['problem']


def test_trakt_files_are_renamed_and_old_history_removed(workspace):
    existing(workspace, 'trakt_exports', 'history-9.json')
    existing(workspace, 'trakt_exports', 'ratings-shows.json', 'kept')
    put_zip(workspace, 'trakt-export-me.zip', {'watched-history-1.json': '[]', 'lists.json': '[]'})
    import_export('trakt', ['trakt-export-me.zip'])
    assert sorted(os.listdir(workspace / 'files/exports/trakt_exports')) == ['history-1.json', 'ratings-shows.json']


def test_offscreen_files_are_grouped(workspace):
    header = 'id,deviceId,start,end\n'
    put(workspace, '2026-12-30 21:00:00 000-Pickup.csv', header)
    put(workspace, '2026-12-30 21:00:01 000-Walk.csv', header)
    put(workspace, '2025-01-01 21:00:01 000-Tag.csv', header, 300)
    found = scan('offscreen')
    assert len(found['files']) == 2
    import_export('offscreen', found['files'])
    assert sorted(os.listdir(workspace / 'files/exports/offscreen_exports')) == ['Pickup.csv', 'Walk.csv']


def test_truncated_timeline_is_refused(workspace):
    put(workspace, 'Timeline.json', '[{"a": 1}, {"b"')
    found = scan('google_maps')
    assert not found['files'] and 'incomplete' in found['problem']


def test_unpacked_folder_is_imported_but_never_deleted(workspace):
    folder = workspace / 'Downloads/garmin stuff'
    (folder / 'DI_CONNECT/DI-Connect-Fitness').mkdir(parents=True)
    (folder / 'notes.txt').write_text('mine')
    assert scan('garmin')['files'] == ['garmin stuff']


@pytest.mark.parametrize('name', ['../secret.csv', '/etc/passwd', 'other.csv'])
def test_only_matching_names_in_downloads_can_be_imported(workspace, name):
    with pytest.raises(ImportFailed):
        import_export('goodreads', [name])


def test_interrupted_import_is_recovered(workspace):
    existing(workspace, '.previous_goodreads_exports', 'gr_export.csv')
    put(workspace, 'goodreads_library_export.csv', 'wrong content')
    with pytest.raises(ImportFailed):
        import_export('goodreads', ['goodreads_library_export.csv'])
    assert (workspace / 'files/exports/goodreads_exports/gr_export.csv').read_text() == 'old'


def test_full_disk_is_reported_before_unpacking(workspace, monkeypatch):
    old = existing(workspace, 'letterboxd_exports', 'watched.csv')
    path = put_zip(workspace, 'letterboxd-me.zip', {'watched.csv': 'n', 'ratings.csv': 'r', 'diary.csv': 'd'})
    monkeypatch.setattr(importer.shutil, 'disk_usage', lambda folder: type('Usage', (), {'free': 1}))
    with pytest.raises(ImportFailed, match='disk space'):
        import_export('letterboxd', [path.name])
    assert old.read_text() == 'old' and path.exists()
