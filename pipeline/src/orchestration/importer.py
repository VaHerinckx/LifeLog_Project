"""
Finds exports in Downloads and brings them into files/exports/.

Files are recognised by name and content, whatever their date or " (1)" suffix.
A new export is fully unpacked and checked next to the current one before
replacing it, so a damaged download never costs the existing data.
"""
import json
import os
import re
import shutil
import zipfile
from datetime import datetime
from glob import escape as glob_escape, glob

from src.orchestration import state

EXPORTS_DIR = 'files/exports'
COPY_SUFFIX = r'(?: ?\(\d+\)| \d+)?'  # " (1)" added by browsers, " 2" by macOS


class ImportFailed(Exception):
    """The export could not be imported. The message is shown to the user as is."""


def downloads_dir():
    return os.environ.get('LIFELOG_DOWNLOADS') or os.path.expanduser('~/Downloads')


# ----------------------------------------------------------------------------
# Content checks: raise ImportFailed when a file is not what its name suggests
# ----------------------------------------------------------------------------

def _require_text_start(*expected):
    def check(path):
        with open(path, encoding='utf-8-sig', errors='replace') as f:
            start = f.read(4096)
        if not all(text in start for text in expected):
            raise ImportFailed(f"{os.path.basename(path)} does not look like the expected export")
    return check


def _check_money_manager(path):
    from openpyxl import load_workbook
    try:
        workbook = load_workbook(path, read_only=True)
        header = next(workbook.active.iter_rows(max_row=1, values_only=True), ())
        workbook.close()
    except Exception as e:
        raise ImportFailed(f"{os.path.basename(path)} cannot be opened as an Excel file ({e})")
    if not {'Period', 'Accounts', 'Income/Expense'} <= set(header):
        raise ImportFailed(f"{os.path.basename(path)} is not a Money Manager export")


def _check_complete_json(path):
    with open(path, 'rb') as f:
        start = f.read(200).strip()
        f.seek(max(0, os.path.getsize(path) - 200))
        end = f.read().strip()
    if start[:1] not in (b'[', b'{') or end[-1:] not in (b']', b'}'):
        raise ImportFailed(f"{os.path.basename(path)} is incomplete or not a Timeline export")


# ----------------------------------------------------------------------------
# One rule per source
#   file:  a single file, renamed to 'target'
#   files: several files exported together, named by the pattern's 'name' group
#   zip:   an archive (or the folder unpacked from it) containing 'marker',
#          or a file whose name starts with it when 'marker_is_prefix'
# ----------------------------------------------------------------------------

RULES = {
    'goodreads': {
        'kind': 'file', 'folder': 'goodreads_exports', 'target': 'gr_export.csv',
        'pattern': rf'goodreads_library_export{COPY_SUFFIX}\.csv',
        'looking_for': 'goodreads_library_export.csv',
        'check': _require_text_start('Book Id,', 'Exclusive Shelf'),
    },
    'nutrilio': {
        'kind': 'file', 'folder': 'nutrilio_exports', 'target': 'nutrilio_export.csv',
        'pattern': r'nutrilio.*\.csv',
        'looking_for': 'a CSV starting with "Nutrilio"',
        'check': _require_text_start('Full Date', 'Daily Summary'),
    },
    'moneymgr': {
        'kind': 'file', 'folder': 'moneymgr_exports', 'target': 'moneymgr_export.xlsx',
        'pattern': rf'\d{{4}}-\d{{2}}-\d{{2}}{COPY_SUFFIX}\.xlsx',
        'looking_for': 'an Excel file named with a date, like 2026-12-30.xlsx',
        'check': _check_money_manager,
    },
    'google_maps': {
        'kind': 'file', 'folder': 'google_exports', 'target': 'location_history.json',
        'pattern': rf'(?:Timeline|location-history){COPY_SUFFIX}\.json',
        'looking_for': 'Timeline.json or location-history.json',
        'check': _check_complete_json,
    },
    'offscreen': {
        'kind': 'files', 'folder': 'offscreen_exports', 'marker': 'Pickup.csv',
        'pattern': rf'\d{{4}}-\d{{2}}-\d{{2}}.*-(?P<name>Pickup|Alive|Device|Focus|Tag|Walk){COPY_SUFFIX}\.csv',
        'looking_for': 'a file ending in "-Pickup.csv"',
        'check': _require_text_start('deviceId', 'start', 'end'),
    },
    'apple': {
        'kind': 'zip', 'folder': 'apple_exports', 'pattern': r'.*',
        'marker': 'apple_health_export/export.xml',
        'looking_for': 'the Apple Health export.zip',
    },
    'garmin': {
        'kind': 'zip', 'folder': 'garmin_exports', 'pattern': r'.*',
        'marker': 'DI_CONNECT/DI-Connect-Fitness/',
        'looking_for': 'the Garmin zip (a long name of letters and numbers)',
    },
    'kindle': {
        'kind': 'zip', 'folder': 'kindle_exports', 'pattern': r'.*',
        'marker': 'Kindle.Devices.ReadingSession/Kindle.Devices.ReadingSession.csv',
        'looking_for': 'Kindle.zip',
    },
    'letterboxd': {
        'kind': 'zip', 'folder': 'letterboxd_exports', 'pattern': r'letterboxd.*',
        'marker': 'watched.csv', 'also_requires': ['ratings.csv', 'diary.csv'],
        'looking_for': 'a zip starting with "letterboxd-"',
    },
    'pocket_casts': {
        'kind': 'zip', 'folder': 'pocket_casts_exports',
        'pattern': rf'(?:data_export|pocket_?casts.*?){COPY_SUFFIX}(?:\.zip)?',
        'marker': 'data.txt',
        'looking_for': 'data_export.zip',
    },
    'spotify': {
        'kind': 'zip', 'folder': 'spotify_exports', 'pattern': r'.*',
        'marker': 'Streaming_History_Audio_', 'marker_is_prefix': True,
        'looking_for': 'my_spotify_data.zip with the extended streaming history',
    },
    'trakt': {
        'kind': 'zip', 'folder': 'trakt_exports', 'pattern': r'.*(?:trakt|entinval).*',
        'marker': 'watched-history-1.json',
        'looking_for': 'a zip with "trakt" in its name',
    },
}


def _arrived(path):
    """When the file landed in Downloads. AirDrop can keep the original modification date."""
    info = os.stat(path)
    return max(info.st_mtime, getattr(info, 'st_birthtime', 0))


def last_import(source):
    """(timestamp, formatted date) of the current export, or (0, None) when there is none."""
    recorded = state.load()['sources'].get(source, {}).get('imported_at')
    if recorded:
        return datetime.strptime(recorded, '%Y-%m-%d %H:%M:%S').timestamp(), recorded
    rule = RULES.get(source)
    if not rule:
        return 0, None
    marker = os.path.join(EXPORTS_DIR, rule['folder'], rule.get('target') or rule['marker'])
    if rule.get('marker_is_prefix'):
        marker = max(glob(f'{marker}*'), key=os.path.getmtime, default=marker)
    # Trakt files are renamed on import
    marker = marker.replace('watched-history-', 'history-')
    if not os.path.exists(marker):
        return 0, None
    # A folder's own date changes whenever something touches it, its files' dates do not
    files = [e.path for e in os.scandir(marker) if e.is_file() and e.name != '.DS_Store'] if os.path.isdir(marker) else []
    modified = max(map(os.path.getmtime, files or [marker]))
    return modified, datetime.fromtimestamp(modified).strftime('%Y-%m-%d %H:%M:%S')


def _archive_root(names, rule):
    """Path inside the archive that corresponds to the export folder, or None if not this export."""
    marker = rule['marker']
    roots = set()
    for name in names:
        position = name.find(marker)
        if position == 0 or (position > 0 and name[position - 1] == '/'):
            if marker.endswith('/') or name.endswith(marker) or (
                    rule.get('marker_is_prefix') and '/' not in name[position:]):
                roots.add(name[:position])
    names = set(names)
    for root in sorted(roots, key=len):
        if all(root + other in names for other in rule.get('also_requires', [])):
            return root
    return None


def _folder_root(path, rule):
    """Same as _archive_root for an unpacked folder, looking at most one level down."""
    levels = [''] + [d + '/' for d in sorted(os.listdir(path)) if os.path.isdir(os.path.join(path, d))]
    for level in levels:
        wanted = [rule['marker']] + rule.get('also_requires', [])
        if rule.get('marker_is_prefix'):
            found = glob(os.path.join(glob_escape(os.path.join(path, level)), f"{rule['marker']}*"))
        else:
            found = all(os.path.exists(os.path.join(path, level, w)) for w in wanted)
        if found:
            return level
    return None


def _is_export_archive(path, rule):
    try:
        if os.path.isdir(path):
            return _folder_root(path, rule) is not None
        if path.lower().endswith('.zip'):
            with zipfile.ZipFile(path) as archive:
                return _archive_root(archive.namelist(), rule) is not None
    except (zipfile.BadZipFile, OSError):
        return False
    return False


def scan(source):
    """
    Look for a new export of this source in Downloads.

    Returns:
        {'looking_for', 'files': [...names], 'arrived', 'is_new', 'problem'}
        'files' is empty when nothing matches. 'is_new' is False when the best
        match predates the last import.
    """
    rule = RULES[source]
    folder = downloads_dir()
    result = {'looking_for': rule['looking_for'], 'files': [], 'arrived': None, 'is_new': False, 'problem': None}
    pattern = re.compile(rule['pattern'], re.IGNORECASE)
    last, _ = last_import(source)

    matches = []
    for name in os.listdir(folder):
        match = pattern.fullmatch(name)
        if match and not name.startswith('.'):
            path = os.path.join(folder, name)
            try:
                matches.append((_arrived(path), name, match))
            except OSError:
                continue  # removed meanwhile, or a broken link
    matches.sort(key=lambda m: m[0], reverse=True)

    if rule['kind'] == 'files':
        newest = {}
        for arrived, name, match in matches:
            newest.setdefault(match.group('name').lower(), (arrived, name))
        main = newest.get(rule['marker'].split('.')[0].lower())
        if main:
            # Only files belonging to the same export, i.e. that arrived around the same time
            group = [(a, n) for a, n in newest.values() if abs(a - main[0]) < 3600]
            result['files'] = sorted(n for _, n in group)
            result['arrived'] = main[0]
            main_path = os.path.join(folder, main[1])
    else:
        for arrived, name, _ in matches:
            path = os.path.join(folder, name)
            if rule['kind'] == 'zip' and not _is_export_archive(path, rule):
                if arrived > last and rule['pattern'] != r'.*' and name.lower().endswith('.zip'):
                    result['problem'] = result['problem'] or f"{name} is damaged or is not the expected export"
                continue
            result['files'], result['arrived'], main_path = [name], arrived, path
            break

    if result['files']:
        result['is_new'] = result['arrived'] > last
        if 'check' in rule and result['is_new']:
            try:
                rule['check'](main_path)
            except ImportFailed as e:
                result.update(files=[], arrived=None, is_new=False, problem=str(e))
    if result['arrived']:
        result['arrived'] = datetime.fromtimestamp(result['arrived']).strftime('%Y-%m-%d %H:%M')
    return result


def _unpack(path, rule, staging):
    if os.path.isdir(path):
        root = _folder_root(path, rule)
        if root is None:
            raise ImportFailed(f"{os.path.basename(path)} is not the expected export")
        shutil.copytree(os.path.join(path, root), staging, dirs_exist_ok=True)
        return
    try:
        with zipfile.ZipFile(path) as archive:
            root = _archive_root(archive.namelist(), rule)
            if root is None:
                raise ImportFailed(f"{os.path.basename(path)} is not the expected export")
            needed = sum(member.file_size for member in archive.infolist())
            free = shutil.disk_usage(os.path.dirname(staging)).free
            if needed > free:
                raise ImportFailed(f"Not enough disk space: {os.path.basename(path)} needs "
                                   f"{needed / 1e9:.1f} GB unpacked, {free / 1e9:.1f} GB is free")
            raw = staging + '_raw'
            try:
                archive.extractall(raw)  # also verifies checksums
                shutil.rmtree(staging)
                shutil.move(os.path.join(raw, root) if root else raw, staging)
            finally:
                shutil.rmtree(raw, ignore_errors=True)
    except zipfile.BadZipFile as e:
        raise ImportFailed(f"{os.path.basename(path)} is damaged, download it again ({e})")


def _prepare_trakt(staging, current):
    """Keep only history and rating files, under the names the processor expects."""
    for name in os.listdir(staging):
        path = os.path.join(staging, name)
        if re.fullmatch(r'watched-history-\d+\.json', name):
            os.rename(path, os.path.join(staging, name[len('watched-'):]))
        elif not re.fullmatch(r'ratings-\w+\.json', name):
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    for name in os.listdir(current) if os.path.isdir(current) else []:
        if name.startswith('ratings-') and not os.path.exists(os.path.join(staging, name)):
            shutil.copy2(os.path.join(current, name), staging)


def _check_spotify_is_complete(staging, current):
    """The new export replaces the old one, so it must contain everything the old one has."""
    from src.sources_processing.spotify.spotify_processing import read_history
    new, old = (read_history(folder).drop_duplicates(['ended_at', 'track_name']) for folder in (staging, current))
    if new.empty:
        raise ImportFailed('This Spotify export contains no plays')
    if old.empty:
        return
    # ISO dates sort as text. 1% of tolerance for corrections by Spotify
    plays = new['ended_at'].between(old['ended_at'].min(), old['ended_at'].max()).sum()
    if plays < 0.99 * len(old):
        raise ImportFailed(f"This Spotify export is incomplete: it has {plays:,} of the {len(old):,} plays you already have. "
                           "Ask for the \"Extended streaming history\". Your current history was kept")


def _after_garmin():
    """Forget which FIT files were already read, so that all files of the new export are."""
    from src.sources_processing.garmin.garmin_processing import DICT_PATH
    state.write_json(DICT_PATH, {})


def import_export(source, files):
    """
    Replace the current export of a source with the given files from Downloads,
    then remove them from Downloads (unpacked folders are left in place). Raises ImportFailed and leaves both the
    current export and Downloads untouched if anything is wrong.
    """
    rule = RULES[source]
    paths = []
    for name in files:
        if os.path.basename(name) != name or not re.fullmatch(rule['pattern'], name, re.IGNORECASE):
            raise ImportFailed(f"{name} is not a {source} export")
        path = os.path.join(downloads_dir(), name)
        if not os.path.exists(path):
            raise ImportFailed(f"{name} is no longer in Downloads")
        paths.append(path)
    if not paths:
        raise ImportFailed('No file to import')

    current = os.path.join(EXPORTS_DIR, rule['folder'])
    staging = os.path.join(EXPORTS_DIR, f".new_{rule['folder']}")
    previous = os.path.join(EXPORTS_DIR, f".previous_{rule['folder']}")
    if os.path.isdir(previous) and not os.path.isdir(current):
        os.rename(previous, current)  # a former import was interrupted in between the two renames
    for leftover in (staging, previous):
        shutil.rmtree(leftover, ignore_errors=True)
    os.makedirs(staging)

    try:
        if rule['kind'] == 'zip':
            _unpack(paths[0], rule, staging)
        elif rule['kind'] == 'file':
            rule['check'](paths[0])
            shutil.copy2(paths[0], os.path.join(staging, rule['target']))
        else:
            for path in paths:
                name = re.fullmatch(rule['pattern'], os.path.basename(path), re.IGNORECASE).group('name')
                target = f'{name.capitalize()}.csv'
                if target == rule['marker']:
                    rule['check'](path)
                shutil.copy2(path, os.path.join(staging, target))
            if not os.path.exists(os.path.join(staging, rule['marker'])):
                raise ImportFailed(f"{rule['marker']} is missing")
        if source == 'trakt':
            _prepare_trakt(staging, current)
        if source == 'spotify':
            _check_spotify_is_complete(staging, current)

        if os.path.isdir(current):
            os.rename(current, previous)
        os.rename(staging, current)
    except ImportFailed:
        raise
    except Exception as e:
        raise ImportFailed(f"Could not import {', '.join(files)}: {e}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if os.path.isdir(previous) and not os.path.isdir(current):
            os.rename(previous, current)

    shutil.rmtree(previous, ignore_errors=True)
    if source == 'garmin':
        _after_garmin()
    state.update('sources', source, imported_at=state.now(), imported_files=list(files), requested_at=None)
    for path in paths:
        try:
            if not os.path.isdir(path):  # never delete a folder, it may hold other things
                os.remove(path)
        except OSError:
            pass  # imported correctly; the leftover is ignored next time because it predates the import
