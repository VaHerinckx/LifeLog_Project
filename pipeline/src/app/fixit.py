"""
Corrections that processing cannot make by itself: podcast names, place names, book covers.

Every save first copies the edited file to files/work_files/backups/ and marks
the source, so the page can offer to apply the change.
"""
import json
import os
import shutil
from datetime import datetime

from src.orchestration import state

BACKUP_DIR = 'files/work_files/backups'
MAX_RESULTS = 30


def _backup(path):
    if os.path.exists(path):
        os.makedirs(BACKUP_DIR, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        shutil.copy2(path, os.path.join(BACKUP_DIR, f'{stamp}_{os.path.basename(path)}'))


def _required(value, label):
    value = str(value or '').strip()
    if not value:
        raise ValueError(f'{label} is missing')
    return value


# ---- Podcasts ----

def _podcasts():
    from src.sources_processing.pocket_casts import pocket_casts_processing
    return pocket_casts_processing


def podcasts(search=''):
    """Podcasts waiting for a name, and all known ones matching the search."""
    module = _podcasts()
    known = module.list_podcasts()
    found = [p for p in known if search.lower() in f"{p['podcast_name']} {p['genre']}".lower()]
    return {'pending': module.load_pending_podcasts(),
            'genres': sorted({p['genre'] for p in known if p['genre'] not in ('', 'Check')}),
            'podcasts': found[:MAX_RESULTS], 'total': len(found)}


def _link(value, label):
    if value and not value.startswith(('http://', 'https://')):
        raise ValueError(f'{label} must be a link starting with http:// or https://')
    return value


def save_podcast(data):
    """Name a new podcast ('podcast_id') or edit a known one ('podcast_name')."""
    module = _podcasts()
    name, genre = _required(data.get('name'), 'The name'), _required(data.get('genre'), 'The genre')
    files = (module.PODCAST_MAPPING_FILE, module.ITUNES_CACHE_FILE,
             module.ARTWORK_CACHE_FILE, module.GENRE_OVERRIDES_FILE)
    if data.get('podcast_id'):
        if data['podcast_id'] not in [p['podcast_id'] for p in module.load_pending_podcasts()]:
            raise ValueError('This podcast is not waiting for a name')
        for path in files:
            _backup(path)
        module.save_podcast_mapping(data['podcast_id'], name, genre)
    else:
        current = _required(data.get('podcast_name'), 'The podcast')
        artwork = _link(str(data.get('artwork_url') or '').strip(), 'The artwork')
        if current not in [p['podcast_name'] for p in module.list_podcasts()]:
            raise ValueError('This podcast is not known')
        for path in files:
            _backup(path)
        module.update_podcast(current, name, genre, artwork)
    state.update('sources', 'pocket_casts', needs_reprocessing=True)


# ---- Places ----

_frequent_cache = {'version': None, 'places': []}


def _places():
    from src.sources_processing.google_maps import google_maps_processing
    return google_maps_processing


def places(search=''):
    """Frequent places without a name, or any known place when searching."""
    module = _places()
    if search:
        _backup_once(module.PLACE_NAME_MAPPINGS_PATH)  # listing may migrate old coordinates
        found = module.search_locations(module.list_known_locations(), search)
        return {'places': found[:MAX_RESULTS], 'total': len(found)}

    visits = 'files/source_processed_files/google_maps/google_maps_minute_processed.csv'
    version = [os.path.getmtime(p) if os.path.exists(p) else None
               for p in (visits, module.PLACE_NAME_MAPPINGS_PATH)]
    if _frequent_cache['version'] != version:
        unnamed = module.find_unnamed_frequent_places()
        if unnamed is None:
            raise ValueError('Update Google Maps first: there are no visits to look at yet')
        for place in unnamed:
            place['last_visit'] = str(place.pop('dates_visited')[-1])
        _frequent_cache.update(version=version, places=unnamed)
    found = _frequent_cache['places']
    return {'places': found[:MAX_RESULTS], 'total': len(found)}


_backed_up = set()


def _backup_once(path):
    if path not in _backed_up:
        _backup(path)
        _backed_up.add(path)


def save_place(data):
    module = _places()
    coordinates, name = _required(data.get('coordinates'), 'The place'), _required(data.get('name'), 'The name')
    known = {p['coordinates']: p for p in places()['places'] + _frequent_cache['places']}
    place = known.get(coordinates) or next(
        (p for p in module.list_known_locations() if p['coordinates'] == coordinates), None)
    if place is None:
        raise ValueError('This place is not known')
    _backup(module.PLACE_NAME_MAPPINGS_PATH)
    mappings = module.load_place_name_mappings()
    module.set_place_name(mappings, place, name)
    module.save_place_name_mappings(mappings)
    state.update('sources', 'google_maps', needs_reprocessing=True)


# ---- Book covers ----

def _reading():
    from src.topic_processing.reading import reading_processing
    return reading_processing


def books(search=''):
    module = _reading()
    with open(module.READING_DATES_PATH, encoding='utf-8') as f:
        found = module.search_books(json.load(f), search)
    found.sort(key=lambda b: (bool(b['cover_url']), b['title'].lower()))  # without a cover first
    return {'books': found[:MAX_RESULTS], 'total': len(found)}


def save_cover(data):
    module = _reading()
    book_id, url = _required(data.get('book_id'), 'The book'), _required(data.get('cover_url'), 'The link')
    _link(url, 'The cover')
    with open(module.READING_DATES_PATH, encoding='utf-8') as f:
        dates = json.load(f)
    if book_id not in dates:
        raise ValueError('This book is not known')
    _backup(module.READING_DATES_PATH)
    dates[book_id]['cover_url'] = url
    state.write_json(module.READING_DATES_PATH, dates)
    state.update('sources', 'goodreads', needs_reprocessing=True)
