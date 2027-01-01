"""
ListenBrainz Source Processor

Fetches new plays from the public ListenBrainz API (no key needed). ListenBrainz records
them from Spotify, so this is the source of everything played after the last Spotify export.
Does NOT upload to Drive (handled by the Music topic coordinator).

Output: files/exports/listenbrainz_exports/listenbrainz_export.csv (raw plays, UTC)
        files/source_processed_files/listenbrainz/listenbrainz_processed.csv
"""

import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from src.utils.logger import log
from src.utils.utils_functions import enforce_snake_case, time_difference_correction

load_dotenv()

API_URL = 'https://api.listenbrainz.org/1/user/{username}/listens'
EXPORT_PATH = 'files/exports/listenbrainz_exports/listenbrainz_export.csv'
OUTPUT_PATH = 'files/source_processed_files/listenbrainz/listenbrainz_processed.csv'

PAGE_SIZE = 1000
MAX_ATTEMPTS = 3
# Plays can reach ListenBrainz late, so the last days are fetched again every time
OVERLAP_SECONDS = 7 * 24 * 3600


# ============================================================================
# DOWNLOAD FUNCTIONS
# ============================================================================

def _get_page(username, max_ts=None):
    """Plays before max_ts, newest first. Raises RequestException when it keeps failing."""
    params = {'count': PAGE_SIZE}
    if max_ts:
        params['max_ts'] = max_ts
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(API_URL.format(username=username), params=params, timeout=30)
            if response.status_code == 404:
                raise ValueError(f"ListenBrainz has no user named {username}")
            response.raise_for_status()
            return response.json()['payload']['listens']
        except requests.exceptions.RequestException as e:
            if attempt == MAX_ATTEMPTS:
                raise
            log.warning(f"ListenBrainz did not answer properly, retry {attempt}/{MAX_ATTEMPTS - 1}: {e}")
            time.sleep(2 ** attempt)


def _main_artist(track):
    """
    One artist per play, like in the Spotify export: the artist of the album, or of the
    track when the album is a compilation. ListenBrainz joins all artists ("Blu, Exile").
    """
    info = track.get('additional_info') or {}
    album_artists = [a for a in info.get('release_artist_names') or [] if a != 'Various Artists']
    return (album_artists or info.get('artist_names') or [track['artist_name']])[0]


def parse_listens(listens):
    return pd.DataFrame([{
        'listened_at': listen['listened_at'],
        'artist_name': _main_artist(listen['track_metadata']),
        'album_name': listen['track_metadata'].get('release_name') or 'Unknown Album',
        'track_name': listen['track_metadata']['track_name'],
        'duration_ms': (listen['track_metadata'].get('additional_info') or {}).get('duration_ms'),
    } for listen in listens], columns=['listened_at', 'artist_name', 'album_name', 'track_name', 'duration_ms'])


def download_listenbrainz_data():
    """
    Add new plays to the export file. Saves everything or nothing, so that an interrupted
    fetch never leaves a hole in the history.

    Returns:
        bool: True if successful, False otherwise
    """
    username = os.environ.get('LISTENBRAINZ_USERNAME')
    if not username:
        log.error("Add a line LISTENBRAINZ_USERNAME=<your username> to the .env file")
        return False

    log.normal("Fetching new plays from ListenBrainz...")
    known = pd.read_csv(EXPORT_PATH, sep='|', encoding='utf-8') if os.path.exists(EXPORT_PATH) else parse_listens([])
    since = int(known['listened_at'].max()) - OVERLAP_SECONDS if len(known) else 0

    listens, max_ts = [], None
    try:
        while True:
            page = _get_page(username, max_ts)
            listens += [listen for listen in page if listen['listened_at'] > since]
            if len(page) < PAGE_SIZE or page[-1]['listened_at'] <= since:
                break
            max_ts = page[-1]['listened_at']
            log.info(f"Fetched {len(listens):,} plays so far")
    except (requests.exceptions.RequestException, ValueError, KeyError) as e:
        log.error(f"ListenBrainz fetch failed, nothing was saved: {e}")
        return False

    parts = [part for part in (known, parse_listens(listens)) if len(part)]
    if not parts:
        log.warning("ListenBrainz has no plays yet")
        return False
    plays = pd.concat(parts, ignore_index=True).drop_duplicates(subset=['listened_at', 'track_name'], keep='first')
    plays = plays.sort_values('listened_at', ascending=False)

    os.makedirs(os.path.dirname(EXPORT_PATH), exist_ok=True)
    temporary = f'{EXPORT_PATH}.new'
    plays.to_csv(temporary, sep='|', index=False, encoding='utf-8')
    os.replace(temporary, EXPORT_PATH)
    log.normal_success(f"{len(plays) - len(known):,} new plays, {len(plays):,} in total")
    return True


# ============================================================================
# PROCESSING FUNCTIONS
# ============================================================================

def create_listenbrainz_file():
    """
    Process the ListenBrainz export and create the source processed file.

    Returns:
        bool: True if successful, False otherwise
    """
    log.normal("Processing ListenBrainz data...")
    try:
        if not os.path.exists(EXPORT_PATH):
            log.error(f"Export file not found: {EXPORT_PATH}")
            return False
        df = pd.read_csv(EXPORT_PATH, sep='|', encoding='utf-8').sort_values('listened_at')

        # Spotify reports when a play ended. It started one track length earlier, or when the
        # previous play ended if that is later (the rest was skipped).
        since_previous = df['listened_at'].diff() * 1000
        duration = pd.to_numeric(df['duration_ms'], errors='coerce')
        df['ms_played'] = pd.concat([duration, since_previous], axis=1).min(axis=1).where(duration.notna())
        df['timestamp'] = pd.to_datetime(df['listened_at'] * 1000 - df['ms_played'].fillna(0), unit='ms', utc=True).dt.floor('s')
        df = time_difference_correction(df, 'timestamp', 'UTC')

        df['song_key'] = df['track_name'] + ' /: ' + df['artist_name']
        df['source'] = 'listenbrainz'
        df = df.sort_values('timestamp', ascending=False)
        df = df[['artist_name', 'album_name', 'track_name', 'timestamp', 'ms_played', 'song_key', 'source']]
        df = enforce_snake_case(df, "listenbrainz_processed")

        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        df.to_csv(OUTPUT_PATH, sep='|', index=False, encoding='utf-8')
        log.normal_success(f"Processed {len(df):,} plays, {df['timestamp'].min()} to {df['timestamp'].max()}")
        return True

    except Exception as e:
        log.error(f"Error processing ListenBrainz data: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================================
# PIPELINE FUNCTIONS
# ============================================================================

def full_listenbrainz_pipeline(auto_full=False):
    """
    Fetch and process, or process the existing export only. Upload is handled by the Music topic.

    Args:
        auto_full (bool): If True, fetches and processes without asking

    Returns:
        bool: True if pipeline completed successfully, False otherwise
    """
    if auto_full:
        choice = '1'
    else:
        log.prompt("\nSelect an option:")
        log.prompt("1. Fetch new plays from ListenBrainz and process")
        log.prompt("2. Process existing data")
        choice = input("\nEnter your choice (1-2): ").strip()

    if choice == '1':
        return download_listenbrainz_data() and create_listenbrainz_file()
    if choice == '2':
        return create_listenbrainz_file()
    log.error("Invalid choice. Please select 1-2.")
    return False


if __name__ == "__main__":
    full_listenbrainz_pipeline()
