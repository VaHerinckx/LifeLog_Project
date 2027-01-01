"""
Spotify Source Processor

Processes Spotify's "Extended streaming history" export: every play since the account was
created, up to the day of the request. ListenBrainz takes over from there.
Does NOT upload to Drive (handled by Music topic coordinator).

Input: files/exports/spotify_exports/Streaming_History_*.json
Output: files/source_processed_files/spotify/spotify_processed.csv
"""

import json
import os
from glob import glob

import pandas as pd

from src.utils.utils_functions import time_difference_correction, enforce_snake_case
from src.utils.logger import log

EXPORT_DIR = 'files/exports/spotify_exports'
OUTPUT_PATH = 'files/source_processed_files/spotify/spotify_processed.csv'

# Spotify lists every skip. From 30 seconds on it counts as a play, for Spotify itself and
# for ListenBrainz, so both sources count the same way.
MIN_MS_PLAYED = 30_000

COLUMNS = {
    'master_metadata_album_artist_name': 'artist_name',
    'master_metadata_album_album_name': 'album_name',
    'master_metadata_track_name': 'track_name',
    'ts': 'ended_at',
    'ms_played': 'ms_played',
}


# ============================================================================
# PROCESSING FUNCTIONS
# ============================================================================

def read_history(folder):
    """All rows of an export folder, one DataFrame."""
    parts = []
    for path in sorted(glob(os.path.join(folder, 'Streaming_History_*.json'))):
        with open(path, encoding='utf-8') as f:
            rows = json.load(f)
        log.info(f"{os.path.basename(path)}: {len(rows):,} rows")
        parts.append(pd.DataFrame(rows, columns=list(COLUMNS)))
    return pd.concat(parts, ignore_index=True).rename(columns=COLUMNS) if parts else pd.DataFrame(columns=COLUMNS.values())


def create_spotify_file():
    """
    Process the Spotify export and create the source processed file.

    Returns:
        bool: True if successful, False otherwise
    """
    log.normal("Processing Spotify data...")
    try:
        df = read_history(EXPORT_DIR)
        if df.empty:
            log.error(f"No Streaming_History_*.json files found in {EXPORT_DIR}")
            return False
        total = len(df)

        # Podcasts, audiobooks and local files have no track name
        df = df[df['track_name'].notna() & (df['ms_played'] >= MIN_MS_PLAYED)].copy()
        # The same play can be listed twice, with a different ms_played
        df = df.sort_values('ms_played').drop_duplicates(subset=['ended_at', 'track_name', 'artist_name'], keep='last')
        log.normal(f"Kept {len(df):,} plays of 30 seconds or more, out of {total:,} rows")

        # Spotify gives the moment a play ended
        df['timestamp'] = pd.to_datetime(df['ended_at'], utc=True) - pd.to_timedelta(df['ms_played'], unit='ms')
        df['timestamp'] = df['timestamp'].dt.floor('s')
        df = time_difference_correction(df, 'timestamp', 'GMT')

        df['song_key'] = df['track_name'] + ' /: ' + df['artist_name']
        df['source'] = 'spotify'
        df = df.sort_values('timestamp', ascending=False)
        df = df[['artist_name', 'album_name', 'track_name', 'timestamp', 'ms_played', 'song_key', 'source']]
        df = enforce_snake_case(df, "spotify_processed")

        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        df.to_csv(OUTPUT_PATH, sep='|', index=False, encoding='utf-8')
        log.normal_success(f"Processed {len(df):,} plays, {df['timestamp'].min()} to {df['timestamp'].max()}")
        return True

    except Exception as e:
        log.error(f"Error processing Spotify data: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================================
# PIPELINE FUNCTIONS
# ============================================================================

def full_spotify_pipeline():
    """
    Process the existing export. New exports are imported by the control panel.

    Returns:
        bool: True if pipeline completed successfully, False otherwise
    """
    return create_spotify_file()


if __name__ == "__main__":
    full_spotify_pipeline()
