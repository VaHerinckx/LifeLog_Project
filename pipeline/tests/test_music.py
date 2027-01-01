import json
import zipfile

import pandas as pd
import pytest
import requests

from src.orchestration.importer import ImportFailed, import_export, scan
from src.sources_processing.listenbrainz import listenbrainz_processing as listenbrainz
from src.sources_processing.spotify import spotify_processing as spotify
from src.topic_processing.music import music_processing as music

DAY = 86400
START = 1_798_000_000


@pytest.fixture(autouse=True)
def utc(workspace, monkeypatch):
    def to_utc(df, column, zone):
        df = df.copy()
        df[column] = pd.to_datetime(df[column], utc=True).dt.tz_localize(None)
        return df
    for module in (listenbrainz, spotify):
        monkeypatch.setattr(module, 'time_difference_correction', to_utc)
    monkeypatch.setattr(listenbrainz.time, 'sleep', lambda seconds: None)
    monkeypatch.setenv('LISTENBRAINZ_USERNAME', 'someone')


def listen(at, track='Song', duration=200_000, artists=('A',), album_artists=('A',)):
    return {'listened_at': at, 'track_metadata': {
        'artist_name': ', '.join(artists), 'track_name': track, 'release_name': 'Album',
        'additional_info': {'duration_ms': duration, 'artist_names': list(artists), 'release_artist_names': list(album_artists)}}}


@pytest.fixture
def serve(monkeypatch):
    """A fake ListenBrainz holding self.listens; raises when .broken_from pages were served."""
    class Server:
        listens, calls, broken_from = [], 0, None

    def get(url, params, timeout):
        Server.calls += 1
        if Server.broken_from and Server.calls >= Server.broken_from:
            raise requests.exceptions.ConnectionError('offline')
        found = sorted((x for x in Server.listens if x['listened_at'] < params.get('max_ts', 1e12)),
                       key=lambda x: -x['listened_at'])[:params['count']]

        class Response:
            status_code = 200
            raise_for_status = staticmethod(lambda: None)
            json = staticmethod(lambda: {'payload': {'listens': found}})
        return Response
    monkeypatch.setattr(listenbrainz.requests, 'get', get)
    monkeypatch.setattr(listenbrainz, 'PAGE_SIZE', 3)
    return Server


def exported():
    return pd.read_csv(listenbrainz.EXPORT_PATH, sep='|')


def test_all_pages_then_only_new_and_late_plays(serve):
    serve.listens = [listen(START + n * 300, f'S{n}') for n in range(8)]
    assert listenbrainz.download_listenbrainz_data() and len(exported()) == 8
    serve.listens = serve.listens + [listen(START + 100, 'late'), listen(START + 9 * 300, 'new')]
    assert listenbrainz.download_listenbrainz_data()
    assert len(exported()) == 10 and exported().track_name[0] == 'new'


def test_interrupted_fetch_keeps_what_was_there(serve):
    serve.listens = [listen(START)]
    assert listenbrainz.download_listenbrainz_data()
    serve.listens = [listen(START + n * 300, f'S{n}') for n in range(1, 9)]
    serve.broken_from = serve.calls + 2
    assert listenbrainz.download_listenbrainz_data() is False
    assert len(exported()) == 1


def test_listens_get_start_time_and_one_artist(serve):
    serve.listens = [
        listen(START, artists=('Blu', 'Exile'), album_artists=('Blu',)),
        listen(START + 50, 'Skipped', artists=('Nujabes', 'Substantial'), album_artists=('Various Artists',)),
        listen(START + 1000, 'Full')]
    assert listenbrainz.download_listenbrainz_data() and listenbrainz.create_listenbrainz_file()
    df = pd.read_csv(listenbrainz.OUTPUT_PATH, sep='|', parse_dates=['timestamp']).set_index('track_name')
    assert list(df.loc[['Song', 'Skipped'], 'artist_name']) == ['Blu', 'Nujabes']
    starts = {name: int(t.timestamp()) - START for name, t in df.timestamp.items()}
    assert starts == {'Song': -200, 'Skipped': 0, 'Full': 800}
    assert df.loc['Skipped', 'ms_played'] == 50_000


def row(ts, track='Song', ms=200_000):
    return {'ts': ts, 'ms_played': ms, 'master_metadata_track_name': track,
            'master_metadata_album_artist_name': 'A', 'master_metadata_album_album_name': 'B'}


def spotify_folder(workspace, rows):
    folder = workspace / spotify.EXPORT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'Streaming_History_Audio_2013_0.json').write_text(json.dumps(rows))
    return folder


def test_spotify_keeps_real_plays_once_with_their_start_time(workspace):
    spotify_folder(workspace, [
        row('2020-01-01T10:00:00Z'), row('2020-01-01T10:00:00Z', ms=100_000),
        row('2020-01-01T11:00:00Z', 'Skip', 29_999), row('2020-01-01T12:00:00Z', None)])
    assert spotify.create_spotify_file()
    df = pd.read_csv(spotify.OUTPUT_PATH, sep='|')
    assert list(df.timestamp) == ['2020-01-01 09:56:40'] and list(df.ms_played) == [200_000]


def spotify_zip(workspace, rows):
    path = workspace / 'Downloads' / 'my_spotify_data.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('Spotify Extended Streaming History/ReadMeFirst.pdf', 'x')
        archive.writestr('Spotify Extended Streaming History/Streaming_History_Audio_2013-2027_0.json', json.dumps(rows))


def test_spotify_export_replaces_the_old_one_only_when_complete(workspace):
    old = [row(f'2020-01-01T{h:02}:00:00Z') for h in range(20)]
    folder = spotify_folder(workspace, old)
    spotify_zip(workspace, old[10:] + [row('2027-01-01T00:00:00Z')])
    assert scan('spotify')['files'] == ['my_spotify_data.zip'] and scan('spotify')['is_new']
    with pytest.raises(ImportFailed, match='incomplete'):
        import_export('spotify', ['my_spotify_data.zip'])
    assert [p.name for p in folder.iterdir()] == ['Streaming_History_Audio_2013_0.json']
    spotify_zip(workspace, old + [row('2027-01-01T00:00:00Z')])
    import_export('spotify', ['my_spotify_data.zip'])
    assert sorted(p.name for p in folder.iterdir()) == ['ReadMeFirst.pdf', 'Streaming_History_Audio_2013-2027_0.json']


def test_spotify_account_data_is_not_taken_for_the_history(workspace):
    with zipfile.ZipFile(workspace / 'Downloads' / 'my_spotify_data.zip', 'w') as archive:
        archive.writestr('Spotify Account Data/StreamingHistory_music_0.json', '[]')
    assert scan('spotify')['files'] == []


def source_files(workspace, monkeypatch, **plays):
    files = []
    for name, times in plays.items():
        path = workspace / f'{name}.csv'
        pd.DataFrame({'timestamp': times, 'song_key': [f'{name}{n}' for n in range(len(times))]}).to_csv(path, sep='|', index=False)
        files.append((name, str(path)))
    monkeypatch.setattr(music, 'SOURCE_FILES', files)


def test_each_source_only_adds_what_comes_after_the_previous_one(workspace, monkeypatch, capsys):
    source_files(workspace, monkeypatch,
                 Spotify=['2023-01-01 10:00:00', '2023-08-24 10:00:00'],
                 Lastfm=['2023-05-01 10:00:00', '2023-08-24 10:00:05', '2023-08-24 10:05:00', '2026-07-25 10:00:00'],
                 ListenBrainz=['2026-12-27 10:00:00'])
    assert sorted(music.load_source_data().song_key) == ['Lastfm2', 'Lastfm3', 'ListenBrainz0', 'Spotify0', 'Spotify1']
    assert 'between 25 Jul 2026 and 27 Dec 2026' in capsys.readouterr().out


def test_a_newer_spotify_export_makes_lastfm_unnecessary(workspace, monkeypatch):
    source_files(workspace, monkeypatch,
                 Spotify=['2013-01-01 10:00:00', '2026-12-31 10:00:00'], Lastfm=['2026-07-25 10:00:00'],
                 ListenBrainz=['2026-12-27 10:00:00', '2027-01-01 10:00:00'])
    assert sorted(music.load_source_data().song_key) == ['ListenBrainz1', 'Spotify0', 'Spotify1']


def test_completion_uses_the_time_played_when_known():
    df = music.compute_completion(pd.DataFrame({
        'timestamp': pd.to_datetime(['2027-01-01 10:00', '2027-01-01 10:01', '2027-01-01 10:10', '2027-01-01 11:00']),
        'track_duration': [200_000, 200_000, 200_000, 'Unknown'],
        'ms_played': [None, 100_000, 197_000, 60_000]}))
    assert list(df.sort_values('timestamp').completion) == [0.3, 0.5, 1.0, 1.0]
