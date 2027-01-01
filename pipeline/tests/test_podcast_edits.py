import json

import pandas as pd
import pytest

from src.app import fixit, server
from src.sources_processing.pocket_casts import pocket_casts_processing as module

HOST = {'base_url': 'http://127.0.0.1:8765'}


@pytest.fixture
def client(workspace):
    (workspace / module.WORK_DIR).mkdir(parents=True)
    pd.DataFrame([
        {'podcast_id': 'a1', 'podcast_name': 'Alpha', 'genre': 'News'},
        {'podcast_id': 'a2', 'podcast_name': 'Alpha', 'genre': 'News'},
        {'podcast_id': 'b', 'podcast_name': 'Beta', 'genre': 'Humor'},
    ]).to_excel(module.PODCAST_MAPPING_FILE, index=False)
    pd.DataFrame([
        {'podcast_name': n, 'itunes_name': n, 'artist': 'X', 'artwork_large': f'https://{n}', 'genre': 'From iTunes', 'feed_url': 'f'}
        for n in ('Alpha', 'Beta')
    ]).to_csv(module.ITUNES_CACHE_FILE, sep='|', index=False)
    return server.create_app().test_client()


def save(client, **data):
    return client.post('/api/fix/podcasts', json=data, **HOST)


def processed(monkeypatch):
    """What processing makes of one episode of each podcast."""
    monkeypatch.setattr(module, 'get_podcast_info', lambda name: pytest.fail(f'{name} looked up again'))
    episodes = module.retrieve_name_genre(pd.DataFrame({'podcast': ['a1', 'a2', 'b']}))
    return module.enrich_podcast_data(episodes).set_index('podcast')


def test_podcasts_are_listed_once_with_effective_values(client):
    data = client.get('/api/fix/podcasts?search=alp', **HOST).get_json()
    assert data['podcasts'] == [{'podcast_name': 'Alpha', 'genre': 'From iTunes', 'artwork_url': 'https://Alpha'}]


def test_edits_survive_processing(client, monkeypatch):
    assert save(client, podcast_name='Alpha', name='Gamma', genre='Mine', artwork_url='https://new').status_code == 200
    result = processed(monkeypatch)
    for episode in ('a1', 'a2'):
        row = result.loc[episode]
        assert (row.podcast_name, row.genre, row.artwork_large, row.artist) == ('Gamma', 'Mine', 'https://new', 'X')
    assert result.loc['b'].genre == 'From iTunes'
    assert client.get('/api/status', **HOST).get_json()['sources']['pocket_casts']['needs_reprocessing']


def test_merging_two_podcasts_does_not_duplicate_episodes(client, monkeypatch):
    save(client, podcast_name='Beta', name='Alpha', genre='News')
    result = processed(monkeypatch)
    assert len(result) == 3 and set(result.podcast_name) == {'Alpha'}


def test_artwork_set_by_hand_follows_a_rename(client, monkeypatch):
    save(client, podcast_name='Alpha', name='Alpha', genre='News', artwork_url='https://mine')
    save(client, podcast_name='Alpha', name='Gamma', genre='News')
    assert processed(monkeypatch).loc['a1'].artwork_large == 'https://mine'


def test_invalid_edits_change_nothing(client, workspace):
    assert save(client, podcast_name='Nope', name='x', genre='y').status_code == 400
    assert save(client, podcast_name='Alpha', name='', genre='y').status_code == 400
    assert save(client, podcast_name='Alpha', name='x', genre='y', artwork_url='javascript:x').status_code == 400
    assert not (workspace / fixit.BACKUP_DIR).exists()
