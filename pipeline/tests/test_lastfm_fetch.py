import pytest
import requests

from src.sources_processing.lastfm import lastfm_processing


def page(number, total):
    track = {'artist': {'#text': 'A'}, 'album': {'#text': 'B'}, 'name': f'Track {number}',
             'date': {'uts': str(1767225600 - number)}}
    return {'recenttracks': {'track': [track], '@attr': {'totalPages': str(total), 'total': str(total)}}}


@pytest.fixture
def processor(workspace, monkeypatch):
    monkeypatch.setattr(lastfm_processing.time, 'sleep', lambda seconds: None)
    result = lastfm_processing.LastFmAPIProcessor()
    result.api_key = 'secret-key'
    return result


def serve(monkeypatch, answer):
    class Response:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data
    monkeypatch.setattr(lastfm_processing.requests, 'get', lambda url, params, **kw: Response(answer(params['page'])))


def export(workspace):
    path = workspace / 'files/exports/lastfm_exports/lastfm_export.csv'
    return path.read_text() if path.exists() else None


def test_all_pages_are_saved(processor, workspace, monkeypatch):
    serve(monkeypatch, lambda number: page(number, 3))
    assert processor.fetch_tracks_since_timestamp()
    assert [f'Track {n}' in export(workspace) for n in (1, 2, 3)] == [True] * 3


def test_interrupted_fetch_saves_nothing(processor, workspace, monkeypatch, capsys):
    def answer(number):
        if number == 2:
            raise requests.exceptions.ConnectionError('url?api_key=secret-key')
        return page(number, 3)
    serve(monkeypatch, answer)
    assert processor.fetch_tracks_since_timestamp() is False
    assert export(workspace) is None
    assert 'secret-key' not in capsys.readouterr().out


def test_api_error_is_a_failure(processor, monkeypatch):
    serve(monkeypatch, lambda number: {'error': 10, 'message': 'Invalid key'})
    assert processor.fetch_tracks_since_timestamp() is False


def test_paid_api_is_explained_without_retrying(processor, workspace, monkeypatch, capsys):
    asked = []
    serve(monkeypatch, lambda number: asked.append(number) or {'error': 33, 'message': 'Pro Required'})
    assert processor.fetch_tracks_since_timestamp() is False
    assert asked == [1] and 'Pro subscription' in capsys.readouterr().out and export(workspace) is None


def test_busy_api_is_tried_again(processor, workspace, monkeypatch):
    answers = [{'error': 29, 'message': 'Rate limit exceeded'}, page(1, 1)]
    serve(monkeypatch, lambda number: answers.pop(0))
    assert processor.fetch_tracks_since_timestamp()
    assert 'Track 1' in export(workspace)
