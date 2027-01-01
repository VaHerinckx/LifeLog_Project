import pytest

from src.orchestration import runner, state
from src.orchestration.planner import build_plan
from src.utils.interaction import NeedsInput, PromptBlocked


@pytest.fixture
def fake(workspace, monkeypatch):
    """Replaces every processor. Set fake[function name] to a result or an exception."""
    behaviour, calls = {}, []

    def resolve(reference):
        name = reference.split(':')[1]

        def function(*args, **kwargs):
            calls.append(name)
            result = behaviour.get(name, True)
            if isinstance(result, BaseException):
                raise result
            return result
        return function

    def fake_import(source, files):
        calls.append(f'import {source}')
        if isinstance(behaviour.get('import'), BaseException):
            raise behaviour['import']

    monkeypatch.setattr(runner, 'resolve', resolve)
    monkeypatch.setattr(runner, 'import_export', fake_import)
    behaviour['calls'] = calls
    return behaviour


def run(*args, **kwargs):
    events = []
    dry_run = kwargs.pop('dry_run', False)
    stop = kwargs.pop('should_stop', lambda: False)
    results = runner.run_plan(build_plan(*args, **kwargs), events.append, stop, dry_run)
    return results, {line['target']: line['outcome'] for line in events[-1]['summary']}


def test_new_data_is_reported_as_updated(fake):
    _, outcome = run(['trakt'], imports={'trakt': ['x.zip']})
    assert outcome == {'shows': 'updated'}
    saved = state.load()
    assert saved['sources']['trakt']['processed_at'] and saved['topics']['shows']['uploaded_at']
    assert {'source_trakt', 'topic_shows'} <= set(state.last_runs())


def test_existing_data_is_not_reported_as_updated(fake):
    assert run(['trakt'])[1] == {'shows': 'reprocessed'}


def test_failed_import_is_never_a_success(fake):
    fake['import'] = runner.ImportFailed('damaged')
    results, outcome = run(['trakt'], imports={'trakt': ['x.zip']})
    assert outcome == {'shows': 'failed'}
    assert results['process:trakt'] == results['upload:shows'] == 'skipped'
    assert 'create_trakt_file' not in fake['calls']


def test_failed_fetch_is_never_a_success(fake):
    fake['download_listenbrainz_data'] = False
    assert run(['listenbrainz'], fetch=True)[1] == {'music': 'failed'}


def test_one_failing_source_does_not_block_the_others(fake):
    fake['create_goodreads_file'] = False
    results, outcome = run(['goodreads', 'kindle', 'moneymgr'])
    assert outcome == {'reading': 'partial', 'finance': 'reprocessed'}
    assert results['upload:reading'] == 'ok'


def test_exception_and_unexpected_question_fail_the_step(fake):
    fake['create_trakt_file'] = RuntimeError('boom')
    assert run(['trakt'])[1] == {'shows': 'failed'}
    fake['create_trakt_file'] = PromptBlocked('question')
    assert run(['trakt'])[1] == {'shows': 'failed'}


def test_unnamed_podcast_blocks_the_upload(fake):
    fake['create_pocket_casts_file'] = NeedsInput('name it')
    results, outcome = run(['pocket_casts'])
    assert outcome == {'podcasts': 'needs_input'}
    assert 'upload_podcasts_results' not in fake['calls']


def test_without_drive_nothing_is_uploaded_but_data_is_processed(fake):
    fake['test_drive_connection'] = False
    results, outcome = run(['moneymgr'])
    assert results['create:finance'] == 'ok' and results['upload:finance'] == 'skipped'
    assert outcome == {'finance': 'failed'}


def test_dry_run_never_reaches_drive(fake):
    run(['moneymgr'], dry_run=True)
    assert not {'test_drive_connection', 'upload_finance_results', 'full_website_maintenance_pipeline'} & set(fake['calls'])


def test_stop_between_steps(fake):
    answers = iter([False, False, True])
    results, outcome = run(['moneymgr'], should_stop=lambda: next(answers))
    assert list(results) == ['drive:check', 'process:moneymgr']
    assert outcome == {'finance': 'cancelled'}


def test_source_without_topic_is_reported(fake):
    assert run(['meteostat'])[1] == {'meteostat': 'updated'}
