import pytest

from src.orchestration.planner import affected_topics, build_plan
from src.orchestration.registry import SOURCES, TOPICS


def ids(steps):
    return [s['id'] for s in steps]


def test_goodreads_only_never_touches_kindle():
    plan = ids(build_plan(['goodreads'], imports={'goodreads': ['x.csv']}))
    assert plan == ['drive:check', 'import:goodreads', 'process:goodreads',
                    'create:reading', 'upload:reading', 'maintenance:website']


def test_kindle_is_matched_on_new_export_or_on_request():
    def match(**kwargs):
        return {s['id']: s.get('match') for s in build_plan(**kwargs)}.get('process:kindle')
    assert match(sources=['kindle'], imports={'kindle': ['Kindle.zip']}) is True
    assert match(sources=['kindle']) is False
    assert match(sources=['goodreads'], rematch_kindle=True) is True
    assert match(sources=['goodreads']) is None


def test_location_topic_is_built_before_everything_that_reads_it():
    plan = ids(build_plan(list(SOURCES)))
    location = plan.index('create:location')
    assert plan.index('process:google_maps') < location
    assert plan.index('process:manual_location') < location
    for later in ('listenbrainz', 'pocket_casts', 'garmin', 'offscreen', 'meteostat'):
        assert location < plan.index(f'process:{later}')
    assert location < plan.index('create:health')
    assert plan.index('process:goodreads') < plan.index('process:kindle')


def test_imports_come_before_any_processing():
    kinds = [s['kind'] for s in build_plan(['trakt', 'moneymgr'], imports={'trakt': ['a'], 'moneymgr': ['b']})]
    assert kinds.index('process') > max(i for i, k in enumerate(kinds) if k == 'import')


def test_affected_topics():
    assert affected_topics(['garmin']) == ['fitness', 'health']
    assert affected_topics(['nutrilio']) == ['nutrition', 'health']
    assert affected_topics(['google_maps']) == ['health', 'location']
    assert affected_topics(['meteostat']) == []


def test_every_source_is_reachable_and_every_reference_valid():
    for topic in TOPICS.values():
        assert set(topic['sources'] + topic.get('also_reads', [])) <= set(SOURCES)


def test_process_only_and_upload_only():
    assert ids(build_plan(['moneymgr'], topics=['finance'], upload=False)) == ['process:moneymgr', 'create:finance']
    assert ids(build_plan(topics=['finance'])) == ['drive:check', 'upload:finance', 'maintenance:website']


def test_listenbrainz_is_fetched_only_when_updating():
    assert 'fetch:listenbrainz' in ids(build_plan(['listenbrainz'], fetch=True))
    assert 'fetch:listenbrainz' not in ids(build_plan(['listenbrainz']))


def test_maintenance_runs_once():
    assert [s['kind'] for s in build_plan(list(SOURCES))].count('maintenance') == 1


@pytest.mark.parametrize('kwargs', [
    {'sources': ['nope']}, {'sources': ['trakt'], 'topics': ['nope']},
    {'sources': ['trakt'], 'imports': {'moneymgr': ['x']}},
])
def test_invalid_requests_are_refused(kwargs):
    with pytest.raises(ValueError):
        build_plan(**kwargs)
