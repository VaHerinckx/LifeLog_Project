"""
Turns "update these sources" into an ordered list of steps.

Only the selected sources are imported and processed; the topics they feed are
then rebuilt, using the already processed files of the sources left out.
"""
from src.orchestration.registry import SOURCES, TOPICS, API

# Processed right after location sources, because timezone correction reads its output
LOCATION_TOPIC = 'location'


def topics_using(source):
    """Topics whose output changes when this source changes."""
    return [key for key, topic in TOPICS.items()
            if source in topic['sources'] or source in topic.get('also_reads', [])]


def affected_topics(sources):
    affected = set()
    for source in sources:
        affected.update(topics_using(source))
    return [key for key in TOPICS if key in affected]


def _check_known(names, known, kind):
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise ValueError(f"Unknown {kind}: {', '.join(unknown)}")


def build_plan(sources=(), topics=None, imports=None, fetch=False, upload=True, rematch_kindle=False):
    """
    Args:
        sources: sources to (re)process
        topics: topics to rebuild; every affected topic when None
        imports: {source: Downloads file name(s) confirmed by the user}
        fetch: call the API of the selected API sources first
        upload: also upload the rebuilt topics to Google Drive.
                With topics and no sources, nothing is rebuilt: upload only.
        rematch_kindle: redo the Kindle/Goodreads book matching and reprocess Kindle

    Returns:
        list of steps: {'id', 'kind', 'target', 'name', 'needs': [step ids], ...}
    """
    imports = dict(imports or {})
    sources = set(sources)
    topics = set(affected_topics(sources) if topics is None else topics)
    _check_known(sources | set(imports), SOURCES, 'source')
    _check_known(topics, TOPICS, 'topic')
    if set(imports) - sources:
        raise ValueError('Cannot import a file for a source that is not selected')

    match_kindle = rematch_kindle or 'kindle' in imports
    if match_kindle:
        sources.add('kindle')

    steps = []

    def add(kind, target, name, needs=(), **extra):
        step = {'id': f'{kind}:{target}', 'kind': kind, 'target': target, 'name': name,
                'needs': [n for n in needs if any(s['id'] == n for s in steps)], **extra}
        steps.append(step)
        return step['id']

    if upload:
        add('drive', 'check', 'Check the Google Drive connection')

    # Bring in all new files first, so that a bad file shows up before the long work
    for key, source in SOURCES.items():
        if key not in sources:
            continue
        if key in imports:
            add('import', key, f"Import the {source['name']} export", files=imports[key])
        elif fetch and source['type'] == API and 'fetch' in source:
            add('fetch', key, f"Fetch new data from {source['name']}")

    def add_topic(key):
        topic = TOPICS[key]
        if sources:
            # 'any_of': still worth rebuilding as long as one of its sources went through
            add('create', key, f"Rebuild {topic['name']}",
                any_of=[f'process:{s}' for s in SOURCES
                        if s in sources and (s in topic['sources'] or s in topic.get('also_reads', []))])
        if upload:
            add('upload', key, f"Upload {topic['name']}", needs=['drive:check', f'create:{key}'])

    location_sources = TOPICS[LOCATION_TOPIC]['sources']
    location_pending = LOCATION_TOPIC in topics

    for key, source in SOURCES.items():
        if location_pending and key not in location_sources:
            add_topic(LOCATION_TOPIC)
            location_pending = False
        if key not in sources:
            continue
        add('process', key, f"Process {source['name']}",
            needs=[f'import:{key}', f'fetch:{key}'],
            match=bool(key == 'kindle' and match_kindle))

    for key in TOPICS:
        if key in topics and key != LOCATION_TOPIC:
            add_topic(key)

    if upload and topics:
        add('maintenance', 'website', 'Update the website refresh dates', needs=['drive:check'],
            any_of=[f'upload:{t}' for t in topics])
    return steps
