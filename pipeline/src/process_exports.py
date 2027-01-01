"""
LifeLog pipeline in the terminal. The control panel (src/app/server.py) offers
the same actions in the browser; both use src/orchestration/.

Interactive:
    python src/process_exports.py

Direct:
    python src/process_exports.py --topic reading --source goodreads --action update
    python src/process_exports.py --topic finance --action process
    python src/process_exports.py --topic finance --action upload
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.orchestration import importer, state
from src.orchestration.planner import affected_topics, build_plan
from src.orchestration.registry import API, EMAIL, LOCAL, SOURCES, TOPICS
from src.orchestration.runner import run_plan
from src.utils.logger import Verbosity, log
from src.utils.web_operations import open_web_urls

ACTIONS = ('update', 'process', 'upload')
OUTCOMES = {
    'updated': 'updated with new data',
    'reprocessed': 'rebuilt from existing data, nothing new',
    'uploaded': 'uploaded as it was',
    'partial': 'rebuilt, but one of its sources failed',
    'needs_input': 'needs your input',
    'failed': 'FAILED',
    'cancelled': 'not finished',
}


def ask(question, choices):
    while True:
        answer = input(f'{question} ').strip().lower()
        if answer in choices:
            return answer
        log.prompt(f"Please answer with one of: {', '.join(c for c in choices if c)}")


def guide_source(key):
    """
    Help the user get one export, then look in Downloads once they say it is there.

    Returns:
        list of file names to import, [] to use existing data, None to leave the source out
    """
    source = SOURCES[key]
    log.subheader(source['name'])

    if source['type'] == EMAIL:
        answer = ask(f"Do you already have a new {source['name']} export? (y = yes, n = request it, s = skip, use existing data)", 'yns')
        if answer == 's':
            return []
    else:
        answer = 'n'

    if answer == 'n':
        if 'url' in source:
            open_web_urls([source['url']])
            log.prompt(f"Opened in your browser: {source['url']}")
        for number, text in enumerate(source['instructions'], 1):
            log.prompt(f'  {number}. {text}')
        if 'email' in source:
            email = source['email']
            log.prompt(f"\nTo: {email['to']}\nSubject: {email['subject']}\n\n{email['body']}")
        if source['type'] == EMAIL:
            if ask('Did you request it? (y/n)', 'yn') == 'y':
                state.update('sources', key, requested_at=state.now())
            return None

    while True:
        if ask('Is the file in Downloads? (y = yes, s = skip, use existing data)', 'ys') == 's':
            return []
        found = importer.scan(key)
        if not found['files']:
            log.warning(f"{found['problem'] or 'No export found'}. Looking for {found['looking_for']}.")
            continue
        age = '' if found['is_new'] else ' It is OLDER than your last import.'
        if ask(f"Found {', '.join(found['files'])} ({found['arrived']}).{age} Use it? (y/n)", 'yn') == 'y':
            return found['files']


def plan_update(sources, upload):
    imports, kept = {}, []
    for key in [s for s in SOURCES if s in sources]:
        if SOURCES[key]['type'] in (API, LOCAL):
            kept.append(key)
            continue
        files = guide_source(key)
        if files is not None:
            kept.append(key)
        if files:
            imports[key] = files
    return build_plan(kept, imports=imports, fetch=True, upload=upload)


def regular_sources(topic):
    return [s for s in TOPICS[topic]['sources'] if not SOURCES[s].get('occasional')]


def choose_interactively():
    """Returns (sources, topics, action) or None to quit."""
    log.header('LIFELOG PIPELINE')
    options = []
    for key, topic in TOPICS.items():
        log.prompt(f"\n{topic['name']}")
        for source in topic['sources']:
            options.append((key, source))
            log.prompt(f"  {len(options):2d}. {SOURCES[source]['name']}")
    while True:
        answer = input('\nNumbers to run, separated by commas ("all", or Enter to quit): ').strip().lower()
        if not answer:
            return None
        try:
            numbers = range(1, len(options) + 1) if answer == 'all' else [int(n) for n in answer.split(',')]
            if all(1 <= n <= len(options) for n in numbers):
                break
        except ValueError:
            pass
        log.prompt(f'Enter numbers from 1 to {len(options)}')
    chosen = [options[n - 1] for n in numbers]
    if answer == 'all':
        chosen = [(t, s) for t, s in chosen if s in regular_sources(t)]
    letter = ask('(u)pdate with new data, (p)rocess existing data, or up(l)oad only?', 'upl')
    return ({s for _, s in chosen}, {t for t, _ in chosen}, {'u': 'update', 'p': 'process', 'l': 'upload'}[letter])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--topic', choices=TOPICS, action='append', default=[])
    parser.add_argument('--source', choices=SOURCES, action='append', default=[],
                        help='only this source (default: all regular sources of the topic)')
    parser.add_argument('--action', choices=ACTIONS)
    parser.add_argument('--no-upload', action='store_true', help='with update: do not upload to Google Drive')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--quiet', action='store_true', help='milestones, errors and warnings only')
    group.add_argument('--normal', action='store_true', help='summary per source (default)')
    group.add_argument('--verbose', action='store_true', help='all progress steps')
    group.add_argument('--debug', action='store_true', help='everything, including data samples')
    args = parser.parse_args()
    if (args.topic or args.source) and not args.action:
        parser.error('--topic and --source need an --action')
    if args.action and not (args.topic or args.source):
        parser.error('--action needs a --topic or --source')
    if args.action == 'upload' and not args.topic:
        parser.error('--action upload needs a --topic')
    for source in args.source:
        if args.topic and not any(source in TOPICS[t]['sources'] for t in args.topic):
            parser.error(f'{source} does not belong to the chosen topic')
    return args


def main():
    args = parse_args()
    log.set_verbosity(Verbosity.QUIET if args.quiet else Verbosity.VERBOSE if args.verbose
                      else Verbosity.DEBUG if args.debug else Verbosity.NORMAL)

    if args.action:
        sources = set(args.source) or {s for t in args.topic for s in regular_sources(t)}
        topics, action = set(args.topic) or set(affected_topics(sources)), args.action
    else:
        choice = choose_interactively()
        if not choice:
            return 0
        sources, topics, action = choice

    if action == 'update':
        steps = plan_update(sources, upload=not args.no_upload)
    elif action == 'process':
        steps = build_plan(sources, topics=topics, upload=False)
    else:
        steps = build_plan(topics=topics)
    if not any(s['kind'] not in ('drive', 'maintenance') for s in steps):
        log.prompt('Nothing to run for now.')
        return 0

    step_names = {s['id']: s['name'] for s in steps}
    report = {}

    def show(event):
        if event['type'] == 'done':
            report.update(event)
        elif event['status'] == 'running':
            log.subheader(step_names[event['id']])
        elif event['status'] == 'ok':
            log.milestone(f"Done ({event['seconds']}s)")
        elif event['status'] == 'skipped':
            log.warning(f"{step_names[event['id']]}: skipped. {event['message']}.")
        else:
            log.error(event['message'])

    results = run_plan(steps, show, dry_run=os.environ.get('LIFELOG_DRY_RUN') == '1')
    log.header('RESULT')
    for line in report['summary']:
        log.summary(f"{line['name']}: {OUTCOMES[line['outcome']]}")
    return 0 if all(status == 'ok' for status in results.values()) else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log.blank()
        log.warning('Stopped. The step that was running may be incomplete until you run it again.')
        sys.exit(130)
