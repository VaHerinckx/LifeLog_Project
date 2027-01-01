"""
Runs a plan step by step.

As a module (`python -m src.orchestration.runner`), reads the plan as JSON on
stdin and writes events to stdout as lines starting with EVENT_PREFIX, mixed
with the processors' normal output. Used by the control panel, which runs every
job in its own process.
"""
import json
import os
import sys
import time
import traceback

from src.orchestration import state
from src.orchestration.importer import ImportFailed, import_export
from src.orchestration.registry import DRIVE_CHECK, MAINTENANCE, SOURCES, TOPICS, resolve
from src.utils.interaction import NeedsInput, PromptBlocked

EVENT_PREFIX = '@@LIFELOG '

OK, FAILED, SKIPPED, NEEDS_INPUT = 'ok', 'failed', 'skipped', 'needs_input'


class StepFailed(Exception):
    pass


def _require(result, message):
    # create_asin_bookid_mapping returns its results instead of True
    if not result:
        raise StepFailed(message)


def _run_step(step, dry_run):
    kind, target = step['kind'], step['target']
    see_log = 'see the log for the reason'

    if kind == 'drive':
        if not dry_run:
            _require(resolve(DRIVE_CHECK)(), 'Cannot connect to Google Drive, so nothing will be uploaded')
    elif kind == 'import':
        import_export(target, step['files'])
    elif kind == 'fetch':
        _require(resolve(SOURCES[target]['fetch'])(), f'Fetching new data failed, {see_log}')
        state.update('sources', target, imported_at=state.now())
    elif kind == 'process':
        source = SOURCES[target]
        functions = ([source['match']] if step.get('match') else []) + source['process']
        for function in functions:
            _require(resolve(function)(), f'Processing failed, {see_log}')
        if source.get('fetches_while_processing'):
            state.update('sources', target, imported_at=state.now())
        state.update('sources', target, processed_at=state.now(), needs_reprocessing=None)
        _record_run(source['tracking'], 'active')
    elif kind == 'create':
        _require(resolve(TOPICS[target]['create'])(), f'Rebuilding failed, {see_log}')
        state.update('topics', target, processed_at=state.now())
    elif kind == 'upload':
        if dry_run:
            print(f"Dry run: {TOPICS[target]['name']} not uploaded")
            return
        _require(resolve(TOPICS[target]['upload'])(), f'Upload failed, {see_log}')
        state.update('topics', target, uploaded_at=state.now())
        _record_run(f'topic_{target}', TOPICS[target].get('tracking_type', 'active'))
    elif kind == 'maintenance':
        if not dry_run:
            _require(resolve(MAINTENANCE)(auto_mode=True, quiet=True), f'Updating the dates failed, {see_log}')


def _record_run(name, pipeline_type):
    from src.utils.utils_functions import record_successful_run
    record_successful_run(name, pipeline_type)


def _reason_to_skip(step, results):
    """Why a step cannot run given the earlier results, or None."""
    for needed in step.get('needs', []):
        if results.get(needed, OK) != OK:
            return 'An earlier step did not succeed'
    alternatives = [results[s] for s in step.get('any_of', []) if s in results]
    if alternatives and OK not in alternatives:
        return 'None of the earlier steps it depends on succeeded'
    return None


def summarise(steps, results):
    """
    One outcome per topic, or per source when it feeds no topic of the plan:
    'updated' (new data), 'reprocessed' (existing data), 'uploaded' (upload only),
    'partial', 'needs_input', 'failed' or 'cancelled'.
    """
    by_id = {s['id']: s for s in steps}
    fresh = {s['target'] for s in steps
             if results.get(s['id']) == OK and (s['kind'] in ('import', 'fetch') or (
                 s['kind'] == 'process' and SOURCES[s['target']].get('fetches_while_processing')))}
    planned_topics = [s['target'] for s in steps if s['kind'] in ('create', 'upload')]
    summary, covered = [], set()

    def outcome(own, feeding):
        statuses = [results.get(s['id']) for s in own + feeding]
        if NEEDS_INPUT in statuses:
            return NEEDS_INPUT
        if any(results.get(s['id']) in (FAILED, SKIPPED) for s in own):
            return FAILED
        if None in statuses:
            return 'cancelled'
        if FAILED in statuses or SKIPPED in statuses:
            return 'partial'
        if any(s['target'] in fresh for s in feeding):
            return 'updated'
        return 'reprocessed' if feeding else 'uploaded'

    for key in dict.fromkeys(planned_topics):
        topic = TOPICS[key]
        reads = topic['sources'] + topic.get('also_reads', [])
        feeding = [s for s in steps if s['kind'] in ('import', 'fetch', 'process') and s['target'] in reads]
        covered.update(s['target'] for s in feeding)
        own = [by_id[i] for i in (f'create:{key}', f'upload:{key}') if i in by_id]
        summary.append({'name': topic['name'], 'target': key, 'outcome': outcome(own, feeding)})

    for step in steps:
        if step['kind'] == 'process' and step['target'] not in covered:
            own = [s for s in steps if s['target'] == step['target']]
            summary.append({'name': SOURCES[step['target']]['name'], 'target': step['target'],
                            'outcome': outcome(own, own)})
    return summary


def run_plan(steps, emit=lambda event: None, should_stop=lambda: False, dry_run=False):
    """Run all steps; a failure only stops what depends on it. Returns {step id: status}."""
    results, cancelled = {}, False

    for step in steps:
        if should_stop():
            cancelled = True
            break
        reason = _reason_to_skip(step, results)
        if reason:
            results[step['id']] = SKIPPED
            emit({'type': 'step', 'id': step['id'], 'status': SKIPPED, 'message': reason})
            continue

        emit({'type': 'step', 'id': step['id'], 'status': 'running'})
        started, message = time.time(), None
        try:
            _run_step(step, dry_run)
            status = OK
        except NeedsInput as e:
            status, message = NEEDS_INPUT, str(e)
        except (StepFailed, ImportFailed, PromptBlocked) as e:
            status, message = FAILED, str(e)
        except Exception as e:
            traceback.print_exc()
            status, message = FAILED, f'{type(e).__name__}: {e}'
        results[step['id']] = status
        emit({'type': 'step', 'id': step['id'], 'status': status, 'message': message,
              'seconds': round(time.time() - started, 1)})

    emit({'type': 'done', 'cancelled': cancelled, 'summary': summarise(steps, results)})
    return results


def main():
    from src.utils.interaction import block_prompts
    from src.utils.logger import Verbosity, log

    job = json.load(sys.stdin)
    block_prompts()
    log.set_verbosity(Verbosity.VERBOSE)
    stop_file = job.get('stop_file')

    def emit(event):
        sys.stdout.write(f'\n{EVENT_PREFIX}{json.dumps(event)}\n')
        sys.stdout.flush()

    run_plan(job['steps'], emit, lambda: bool(stop_file and os.path.exists(stop_file)),
             dry_run=os.environ.get('LIFELOG_DRY_RUN') == '1')


if __name__ == '__main__':
    main()
