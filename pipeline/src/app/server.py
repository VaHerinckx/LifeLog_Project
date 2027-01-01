"""
LifeLog control panel: a page on this Mac to update any source or topic.

Start with run_lifelog.command, or from pipeline/:
    python -m src.app.server
"""
import argparse
import subprocess
import sys
import threading
import urllib.request

from flask import Flask, jsonify, request, send_from_directory

from src.app import fixit, phone, status
from src.app.jobs import JobManager, JobRunning
from src.orchestration import importer, state
from src.orchestration.planner import build_plan
from src.orchestration.registry import SOURCES

PORT = 8765
FIXES = {
    'podcasts': (fixit.podcasts, fixit.save_podcast),
    'places': (fixit.places, fixit.save_place),
    'books': (fixit.books, fixit.save_cover),
}


def open_in_browser(url):
    """Firefox like the rest of the pipeline, or the default browser without it."""
    if subprocess.run(['open', '-a', 'Firefox', url], stderr=subprocess.DEVNULL).returncode != 0:
        subprocess.run(['open', url], check=True)


def open_on_mac(path):
    """Opens a folder in Finder, or a .command file in Terminal."""
    subprocess.run(['open', path], check=True)


def create_app(port=PORT, open_url=open_in_browser, open_path=open_on_mac):
    app = Flask(__name__, static_folder=None)
    jobs = JobManager()
    app.extensions['jobs'] = jobs
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}

    @app.before_request
    def only_this_page():
        """Other websites open in the browser must not be able to reach the control panel."""
        origin = request.headers.get('Origin')
        if request.host not in hosts or (origin and origin not in {f'http://{h}' for h in hosts}):
            return jsonify(error='Not allowed'), 403
        if request.method == 'POST' and not request.is_json:
            return jsonify(error='Not allowed'), 403

    @app.errorhandler(ValueError)
    def bad_request(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(JobRunning)
    def busy(error):
        return jsonify(error=str(error)), 409

    @app.errorhandler(OSError)
    def file_problem(error):
        return jsonify(error=f'Problem with a file: {error}'), 500

    def chosen_source():
        key = request.get_json().get('source')
        if key not in SOURCES:
            raise ValueError('Unknown source')
        return key

    def requested_plan():
        data = request.get_json()
        return build_plan(
            sources=data.get('sources', []), topics=data.get('topics'), imports=data.get('imports'),
            fetch=bool(data.get('fetch')), upload=bool(data.get('upload', True)),
            rematch_kindle=bool(data.get('rematch_kindle')))

    @app.get('/')
    def page():
        return send_from_directory(app.root_path + '/static', 'index.html', max_age=0)

    @app.get('/static/<path:name>')
    def static_file(name):
        return send_from_directory(app.root_path + '/static', name, max_age=0)

    @app.get('/api/status')
    def get_status():
        return jsonify(status.overview())

    @app.post('/api/open')
    def open_export_page():
        url = SOURCES[chosen_source()].get('url')
        if not url:
            raise ValueError('This source has no export page')
        open_url(url)
        return jsonify(ok=True)

    @app.post('/api/requested')
    def export_requested():
        state.update('sources', chosen_source(), requested_at=state.now())
        return jsonify(ok=True)

    @app.post('/api/scan')
    def scan_downloads():
        key = chosen_source()
        if key not in importer.RULES:
            raise ValueError('This source does not use Downloads')
        try:
            return jsonify(importer.scan(key))
        except PermissionError:
            raise ValueError('macOS does not allow access to Downloads. Allow it for Terminal in '
                             'System Settings > Privacy & Security > Files and Folders.')

    @app.post('/api/run')
    def run():
        steps = requested_plan()
        if not steps:
            raise ValueError('Nothing to run')
        return jsonify(id=jobs.start(steps, str(request.get_json().get('title') or 'Run')))

    @app.get('/api/job')
    def job():
        return jsonify(jobs.snapshot(request.args.get('since', 0, type=int)))

    @app.post('/api/job/stop')
    def stop():
        jobs.kill() if request.get_json().get('now') else jobs.stop_after_step()
        return jsonify(ok=True)

    @app.get('/api/phone')
    def phone_status():
        return jsonify(phone.overview())

    @app.post('/api/phone/install')
    def install_phone_app():
        if jobs.running():
            raise JobRunning('Wait for the current run to finish before installing the app')
        open_path(phone.INSTALL_SCRIPT)
        return jsonify(ok=True)

    @app.post('/api/phone/space')
    def show_old_ios_files():
        open_path(phone.OLD_IOS_FILES)
        return jsonify(ok=True)

    @app.get('/api/fix/<kind>')
    def get_fixes(kind):
        if kind not in FIXES:
            raise ValueError('Unknown form')
        return jsonify(FIXES[kind][0](request.args.get('search', '').strip()))

    @app.post('/api/fix/<kind>')
    def save_fix(kind):
        if kind not in FIXES:
            raise ValueError('Unknown form')
        if jobs.running():
            raise JobRunning('Wait for the current run to finish before saving')
        FIXES[kind][1](request.get_json())
        return jsonify(ok=True)

    return app


def already_running(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=2) as response:
            return b'LifeLog control panel' in response.read()
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description='LifeLog control panel')
    parser.add_argument('--port', type=int, default=PORT)
    parser.add_argument('--no-browser', action='store_true', help='do not open the page')
    args = parser.parse_args()
    url = f'http://127.0.0.1:{args.port}/'

    if already_running(args.port):
        print(f'The control panel is already running: {url}')
        if not args.no_browser:
            subprocess.run(['open', url])
        return 0
    if not args.no_browser:
        threading.Timer(1, lambda: subprocess.run(['open', url])).start()
    print(f'LifeLog control panel: {url}\nKeep this window open. Press Ctrl+C to stop.')
    create_app(args.port).run(host='127.0.0.1', port=args.port, threaded=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
