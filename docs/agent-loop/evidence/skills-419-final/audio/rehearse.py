"""macOS Dojo. Run from the repository with PYTHONPATH=. No audible cue unless --chime."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
from tempfile import TemporaryDirectory
import threading
import wave

from alphonse.agent_v2.evaluation.owner_timer_fixture import fixture


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DESKTOP = ROOT / 'desktop'
BIN = DESKTOP / 'node_modules/.bin'
NATIVE = DESKTOP / 'src-tauri'


def build(work):
    """Use an isolated app identifier and a hidden window. No release signing keys or sidecar."""
    src = work / 'src-tauri'
    src.mkdir(exist_ok=True)
    for path in ['Cargo.toml', 'Cargo.lock', 'build.rs', 'Info.plist']:
        shutil.copyfile(NATIVE / path, src / path)
    for path in ['src', 'capabilities', 'icons']:
        shutil.copytree(NATIVE / path, src / path, dirs_exist_ok=True)
    config = json.loads((NATIVE / 'tauri.conf.json').read_text())
    config.update(identifier='local.alphonse.dojo.timers419', productName='Timers419Dojo',
                  build={'frontendDist': '../probe'})
    config['app']['windows'][0].update(visible=False, focus=False, title='Timer Dojo')
    config['bundle'].pop('externalBin')
    (src / 'tauri.conf.json').write_text(json.dumps(config))
    probe = work / 'probe'
    probe.mkdir(exist_ok=True)
    (probe / 'index.html').write_text(
        '<!doctype html><html lang="en"><head><link rel="stylesheet" href="probe.css"></head>'
        '<body><div id="root"></div><script src="probe.js"></script></body></html>')
    subprocess.run([BIN / 'esbuild', HERE / 'probe.tsx', '--bundle', '--jsx=automatic', '--minify',
                    '--alias:@tauri-apps/api/core=' + str(HERE / 'observe.ts'),
                    '--outfile=' + str(probe / 'probe.js')], check=True, cwd=ROOT,
                   env={**os.environ, 'NODE_PATH': os.pathsep.join(map(str, [ROOT, DESKTOP / 'node_modules']))})
    subprocess.run([BIN / 'tauri', 'build', '--ci', '--bundles', 'app', '--no-sign', '--', '--locked'],
                   cwd=work, env={**os.environ, 'CARGO_NET_OFFLINE': 'true'}, check=True)
    return src / 'target/release/bundle/macos/Timers419Dojo.app/Contents/MacOS/alphonse-desktop'


def run(app, work, chime):
    invalid = work / 'invalid.wav'
    invalid.write_bytes(b'not a valid sound')
    silent = work / 'silent.wav'
    with wave.open(str(silent), 'wb') as stream:
        stream.setparams((1, 2, 8000, 0, 'NONE', 'uncompressed'))
        stream.writeframes(bytes(1600))
    controls = {'chime': chime, 'silent': str(silent), 'invalid': str(invalid)}
    reports = []
    finished = threading.Event()
    errors = []

    class Bridge(socketserver.StreamRequestHandler):
        def handle(self):
            req = json.loads(self.rfile.readline())
            method, params = req['method'], req['params']
            if method == 'dojo_options':
                result = {**controls, 'chime': controls.pop('chime', False)}
            elif method == 'dojo_report':
                reports.append(params)
                result = {}
            elif method == 'dojo_finish':
                if params.get('error'):
                    errors.append(params['error'])
                result = {}
            elif method in ('owner_timer_start', 'owner_timer_list', 'owner_timer_get'):
                result = client.request(method, **params)
            else:
                raise ValueError('unexpected fixture method')
            try:
                self.wfile.write(json.dumps({'ok': True, 'result': result}).encode())
            except BrokenPipeError:
                # The unmounted component can still have one idle listener
                # in flight while the temporary app exits.
                if method != 'owner_timer_list' or not finished.is_set():
                    raise
            if method == 'dojo_finish':
                finished.set()

    sock = str(work / 'bridge.sock')
    with fixture() as (client, _), socketserver.ThreadingUnixStreamServer(sock, Bridge) as bridge:
        listener = threading.Thread(target=bridge.serve_forever, daemon=True)
        listener.start()
        env = {k: os.environ[k] for k in ('PATH', 'LANG', 'TMPDIR') if k in os.environ}
        env.update(HOME=str(work), ALPHONSE_V2_SOCKET_PATH=sock)
        try:
            with subprocess.Popen([app], env=env, cwd=work) as process:
                try:
                    if not finished.wait(50):
                        errors.append('Native probe timed out')
                finally:
                    process.terminate()
        finally:
            bridge.shutdown()
            listener.join()
    for row in reports:
        cues = row['playbacks']
        expected = 0 if row['title'] == 'muted' else 1
        fails = row['title'] == 'invalid'
        if not (row.get('visual') and row['state'] == 'elapsed' and row['issued'] == 1
                and row['missed'] == 0 and len(cues) == expected and row['failure'] == fails
                and all(cue.get('end') and bool(cue.get('error')) == fails for cue in cues)):
            errors.append('Unexpected outcome for ' + row['title'])
    if len(reports) != 3 + int(chime):
        errors.append('Missing cases')
    files = [NATIVE / 'src/main.rs', DESKTOP / 'src/OwnerTimers.tsx', DESKTOP / 'src/api.ts',
             HERE / 'probe.tsx', HERE / 'observe.ts', HERE / 'rehearse.py',
             ROOT / 'alphonse/agent_v2/owner_timers.py', ROOT / 'alphonse/agent_v2/timed_sessions.py']
    print(json.dumps(dict(completed_utc=datetime.now(timezone.utc).isoformat(), reports=reports,
                          errors=errors, source={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                                for p in files}), indent=2))
    return bool(errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--chime', action='store_true', help='Play one macOS default alert')
    args = parser.parse_args()
    with TemporaryDirectory(prefix='timer-dojo-', dir='/tmp') as temp:
        root = Path(temp).resolve()
        raise SystemExit(run(build(root), root, args.chime))
