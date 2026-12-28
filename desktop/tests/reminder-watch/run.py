"""Run synthetic reminder workloads in an isolated macOS Tauri application."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import socket
import socketserver
import subprocess
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
DESKTOP = HERE.parents[1]
OWNER = 'dojo-reminders'
WATCH = 'owner_reminder_watch_snapshot'
POLL = 'owner_reminder_snapshot'


def build(root, script=HERE / "rehearse.js"):
    """Compile a disposable copy with one observation-only command."""
    native = root / 'src-tauri'
    src = DESKTOP / 'src-tauri'
    shutil.copytree(src, native, ignore=shutil.ignore_patterns('target', 'gen', 'binaries'))
    for name in ('Cargo.toml', 'Cargo.lock'):
        file = native / name
        file.write_text(file.read_text().replace('name = "alphonse-desktop"',
                                                 'name = "reminder-dojo"'))
    main = native / 'src/main.rs'
    registration = '.invoke_handler(tauri::generate_handler!['
    assert registration in main.read_text()
    setup = '.setup(move |app| {'
    load = '.on_page_load(|view, page| {'
    main.write_text(main.read_text()
                    .replace(setup, setup + ' app.set_activation_policy(tauri::ActivationPolicy::Accessory);')
                    .replace(load, load + ' eprintln!("page {:?}", page.event());')
                    .replace(registration, registration + '\n            dojo_capture,')
                    + '\n' + (HERE / 'capture.rs').read_text())
    subprocess.run(['clang', '-fobjc-arc', '-fmodules-cache-path=' + str(root / 'modules'),
                    '-c', str(HERE / 'capture.m'), '-o', str(root / 'capture.o')], check=True)
    build_script = native / 'build.rs'
    build_script.write_text(build_script.read_text().replace('tauri_build::build()',
        f'println!("cargo:rustc-link-arg={root}/capture.o");\n    tauri_build::build()'))
    config_file = native / 'tauri.conf.json'
    config = json.loads(config_file.read_text())
    config['identifier'] = 'local.alphonse.dojo.' + root.name
    config['productName'] = 'Reminder Dojo'
    config['app']['windows'][0].update(title='Alphonse · Disposable Dojo', incognito=True, focus=False)
    del config['bundle']['externalBin']
    del config['build']['devUrl']
    config_file.write_text(json.dumps(config))
    caps = native / 'capabilities/default.json'
    if caps.exists():
        rules = json.loads(caps.read_text())
        rules['permissions'] = [p for p in rules['permissions'] if isinstance(p, str)]
        caps.write_text(json.dumps(rules))
    shutil.copytree(DESKTOP / 'src', root / 'src')
    shutil.copytree(DESKTOP / 'public', root / 'public')
    for name in ('index.html', 'vite.config.ts', 'package.json', 'tsconfig.json'):
        shutil.copy(DESKTOP / name, root)
    (root / 'node_modules').symlink_to(DESKTOP / 'node_modules')
    with (root / 'src/main.tsx').open('a') as file:
        file.write('\nimport "./rehearse.js";\n')
    shutil.copy(script, root / 'src/rehearse.js')
    subprocess.run(['node_modules/.bin/vite', 'build'], cwd=root, check=True)
    target = src / 'target'
    subprocess.run(['cargo', 'build', '--offline', '--locked'], cwd=native, check=True,
                   env={**os.environ, 'CARGO_TARGET_DIR': str(target), 'CARGO_INCREMENTAL': '0'})
    exe = root / 'reminder-dojo'
    shutil.copy(target / 'debug/reminder-dojo', exe)
    return exe


def now():
    return time.monotonic_ns() // 1_000_000


def process_sample(pid):
    raw = subprocess.check_output(['ps', '-p', str(pid), '-o', 'time=,rss='], text=True)
    cpu, rss = raw.strip().split()
    minutes, seconds = cpu.split(':')
    return {'cpu_seconds': round(int(minutes) * 60 + float(seconds), 2), 'rss_KiB': int(rss)}


class Scenario:
    def __init__(self, mode, output):
        self.mode, self.output = mode, output
        self.compact = output.name == 'compact'
        self.pending = None
        self.measurements = {}
        self.cues = 0
        self.cue = None
        self.offered = None
        self.done, self.lock = threading.Event(), threading.RLock()
        self.records = []
        self.calls = collections.Counter()
        self.volume = collections.Counter()
        self.version, self.generation = 1, 1
        self.peers = set()
        self.started = now()
        self.first = True
        self.denied = False
        self.old = mode == 'poll'
        origin = datetime.datetime.now(datetime.timezone.utc)
        self.dates = [(origin + datetime.timedelta(minutes=m)).isoformat() for m in (0, 30, 40)]

    def measure(self, label):
        stem = self.output / 'loaded.pid'
        if stem.exists():
            pid = int(stem.read_text())
            self.measurements[label] = dict(host=process_sample(self.process.pid),
                                            renderer=process_sample(pid), renderer_pid=pid)
        else:
            self.measurements[label] = dict(host=process_sample(self.process.pid))
        self.measurements[label].update(calls=dict(self.calls), bytes=dict(self.volume), ms=now() - self.started)

    @property
    def epoch(self):
        return f'{self.generation:032x}'

    def send(self, conn, kind):
        data = {'kind': kind}
        if kind != 'denied':
            data.update(generation=self.epoch, revision=self.version)
        frame = (json.dumps(data) + '\n').encode()
        conn.sendall(frame)
        self.volume['watch'] += len(frame)
        self.calls['notice.' + kind] += 1

    def watch(self, conn, request):
        assert request['method'] == 'watch_reminders' and request['params'] == {'user': OWNER}
        with self.lock:
            self.send(conn, 'denied' if self.denied else 'ready')
            if self.denied:
                return
            self.peers.add(conn)
        try:
            while not select.select([conn], [], [], 3)[0]:
                with self.lock:
                    if conn not in self.peers or self.done.is_set():
                        return
                    self.send(conn, 'heartbeat')
        finally:
            with self.lock:
                self.peers.discard(conn)

    def interrupt(self, op):
        self.old = op == 'rollback'
        self.denied = op == 'deny'
        self.generation += 1
        for conn in self.peers:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.peers.clear()

    def step(self, params):
        op = params['op']
        if op == 'cue':
            self.cue = dict(id=str(self.cues + 1) * 32, message='Collect parcel', due_at=self.dates[0],
                            acknowledgement_token='dojo')
        status = dict(ms=now() - self.started, cancellations=self.calls['experimental_owner_cancel_schedule'],
                      cues=self.cues, acks=self.calls['owner_reminder_ack'],
                      oldReads=self.calls[POLL], watchReads=self.calls[WATCH],
                      peers=len(self.peers), denied=bool(self.calls['notice.denied']),
                      generation=self.generation, revision=self.version)
        self.records.append(dict(**status, **params))
        if op == 'boot':
            return dict(mode=self.mode, compact=self.compact)
        if op in ('baseline', 'idle'):
            self.measure(op)
        if op == 'restart':
            self.interrupt(op)
        if op in ('burst', 'interrupt'):
            self.pending = 'burst' if op == 'burst' else self.mode
        if op in ('cancel', 'silent', 'burst', 'interrupt', 'race'):
            self.version += 1
            if op != 'silent':
                for conn in self.peers:
                    self.send(conn, 'changed')
        if op in ('fail', 'done'):
            self.done.set()
        return status

    def during_snapshot(self, result):
        """Deliberately race a stale response against notices or a reconnect."""
        if self.mode == 'race' and self.first:
            self.first = False
            self.step({'op': 'race'})
            return 0.35
        op, self.pending = self.pending, None
        if op == 'burst':
            for _ in range(4):
                self.version += 1
                for conn in self.peers:
                    self.send(conn, 'changed')
                    self.send(conn, 'changed')
            return 0.35
        if op == 'local':
            return 0.9
        if op == 'retry':
            return -1
        if op == 'expiry':
            deadline = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=1)
            result['expires_at'] = deadline.isoformat()
            self.denied = True
        elif op:
            self.interrupt(op)
            return 1
        return 0

    def delayed_notice(self):
        with self.lock:
            for conn in self.peers:
                self.send(conn, 'changed')

    def respond(self, method, params):
        if method == 'dojo_observation':
            return self.step(params)
        if method == 'ping':
            result = {'service': 'alphonse-v2-daemon', 'status': 'ready'}
            if not self.old and params.get('watch') == 'reminders':
                result['reminder_watch'] = 1
            return result
        if method == 'current_user':
            return {'onboarded': True, 'workspace_configured': True,
                    'user': {'user_id': OWNER, 'display_name': 'Jo Rivera', 'role': 'admin', 'is_active': True}}
        if method == 'desktop_poll':
            return dict(daemon_id='dojo-reminders', next_sequence=0, next_ui_sequence=0,
                        deliveries=[], questions=[], events=[], ui_events=[],
                        status=dict(queue=dict(ready=0, processing=0), activity=dict(state='idle'), active_work={}))
        if method == 'desktop_widget_context':
            return dict(daemon_id=OWNER, widget_context=None)
        if method == 'desktop_conversation_history':
            return {'messages': [], 'private_cards_checked': True}
        if method == 'experimental_owner_status':
            return {'owner_only': True, 'processing_ready': True, 'paused_legacy_requests': 0}
        if method == 'timezone_settings':
            return {'timezone': 'UTC'}
        if method == 'experimental_owner_cancel_schedule':
            task = params['scheduled_task_id']
            assert task == 'scheduled_task_0123456789abcdef' and self.version == 1
            self.version += 1
            if self.mode == 'receipt':
                self.interrupt('restore')
            else:
                self.pending = 'local'
                threading.Timer(0.8, self.delayed_notice).start()
            return dict(scheduled_task_id=task, status='cancelled', execution_may_have_started=False)
        if method == 'owner_reminder_take':
            reminder, self.cue = self.cue, None
            if reminder:
                self.cues += 1
                self.offered = reminder
            return dict(reminder=reminder)
        if method == 'owner_reminder_list':
            return dict(reminders=[dict(self.offered, state='offered')] if self.offered else [])
        if method == 'owner_reminder_ack':
            assert params['id'] == self.offered['id'] and params['token'] == 'dojo'
            self.offered = None
            return dict(status='client_acknowledged')
        if method in (POLL, WATCH):
            assert params['user'] == OWNER
            items = [dict(id='a' * 32, channel='desktop', message='Water the seedlings', due_at=self.dates[1],
                          origin_at=self.dates[0], state='pending')]
            if self.version == 1 or (self.generation > 1 and self.mode != 'wake'):
                items.append(dict(id='scheduled_task_0123456789abcdef', channel='telegram', state='pending',
                                  message='Check the oven' if self.generation == 1 else 'Restored plan',
                                  origin_at=self.dates[0], due_at=self.dates[2], delegated=False))
            elif self.version > 2:
                items.append(dict(id='b' * 32, channel='desktop', state='pending',
                                  message='Put out bread' if self.version == 3 else 'Wash dishes',
                                  due_at=self.dates[2], origin_at=self.dates[0]))
            result = dict(owner_id=OWNER, items=items)
            if method == WATCH:
                assert params['generation'] == self.epoch
                result.update(revision=self.version, generation=self.epoch)
            return result
        return {
            'owner_scheduled_results_list': {'results': []}, 'owner_timer_list': {'sessions': [], 'cues': []},
            'experimental_owner_questions': {'questions': []}, 'manageable_projects': {'projects': []},
        }.get(method, {'items': []})


class ViewPeer(Scenario):
    """An authorized empty Desktop feed, also used for scripted changes in the other rehearsals."""
    def __init__(self, mode, output):
        super().__init__(mode, output)
        self.view, self.case = mode.split('-')
        self.old = self.case == 'poll'
        self.scopes = {}
        self.read_count = 0
        self.generation = 0

    def validate(self, params):
        assert params['view'] == self.view and params['user'] == OWNER
        scope = params['scope']
        if self.view == 'conversation':
            assert scope == {'local_date': datetime.date.fromisoformat(scope['local_date']).isoformat()}
        else:
            assert scope == {}

    def payload(self, scope):
        if self.view == 'session':
            return dict(daemon_id=OWNER, active_owner_waiting_message_id=None, active_owner_readback_message_id=None,
                        delivery_revision=0, mascot=dict(task_id='', ready=False, appearance=None))
        if self.view == 'activity':
            return dict(daemon_id=OWNER, events=[], ui_events=[], next_sequence=0, next_ui_sequence=0,
                        status=dict(queue=dict(ready=0, processing=0), activity=dict(state='idle'), active_work={}))
        if self.view == 'conversation':
            return dict(messages=[], private_cards_checked=True)
        if self.view == 'questions':
            return dict(questions=[])
        assert self.view == 'owner_work'
        return dict(drafts=[], followups=[], steering=[])

    def send(self, conn, kind):
        # Each subscription owns a generation. Old peers may still be closing.
        data = {'kind': kind}
        if kind != 'denied':
            data.update(generation=self.scopes[conn][0], revision=self.version)
        frame = (json.dumps(data) + '\n').encode()
        conn.sendall(frame)
        self.volume['view_frames'] += len(frame)
        self.calls['notice.' + kind] += 1

    def watch(self, conn, request):
        assert request['method'] == 'watch_view' and request['version'] == 1
        self.validate(request['params'])
        scope = request['params']['scope']
        with self.lock:
            self.generation += 1
            if self.denied:
                self.send(conn, 'denied')
                return
            self.scopes[conn] = self.epoch, scope
            self.peers.add(conn)
            self.send(conn, 'ready')
            self.step(dict(op='registered', scope=scope))
        try:
            while not select.select([conn], [], [], 3)[0]:
                with self.lock:
                    if conn not in self.peers or self.done.is_set():
                        return
                    self.send(conn, 'heartbeat')
        finally:
            with self.lock:
                self.peers.discard(conn)
                del self.scopes[conn]

    def respond(self, method, params):
        if method == 'ping':
            ready = {'service': 'alphonse-v2-daemon', 'status': 'ready'}
            if params.get('watch') == self.view and not self.old:
                ready['view_watch'] = 1
            return ready
        if method == 'desktop_view_snapshot':
            self.validate(params)
            assert (params['generation'], params['scope']) in self.scopes.values()
            self.read_count += 1
            return dict(**params, revision=self.version, data=self.payload(params['scope']))
        return super().respond(method, params)


class Server(socketserver.ThreadingUnixStreamServer):
    # The complete Desktop opens several independent workers at launch.
    request_queue_size = 64
    daemon_threads = True


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        scenario = self.server.scenario
        try:
            raw = self.rfile.readline(65536)
            msg = json.loads(raw)
            method, params = msg['method'], msg['params']
            # Give the general session and its independent views their own sockets,
            # without consuming faults intended for a reminder or workspace read.
            if method in ('ping', 'watch_view', 'desktop_view_snapshot'):
                view = params.get('watch' if method == 'ping' else 'view')
                scenario = scenario.background.get(view, scenario)
            with scenario.lock:
                scenario.calls[method] += 1
                scenario.volume[method] += len(raw)
            if method in ('watch_reminders', 'watch_view'):
                return scenario.watch(self.connection, msg)
            with scenario.lock:
                result = scenario.respond(method, params)
                if method == 'desktop_ack_delivery' and result is None:
                    return  # Drop the socket without confirming this delivery.
                delay = scenario.during_snapshot(result) if method in (WATCH, 'desktop_view_snapshot') else 0
                if method == 'experimental_owner_cancel_schedule' and scenario.mode == 'receipt':
                    delay = 1.2
                if delay < 0:
                    return
                reply = json.dumps(dict(ok=True, result=result)).encode()
                scenario.volume[method] += len(reply)
            time.sleep(delay)
            self.wfile.write(reply)
            if method in (WATCH, POLL, 'experimental_owner_cancel_schedule', 'desktop_view_snapshot',
                          'household_overview', 'work_dashboard'):
                with scenario.lock:
                    scenario.step(dict(op='reply', method=method, delayed=delay,
                                       sourceRevision=result.get('revision'),
                                       sourceGeneration=result.get('generation')))
        except (BrokenPipeError, ConnectionResetError):
            pass


def run(exe, mode, out, scenario_type=Scenario):
    scenario = scenario_type(mode, out)
    scenario.background = {}
    if not scenario.old and not hasattr(scenario, 'feeds'):
        for view in ('session', 'conversation', 'activity', 'questions', 'owner_work'):
            peer = ViewPeer(view + '-watch', out)
            peer.lock, peer.done = scenario.lock, scenario.done
            peer.calls, peer.volume = scenario.calls, scenario.volume
            scenario.background[view] = peer
    home = exe.parent / (mode + out.name)
    home.mkdir()
    path = str(home / 'dojo.sock')
    with Server(path, Handler) as ipc, Server(path + '.watch', Handler) as watch:
        for server in (ipc, watch):
            server.scenario = scenario
            threading.Thread(target=server.serve_forever, daemon=True).start()
        env = dict(PATH='/usr/bin:/bin', HOME=str(home), DOJO_OUT=str(out),
                 ALPHONSE_V2_SOCKET_PATH=path, ALPHONSE_V2_DB_PATH=str(home / 'dojo.sqlite'))
        with (out / 'host.log').open('wb') as log:
            process = subprocess.Popen([str(exe)], env=env, cwd=home, stdout=log, stderr=log)
            scenario.process = process
            try:
                deadline = time.monotonic() + 60
                while process.poll() is None and not scenario.done.wait(0.1) and time.monotonic() < deadline:
                    pass
                time.sleep(0.2)
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=5)
                ipc.shutdown()
                watch.shutdown()
    pages = (out / 'host.log').read_text().splitlines()
    pids = sorted({int(path.read_text()) for path in out.glob('*.pid')})
    verdicts = [r for r in scenario.records if r['op'] in ('done', 'fail')]
    ok = (len(verdicts) == 1 and verdicts[0]['op'] == 'done' and pages.count('page Started') == 1
          and pages.count('page Finished') == 1 and len(pids) <= 1 and any(out.glob('*.png')))
    reads = {name: peer.read_count for name, peer in scenario.background.items()}
    if reads:
        ok = ok and all(reads.values()) and not scenario.calls['desktop_poll']
    report = dict(mode=mode, measurements=scenario.measurements, records=scenario.records, sessionReads=reads,
                  calls=scenario.calls, bytes=scenario.volume, renderer_pids=pids, passed=ok)
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(mode, out.name, 'PASS' if ok else verdicts or scenario.calls, flush=True)
    return ok


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    modes = ['poll', 'watch', 'local', 'receipt', 'privacy', 'race',
             'wake', 'retry', 'restore', 'rollback', 'deny', 'expiry']
    parser.add_argument('--cases', nargs='+', choices=modes, default=modes)
    parser.add_argument('--sizes', nargs='+', choices=['desktop', 'compact'], default=['desktop', 'compact'])
    parser.add_argument('--parallel-sizes', action='store_true')
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dw-', dir='/private/tmp') as tmp:
        files = ['src/App.tsx', 'src/clientView.ts', 'src/desktopSession.ts', 'src/reminderWatch.ts', 'src/ReminderWidget.tsx',
                 'src-tauri/src/main.rs', 'src-tauri/src/reminder_watch.rs']
        hashes = {f: hashlib.sha256((DESKTOP / f).read_bytes()).hexdigest() for f in files}
        (output / 'candidate.json').write_text(json.dumps(hashes, indent=2) + '\n')
        exe = build(Path(tmp))
        ok = True
        with ThreadPoolExecutor(max_workers=2 if args.parallel_sizes else 1) as pool:
            for mode in args.cases:
                futures = []
                for size in args.sizes:
                    out = output / mode / size
                    out.mkdir(parents=True)
                    futures.append(pool.submit(run, exe, mode, out))
                for future in futures:
                    ok = future.result() and ok
        raise SystemExit(0 if ok else 1)
