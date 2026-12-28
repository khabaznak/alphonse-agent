"""S1/S2/S5a. Real owner IPC, synthetic household and no external delivery."""
import json
import os
import socket
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from alphonse.agent_v2 import reminder_watch
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.owner_desktop_reminders import OwnerDesktopReminders
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_snapshot import create
from test_owner_telegram_handoff import ready


@pytest.fixture
def home(ready):
    queue, atomic, _ = ready
    runtime = SimpleNamespace(user_store=V2UserStore(queue.db_path), queue=queue)
    daemon = SimpleNamespace(runtime=runtime, experimental_owner_only=True)
    with tempfile.TemporaryDirectory(dir='/tmp') as folder:
        path = Path(folder) / 'ipc'
        server = V2DaemonServer(daemon, path, experimental_owner_ingress=True)
        server.start()
        try:
            client = V2DaemonClient(path)
            assert client.ping() == {'service': 'alphonse-v2-daemon', 'status': 'ready'}
            assert client.request('ping', watch='reminders') == dict(client.ping(), reminder_watch=1)
            yield SimpleNamespace(client=client, path=str(path) + '.watch', owner=atomic.task.user,
                                  desktop=OwnerDesktopReminders(queue.db_path), queue=queue, server=server)
        finally:
            server.stop()
            assert server.wait_quiescent(3)
            assert not Path(str(path) + '.watch').exists()


@contextmanager
def subscribe(home, user=None):
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(5)
        connection.connect(home.path)
        request = dict(version=1, method='watch_reminders', params={'user': user or home.owner})
        connection.sendall((json.dumps(request) + '\n').encode())
        with connection.makefile('rb') as reader:
            yield reader


def notice(reader, kind):
    line = reader.readline(512)
    frame = json.loads(line)
    assert frame['kind'] == kind
    assert set(frame) == {'kind', 'generation', 'revision'}
    return frame


def read(home, frame):
    return home.client.request('owner_reminder_watch_snapshot', generation=frame['generation'], user=home.owner)


def add(home, message='Pack lunch', due=300):
    now = datetime.now(timezone.utc) - timedelta(seconds=10)
    return home.desktop.create(home.owner, message, (now + timedelta(seconds=due)).isoformat(),
                               uuid4().hex, now=now)['id']


def test_s1_rollback_unrelated_commit_and_idle_then_cancel(home, monkeypatch):
    monkeypatch.setattr(reminder_watch, '_HEARTBEAT', 0.25)
    first, second = add(home), add(home, 'Check oven')
    calls = []
    original = reminder_watch.reminder_snapshot

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(reminder_watch, 'reminder_snapshot', counted)
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        assert len(read(home, start)['items']) == 2
        with home.queue._connect() as conn:
            conn.execute("UPDATE owner_desktop_reminders SET state='cancelled'")
            conn.rollback()
        for _ in range(2):
            assert notice(stream, 'heartbeat')['revision'] == start['revision']
        assert len(calls) == 2  # Registration and initial read only.
        with home.queue._connect() as conn:
            conn.execute("UPDATE v2_users SET display_name='Private marker'")
        assert notice(stream, 'heartbeat')['revision'] == start['revision']
        home.client.request('owner_reminder_cancel', id=second)
        changed = notice(stream, 'changed')
        snapshot = read(home, start)
        assert [row['id'] for row in snapshot['items']] == [first]
        assert start['revision'] + 1 == snapshot['revision'] == changed['revision']


def test_s1_grant_deadline_without_db_write(home, ready):
    due, _, _ = create(ready)
    deadline = due + timedelta(minutes=1)
    started = time.monotonic()
    home.queue._owner_schedule_clock = lambda: deadline + timedelta(seconds=time.monotonic() - started - 0.6)
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        assert read(home, start)['expires_at'] == deadline.isoformat()
        assert 'expires_at' not in home.client.request('owner_reminder_snapshot', user=home.owner)
        assert notice(stream, 'changed')['revision'] > start['revision']
        assert read(home, start)['items'] == []


@pytest.mark.parametrize('mode', ['poll', 'watch', 'closed'])
def test_s1_exactly_one_cue_and_ack(home, mode):
    key = add(home, due=1)
    with subscribe(home) if mode == 'watch' else nullcontext() as stream:
        if stream:
            assert read(home, notice(stream, 'ready'))['items'][0]['state'] == 'pending'
        if mode == 'poll':
            assert home.client.request('owner_reminder_snapshot', user=home.owner)['items'][0]['state'] == 'pending'
        cue = home.client.request('owner_reminder_take')['reminder']
        assert cue['id'] == key
        assert home.client.request('owner_reminder_take')['reminder'] is None
        if stream:
            assert read(home, notice(stream, 'changed'))['items'][0]['state'] == 'offered'
        assert home.client.request('owner_reminder_ack', id=key, token=cue['acknowledgement_token']) == {
            'status': 'client_acknowledged'}
        if stream:
            assert read(home, notice(stream, 'changed'))['items'] == []
    with home.queue._connect() as conn:
        assert tuple(conn.execute('SELECT id,state FROM owner_desktop_reminders').fetchone()) == (key, 'acknowledged')


def test_s2_external_commit_lost_wake_and_lost_notice(home, monkeypatch):
    key = add(home)
    original = reminder_watch._send
    dropped = []

    def lose_one(connection, **frame):
        if frame['kind'] == 'changed' and not dropped:
            dropped.append(frame)
            return
        original(connection, **frame)

    monkeypatch.setattr(reminder_watch, '_send', lose_one)
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        before = time.monotonic()
        home.desktop.cancel(home.owner, key)
        frame = notice(stream, 'heartbeat')
        elapsed = time.monotonic() - before
        assert frame['revision'] == dropped[0]['revision'] > start['revision']
        assert elapsed < 4 and read(home, frame)['items'] == []
        print(f'lost notice recovery {elapsed:.3f}s')
        before = time.monotonic()
        with sqlite3.connect(home.queue.db_path) as raw:
            raw.execute("UPDATE owner_desktop_reminders SET state='pending'")
        assert notice(stream, 'changed')['revision'] > frame['revision']
        elapsed = time.monotonic() - before
        assert elapsed < 4 and read(home, frame)['items'][0]['id'] == key
        print(f'external commit recovery {elapsed:.3f}s')


def test_s2_slow_stream_does_not_block_cancellation_or_reconnect(home, monkeypatch):
    first, second = add(home), add(home)
    stalled, timed_out = threading.Event(), threading.Event()
    original = reminder_watch._send

    def backpressure(connection, **frame):
        if frame['kind'] == 'changed' and not stalled.is_set():
            # Hold the receiver idle and fill the real Unix send queue
            # with duplicate notices. The production send must time out.
            connection.setblocking(False)
            try:
                while True:
                    original(connection, **frame)
            except BlockingIOError:
                connection.settimeout(1)
            stalled.set()
        try:
            original(connection, **frame)
        except TimeoutError:
            timed_out.set()
            raise

    monkeypatch.setattr(reminder_watch, '_send', backpressure)
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        home.desktop.cancel(home.owner, first)
        assert stalled.wait(1)
        before = time.monotonic()
        assert home.client.request('owner_reminder_cancel', id=second) == {'status': 'cancelled'}
        elapsed = time.monotonic() - before
        assert elapsed < 1 and not timed_out.is_set()
        print(f'cancel during backpressure {elapsed:.3f}s')
        assert timed_out.wait(2)
        assert stream.read()  # Discard buffered notices through EOF.
    with subscribe(home) as stream:
        current = notice(stream, 'ready')
        assert current['generation'] != start['generation'] and read(home, current)['items'] == []


def test_s2_restart_and_restore_repeated_revision(home, tmp_path):
    key = add(home)
    backup = tmp_path / 'backup.sqlite'
    with sqlite3.connect(backup) as copy, sqlite3.connect(home.queue.db_path) as conn:
        conn.backup(copy)
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        assert read(home, start)['items'][0]['id'] == key
    home.desktop.cancel(home.owner, key)
    home.server.stop()
    assert home.server.wait_quiescent(3)
    home.server.start()
    assert home.client.request('ping', watch='reminders')['reminder_watch'] == 1
    with subscribe(home) as stream:
        cancelled = notice(stream, 'ready')
        assert read(home, cancelled)['items'] == []
        with pytest.raises(RuntimeError):
            read(home, start)
    home.server.stop()
    assert home.server.wait_quiescent(3)
    with sqlite3.connect(backup) as copy, sqlite3.connect(home.queue.db_path) as conn:
        copy.backup(conn)
    home.server.start()
    assert home.client.request('ping', watch='reminders')['reminder_watch'] == 1
    with subscribe(home) as stream:
        restored = notice(stream, 'ready')
        assert cancelled['revision'] == restored['revision']
        assert cancelled['generation'] != restored['generation']
        assert read(home, restored)['items'][0]['id'] == key


def test_s5a_scope_and_access_loss(home):
    assert os.stat(home.path).st_mode & 0o777 == 0o600
    with subscribe(home, 'unrelated') as stream:
        assert json.loads(stream.readline()) == {'kind': 'denied'}
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        with pytest.raises(RuntimeError):
            home.client.request('owner_reminder_watch_snapshot', generation=start['generation'], user='other')
        with home.queue._connect() as conn:
            conn.execute("UPDATE v2_users SET is_active=0")
        assert json.loads(stream.readline()) == {'kind': 'denied'}
        assert stream.readline() == b''
        with pytest.raises(RuntimeError):
            read(home, start)


def test_s5a_capability_rollback_and_owner_ingress_loss(home, monkeypatch):
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        home.server.experimental_owner_ingress = False
        add(home)
        assert json.loads(stream.readline()) == {'kind': 'denied'}
        assert stream.readline() == b''
    home.server.stop()
    assert home.server.wait_quiescent(3)
    monkeypatch.setenv('ALPHONSE_V2_REMINDER_WATCH', '0')
    home.server.experimental_owner_ingress = True
    home.server.start()
    assert home.client.request('ping', watch='reminders') == home.client.ping()
    assert not Path(home.path).exists()
    with pytest.raises(RuntimeError):
        read(home, start)
    assert len(home.client.request('owner_reminder_snapshot', user=home.owner)['items']) == 1


def test_s1_dense_commits_coalesce_without_exposing_unrelated_edits(home, monkeypatch):
    original = reminder_watch.reminder_snapshot
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(reminder_watch, 'reminder_snapshot', counted)
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        with home.queue._connect() as conn:
            for i in range(30):
                conn.execute('UPDATE v2_users SET display_name=?', (f'Unrelated {i}',))
                conn.commit()
        key = add(home)
        changed = notice(stream, 'changed')
        assert changed['revision'] == start['revision'] + 1
        print(f'30 unrelated writes plus one creation, {len(calls) - 1} monitor projections')
        assert read(home, start)['items'][0]['id'] == key


@pytest.mark.parametrize('change', ['cancel', 'expire', 'revoke', 'lost_wake'])
def test_s1_s2_change_during_unrelated_writes(home, ready, monkeypatch, change):
    """Jo cancels a plan or loses a grant while another view updates its cursor."""
    from alphonse.agent_v2.database import AlphonseSQLiteConnection

    _, telegram_id, grant = create(ready)
    local_id = add(home)
    calls = []
    project = reminder_watch.reminder_snapshot

    def counted(*args, **kwargs):
        if kwargs.get('monitor') is not None:
            calls.append(time.monotonic())
        return project(*args, **kwargs)

    monkeypatch.setattr(reminder_watch, 'reminder_snapshot', counted)
    deadline = time.monotonic() + 0.85
    if change == 'expire':
        expiry = datetime.fromisoformat(grant['expires_at'])
        home.queue._owner_schedule_clock = lambda: expiry + timedelta(seconds=time.monotonic() - deadline)

    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        assert {r['id'] for r in read(home, start)['items']} == {local_id, telegram_id}
        calls.clear()
        stop = threading.Event()
        writes = []

        def mark_seen():
            while not stop.wait(0.04):
                ready[2].conversation_store.mark_user_seen(owner_user_id=home.owner)
                writes.append(time.monotonic())

        worker = threading.Thread(target=mark_seen)
        worker.start()
        try:
            time.sleep(0.25)
            assert len(writes) >= 2 and not calls
            before = time.monotonic()
            if change == 'cancel':
                assert home.client.request('owner_reminder_cancel', id=local_id)['status'] == 'cancelled'
            elif change == 'expire':
                before = deadline
            else:
                with monkeypatch.context() as patch:
                    if change == 'lost_wake':
                        patch.setattr(AlphonseSQLiteConnection, '_notify', lambda self: None)
                    result = home.client.request('experimental_owner_reminder_grants', action='revoke',
                                                 destination=grant['destination'], version=grant['version'])
                    assert result['destinations'][0]['status'] == 'revoked'
            updated = notice(stream, 'changed')
            assert updated['revision'] == start['revision'] + 1
            final = read(home, updated)
            lag = time.monotonic() - before
            assert 0 <= lag < (4 if change == 'lost_wake' else 1)
            assert [r['id'] for r in final['items']] == [telegram_id if change == 'cancel' else local_id]
            if change != 'cancel':
                assert 'expires_at' not in final
            time.sleep(0.12)
            assert len(calls) == 1 and writes[-1] > calls[0]
            print(f'{change} {lag * 1000:.1f} ms, {len(writes)} cursor writes, one monitor read')
        finally:
            stop.set()
            worker.join(2)
            assert not worker.is_alive()


def test_s1_dependencies_cover_triggers_cached_statements_and_both_watchers(home):
    from contextlib import closing

    key = add(home)
    with home.queue._connect() as conn:
        conn.execute("""CREATE TRIGGER change_reminder AFTER UPDATE OF display_name ON v2_users
                        BEGIN UPDATE owner_desktop_reminders SET message=NEW.display_name; END""")
    with subscribe(home) as a, subscribe(home) as b:
        first, second = notice(a, 'ready'), notice(b, 'ready')
        assert first['generation'] != second['generation']
        with closing(home.queue._connect()) as writer:
            for label in ('First', 'Second'):
                with writer:
                    writer.execute('UPDATE v2_users SET display_name=?', (label,))
                for stream in (a, b):
                    row, = read(home, notice(stream, 'changed'))['items']
                    assert (row['id'], row['message']) == (key, label)


def test_s1_new_dependencies_after_subscription_and_finalized_origin(home, ready):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import (
        dispatch_telegram_reply, finalize_telegram_reply, stage_telegram_reply,
    )

    queue, atomic, context = ready
    with subscribe(home) as stream:
        start = notice(stream, 'ready')
        assert read(home, start)['items'] == []
        _, key, _ = create(ready)
        assert read(home, notice(stream, 'changed'))['items'][0]['id'] == key
        stage_telegram_reply(atomic, context)
        dispatch_telegram_reply(atomic, context, send=lambda **_: '71')
        finalize_telegram_reply(atomic, context)
        # Let the monitor discover the checkpoint lookup after finalization.
        assert notice(stream, 'heartbeat')['revision'] == start['revision'] + 1
        with queue._connect() as conn:
            conn.execute("UPDATE v2_task_checkpoints SET task_state_json='{}' WHERE task_id=?", (atomic.task.task_id,))
        assert read(home, notice(stream, 'changed'))['items'] == []
